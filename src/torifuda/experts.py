"""Run a single sequence in a fixed top-8 order, independent of cache hits."""

import ctypes as ct
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .adaptive import Recent
from .cpu import Share
from .kernels import ptr
from .weights import EXPERT, STRIDE


@dataclass
class Group:
    experts: np.ndarray
    positions: np.ndarray
    from_cache: bool


def extra_available(q4):
    cuda = torch.cuda
    free, _ = cuda.mem_get_info()
    unused = cuda.memory_reserved() - cuda.memory_allocated()
    if free + unused < 2048 * 2**20:
        return False
    # A fresh 1,200 MiB BF16 block can fit without an allocator retry
    # while leaving less than 512 MiB free. Reclaim unused blocks in that
    # interval only. Below 1,200 MiB, reuse or retry is already necessary.
    # Q4 keeps its existing 1,600 MiB threshold for a 1,080 MiB block.
    minimum = (1600 if q4 else 1200 + 512) * 2**20
    if free < minimum and (q4 or free >= 1200 * 2**20):
        cuda.empty_cache()
        free, _ = cuda.mem_get_info()
        return free >= minimum
    return True


class Experts:
    def __init__(self, files, kernels, pool, copy_stream):
        self.k = kernels
        self.files = files
        self.q4 = files.q4
        self.stage = self.k.host.clef_stage4 if self.q4 else self.k.host.clef_stage
        self.tile, self.slots = 8, 68 if self.q4 else 20
        width, dtype = (STRIDE, torch.uint8) if self.q4 else (EXPERT, torch.bfloat16)
        self.indices = np.full((40, 256), -1, dtype=np.int32)
        self.cache = torch.empty((40, self.slots, width), device="cuda", dtype=dtype)
        self.recent = None
        self.route_host = torch.empty((4096, 8), dtype=torch.int32, pin_memory=True)
        self.routed = torch.cuda.Event()
        self.ordered = np.empty(256, dtype=np.int32)
        self.plan = np.empty((256, 4), dtype=np.int32)
        self.copy = copy_stream
        torch.cuda.synchronize()
        self.host = [torch.empty((self.tile, width), pin_memory=True, dtype=dtype) for _ in range(2)]
        self.dev = [torch.empty_like(t, device="cuda") for t in self.host]
        self.maps = torch.empty(4096 * 8 * self.tile + 256 * 8, dtype=torch.int32, pin_memory=True)
        self.filled = [torch.cuda.Event() for _ in range(2)]
        self.used = [torch.cuda.Event() for _ in range(2)]
        self.serial = 0
        self.share = Share(pool)

    def prepare(self, tokens):
        self.uploaded = self.hits = self.active = self.fused = 0
        self.restored = self.promoted = 0
        self.share.reset()
        if tokens > 768:
            self.recent = None
        elif self.recent is None and extra_available(self.q4):
            try:
                self.recent = Recent(16 if self.q4 else 5, width=self.cache.shape[-1], dtype=self.cache.dtype)
            except torch.cuda.OutOfMemoryError:
                # Optional only. Base slots, arithmetic and order stay fixed.
                self.recent = None

    def transfer(self, layer, ids, host, dest, threads):
        a, b = self.files.experts[layer]
        self.stage(len(ids), ct.c_void_p(ids.ctypes.data), ptr(a), ptr(b), ptr(host), threads)
        size = host.numel() * host.element_size()
        self.k.checked("transfer", size, ct.c_void_p(self.copy.cuda_stream), ptr(host), ptr(dest), 4)
        self.uploaded += size

    def load(self, layer, group, selected, sources, extra, threads):
        """Stage only missing rows. Assemble mixed tiles in the original order."""
        m = len(group.experts)
        host_slot = self.serial % 2
        slot = self.serial % len(self.dev)
        self.serial += 1
        host = self.host[host_slot][:m]
        dest = self.dev[slot][:m]
        self.filled[host_slot].synchronize()  # pinned host memory is reusable
        self.copy.wait_event(self.used[slot])  # device buffer is reusable
        if selected is None:
            self.transfer(layer, group.experts, host, dest, threads)
        else:
            if len(selected):
                a, b = self.files.experts[layer]
                self.stage(
                    len(selected), ct.c_void_p(selected.ctypes.data), ptr(a), ptr(b), ptr(host), threads
                )
            stride = host.stride(0) * host.element_size()
            self.uploaded += len(selected) * stride
            self.k.checked(
                "assemble",
                m,
                stride,
                ct.c_void_p(self.copy.cuda_stream),
                ptr(sources),
                ptr(host),
                ptr(self.cache[layer]),
                ptr(extra),
                ptr(dest),
                4,
            )
        self.filled[host_slot].record(self.copy)
        return dest, slot, self.filled[host_slot]

    def stage_routes(self, routes):
        # Start D2H before enqueuing the shared expert. The CPU only waits
        # for this event, which also fences the previous layer's metadata.
        host = self.route_host[: routes.size(0)]
        host.copy_(routes, non_blocking=True)
        self.routed.record()
        return host

    def native_plan(self, routes, cache):
        if routes.is_cuda:
            routes = self.stage_routes(routes)
        if routes.dtype != torch.int32 or routes.shape[1:] != (8,):
            raise ValueError("expected contiguous int32 top-8 routes")
        self.routed.synchronize()
        count = self.k.host.clef_plan(
            routes.numel(),
            self.tile,
            ptr(routes),
            ct.c_void_p(cache.ctypes.data),
            ct.c_void_p(self.ordered.ctypes.data),
            ct.c_void_p(self.plan.ctypes.data),
            ptr(self.maps),
        )
        if count < 1:
            raise RuntimeError("invalid expert routes")
        plans = []
        offset = 0
        maps = self.maps.numpy()
        for first, size, width, hit in self.plan[:count].tolist():
            end = offset + size * width
            pos = maps[offset:end].reshape(size, width)
            plans.append(Group(self.ordered[first : first + size], pos, bool(hit)))
            offset = end
        return plans, offset

    def small_rows(self, first, n):
        if n > 768 or self.tile != 8 or len(first) != 8 or first[4] >= 0:
            return 0
        rows = 4
        while rows > 1 and first[rows // 2] < 0:
            rows //= 2
        return rows

    def layer(self, layer, x, routes):
        n = x.size(0)
        short = n <= 768
        cache_index = self.indices[layer]
        prime = self.slots > 0 and not np.any(cache_index >= 0)
        plans, offset = self.native_plan(routes, cache_index)
        count = sum(len(g.experts) for g in plans)
        self.active += count
        sources = self.maps.numpy()[offset : offset + count]
        restores, promotions = {}, {}
        extra = None
        if self.recent is not None:
            restores, promotions = self.recent.plan(
                layer, self.ordered[:count], self.tile, self.slots if prime else 0, cache_index
            )
            extra = self.recent.data[layer]
            for i, restore in restores.items():
                for row, slot in restore.items():
                    sources[i * self.tile + row] = 256 + slot
                self.restored += len(restore)

        # All hit/miss decisions are made *after* the group boundaries.
        # Fully resident tiles can be interleaved with PCIe reads.
        ready, pending, eligible = [], [], []
        sizes = []
        counts = np.add.reduceat((sources >= 0).astype(np.int32), np.arange(0, count, self.tile))
        self.hits += int(counts.sum())
        for i, (group, hits) in enumerate(zip(plans, counts.tolist(), strict=True)):
            rows = self.small_rows(group.positions[0], n) if short else 0
            sizes.append(rows)
            start = i * self.tile
            ids = group.experts
            table = sources[start : start + len(ids)]
            if group.from_cache:
                ready.append((i, self.cache[layer]))
            elif hits and len(restores.get(i, ())) == len(ids):
                table -= 256
                ready.append((i, extra))
            else:
                selected = ids[table < 0] if hits else None
                pending.append((i, selected))
                # A few incidental hits need not strand an otherwise cheap
                # tile on the GPU. Never skip a write to either cache.
                if (
                    not self.q4
                    and rows
                    and 4 * hits <= len(ids)
                    and i not in promotions
                    and (not prime or start >= self.slots)
                ):
                    eligible.append(i)

        metadata = self.maps[: offset + count].cuda(non_blocking=True)
        stream = torch.cuda.current_stream()
        # The copy stream also consumes the source table. The next layer's
        # routing fence protects the host table, and all copies join this stream.
        self.copy.wait_stream(stream)
        indices = metadata[offset:]
        positions = []
        off = 0
        for g in plans:
            end = off + g.positions.size
            positions.append(metadata[off:end].view(g.positions.shape))
            off = end
        share = self.share if eligible else None
        deferred = (
            share.start(self, layer, x, plans, eligible, sizes, count - int(counts.sum())) if share else ()
        )
        for i in deferred:
            # CPU rows use the original mmap, including any incidental hits.
            self.hits -= int(counts[i])
            self.restored -= len(restores.get(i, ()))
        output = torch.empty((n * 8, 2048), device="cuda", dtype=torch.float32)

        def apply(i, data, slot=None, index=None):
            pos = positions[i]
            size, rows = pos.shape[0], sizes[i]
            if self.q4:
                # One tile on the compute stream, after transfer / cache assembly.
                # Both the short and long paths see the same rounded BF16 rows.
                unpacked = torch.empty((size, EXPERT), dtype=torch.bfloat16, device="cuda")
                self.k("unpack4", size, data, index, unpacked)
                data, index = unpacked, None
            if rows:
                gu = torch.empty((size, rows, 1024), device="cuda", dtype=torch.bfloat16)
                self.k.small(data, index, pos, x, gu, False, rows)
                gate, up = gu.chunk(2, dim=2)
                self.k.small(data, index, pos, F.silu(gate) * up, output, True, rows)
                # The second projection still reads the BF16 device tile.
                if slot is not None:
                    self.used[slot].record(stream)
                self.fused += size
                return
            weights = data.index_select(0, index) if index is not None else data
            gu = weights[:, : 2**21].view(size, 1024, 2048)
            down = weights[:, 2**21 :].view(size, 2048, 512)
            rows = torch.empty((*pos.shape, 2048), dtype=x.dtype, device="cuda")
            self.k("take", pos.numel(), pos, x, rows)
            gate, up = torch.bmm(rows, gu.transpose(1, 2)).chunk(2, dim=2)
            y = torch.bmm(F.silu(gate) * up, down.transpose(1, 2))
            if slot is not None:
                self.used[slot].record(stream)
            self.k("scatter", pos.numel(), pos, y, output)

        def cached(j):
            i, cache = ready[j]
            apply(i, cache, index=indices[i * self.tile : (i + 1) * self.tile])

        threads = 4 if short else 6
        done = 0
        for i, selected in pending:
            if i in deferred:
                continue
            group = plans[i]
            start = i * self.tile
            data, slot, filled = self.load(
                layer, group, selected, indices[start : start + self.tile], extra, threads
            )
            if done < len(ready):
                cached(done)
                done += 1
            stream.wait_event(filled)
            if i in promotions:
                self.recent.fill(layer, data, group.experts, promotions[i])
                self.promoted += len(promotions[i])
            if prime and start < self.slots:
                end = min(start + len(group.experts), self.slots)
                self.cache[layer, start:end].copy_(data[: end - start])
                cache_index[group.experts[: end - start]] = np.arange(start, end)
            apply(i, data, slot)
        for j in range(done, len(ready)):
            cached(j)
        if share is not None:
            share.finish(self.k, output)
        return output
