"""Run each sequence in its own top-8 order, independent of weight reuse."""

import ctypes as ct
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .adaptive import Recent, RecentBatch
from .cpu import Share
from .kernels import ptr
from .protocol import CONTEXT
from .system import MIN_FREE, Q4_CACHES, SetupError, cache_slots
from .weights import EXPERT, STRIDE

Q4_SLOT_BYTES = 40 * STRIDE
BASE_RESERVE = 4096 << 20  # long sequences, images, staging and allocator overhead
RECENT_RESERVE = 1024 << 20


def check_startup_cache(expert_cache, free):
    if expert_cache == "large-base":
        extra = Q4_CACHES[expert_cache][0] - Q4_CACHES["standard"][0]
        require_free(free, MIN_FREE + extra * Q4_SLOT_BYTES)


def require_free(free, required):
    if free < required:
        raise SetupError(
            f"large-base needs {required >> 20} MiB free at this stage, "
            f"found {free >> 20} MiB. Use standard or free GPU memory"
        )


def room_for(required):
    # Reserved blocks may be fragmented. Count only actual free bytes.
    cuda = torch.cuda
    free, _ = cuda.mem_get_info()
    if free < required and free + cuda.memory_reserved() - cuda.memory_allocated() >= required:
        cuda.empty_cache()
        free, _ = cuda.mem_get_info()
    return free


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
    def __init__(self, files, kernels, pool, copy_stream, expert_cache="standard"):
        self.k = kernels
        self.files = files
        self.q4 = files.q4
        self.stage = self.k.host.clef_stage4 if self.q4 else self.k.host.clef_stage
        self.tile = 8
        self.requested = expert_cache
        self.slots, self.short_slots = cache_slots("q4" if self.q4 else "bf16", expert_cache)
        self.reason = "not_started"
        self._recent_reason = None
        self.optional_ooms = 0
        width, dtype = (STRIDE, torch.uint8) if self.q4 else (EXPERT, torch.bfloat16)
        self.indices = np.full((40, 256), -1, dtype=np.int32)
        if expert_cache == "large-base":
            required = self.slots * Q4_SLOT_BYTES + BASE_RESERVE
            require_free(room_for(required), required)
        # The base cache is mandatory. Never catch an allocation failure here.
        self.cache = torch.empty((40, self.slots, width), device="cuda", dtype=dtype)
        if expert_cache == "large-base":
            require_free(torch.cuda.mem_get_info()[0], BASE_RESERVE)
        self.recent = None
        self.route_host = torch.empty((4096, 8), dtype=torch.int32, pin_memory=True)
        self.routed = torch.cuda.Event()
        self.ordered = np.empty(256, dtype=np.int32)
        self.plan = np.empty((256, 4), dtype=np.int32)
        self.copy = copy_stream
        self.pending = None
        torch.cuda.synchronize()
        self.host = [torch.empty((self.tile, width), pin_memory=True, dtype=dtype) for _ in range(2)]
        self.dev = [torch.empty_like(t, device="cuda") for t in self.host]
        # clef_plan pads each expert by at most 7 positions plus one index,
        # independently for each of up to eight requests.
        # Reserve one more index per possible recent row for batch writeback.
        capacity = CONTEXT * 8 * self.tile + 8 * 256 * 8 + self.short_slots
        self.maps = torch.empty(capacity, dtype=torch.int32, pin_memory=True)
        self.filled = [torch.cuda.Event() for _ in range(2)]
        self.used = [torch.cuda.Event() for _ in range(2)]
        self.serial = 0
        self.share = Share(pool)

    def status(self):
        return {
            "requested": self.requested,
            "base": self.slots,
            "short_limit": self.short_slots,
            "recent": self.recent.slots if self.recent is not None else 0,
            "reason": self.reason,
            "optional_ooms": self.optional_ooms,
        }

    def reset(self):
        self.uploaded = self.hits = self.active = self.fused = 0
        self.restored = self.promoted = 0
        self.share.reset()

    def prepare(self, tokens, *, fallback=None):
        self.reset()
        self._prepare_recent(tokens)
        # Serial recovery can change capacity mid-group. Keep the admission
        # failure visible until the next independent group or single request.
        self.reason = fallback or self._recent_reason

    def shared_pool(self, tokens):
        """Admit a group before inference. Only optional allocation can fall back."""
        recent = self.requested == "large-recent"
        if recent and (self.recent is None or self.recent.slots != self.short_slots):
            return None
        # The last inference joined the copy stream and completed all CPU work.
        torch.cuda.synchronize()
        if not recent:
            self.recent = None
            self.reason = None
            self.reset()
        pool, reason = self._allocate_pool(tokens)
        self.reason = "shared" if pool is not None and not recent else reason
        return pool

    def _allocate_pool(self, tokens):
        # Preserve 1 GiB of headroom plus 128 KiB/token for retained states.
        # This is an admission estimate, not a guarantee against fragmentation.
        reserve = RECENT_RESERVE + tokens * (128 << 10)
        required = 256 * STRIDE + reserve
        if room_for(required) < required:
            return None, "shared_space"
        try:
            pool = torch.empty((256, STRIDE), dtype=torch.uint8, device="cuda")
        except torch.cuda.OutOfMemoryError:
            self.optional_ooms += 1
            return None, "shared_oom"
        if torch.cuda.mem_get_info()[0] < reserve:
            del pool
            torch.cuda.empty_cache()
            return None, "shared_headroom"
        return pool, None

    def _prepare_recent(self, tokens):
        if tokens > 768:
            # All copies joined the compute stream and infer synchronized it
            # before returning the previous result. Discard data and indices together.
            self.recent = None
            self._recent_reason = "long_input"
        elif self.recent is None:
            self._recent_reason = None
            if self.requested == "large-recent":
                required = self.short_slots * Q4_SLOT_BYTES + RECENT_RESERVE
                if room_for(required) >= required:
                    self._allocate_recent(self.short_slots)
                    if self.recent is not None:
                        if torch.cuda.mem_get_info()[0] >= RECENT_RESERVE:
                            return
                        self.recent = None
                        torch.cuda.empty_cache()
                        self._recent_reason = "large_headroom"
                else:
                    self._recent_reason = "large_space"
            if extra_available(self.q4):
                self._allocate_recent(Q4_CACHES["standard"][1] if self.q4 else 5)
            else:
                self._recent_reason = self._recent_reason or "standard_space"

    def _allocate_recent(self, slots):
        try:
            self.recent = Recent(slots, width=self.cache.shape[-1], dtype=self.cache.dtype)
        except torch.cuda.OutOfMemoryError:
            # Only an optional block allocation can fall back. All CUDA
            # errors from inference, synchronization and the free checks propagate.
            self.optional_ooms += 1
            self._recent_reason = "large_oom" if slots == Q4_CACHES["large-recent"][1] else "standard_oom"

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

    def native_plan(self, routes, cache, start=0):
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
            ptr(self.maps[start:]),
        )
        if count < 1:
            raise RuntimeError("invalid expert routes")
        plans = []
        offset = 0
        maps = self.maps.numpy()[start:]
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

    def _project(self, x, output, pos, rows, data, index, slot, stream):
        size = pos.size(0)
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
        # The next routing fence protects the host table. Native assemble
        # reads the device indices on the copy stream, so keep them alongside
        # the persistent tiles even if the caller clears exception frames.
        self.pending = metadata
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
            self._project(x, output, positions[i], sizes[i], data, index, slot, stream)

        def cached(j):
            i, cache = ready[j]
            apply(i, cache, index=indices[i * self.tile : (i + 1) * self.tile])

        # Four workers can keep up with Q4 transfers even on long inputs.
        # Keep the larger BF16 tiles on their original schedule.
        threads = 4 if self.q4 or short else 6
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
        self.pending = None  # all transfers joined the allocating stream
        return output

    def _shared_plan(self, layer, routes, lengths, recent=None):
        # Pool slots start with the base cache in its original order. Assign
        # new rows on first use. Only the staging order depends on other inputs.
        slots = self.indices[layer].copy()
        base = int(np.count_nonzero(slots >= 0))
        if recent is not None:
            base = recent.include(slots, base)
        missing = []
        prime = 0
        jobs = [[] for _ in range(256 // self.tile + 1)]
        offset = start = 0
        maps = self.maps.numpy()
        for seq, n in enumerate(lengths):
            plans, width = self.native_plan(routes[start : start + n], slots, offset)
            start += n
            count = sum(len(g.experts) for g in plans)
            self.active += count
            ids = self.ordered[:count]
            if seq == 0 and not base:
                prime = min(count, self.slots)
            if recent is not None:
                recent.advance(ids, self.tile, prime if seq == 0 else 0)
            new = ids[slots[ids] < 0]
            begin = base + len(missing)
            slots[new] = np.arange(begin, begin + len(new))
            missing.extend(new.tolist())
            self.hits += count - len(new)

            # One clef_plan per request, with local positions, widths and
            # small-row decisions. Only its source indices refer to the pool.
            index = offset + width
            maps[index : index + count] = slots[ids]
            for g in plans:
                size, cols = g.positions.shape
                rows = self.small_rows(g.positions[0], n)
                last = int(maps[index : index + size].max())
                # Independent tiles can run as soon as their last row arrives.
                ready = 0 if last < base else 1 + (last - base) // self.tile
                jobs[ready].append((seq, offset, size, cols, rows, index))
                offset += g.positions.size
                index += size
            offset = index
        if recent is not None:
            restored, promoted = recent.finish(slots, maps[offset:])
            self.restored += restored
            self.promoted += promoted
            offset += recent.write
        metadata = self.maps[:offset].cuda(non_blocking=True)
        return base, prime, np.asarray(missing, dtype=np.int32), metadata, jobs

    def shared_layer(self, layer, xs, routes, pool):
        """Reuse packed rows in this layer; project and scatter per input."""
        lengths = [x.size(0) for x in xs]
        recent = None
        if self.recent is not None:
            recent = RecentBatch(self.recent, layer, self.indices[layer])
        prefix, prime, missing, metadata, jobs = self._shared_plan(layer, routes, lengths, recent)
        stream = torch.cuda.current_stream()
        # The last routing fence has joined all previous pool readers.
        # Also fence allocator reuse before writing from the copy stream.
        self.copy.wait_stream(stream)
        base = prefix - recent.live if recent is not None else prefix
        if base:
            pool[:base].copy_(self.cache[layer, :base])
        if recent is not None and recent.live:
            pool[base:prefix].copy_(self.recent.data[layer, : recent.live])
        outputs = [torch.empty((n * 8, 2048), device="cuda", dtype=torch.float32) for n in lengths]
        filled = None
        for k, work in enumerate(jobs):
            if filled is not None:
                stream.wait_event(filled)
            # The next PCIe transfer overlaps the projections already ready.
            start = k * self.tile
            ids = missing[start : start + self.tile]
            if len(ids):
                slot = self.serial % len(self.host)
                self.serial += 1
                filled = self.filled[slot]
                filled.synchronize()
                dest = pool[prefix + start : prefix + start + len(ids)]
                self.transfer(layer, ids, self.host[slot][: len(ids)], dest, 4)
                filled.record(self.copy)
            for seq, off, size, cols, rows, index in work:
                pos = metadata[off : off + size * cols].view(size, cols)
                self._project(
                    xs[seq], outputs[seq], pos, rows, pool, metadata[index : index + size], None, stream
                )
            if not len(ids):
                break
        if prime:
            # Match the first standalone decision even on a cold batch.
            self.cache[layer, :prime].copy_(pool[:prime])
            self.indices[layer, missing[:prime]] = np.arange(prime)
        if recent is not None and recent.write:
            # All transfers have joined. Projections and the final gather
            # run in order on the compute stream, before the next layer.
            target = self.recent.data[layer, : recent.write]
            torch.index_select(pool, 0, metadata[-recent.write :], out=target)
        return outputs
