import ctypes as ct

import numpy as np
import torch
import torch.nn.functional as F

from .kernels import ptr


def activation_table():
    values = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16)
    return F.silu(values.cuda()).cpu()


class Share:
    """Balance eligible work against the remaining PCIe reads in each layer."""

    def __init__(self, pool):
        self.pool = pool
        self.threads = 4
        self.fraction = 0.60
        self.job = None
        self.lut = activation_table()
        self.gate = torch.empty(1024, 1024, dtype=torch.bfloat16)
        self.hidden = torch.empty(1024, 512, dtype=torch.bfloat16)
        self.out = torch.empty(1024, 2048, dtype=torch.bfloat16, pin_memory=True)
        self.inputs = torch.empty_like(self.out, pin_memory=True)
        self.index = torch.empty(1024, dtype=torch.int32, pin_memory=True)
        self.ready = torch.cuda.Event()
        self.reset()

    def reset(self):
        self.count = self.input_bytes = 0

    def start(self, e, layer, x, plans, eligible, sizes, missing):
        # The cheapest work per byte avoided is at the tail of the sorted
        # plan. Cache writes and mostly resident groups were excluded.
        budget = int(missing * self.fraction)
        take = []
        for i in reversed(eligible):
            size = len(plans[i].experts)
            if size > budget:
                break
            budget -= size
            take.append(i)
        if not take:
            return ()
        ids = np.concatenate([plans[i].experts for i in take])
        pos = np.concatenate([plans[i].positions[:, : sizes[i]].ravel() for i in take])
        self.positions = torch.from_numpy(pos).cuda(non_blocking=True)
        # Gather compact inputs before D2H, including padding for the AVX loop.
        indices = self.index[: len(pos)]
        np.floor_divide(np.maximum(pos, 0), 8, out=indices.numpy())
        gathered = x.index_select(0, indices.cuda(non_blocking=True))
        self.inputs[: len(pos)].copy_(gathered, non_blocking=True)
        self.ready.record()
        self.input_bytes += gathered.numel() * gathered.element_size()
        a, b = e.files.experts[layer]
        self.count += len(ids)
        # Consecutive groups of the same row width share one OpenMP team.
        chunks = {}
        for i in take:
            rows = sizes[i]
            chunks[rows] = chunks.get(rows, 0) + len(plans[i].experts)

        def compute():
            self.ready.synchronize()
            first = offset = 0
            for rows, count in chunks.items():
                if e.k.host.cpu_matched(
                    rows,
                    self.threads,
                    count,
                    ptr(a),
                    ptr(self.inputs[offset:]),
                    ptr(self.gate),
                    ptr(self.hidden),
                    ptr(self.out[offset:]),
                    ct.c_void_p(ids[first:].ctypes.data),
                    ptr(b),
                    ptr(self.lut),
                ):
                    raise RuntimeError("CPU share")
                first += count
                offset += rows * count

        self.job = self.pool.submit(compute)
        return set(take)

    def finish(self, k, output):
        if self.job is not None:
            self.job.result()
            self.job = None
            n = self.positions.numel()
            k("scatter", n, self.positions, self.out[:n].cuda(non_blocking=True), output)
            # Next use occurs only after the following D2H routing fence.
