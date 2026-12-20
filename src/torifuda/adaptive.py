"""Additional expert slots for short requests with a fixed base cache.

Ranks always refer to the full canonical order, including base cache hits.
Only non-base rows are eligible for promotion. An active row is never a replacement candidate.
"""

import numpy as np
import torch

from .weights import EXPERT


class Recent:
    def __init__(self, slots, layers=40, *, width=EXPERT, dtype=torch.bfloat16):
        self.slots = slots
        self.data = torch.empty((layers, slots, width), dtype=dtype, device="cuda")
        self.residents = np.full((layers, slots), -1, dtype=np.int32)
        self.score = np.zeros((layers, 256), dtype=np.float32)

    def plan(self, layer, ordered, tile, skip, base):
        # ordered holds all active ids, sorted by descending token count.
        # During the first decision the first skip rows fill the base cache.
        ids = ordered[skip:]
        eligible = base[ids] < 0
        resident = self.residents[layer]
        rank = np.full(256, -1, dtype=np.int32)
        rank[ids] = np.arange(skip, len(ordered))
        restore = {}
        replace = []
        for slot, expert in enumerate(resident.tolist()):
            ix = int(rank[expert]) if expert >= 0 else -1
            if ix >= 0:
                restore.setdefault(ix // tile, {})[ix % tile] = slot
            else:
                replace.append(slot)
        # Favor recently repeated selections. Original token-count order
        # breaks ties. Hits keep their row until an input stops using it.
        score = self.score[layer]
        score *= 0.5
        score[ids[eligible]] += 1.0
        promote = {}
        if replace and len(ids):
            candidates = score[ids]
            candidates[~eligible] = -1
            used = rank[resident[resident >= 0]]
            candidates[used[used >= 0] - skip] = -1
            for j, slot in zip(np.argsort(-candidates, kind="stable"), replace):
                if candidates[j] < 0:
                    break
                group, row = divmod(int(j) + skip, tile)
                promote.setdefault(group, []).append((row, slot))
        return restore, promote

    def fill(self, layer, data, experts, promote):
        for row, slot in promote:
            self.data[layer, slot].copy_(data[row])
            self.residents[layer, slot] = experts[row]
