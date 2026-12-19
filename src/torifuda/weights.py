"""Read-only file-backed model with separate gate/up and down expert matrices."""

import json
import math
import mmap
import struct

import torch

from .packing import COMMON, ELEMENTS, STRIDE, TABLES, layer_name
from .verify import FILES

BASE = "model.language_model.layers."
PLE = BASE + "1.ple.ple_embedding."
EXPERT = ELEMENTS


def header(mm):
    (length,) = struct.unpack_from("<Q", mm)
    if not 0 < length <= 16 * 2**20 or length + 8 > len(mm):
        raise ValueError("Invalid safetensors header")
    return json.loads(mm[8 : 8 + length]), 8 + length


def mapped(path):
    # MAP_PRIVATE. No updates to the originals. The returned tensors own
    # references to the same mmap and do not allocate a second CPU copy.
    with path.open("rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)


class ModelFiles:
    def __init__(self, root, format):
        self.q4 = format == "q4"
        self.dense = {}
        self.experts = []
        self.ple = []
        if self.q4:
            index = None
            names = (*TABLES, COMMON)
        else:
            index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
            names = sorted(set(index.values()))
            if set(names) - FILES.keys():
                raise ValueError("Unexpected shard")
        for filename in names:
            mm = mapped(root / filename)
            specs, start = header(mm)
            # Each PLE lookup needs 256 bytes. Kernel sequential read-ahead
            # for a miss would pull in many unused pages.
            if any(".ngram_embedding." in key for key in specs):
                mm.madvise(mmap.MADV_RANDOM)
            for key, entry in specs.items():
                if key == "__metadata__" or key.startswith("mtp."):
                    continue
                if index is not None and index[key] != filename:
                    raise ValueError(key)
                lo, hi = entry["data_offsets"]
                dtype = {"BF16": torch.bfloat16, "I64": torch.int64}[entry["dtype"]]
                if (
                    not 0 <= lo < hi <= len(mm) - start
                    or lo % dtype.itemsize
                    or hi - lo != math.prod(entry["shape"]) * dtype.itemsize
                    or key in self.dense
                ):
                    raise ValueError("Invalid tensor layout")
                data = torch.frombuffer(
                    mm, dtype=dtype, count=(hi - lo) // dtype.itemsize, offset=start + lo
                ).view(entry["shape"])
                self.dense[key] = data
        for i in range(128):
            table = self.dense.pop(PLE + f"ngram_embedding.shard_{i}.weight")
            if table.shape != (1250028, 128):
                raise ValueError("PLE layout")
            self.ple.append(table)
        self.tables = torch.tensor([v.data_ptr() for v in self.ple], dtype=torch.int64)
        self.hash_params = [
            self.dense.pop(PLE + key)
            for key in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
        ]
        for i in range(40):
            if self.q4:
                data = torch.frombuffer(mapped(root / layer_name(i)), dtype=torch.uint8).view(256, STRIDE)
                self.experts.append((data, None))
                continue
            key = BASE + f"{i}.mlp.experts."
            gate = self.dense.pop(key + "gate_up_proj")
            down = self.dense.pop(key + "down_proj")
            if (
                gate.shape != (256, 1024, 2048)
                or down.shape != (256, 2048, 512)
                or gate.dtype != torch.bfloat16
                or down.dtype != torch.bfloat16
            ):
                raise ValueError(key)
            self.experts.append((gate, down))
        self.embed = self.dense.pop("model.language_model.embed_tokens.weight")
        self.output = self.dense.pop("lm_head.weight")
        for key, value in self.dense.items():
            v = value.cuda()
            if key.endswith("A_log"):
                v = -v.float().exp()
            elif key.endswith(("q_norm.weight", "k_norm.weight", "layernorm.weight")):
                v = 1 + v.float()
            elif not key.startswith("model.visual.") and (v.ndim != 2 or v.shape[0] == 1):
                v = v.float()
            self.dense[key] = v

    def warm(self, stopping=None):
        # Touch a word per 4 KiB page through the actual private mappings.
        for pair in self.experts:
            for v in pair:
                if v is None:
                    continue
                if stopping is not None and stopping():
                    return
                v.view(torch.int16).view(-1)[::2048].sum().item()
