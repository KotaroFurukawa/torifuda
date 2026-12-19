"""Opt-in CUDA test. Use synthetic rows before conversion, then sample a verified pack."""

import argparse
import json
from pathlib import Path

from torifuda import packing as q
from torifuda.cuda import load_torch
from torifuda.system import check_cpu, check_environment, check_gpu
from torifuda.verify import authorize


def reference(torch, packed):
    # Decode directly on CPU. The two halves of a pair share their scale.
    pairs = packed[:, : q.ELEMENTS // 2].int()
    scales = packed[:, q.ELEMENTS // 2 :].view(torch.float16).float()
    signed = torch.stack([pairs % 16, pairs // 16], dim=2).reshape(-1, 32) - 8
    return (signed * scales.reshape(-1, 1)).bfloat16().reshape(-1, q.ELEMENTS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--cpu-isa", choices=("auto", "avx2", "avx512"), default="auto")
    args = parser.parse_args()
    check_environment()
    check_cpu(args.cpu_isa)
    torch = load_torch()
    check_gpu(torch)
    from torifuda.kernels import Kernels, ptr
    from torifuda.weights import mapped

    from torifuda.build import load

    k = Kernels(libraries=load(args.cpu_isa))

    def compare(packed, ids):
        ref = reference(torch, packed[ids])
        staged = torch.empty((len(ids), q.STRIDE), dtype=torch.uint8, pin_memory=True)
        rows = torch.tensor(ids, dtype=torch.int32)
        k.host.clef_stage4(len(ids), ptr(rows), ptr(packed), None, ptr(staged), 4)
        if not torch.equal(packed[ids], staged):
            raise RuntimeError("Q4 staging error")
        for source, index in ((staged, None), (packed, rows.cuda())):
            out = torch.empty_like(ref, device="cuda")
            k("unpack4", len(ids), source.cuda(), index, out)
            if not torch.equal(ref.view(torch.int16), out.cpu().view(torch.int16)):
                raise RuntimeError("Q4 unpack disagrees with independent CPU decode")
        print(
            json.dumps({"rows": ids, "checked_values": ref.numel(), "mode": ["staged", "indexed"]}),
            flush=True,
        )

    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(2304)
        x = torch.randn(3, q.ELEMENTS, dtype=torch.bfloat16, device="cuda")
        groups = x.view(-1, 32)
        groups[0].zero_()
        groups[1].fill_(1.0)
        groups[2].fill_(-1.0)
        groups[3] = torch.arange(32, device="cuda") % 16 - 8
        payload, scales, stats = q.quantize(x)
        packed = torch.cat([payload.view(3, -1), scales.view(torch.uint8).view(3, -1)], 1).cpu()
        restored = reference(torch, packed)
        if not torch.equal(x[0, :128].cpu(), restored[0, :128]):
            raise RuntimeError("Q4 constant, extreme or zero block")
        delta = (x.cpu().float() - restored.float()).norm().item() / x.float().norm().item()
        if not 0 < delta < 0.11 or abs(delta - (stats[1] / stats[0]).sqrt().item()) > 0.001:
            raise RuntimeError("Unexpected Q4 error")
        print(json.dumps({"relative_l2_bf16": delta}), flush=True)
        compare(packed, [2, 0, 1])
        if args.source:
            root = authorize(args.source, format="q4")
            for i in (0, 19, 39):
                data = torch.frombuffer(mapped(root / q.layer_name(i)), dtype=torch.uint8).view(256, q.STRIDE)
                compare(data, [255, 0, 1, 7, 92, 94, 127, 128])
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
