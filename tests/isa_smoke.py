"""Opt-in CPU/GPU projection agreement without model files."""

import argparse
import json

from torifuda.build import load
from torifuda.cuda import load_torch
from torifuda.system import ISA_CHOICES, check_cpu, check_environment, check_gpu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-isa", choices=ISA_CHOICES, default="auto")
    args = parser.parse_args()
    check_environment()
    check_cpu(args.cpu_isa)
    torch = load_torch()
    check_gpu(torch)
    from torch.nn.functional import silu

    from torifuda.cpu import activation_table
    from torifuda.kernels import Kernels, ptr

    k = Kernels(libraries=load(args.cpu_isa))
    dt = torch.bfloat16
    torch.manual_seed(2026)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        lut = activation_table()
        for n in (1, 3, 8):
            gate = torch.randn((n, 1024, 2048), dtype=dt) * 0.125
            down = torch.randn((n, 2048, 512), dtype=dt) * 0.125
            indices = torch.arange(n - 1, -1, -1, dtype=torch.int32)
            tile = torch.empty((n, 3145728), dtype=dt, pin_memory=True)
            k.host.clef_stage(n, ptr(indices), ptr(gate), ptr(down), ptr(tile), 4)
            expected = torch.cat((gate.flatten(1), down.flatten(1)), dim=1).flip(0)
            if not torch.equal(tile, expected):
                raise RuntimeError("Incorrect BF16 staging")
            for rows in (1, 2, 4):
                x = torch.randn((rows * n, 2048), dtype=dt)
                up = torch.empty((n, rows, 1024), dtype=dt)
                hidden = torch.empty((n, rows, 512), dtype=dt)
                result = torch.empty_like(x)
                if k.host.cpu_matched(
                    rows,
                    4,
                    n,
                    ptr(gate),
                    ptr(x),
                    ptr(up),
                    ptr(hidden),
                    ptr(result),
                    ptr(indices),
                    ptr(down),
                    ptr(lut),
                ):
                    raise RuntimeError("CPU projection failed")
                pos = torch.full((n, 8), -1, dtype=torch.int32)
                pos[:, :rows] = 8 * torch.arange(n * rows, dtype=torch.int32).view(n, rows)
                dev = tile.cuda()
                ref = torch.empty_like(up, device="cuda")
                k.small(dev, None, pos.cuda(), x.cuda(), ref, False, rows)
                g, u = ref.chunk(2, dim=2)
                intermediate = silu(g) * u
                y = torch.empty((n * rows * 8, 2048), dtype=torch.float32, device="cuda")
                k.small(dev, None, pos.cuda(), intermediate, y, True, rows)
                for label, a, b in (
                    ("gate_up", up, ref),
                    ("hidden", hidden, intermediate),
                    ("down", result, y[::8].bfloat16()),
                ):
                    if not torch.equal(a.view(torch.int16), b.cpu().view(torch.int16)):
                        raise RuntimeError("CPU/GPU rounding mismatch at " + label)
                print(
                    json.dumps(
                        {
                            "isa": k.host.cpu_isa,
                            "experts": n,
                            "rows": rows,
                            "compared": up.numel() + hidden.numel() + result.numel(),
                        }
                    ),
                    flush=True,
                )
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
