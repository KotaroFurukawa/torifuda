"""Opt-in test after build. Requires the target GPU, no model."""

import ctypes as ct
import json

from torifuda.build import load
from torifuda.cuda import load_torch
from torifuda.system import check_cpu, check_environment, check_gpu, libraries


def main():
    check_environment()
    check_cpu()
    torch = load_torch()
    check_gpu(torch)
    gpu, host = load()
    from torifuda.kernels import Kernels

    kernels = Kernels(libraries=(gpu, host))
    rng = torch.Generator(device="cuda").manual_seed(20261225)
    for n in (1, 257, 4096):
        shape = (n, 4, 2048)
        up = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)
        hn = torch.randn(shape, device="cuda", dtype=torch.float32, generator=rng)
        expected = torch.empty((n, 2048), device="cuda", dtype=torch.float32)
        actual = torch.empty_like(expected)
        kernels("mix", n, up.float(), hn, expected)
        kernels("mix_bf16", n, up, hn, actual)
        if not torch.equal(actual, expected):
            raise RuntimeError("BF16 mixer changed the output")
        del up, hn, actual, expected
    routes = (ct.c_int * 8)(1, 3, 2, 7, 6, 0, 5, 4)
    cache = (ct.c_int * 256)(*([-1] * 256))
    order, plan, table = (ct.c_int * 256)(), (ct.c_int * 1024)(), (ct.c_int * 4096)()
    groups = host.clef_plan(8, 8, routes, cache, order, plan, table)
    if groups != 1 or list(order[:8]) != list(range(8)) or table[0] != 5:
        raise RuntimeError("Incorrect routing")
    gpu.clef_init_v2.restype = gpu.clef_close.restype = ct.c_char_p
    if gpu.clef_init_v2(4096, 4096) or gpu.clef_close():
        raise RuntimeError("Mixer initialization or shutdown failed")
    print(json.dumps({"groups": groups, "libraries": libraries()}))


if __name__ == "__main__":
    main()
