"""Bindings for the two locally built shared libraries."""

import ctypes as ct

import torch

from .abi import GPU
from .build import load


def ptr(tensor):
    if tensor is None:
        return None
    if not tensor.is_contiguous():
        raise ValueError("non-contiguous native argument")
    return ct.c_void_p(tensor.data_ptr())


class Kernels:
    def __init__(self, capacity=None, libraries=None):
        self.gpu, self.host = load() if libraries is None else libraries
        self.functions = {name: getattr(self.gpu, "clef_" + name) for name in GPU}
        self.state = "idle"
        if capacity is not None:
            self.checked("init_v2", capacity, capacity)

    def checked(self, name, *args):
        # An interrupt crossing ctypes can hide a successful acquisition.
        # Only a returned status can establish ownership or confirm release.
        if name == "init_v2":
            self.state = "unknown"
        error = self.functions[name](*args)
        if name == "init_v2":
            if not error:
                self.state = "active"
            elif b" / cleanup " not in error:
                # The v2 ABI reports secondary rollback errors with this prefix.
                self.state = "idle"
        elif name == "close" and not error:
            self.state = "closed"
        if error:
            raise RuntimeError(f"{name} {error.decode()}")

    def __call__(self, name, n, *tensors, offset=0):
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        args = (offset,) if name in ("attn", "gdn") else ()
        self.checked(name, n, stream, *args, *map(ptr, tensors))

    def small(self, data, index, positions, x, out, down, rows):
        self.checked(
            "small",
            positions.size(0),
            rows,
            ct.c_void_p(torch.cuda.current_stream().cuda_stream),
            ptr(data),
            ptr(index),
            ptr(positions),
            ptr(x),
            ptr(out),
            int(down),
        )
