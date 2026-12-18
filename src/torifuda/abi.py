"""C ABI expected by the Python runtime. Keep in sync with native/identity.cpp."""

import ctypes as ct

API = 2
I = ct.c_int
P = ct.c_void_p

# Every GPU entry point returns a nullable error string. Streams are pointers.
GPU = {
    "init_v2": (I, I),
    "close": (),
    "gdn": (I, P, I) + (P,) * 9,
    "attn": (I, P, I) + (P,) * 10,
    "rows": (I,) + (P,) * 5,
    "ple": (I, P) + (P,) * 9,
    "norm": (I, P, P, P, P),
    "mix": (I, P, P, P, P),
    "inject": (I, P, P, P, P),
    "route": (I, P, P, P, P),
    "merge": (I, P) + (P,) * 6,
    "transfer": (I, P, P, P, I),
    "assemble": (I, I, P) + (P,) * 5 + (I,),
    "small": (I, I, P) + (P,) * 5 + (I,),
    "unpack4": (I, P, P, P, P),
    "take": (I, P, P, P, P),
    "scatter": (I, P, P, P, P),
}
HOST = {
    "clef_gather": (None, (I, P, P, P)),
    "clef_stage": (None, (I, P, P, P, P, I)),
    "clef_stage4": (None, (I, P, P, P, P, I)),
    "clef_plan": (I, (I, I) + (P,) * 5),
    "cpu_matched": (I, (I, I, I) + (P,) * 8),
}


def bind(gpu, host, build_id):
    """Check both identities and resolve the entire ABI before initialization."""
    for lib in (gpu, host):
        lib.torifuda_api.argtypes = ()
        lib.torifuda_api.restype = I
        lib.torifuda_build_id.argtypes = ()
        lib.torifuda_build_id.restype = ct.c_char_p
        if lib.torifuda_api() != API or lib.torifuda_build_id() != build_id.encode("ascii"):
            raise ValueError("Native API or build ID mismatch")
    for name, args in GPU.items():
        fn = getattr(gpu, "clef_" + name)
        fn.argtypes, fn.restype = args, ct.c_char_p
    for name, (result, args) in HOST.items():
        fn = getattr(host, name)
        fn.argtypes, fn.restype = args, result
