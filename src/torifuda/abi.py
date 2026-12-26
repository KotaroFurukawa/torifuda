"""C ABI expected by the Python runtime. Keep in sync with native/identity.cpp."""

import ctypes as ct

API = 4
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
    "mix_bf16": (I, P, P, P, P),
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


VECTORIZED = ("clef_stage", "clef_stage4", "cpu_matched")


def bind(gpu, host, build_id, built, selected):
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
        if name in VECTORIZED:
            # Resolve all required exports. A CDLL wrapper belongs to one classifier.
            for isa in built:
                fn = getattr(host, name + "_" + isa)
                fn.argtypes, fn.restype = args, result
                if isa == selected:
                    setattr(host, name, fn)
        else:
            fn = getattr(host, name)
            fn.argtypes, fn.restype = args, result
    host.cpu_isa = selected
    host.built_isa = tuple(built)
