"""Host checks that run before loading native CPU or CUDA code."""

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
# Include SSE and POPCNT enabled by the compiler along with AVX2.
AVX2 = frozenset(["pni", "ssse3", "sse4_1", "sse4_2", "popcnt", "xsave", "avx", "avx2", "fma"])
TARGETS = {
    "avx2": AVX2,
    "avx512": AVX2.union(["avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"]),
}
ISA_CHOICES = ("auto", *TARGETS)
MIN_FREE = 11 * 2**30
Q4_CACHES = {"standard": (68, 16), "large-base": (128, 16), "large-recent": (68, 76)}


def cache_slots(format, expert_cache):
    if not isinstance(expert_cache, str) or expert_cache not in Q4_CACHES:
        raise SetupError("Expected expert cache standard, large-base or large-recent")
    if format == "q4":
        return Q4_CACHES[expert_cache]
    if expert_cache != "standard":
        raise SetupError("Large expert caches require Q4 (--format q4)")
    return 20, 5


class CleanupNote(str):
    """A fixed stage description that the CLI may forward to stderr."""


class SetupError(RuntimeError):
    """Safe diagnostic for an unmet setup requirement."""


# Strata's q4_lite CUDA prefill on sm_86 / sm_89. Recheck these entry switches
# when changing the gitlink, geometry, KV format or supported devices.
_PREFILL_SWITCHES = (
    # Device dispatch (emulate.hpp, nv8211.hpp).
    "STRATA_EMULATE_CC",
    "STRATA_NV8211",
    "STRATA_SM86_PERF",
    "STRATA_SM89_PERF",
    # q4_gdn.cu, q4_gdn_tc.cu and the remainder in verify_kernels.cu.
    "STRATA_Q4_NO_CHUNK",
    "STRATA_Q4_PF_GDN_TC",
    # A 64-token prefix (<128) takes gdn_chunk.cu and can print to stdout.
    "STRATA_GDN_CHUNK_PROF",
    "STRATA_Q4_GDN_TC_TILES",
    "STRATA_Q4_GDN_TC_NORM",
    "STRATA_Q4_M_NORM_FUSE",
    "STRATA_Q4_GDN_FUSE_IN",
    "STRATA_Q4_GDN_FUSE_IN_EXACT",
    "STRATA_GDN_SPLIT",
    "STRATA_GDN_W64_PIPE",
    "STRATA_GDN_BV8",
    # Attention state, optional LSA scans, scores, top-k and FP16 KV
    # prompt attention. Q4_ARCH also enables GDN normalization fusion.
    "STRATA_Q4_ARCH",
    "STRATA_Q4_ARCH_EXACT",
    "STRATA_QSA_WARD_LSA",
    "STRATA_QSA_LSA_SCAN",
    "STRATA_QSA_WARP",
    "STRATA_SELECT_TC_V2",
    "STRATA_SELECT_F16",
    "STRATA_TOPK_OLD",
    "STRATA_TOPK_CAPACITY_GUARD",
    "STRATA_TOPK_ACTIVE_ANY",
    "STRATA_TOPK_WIDE_V2",
    "STRATA_TOPK_512",
    "STRATA_QSA_PA_V3",
)


if sys.platform == "linux":
    # Reuse the function, never its result. PyDLL keeps the GIL during getenv.
    _getenv = ctypes.PyDLL(None).getenv
    _getenv.argtypes = (ctypes.c_char_p,)
    _getenv.restype = ctypes.c_char_p


def check_environment():
    """Check the same environment as Strata, including libc-only changes."""
    if sys.platform != "linux":
        return  # check_cpu reports unsupported hosts
    # os.environ can be stale in either direction.
    for name in _PREFILL_SWITCHES:
        if _getenv(name.encode("ascii")) is not None:  # even an empty NO_CHUNK counts
            raise SetupError("Unsupported Strata setting: " + name)
    # attn_global_init always sets ROPE_TABLE to 1 and sets ATTN_DAILY
    # only if absent. Preserve conflicting caller state by stopping first.
    if _getenv(b"STRATA_ROPE_TABLE") not in (None, b"1"):
        raise SetupError("Unsupported Strata setting: STRATA_ROPE_TABLE")


def check_cpu(request="auto", built=tuple(TARGETS)):
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise SetupError("Linux x86-64 required")
    if request not in ISA_CHOICES:
        raise SetupError("Expected CPU ISA auto, avx2 or avx512")
    # Linux reports AVX flags only with the corresponding OS state support.
    flags = [
        set(line.split(":", 1)[1].split())
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("flags") and ":" in line
    ]
    features = set.intersection(*flags) if flags else set()
    selected = request
    if request == "auto":
        selected = "avx512" if "avx512" in built and TARGETS["avx512"] <= features else "avx2"
    missing = TARGETS[selected] - features
    if missing:
        raise SetupError("Missing CPU/OS support for " + ", ".join(sorted(missing)))
    if selected not in built:
        raise SetupError(f"CPU path {selected} is absent. Run torifuda build --cpu-isa {selected}")
    return selected


def check_gpu(torch):
    from .cuda import COMPONENTS, runtime

    loaded = runtime(torch)
    count = torch.cuda.device_count()
    select = "Select exactly one sm_86 or sm_89 (experimental) GPU with CUDA_VISIBLE_DEVICES and restart"
    if count == 0:
        raise SetupError(f"0 visible CUDA GPUs. Check the NVIDIA driver and GPU access. {select}")
    if count != 1:
        raise SetupError(f"{count} visible CUDA GPUs. {select}")
    name = torch.cuda.get_device_name()
    major, minor = torch.cuda.get_device_capability()
    capability = f"{major}.{minor}"
    device = f"{name} (compute capability {capability})"
    if (major, minor) not in ((8, 6), (8, 9)):
        raise SetupError(f"Unsupported GPU {device}. {select}")
    free, total = torch.cuda.mem_get_info()
    if free < MIN_FREE:
        raise SetupError(
            f"{device} has {free // 2**20} MiB available. "
            "Startup requires at least 11 GiB of free VRAM. Free GPU memory and retry"
        )
    return {
        "name": name,
        "capability": capability,
        "build_target": COMPONENTS["arch"],
        "free": free,
        "total": total,
        "torch_cuda": torch.version.cuda,
        "cudart": loaded,
    }


def libraries():
    names = ("libtorifuda", "libcuda", "libcublas", "libtorch", "libgomp", "libcudnn")
    return sorted(
        {
            line.split(maxsplit=5)[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if any("/" + name in line for name in names)
        }
    )


def doctor(*, runtime_only=False, cpu_isa="auto", q4_parent=None):
    from . import cuda, packing

    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "disk_free": shutil.disk_usage(ROOT).free,
        "model_bytes": 113870203964,
        "q4_bytes": packing.TOTAL,
        "min_free_vram": MIN_FREE,
        "cpu_isa_requested": cpu_isa,
        "cpu_requirements": {k: sorted(v) for k, v in TARGETS.items()},
        "packages": {name: version(name) for name in ("torch", "numpy", "pillow", "tiktoken", "safetensors")},
    }
    errors = []
    try:
        selection = check_cpu(cpu_isa)
    except SetupError as exc:
        errors.append(str(exc))
    else:
        report["cpu"] = selection
        try:
            check_environment()
            torch = cuda.load_torch()

            report["gpu"] = check_gpu(torch)
            if runtime_only:
                from .build import load

                _, host = load(cpu_isa)
                report["cpu"] = host.cpu_isa
                report["built"] = host.built_isa
            report["loaded"] = libraries()
        except (RuntimeError, OSError, ImportError) as exc:
            errors.append(str(exc) if isinstance(exc, SetupError) else "Cannot initialize CUDA / Torch")
    if sys.platform == "linux":
        report["memory_kib"] = {
            k.rstrip(":"): int(v)
            for k, v, *_ in (line.split() for line in Path("/proc/meminfo").read_text().splitlines())
            if k in ("MemAvailable:", "MemTotal:")
        }
        report["driver"] = (
            Path("/proc/driver/nvidia/version").read_text().splitlines()[0]
            if Path("/proc/driver/nvidia/version").exists()
            else "unknown"
        )
    report["runtime_errors"] = errors.copy()
    # An installed Q4 needs no conversion space. Only check a requested destination.
    storage = []
    if q4_parent is not None:
        try:
            if not q4_parent.is_dir():
                raise NotADirectoryError
            free = shutil.disk_usage(q4_parent).free
            report["q4_parent_free"] = free
            report["q4_shortfall"] = max(0, packing.TOTAL - free)
            if free < packing.TOTAL:
                storage.append(
                    f"Insufficient space for Q4: {free} bytes available, "
                    f"{packing.TOTAL} bytes required plus filesystem overhead. "
                    "Choose another output parent or reuse verified Q4"
                )
        except OSError:
            storage.append("Specify an accessible existing directory for --q4-parent")
    report["storage_errors"] = storage
    errors.extend(storage)
    if runtime_only:
        report["errors"] = errors
        return report
    build_errors = []
    try:
        report["toolkit"] = cuda.toolkit()
    except SetupError as exc:
        build_errors.append(str(exc))
    for tool in ("git", "uv", "cmake", "ninja", "c++", "readelf"):
        try:
            path = shutil.which(tool)
            if not path:
                raise OSError
            lines = subprocess.check_output([path, "--version"], text=True, timeout=10).splitlines()
            report[tool] = {"path": path, "version": lines[0]}
            if tool == "cmake" and tuple(map(int, lines[0].split()[-1].split(".")[:2])) < (3, 24):
                build_errors.append("CMake >= 3.24 required")
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            build_errors.append("Check installation and PATH for " + tool)
    report["build_errors"] = build_errors
    errors.extend(build_errors)
    report["library_path"] = os.getenv("LD_LIBRARY_PATH", "")
    report["errors"] = errors
    return report
