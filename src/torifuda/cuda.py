"""Linux x86-64 CUDA components for the locked cu126 environment."""

import ctypes
import hashlib
import os
import shutil
import subprocess
from importlib.metadata import distribution
from pathlib import Path

from .system import SetupError

TORCH = "2.7.1+cu126"
SONAME = "libcudart.so.12"
# NVIDIA linux-x86_64 12.6.3 redist. The runtime wheel contains the same DSO.
COMPONENTS = {
    "nvcc": "12.6.85",
    "cudart": "12.6.77",
    "torch": TORCH,
    "arch": "86-real",
    "runtime": "Shared",
    "configuration": "Release",
    "sha256": {
        "nvcc": "874d5124e3a7a32f68873fc7fcb0d8ad41b3fb2730fb18e3bb45544b14c8173d",
        "cuda_runtime.h": "4261a6abcc7927beddd88f8c13f99be26b835c61be4e03d30ad56e953195a61e",
        "cuda_runtime_api.h": "487fe8d3561aa7399596f0787497df29a6b5d33ab69e90f2c4914b07ba0da17f",
        SONAME: "095296727cfb5f51e5b3ae69a3cb88cbd7b6592f314ace0fdfc4e1d758c2aa85",
    },
}
BUILD_HINT = "Select CUDA Toolkit 12.6.3 (nvcc 12.6.85) with CUDACXX and run torifuda build"
RUN_HINT = "Check the loader path, run uv sync --locked and torifuda build, then restart"


def checked_file(path, key):
    path = path.resolve(strict=True)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != COMPONENTS["sha256"][key]:
            raise SetupError(f"Unexpected {key}. " + (RUN_HINT if key == SONAME else BUILD_HINT))
    return path


def wheel():
    try:
        package = distribution("nvidia-cuda-runtime-cu12")
        if package.version != COMPONENTS["cudart"]:
            raise SetupError("Expected CUDA Runtime 12.6.77. " + RUN_HINT)
        return checked_file(package.locate_file("nvidia/cuda_runtime/lib/" + SONAME), SONAME)
    except (OSError, ImportError) as exc:
        raise SetupError("Missing CUDA Runtime wheel. " + RUN_HINT) from exc


def toolkit():
    """Only used for doctor and build. Pin the actual executable and header root."""
    try:
        for key in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "CUDAFLAGS"):
            if os.getenv(key):
                raise SetupError(f"Unset {key}. " + BUILD_HINT)
        root = os.getenv("CUDAToolkit_ROOT")
        default = str(Path(root, "bin/nvcc")) if root else "nvcc"
        path = shutil.which(os.getenv("CUDACXX", default))
        if not path:
            raise SetupError(BUILD_HINT)
        compiler = checked_file(Path(path), "nvcc")
        if root and compiler != Path(root, "bin/nvcc").resolve():
            raise SetupError("CUDACXX and CUDAToolkit_ROOT disagree. " + BUILD_HINT)
        include = (compiler.parent.parent / "include").resolve(strict=True)
        for name in ("cuda_runtime.h", "cuda_runtime_api.h"):
            checked_file(include / name, name)
        return {
            "components": COMPONENTS,
            "compiler": str(compiler),
            "include": str(include),
            "library": str(wheel()),
        }
    except OSError as exc:
        raise SetupError(BUILD_HINT) from exc


def check_link(directory, selection):
    """Check CMake's selected inputs and what the linker actually opened."""
    try:
        expected = [selection[key] for key in ("compiler", "include", "library")]
        if (directory / "cuda-selection").read_text().splitlines() != expected:
            raise SetupError("CMake selected unexpected CUDA inputs. " + BUILD_HINT)
        dependencies = subprocess.check_output(["ninja", "-t", "deps"], cwd=directory, text=True)
        for header in ("cuda_runtime.h", "cuda_runtime_api.h"):
            used = {
                Path(line.strip()).resolve()
                for line in dependencies.splitlines()
                if line.rstrip().endswith("/" + header)
            }
            if used != {(Path(selection["include"]) / header).resolve(strict=True)}:
                raise SetupError("Unexpected CUDA header dependency. " + BUILD_HINT)
        entries = (directory / "cuda.map").read_text().splitlines()
        linked = [
            Path(line[5:])
            for line in entries
            if line.startswith("LOAD ") and "libcudart" in Path(line[5:]).name
        ]
        if len(linked) != 1 or not (directory / linked[0]).samefile(selection["library"]):
            raise SetupError("Linker must use only the cu126 wheel Runtime. " + BUILD_HINT)
        dynamic = subprocess.check_output(
            ["readelf", "-dW", directory / "libtorifuda.so"], env={**os.environ, "LC_ALL": "C"}, text=True
        )
        needed = [line.split("[")[-1].rstrip("]") for line in dynamic.splitlines() if "(NEEDED)" in line]
        if (
            [name for name in needed if "cudart" in name] != [SONAME]
            or "(RPATH)" in dynamic
            or "(RUNPATH)" in dynamic
        ):
            raise SetupError("Expected a dynamic dependency on libcudart.so.12 only. " + BUILD_HINT)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SetupError(
            "Cannot verify the CUDA link. Check Ninja, GNU ld and readelf. " + BUILD_HINT
        ) from exc


def check_maps(path, *, required):
    """Compare mapped device/inode, even for aliases and replaced files."""
    info = path.stat()
    expected = (os.major(info.st_dev), os.minor(info.st_dev), info.st_ino)
    count = 0
    for line in Path("/proc/self/maps").read_bytes().splitlines():
        fields = line.split(None, 5)
        if len(fields) < 6 or fields[4] == b"0":
            continue
        dev = fields[3].split(b":")
        key = (int(dev[0], 16), int(dev[1], 16), int(fields[4]))
        if key == expected:
            if b"x" in fields[1]:
                count += 1
        elif b"libcudart" in os.path.basename(fields[5]):
            raise SetupError("Foreign or duplicate CUDA Runtime. " + RUN_HINT)
    # NOLOAD also catches a renamed foreign DSO registered by its SONAME.
    for soname in ("libcudart.so.13", "libcudart.so.11.0"):
        try:
            ctypes.CDLL(soname, mode=os.RTLD_NOLOAD)
        except OSError:
            continue
        raise SetupError("Foreign CUDA Runtime already loaded. " + RUN_HINT)
    if count > 1 or (required and count != 1):
        raise SetupError("Expected one mapped CUDA Runtime from the cu126 wheel. " + RUN_HINT)


def preflight():
    try:
        path = wheel()
        check_maps(path, required=False)
        return path
    except (OSError, ValueError) as exc:
        raise SetupError("Cannot inspect loaded CUDA libraries. " + RUN_HINT) from exc


def runtime(torch, gpu=None):
    """Check symbol resolution without ever loading another Runtime."""
    if torch.__version__ != TORCH or torch.version.cuda != "12.6":
        raise SetupError("Expected Torch 2.7.1+cu126 with CUDA 12.6. " + RUN_HINT)
    try:
        path = wheel()
        check_maps(path, required=True)
        lib = ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD)
        get = lib.cudaRuntimeGetVersion
        get.argtypes = (ctypes.POINTER(ctypes.c_int),)
        get.restype = ctypes.c_int
        version = ctypes.c_int()
        if get(ctypes.byref(version)) or version.value != 12060:
            raise SetupError("Expected CUDA Runtime API 12060. " + RUN_HINT)
        torch_lib = Path(torch.__file__).parent / "lib/libtorch_cuda.so"
        consumers = [ctypes.CDLL(str(torch_lib), mode=os.RTLD_NOLOAD)]
        if gpu is not None:
            consumers.append(gpu)
        for consumer in consumers:
            for name in ("cudaRuntimeGetVersion", "cudaDeviceSynchronize", "cudaMalloc"):
                if (
                    ctypes.cast(getattr(consumer, name), ctypes.c_void_p).value
                    != ctypes.cast(getattr(lib, name), ctypes.c_void_p).value
                ):
                    raise SetupError("CUDA Runtime symbol mismatch. " + RUN_HINT)
        return {"path": str(path), "api": version.value, "sha256": COMPONENTS["sha256"][SONAME]}
    except (OSError, ValueError, AttributeError) as exc:
        raise SetupError("Cannot verify the loaded CUDA Runtime. " + RUN_HINT) from exc


def load_torch():
    preflight()
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise SetupError("Cannot load Torch. " + RUN_HINT) from exc
    runtime(torch)
    return torch
