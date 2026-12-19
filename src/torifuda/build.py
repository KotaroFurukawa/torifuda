"""Verify the native build inputs and load only a matching pair of libraries."""

import ctypes
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

from . import abi, cuda
from .system import BUILD, ROOT, SetupError, check_cpu, check_environment

SUBMODULE = "third_party/strata"
UPSTREAM = "https://github.com/Niko1221/Strata.git"
LIBS = ("libtorifuda.so", "libtorifuda_host.so")
REVISION = "STRATA_REVISION"
REBUILD = "Invalid or stale native build. Check CUDA libraries and run torifuda build"
INIT = "Run git submodule update --init --recursive in the Torifuda clone"


def git(root, *args):
    try:
        return subprocess.check_output(
            ["git", "--no-replace-objects", "--no-optional-locks", "-C", str(root), *args],
            env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
            | {"GIT_NO_LAZY_FETCH": "1"},
            stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SetupError("Cannot read Git checkout. " + INIT) from exc


def present(path):
    # A dangling link or an unreadable checkout must not trigger archive mode.
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def is_root(directory):
    return (
        not (directory / ".git").is_symlink()
        and present(directory / ".git")
        and Path(os.fsdecode(git(directory, "rev-parse", "--show-toplevel").rstrip(b"\n"))).resolve()
        == directory
    )


def expected(root):
    if not present(root / ".git"):
        pin = root / REVISION
        if not present(pin):
            raise SetupError("Missing Git checkout or STRATA_REVISION. Use git clone --recurse-submodules")
        if stat.S_ISREG(pin.lstat().st_mode) and pin.stat().st_size == 41:
            raw = pin.read_bytes()
            if re.fullmatch(rb"[0-9a-f]{40}\n", raw):
                return raw[:-1].decode("ascii")
        raise SetupError("Invalid STRATA_REVISION. Use git clone --recurse-submodules")
    if not is_root(root):
        raise SetupError("Cannot read Torifuda Git checkout")
    entry = git(root, "ls-tree", "HEAD", "--", SUBMODULE).decode().split()
    if len(entry) != 4 or entry[:2] != ["160000", "commit"] or entry[3] != SUBMODULE:
        raise SetupError("Torifuda HEAD has no Strata gitlink")
    module = root / ".gitmodules"
    if module.is_symlink() or module.read_bytes() != git(root, "show", "HEAD:.gitmodules"):
        raise SetupError("Changed .gitmodules")
    for field, value in (("path", SUBMODULE), ("url", UPSTREAM)):
        setting = git(root, "config", "--file", ".gitmodules", "--get-all", f"submodule.{SUBMODULE}.{field}")
        if setting.decode().splitlines() != [value]:
            raise SetupError("Unexpected Strata submodule configuration")
    if not re.fullmatch("[0-9a-f]{40}", entry[2]):
        raise SetupError("Invalid Strata gitlink")
    return entry[2]


def check_source(root, source):
    revision = expected(root)
    source = source.resolve(strict=False)
    if not is_root(source):
        raise SetupError("Strata must be a Git root. " + INIT)
    head, tree = git(source, "rev-parse", "HEAD", "HEAD^{tree}").decode().splitlines()
    if head != revision:
        raise SetupError("Expected Strata " + revision)
    if git(source, "diff-index", "--cached", "--name-only", "HEAD", "--"):
        raise SetupError("Staged Strata changes")
    # Include ignored files, and compare bytes even for assume-unchanged entries.
    if git(source, "ls-files", "-z", "--others"):
        raise SetupError("Untracked files in Strata (including ignored files)")
    for entry in git(source, "ls-tree", "-rz", "HEAD").split(b"\0")[:-1]:
        meta, path = entry.split(b"\t", 1)
        mode, kind, oid = meta.split()
        file = source / os.fsdecode(path)
        info = file.lstat()
        if (
            kind != b"blob"
            or not stat.S_ISREG(info.st_mode)
            or bool(info.st_mode & stat.S_IXUSR) != (mode == b"100755")
            or file.resolve() != file
        ):
            raise SetupError("Unexpected file type or mode in Strata")
        blob = hashlib.sha1(f"blob {info.st_size}\0".encode())
        with file.open("rb") as stream:
            hashlib.file_digest(stream, lambda blob=blob: blob)
        if blob.hexdigest().encode() != oid:
            # The pinned .gitattributes checks out Windows launchers as CRLF.
            if file.suffix in (".bat", ".cmd", ".ps1"):
                expected_bytes = git(source, "cat-file", "blob", oid.decode()).replace(b"\n", b"\r\n")
                if expected_bytes == file.read_bytes():
                    continue
            raise SetupError("Modified Strata file")
    return {"commit": head, "tree": tree}


def sha256(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("Expected regular file")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def native_snapshot():
    """All local build inputs, including CMake, headers and untracked files."""
    base = ROOT / "native"
    files = {}
    stamps = {}

    def visit(path):
        meta = path.lstat()
        name = path.relative_to(base).as_posix()
        # Only compare stamps during compilation. Runtime copies can move.
        stamps[name] = (meta.st_dev, meta.st_ino, meta.st_ctime_ns, meta.st_mtime_ns)
        if stat.S_ISDIR(meta.st_mode):
            for child in path.iterdir():
                visit(child)
        else:
            files[name] = sha256(path)

    visit(base)
    if "CMakeLists.txt" not in files:
        raise ValueError("Missing native/CMakeLists.txt")
    return files, stamps


def hashes(directory):
    if BUILD.is_symlink() or directory.is_symlink():
        raise ValueError("Unexpected link in build path")
    return {name: sha256(directory / name) for name in LIBS}


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def identity(info):
    # The directory distinguishes two builds even with identical inputs.
    return digest(
        {
            key: info[key]
            for key in ("format", "api", "directory", "torifuda", "strata", "native", "cuda", "cpu_paths")
        }
    )


def libraries(info, cpu_isa):
    selected = check_cpu(cpu_isa, info["cpu_paths"])
    directory = BUILD / info["directory"]
    if hashes(directory) != info["sha256"]:
        raise ValueError("Native library mismatch")
    check_environment()
    torch = cuda.load_torch()
    gpu, host = (ctypes.CDLL(str(directory / name)) for name in LIBS)
    cuda.runtime(torch, gpu)
    abi.bind(gpu, host, identity(info), info["cpu_paths"], selected)
    return gpu, host


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key")
    return obj


def check_record(info):
    if not isinstance(info, dict) or info.get("record_sha256") != digest(
        {k: v for k, v in info.items() if k != "record_sha256"}
    ):
        raise ValueError("Invalid build record")
    if (
        type(info["format"]) is not int
        or info["format"] != 3
        or info["cpu_paths"] not in (["avx2"], ["avx2", "avx512"])
        or info["cuda"]["components"] != cuda.COMPONENTS
        or not all(Path(info["cuda"][key]).is_absolute() for key in ("compiler", "include", "library"))
        or type(info["api"]) is not int
        or info["api"] != abi.API
        or (info["torifuda"] is not None and not re.fullmatch("[0-9a-f]{40}", info["torifuda"]))
        or not re.fullmatch("native-[a-z0-9_]+", info["directory"])
        or not re.fullmatch("[0-9a-f]{40}", info["strata"]["commit"])
        or not re.fullmatch("[0-9a-f]{40}", info["strata"]["tree"])
        or not isinstance(info["native"], dict)
        or "CMakeLists.txt" not in info["native"]
        or not all(re.fullmatch("[0-9a-f]{64}", value) for value in info["native"].values())
        or info["commands"][0][-len(configure_flags(info)) :] != configure_flags(info)
    ):
        raise ValueError("Invalid build metadata")

    checkout = present(ROOT / ".git")
    archive = not checkout and present(ROOT / REVISION)
    if (checkout or archive or present(ROOT / "native")) and native_snapshot()[0] != info["native"]:
        raise ValueError("Native source mismatch")
    # When available, also compare the pin. An isolated runtime needs
    # neither Git nor a Strata working tree, even on a different path.
    if archive or (checkout and shutil.which("git")):
        try:
            if expected(ROOT) != info["strata"]["commit"]:
                raise ValueError("Changed Strata pin")
        except SetupError as exc:
            raise ValueError("Invalid Strata pin") from exc


def configure_flags(info):
    return [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DTORIFUDA_AVX512=" + ("ON" if "avx512" in info["cpu_paths"] else "OFF"),
        "-DCMAKE_CUDA_ARCHITECTURES=86-real",
        "-DCMAKE_CUDA_COMPILER=" + info["cuda"]["compiler"],
        "-DTORIFUDA_CUDART=" + info["cuda"]["library"],
        "-DTORIFUDA_BUILD_ID=" + identity(info),
    ]


def _read_record():
    record = BUILD / "native.json"
    meta = record.lstat()
    if not stat.S_ISREG(meta.st_mode) or meta.st_size > 1 << 20:
        raise ValueError("Invalid build record")
    info = json.loads(record.read_bytes(), object_pairs_hook=unique)
    check_record(info)
    return info


def load(cpu_isa="auto"):
    check_environment()
    check_cpu(cpu_isa)
    try:
        return libraries(_read_record(), cpu_isa)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError) as exc:
        raise SetupError(REBUILD) from exc


def build(source, *, cpu_isa="auto"):
    check_environment()
    try:
        return _build(source, cpu_isa)
    except (OSError, ValueError, AttributeError, subprocess.CalledProcessError) as exc:
        raise SetupError("Native build failed. Check the sources and run torifuda build again") from exc


def toolchain(directory):
    """Record the configured tools and expanded per-object and link commands."""
    cache = (directory / "CMakeCache.txt").read_text()
    result = {}
    for key in ("CXX_COMPILER", "LINKER"):
        match = re.search(rf"^CMAKE_{key}:[^=]+=(.+)$", cache, re.MULTILINE)
        if not match:
            raise SetupError(f"Missing CMake {key} selection")
        path = Path(match[1]).resolve(strict=True)
        result[key.lower()] = {
            "path": str(path),
            "sha256": sha256(path),
            "version": subprocess.check_output([str(path), "--version"], text=True).splitlines()[0],
        }
    commands = subprocess.check_output(["ninja", "-t", "commands"], cwd=directory, text=True)
    result["ninja"] = commands.splitlines()
    if not all(name in commands for name in (*LIBS, "host.cpp", "bridge.cu")):
        raise SetupError("Missing native compile or link commands")
    return result


def _build(source, cpu_isa):
    checkout = present(ROOT / ".git")
    if source is None and not checkout:
        expected(ROOT)  # distinguish a plain ZIP from a source archive
        raise SetupError("Use torifuda build --strata-source PATH with a source archive")
    source = (source if source is not None else ROOT / SUBMODULE).resolve()
    before = check_source(ROOT, source)
    selected = check_cpu(cpu_isa)
    if BUILD.is_symlink() or BUILD.resolve().is_relative_to(source):
        raise SetupError("Build directory overlaps Strata")
    native, stamps = native_snapshot()
    BUILD.mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="native-", dir=BUILD))
    info = {
        "format": 3,
        "cpu_paths": ["avx2", "avx512"] if selected == "avx512" else ["avx2"],
        "cuda": cuda.toolkit(),
        "api": abi.API,
        "strata": before,
        "torifuda": git(ROOT, "rev-parse", "HEAD").decode().strip() if checkout else None,
        "native": native,
        "directory": directory.name,
    }
    commands = [
        [
            "cmake",
            "-S",
            str(ROOT / "native"),
            "-B",
            str(directory),
            "-G",
            "Ninja",
            "-DSTRATA_SOURCE=" + str(source),
            *configure_flags(info),
        ],
        ["cmake", "--build", str(directory), "-j", "5"],
    ]
    for command in commands:
        subprocess.run(command, stdout=sys.stderr, check=True)
    if present(ROOT / ".git") != checkout or check_source(ROOT, source) != before:
        raise SetupError("Strata changed during the build. Run torifuda build again")
    if native_snapshot() != (native, stamps):
        raise SetupError("Native inputs changed during the build. Run torifuda build again")
    if cuda.toolkit() != info["cuda"]:
        raise SetupError("CUDA inputs changed during the build. " + cuda.BUILD_HINT)
    cuda.check_link(directory, info["cuda"])
    info["toolchain"] = toolchain(directory)
    info["commands"] = commands
    info["sha256"] = hashes(directory)
    info["record_sha256"] = digest(info)
    check_record(info)
    libraries(info, cpu_isa)
    # Publish only after both libraries have passed the runtime checks.
    record = directory / "native.json"
    with record.open("x") as stream:
        json.dump(info, stream, indent=2)
    if record.stat().st_size > 1 << 20:
        raise ValueError("Build record too large")
    record.replace(BUILD / "native.json")
    return info
