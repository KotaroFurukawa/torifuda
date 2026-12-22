"""Verify the pinned BF16 or derived Q4 files and authorize the Python module."""

import hashlib
import json
import os
import stat
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType

from .system import SetupError

PINS = json.loads(Path(__file__).with_name("pins.json").read_bytes())
FILES = PINS["files"]
SCHEMA = "joint_schema_model.py"
REVERIFY = (
    "Model verification missing or out of date. Run torifuda verify --source PATH with the right format"
)
CONSENT = (
    "Review joint_schema_model.py. Only if you trust it, add --trust-model-code "
    "to verify, decide, batch, serve or pack-q4"
)


def source_path(path):
    if path.is_symlink() or not path.is_dir():
        raise SetupError("Use a materialized model directory")
    return path.resolve()


def receipt(root):
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    target = cache / "torifuda" / (hashlib.sha256(os.fsencode(root)).hexdigest() + ".json")
    if root in target.resolve().parents:
        raise SetupError("Set XDG_CACHE_HOME outside the model directory")
    return target


def stamp(path, files=None):
    info = path.lstat()
    files = FILES if files is None else files
    if not stat.S_ISREG(info.st_mode) or info.st_size != files[path.name]["size"]:
        raise SetupError("Expected a regular file of the pinned size for " + path.name)
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def snapshot(root, files=None):
    files = FILES if files is None else files
    return {name: stamp(root / name, files) for name in files}


def selected(root, format):
    if format == "bf16":
        return FILES
    if format == "q4":
        from .packing import pinned_files

        return pinned_files(root)
    raise SetupError("Expected bf16 or q4")


def record(root, stamps, consent):
    return {
        "revision": PINS["revision"],
        "root": str(root),
        "files": stamps,
        "trust_model_code": FILES[SCHEMA]["sha256"] if consent else None,
    }


def check_files(root, files):
    try:
        initial = snapshot(root, files)

        def check(name):
            with (root / name).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != files[name]["sha256"]:
                raise SetupError("SHA-256 mismatch for " + name)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(check, files))
        if initial != snapshot(root, files):
            raise SetupError("Source changed during verification")
    except OSError as exc:
        raise SetupError("Missing or unreadable model file") from exc
    return initial


def verify(source, trust=False, *, format="bf16"):
    root = source_path(source)
    receipt(root)
    files = selected(root, format)
    initial = check_files(root, files)
    return save_receipt(root, files, initial, trust)


def save_receipt(root, files, initial, trust):
    target = receipt(root)
    if initial != snapshot(root, files):
        raise SetupError("Model files changed before recording verification")

    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, mode="w", delete=False) as tmp:
            json.dump(record(root, initial, trust), tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, target)
    except BaseException as error:
        if tmp is not None:
            try:
                Path(tmp.name).unlink(missing_ok=True)
            except OSError:
                error.add_note("Could not remove the temporary verification record")
        raise
    return {
        "model": PINS["model"],
        "revision": PINS["revision"],
        "verified": len(files),
        "bytes": sum(v["size"] for v in files.values()),
        "trust_model_code": trust,
    }


def authorize(source, trust=False, *, format="bf16"):
    root = source_path(source)
    target = receipt(root)
    if not target.exists() and trust:
        verify(root, True, format=format)
    try:
        if target.is_symlink() or not target.is_file() or target.stat().st_size > 1 << 20:
            raise SetupError(REVERIFY)
        data = json.loads(target.read_bytes())
        current = snapshot(root, selected(root, format))
        if data == record(root, current, False):
            if not trust:
                raise SetupError(CONSENT)
            verify(root, True, format=format)
        elif data != record(root, current, True):
            raise SetupError(REVERIFY)
    except (OSError, ValueError, RecursionError) as exc:
        raise SetupError(REVERIFY) from exc
    return root


def load_schema(root):
    # Never import from the model directory or let an import loader select a .pyc.
    path = root / SCHEMA
    stamp(path)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != FILES[SCHEMA]["sha256"]:
        raise SetupError("Changed joint_schema_model.py")
    name = "_torifuda_verified_schema"
    module = ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module  # dataclasses resolves annotations here
    try:
        exec(compile(content, str(path), "exec", dont_inherit=True), module.__dict__)  # noqa: S102 - pinned, consented source bytes
    finally:
        del sys.modules[name]
    return module
