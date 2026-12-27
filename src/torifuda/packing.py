"""Build a standalone, deterministic local Q4 directory from the pinned BF16 snapshot."""

import ctypes
import hashlib
import json
import os
import shutil
import stat
import struct
import tempfile
import time
from pathlib import Path

from .system import SetupError, check_cpu, check_environment, check_gpu
from .verify import FILES, PINS, authorize, check_files, receipt, save_receipt, snapshot, source_path

BLOCK = 32
ELEMENTS = 3 * 512 * 2048
STRIDE = ELEMENTS // 2 + ELEMENTS // BLOCK * 2
MANIFEST = "manifest.json"
# Independently hashed common tensors and 40 CUDA int4 layers. Trust neither a
# self-declared file list nor the paths in an unverified manifest.
PIN = "be6153f78b28714e5b73d0f39fd7bcc80874b657a6e08ed3a4331abec967ac96"
TOTAL = 65_847_590_097
COMMON = "common.safetensors"
TABLES = tuple(f"model-{i:05d}-of-00033.safetensors" for i in range(1, 11))
COPY = TABLES + (
    "LICENSE",
    "config.json",
    "joint_head.safetensors",
    "joint_head_config.json",
    "joint_schema_model.py",
    "tiktoken.model",
    "tokenizer_config.json",
)


def layer_name(i):
    return f"layer{i:02d}.q4"


def metadata(data):
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def canonical(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()


def manifest(files):
    return (
        canonical(
            {
                "format": "torifuda-q4-v1",
                "block": BLOCK,
                "stride": STRIDE,
                "model": PINS["model"],
                "revision": PINS["revision"],
                "files": files,
            }
        )
        + b"\n"
    )


def pinned_files(root):
    try:
        path = root / MANIFEST
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 65536:
            raise SetupError("Invalid Q4 manifest")
        data = path.read_bytes()
    except OSError as exc:
        raise SetupError("Missing Q4 manifest. Use a complete pack-q4 output") from exc
    identity = metadata(data)
    if identity["sha256"] != PIN:
        raise SetupError("Q4 manifest does not match the pinned conversion")
    return json.loads(data)["files"] | {MANIFEST: identity}


def copy_ranges(out, path, ranges):
    with path.open("rb") as src:
        for offset, size in ranges:
            src.seek(offset)
            while size:
                chunk = src.read(min(size, 8 << 20))
                if not chunk:
                    raise SetupError("Truncated BF16 source")
                out.write(chunk)
                size -= len(chunk)


def describe(root, index):
    """Compact only mixed shards. Leave the ten all-PLE files byte-for-byte intact."""
    specs, ranges = {}, {}
    cursor = 0
    for file in sorted(set(index.values()) - set(TABLES)):
        if file not in FILES:
            raise SetupError("Unknown BF16 shard")
        with (root / file).open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length < 1 << 20:
                raise SetupError("Invalid BF16 header")
            header = json.loads(stream.read(length))
        header.pop("__metadata__", None)
        for name, item in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"][0]):
            if name.startswith("mtp.") or ".mlp.experts." in name:
                continue
            start, end = item["data_offsets"]
            if (
                name in specs
                or index.get(name) != file
                or not 0 <= start < end <= FILES[file]["size"] - 8 - length
            ):
                raise SetupError("Unexpected common tensor layout")
            size = end - start
            specs[name] = dict(item, data_offsets=[cursor, cursor + size])
            ranges.setdefault(file, []).append((8 + length + start, size))
            cursor += size
    data = canonical(specs)
    data += b" " * (-len(data) % 8)
    return struct.pack("<Q", len(data)) + data, ranges


def save_common(source, dest, index):
    for name in COPY:
        with (dest / name).open("xb") as out:
            copy_ranges(out, source / name, [(0, FILES[name]["size"])])
            sync(out)
    header, ranges = describe(source, index)
    path = dest / COMMON
    with path.open("xb") as out:
        out.write(header)
        for name, spans in ranges.items():
            copy_ranges(out, source / name, spans)
        sync(out)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {name: FILES[name] for name in COPY} | {COMMON: {"size": path.stat().st_size, "sha256": digest}}


def sync(stream):
    stream.flush()
    os.fsync(stream.fileno())


def quantize(x):
    """32 consecutive weights share a signed FP16 scale fitted twice."""
    import torch

    x = x.reshape(-1, BLOCK).float()
    high, low = x.amax(1), x.amin(1)
    scale = torch.where(high > -low, high, low) / -8.0

    def codes(d):
        return (x / d.masked_fill(d == 0, 1)[:, None]).round().clamp_(-8, 7)

    for _ in range(2):
        q = codes(scale)
        scale = (x * q).sum(1) / (q * q).sum(1).clamp_min_(1)
    scale = scale.half()
    q = codes(scale.float())
    residual = x - q * scale.float()[:, None]
    stats = torch.stack(((x * x).sum(), (residual * residual).sum()))
    nibbles = (q + 8).byte()
    packed = nibbles[:, ::2] | (nibbles[:, 1::2] << 4)
    return packed, scale, stats


def matrix(source, index, name, shape):
    import torch

    from .weights import header, mapped

    file = index[name]
    if file not in FILES:
        raise SetupError("Unknown expert shard")
    mm = mapped(source / file)
    entries, start = header(mm)
    item = entries[name]
    lo, hi = item["data_offsets"]
    if (
        item["dtype"] != "BF16"
        or item["shape"] != list(shape)
        or hi - lo != 2 * shape[0] * shape[1] * shape[2]
        or not 0 <= lo < hi <= len(mm) - start
    ):
        raise SetupError("Unexpected routed expert layout")
    return torch.frombuffer(mm, dtype=torch.bfloat16, count=(hi - lo) // 2, offset=start + lo).view(256, -1)


def encode_layer(source, index, layer, path):
    import torch

    prefix = f"model.language_model.layers.{layer}.mlp.experts."
    gate = matrix(source, index, prefix + "gate_up_proj", (256, 1024, 2048))
    down = matrix(source, index, prefix + "down_proj", (256, 2048, 512))
    sha = hashlib.sha256()
    totals = torch.zeros(2, device="cuda", dtype=torch.float64)
    with path.open("xb") as out:
        for first in range(0, 256, 8):
            rows = slice(first, first + 8)
            x = torch.cat((gate[rows].cuda(), down[rows].cuda()), dim=1)
            payload, scales, stats = quantize(x)
            totals += stats
            block = (
                torch.cat((payload.view(8, -1), scales.view(torch.uint8).view(8, -1)), dim=1).cpu().numpy()
            )
            sha.update(block)
            out.write(block)
        sync(out)
    energy, error = totals.tolist()
    if path.stat().st_size != STRIDE * 256 or not 0 < error < 0.03 * energy < float("inf"):
        raise SetupError("Invalid Q4 layer or reconstruction error")
    return {"size": STRIDE * 256, "sha256": sha.hexdigest()}, energy, error


def publish(stage, target):
    """Linux renameat2 with RENAME_NOREPLACE, even for an empty destination."""
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    if rename(-100, os.fsencode(stage), -100, os.fsencode(target), 1):
        raise SetupError("Cannot publish Q4 directory. Use a new destination on the same filesystem")


def destination(root, output):
    try:
        target = output.parent.resolve(strict=True) / output.name
    except OSError as exc:
        raise SetupError("Use an existing output parent directory") from exc
    if target.is_relative_to(root) or target.exists() or target.is_symlink() or not target.parent.is_dir():
        raise SetupError("Use a new directory outside the BF16 source")
    receipt(target)
    free = shutil.disk_usage(target.parent).free
    if free < TOTAL:
        raise SetupError(
            f"Insufficient free space for Q4 conversion: {free} bytes available, "
            f"{TOTAL} bytes required plus filesystem overhead. Choose another output parent"
        )
    return target


def pack(source, output, trust=False):
    start = time.monotonic()
    check_environment()
    check_cpu()
    root = source_path(source)
    target = destination(root, output)
    authorize(root, trust)
    from .cuda import load_torch

    torch = load_torch()
    check_gpu(torch)
    original = snapshot(root)
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".torifuda-") as tmp:
        stage = Path(tmp) / "pack"
        stage.mkdir()
        output_files = save_common(root, stage, index)
        energy = error = 0
        with torch.inference_mode():
            for i in range(40):
                name = layer_name(i)
                output_files[name], norm, diff = encode_layer(root, index, i, stage / name)
                energy += norm
                error += diff
        with (stage / MANIFEST).open("xb") as out:
            out.write(manifest(output_files))
            sync(out)
        files = pinned_files(stage)
        initial = check_files(stage, files)
        if original != snapshot(root) or sum(info["size"] for info in files.values()) != TOTAL:
            raise SetupError("Source changed or Q4 length mismatch")
        publish(stage, target)
    result = save_receipt(target, files, initial, True)
    return dict(
        result,
        format="q4",
        manifest=PIN,
        relative_l2=(error / energy) ** 0.5,
        seconds=time.monotonic() - start,
    )
