"""Source setup and an offline UTF-8 JSON Lines client."""

import argparse
import json
import sys
from itertools import batched
from pathlib import Path

from .system import (
    ISA_CHOICES,
    Q4_CACHES,
    CleanupNote,
    SetupError,
    cache_slots,
    check_cpu,
    check_environment,
    doctor,
    libraries,
)
from .verify import verify


def lines(stream, single):
    from .protocol import LINE_LIMIT

    if single:
        data = stream.read(LINE_LIMIT + 2).removesuffix(b"\n")
        yield data if len(data) <= LINE_LIMIT else None
        return
    while part := stream.readline(LINE_LIMIT + 2):
        if len(part.removesuffix(b"\n")) <= LINE_LIMIT:
            yield part
        else:
            while part and not part.endswith(b"\n"):
                part = stream.readline(65536)
            yield None


def parsed(stream, *, single=False, image=None):
    from .protocol import MODEL, Invalid, _preflight, image_url, parse

    for line, data in enumerate(lines(stream, single), 1):
        tracking = {}
        try:
            if data is None:
                raise Invalid("line_too_long")
            request = parse(data)
            if "id" in request:
                key = request.pop("id")
                if not isinstance(key, str) or not 1 <= len(key) <= 128 or not key.isprintable():
                    raise Invalid("invalid_id")
                tracking["id"] = key
            request.setdefault("model", MODEL)
            if image is not None:
                if "images" in request:
                    raise Invalid("invalid_images")
                request["images"] = [image_url(image)]
            if single:
                _preflight(request)
        except Invalid as exc:
            yield line, {**tracking, "error": str(exc), "line": line}, None
        else:
            yield line, tracking, request


def requests(stream, output, *, single=False, image=None):
    for line, tracking, request in parsed(stream, single=single, image=image):
        if request is None:
            emit(output, tracking)
            yield None
        else:
            yield line, tracking, request


def batch(model, stream, output, size):
    status = 0
    first_unconfirmed = 1
    try:
        for rows in batched(parsed(stream), size):
            # Keep parse errors in their original slots. IDs need not be unique.
            valid = [req for _, _, req in rows if req is not None]
            results = model.classify_many(valid) if valid else []
            if len(results) != len(valid):
                raise RuntimeError("Unexpected batch result count")
            answers = iter(results)
            for line, tracking, request in rows:
                item = tracking if request is None else {**tracking, **next(answers)}
                if "error" in item:
                    status = 2
                    item["line"] = line
                emit(output, item)
                first_unconfirmed = line + 1
            # Release parsed image strings before reading the next group.
            del rows, valid, request
    except BaseException:
        print(
            f"torifuda: batch stopped, sender could not confirm write and flush for line {first_unconfirmed}",
            file=sys.stderr,
        )
        raise
    return status


def emit(output, answer):
    line = json.dumps(answer, allow_nan=False) + "\n"
    if output.write(line) != len(line):
        raise OSError("Short write to output")
    output.flush()


def decisions(model, rows, output):
    from .protocol import Invalid

    status = 0
    for row in rows:
        if row is None:
            status = 2
            continue
        line, tracking, request = row
        try:
            response, raw = model.classify(request)
        except Invalid as exc:
            status = 2
            emit(output, {**tracking, "error": str(exc), "line": line})
        else:
            emit(output, {**tracking, **response, "raw": raw})
    return status


def serve(model, stream, output, *, single=False, image=None):
    return decisions(model, requests(stream, output, single=single, image=image), output)


def run(args):
    cache_slots(args.format, args.expert_cache)
    check_environment()
    # Read a bounded snapshot once. A path error must not allocate a GPU model.
    if args.command == "decide" and args.file is not None:
        with args.file.open("rb") as stream:
            row = next(requests(stream, sys.stdout, single=True, image=args.image))
        if row is None:
            return 2
    check_cpu(args.cpu_isa)

    def factory():
        from .cuda import load_torch

        load_torch()
        from .runtime import classifier

        # Let the HTTP owner observe stop signals after imports, before loading weights.
        return classifier(
            args.source,
            trust=args.trust_model_code,
            warm=args.warm and args.command != "serve",
            format=args.format,
            cpu_isa=args.cpu_isa,
            expert_cache=args.expert_cache,
        )

    if args.command == "serve":
        from .http import serve as http_serve

        return http_serve(factory, args.port, warm=args.warm) or 0
    with factory() as model:
        print(
            json.dumps(
                {
                    "ready": True,
                    "libraries": libraries(),
                    "cpu_isa": model.cpu_isa,
                    "format": model.format,
                    "gpu": model.gpu,
                    "expert_cache": model.cache_status,
                }
            ),
            file=sys.stderr,
            flush=True,
        )
        if args.command == "batch":
            return batch(model, sys.stdin.buffer, sys.stdout, args.batch_size)
        if args.file is None:
            return serve(model, sys.stdin.buffer, sys.stdout)
        return decisions(model, [row], sys.stdout)


def q4_directory(value):
    if not value:
        raise argparse.ArgumentTypeError("expected a nonempty directory path")
    return Path(value)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="torifuda", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("doctor", help="inspect this host without a model", allow_abbrev=False)
    inspect.add_argument(
        "--runtime-only", action="store_true", help="check the built libraries without build tools"
    )
    inspect.add_argument(
        "--q4-parent", type=q4_directory, help="compare free space with the Q4 file size lower bound"
    )
    build = commands.add_parser("build", help="build the native libraries", allow_abbrev=False)
    build.add_argument("--strata-source", type=Path, help="clean Strata Git root at the pinned revision")
    check = commands.add_parser("verify", help="hash all required files", allow_abbrev=False)
    decide = commands.add_parser("decide", help="classify a file or read JSON Lines", allow_abbrev=False)
    many = commands.add_parser(
        "batch",
        help="read ordered JSON Lines in groups (use decide for immediate replies)",
        allow_abbrev=False,
    )
    many.add_argument("--batch-size", type=int, required=True, choices=range(1, 9))
    server = commands.add_parser("serve", help="local SystemOne HTTP on 127.0.0.1", allow_abbrev=False)
    server.add_argument("--port", type=int, default=8000, help="loopback port (0 for an assigned port)")
    pack = commands.add_parser("pack-q4", help="convert the pinned BF16 release locally", allow_abbrev=False)
    pack.add_argument("--output", type=Path, required=True, help="new directory outside the source")
    for command in (inspect, build, decide, many, server):
        command.add_argument(
            "--cpu-isa", choices=ISA_CHOICES, default="auto", help="select the native CPU path"
        )
    for command in (check, decide, many, server):
        command.add_argument("--format", choices=("bf16", "q4"), default="bf16")
    for command in (check, decide, many, server, pack):
        command.add_argument("--source", type=Path, required=True)
        command.add_argument(
            "--trust-model-code", action="store_true", help="authorize the reviewed joint_schema_model.py"
        )
    decide.add_argument("--file", type=Path, help="one JSON request instead of JSON Lines on stdin")
    decide.add_argument("--image", type=Path, help="local PNG or JPEG for --file")
    for command in (decide, many, server):
        command.add_argument(
            "--expert-cache",
            choices=tuple(Q4_CACHES),
            default="standard",
            help="per-layer expert cache (large options require Q4)",
        )
        command.add_argument("--warm", action="store_true", help="prefetch expert pages at startup")
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            if not 0 <= args.port <= 65535:
                parser.error("--port must be between 0 and 65535")
            return run(args)
        if args.command == "batch":
            return run(args)
        if args.command == "decide":
            if args.image is not None and args.file is None:
                parser.error("--image requires --file")
            return run(args)
        if args.command == "doctor":
            result = doctor(runtime_only=args.runtime_only, cpu_isa=args.cpu_isa, q4_parent=args.q4_parent)
        elif args.command == "build":
            from .build import build as compile_native

            result = compile_native(args.strata_source, cpu_isa=args.cpu_isa)
        elif args.command == "pack-q4":
            from .packing import pack as convert

            result = convert(args.source, args.output, args.trust_model_code)
        else:
            result = verify(args.source, args.trust_model_code, format=args.format)
        print(json.dumps(result, allow_nan=False))
        return int(bool(result.get("errors")))
    except Exception as exc:  # noqa: BLE001 - final CLI boundary
        # Arbitrary exception text and notes may contain input.
        if isinstance(exc, SetupError):
            print(f"torifuda: {exc}", file=sys.stderr)
        else:
            print(f"torifuda: {args.command} failed ({type(exc).__name__})", file=sys.stderr)
        notes = getattr(exc, "__notes__", None)
        if isinstance(notes, list):
            for note in notes:
                if isinstance(note, CleanupNote):
                    print(note, file=sys.stderr)
    return 1
