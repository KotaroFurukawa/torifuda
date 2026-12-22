"""Opt-in batch comparison on one verified model and GPU. Run as a script."""

import argparse
import base64
import io
import json
import struct
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from torifuda import build, cuda
from torifuda.protocol import MIME, Invalid, image_url
from torifuda.system import ISA_CHOICES, check_cpu, check_environment

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "pair": ["text", "red"],
    "eight": ["joint", "blue", "edge", "red", "text", "blue", "joint", "text"],
    "tail": ["blue", "bad", "joint"],
    "long": ["long"],
    "short": ["edge"],
    "decline": ["red", "text"],
    "retry": ["red", "text"],
}


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def panel(model):
    from torifuda import inputs

    text = json.loads((ROOT / "example.json").read_bytes())
    del text["id"]
    color = json.loads((ROOT / "color.json").read_bytes())
    blue = io.BytesIO()
    Image.new("RGB", (64, 64), "blue").save(blue, format="PNG")
    uri = MIME["PNG"] + base64.b64encode(blue.getvalue()).decode("ascii")
    empty, _, _ = inputs.encode(model.schema, model.processor, dict(text, state=""))
    return {
        "text": text,
        "joint": json.loads((ROOT / "joint.json").read_bytes()),
        "red": dict(color, images=[image_url(ROOT / "examples/red.png")]),
        "blue": dict(color, images=[uri]),
        "edge": dict(text, state="0" * (768 - len(empty.input_ids))),
        "long": dict(text, state="0" * (769 - len(empty.input_ids))),
        "bad": {},
    }


def singles(model, requests):
    reference = {}
    for name, request in requests.items():
        try:
            answer, raw = model.classify(request)
        except Invalid as exc:
            assert name == "bad" and str(exc) == "invalid_request"
            reference[name] = {"error": str(exc)}
        else:
            assert name != "bad"
            assert list(raw) == list(request["questions"])
            for question, spec in request["questions"].items():
                assert list(raw[question]) == sorted(spec["criteria"])
            reference[name] = dict(answer, raw=raw)
    for key, n in (("edge", 768), ("long", 769)):
        assert reference[key]["usage"]["input_tokens"] == n
    for key in ("blue", "red"):
        assert reference[key]["usage"]["image_tokens"] > 0
    return reference


def bits(raw):
    return [(q, k, struct.pack("!f", p)) for q, scores in raw.items() for k, p in scores.items()]


def compare(expected, public, internal, classify):
    # decide_many drops raw. Observe its full result before that step as well.
    actual = iter(internal)
    valid = questions = candidates = 0
    for ref, item in zip(expected, public, strict=True):
        if "error" in ref:
            assert item == ref
            continue
        response, raw = next(actual)
        answer = {key: ref[key] for key in ("model", "answers", "usage")}
        want = bits(ref["raw"])
        assert response == answer and bits(raw) == want
        if classify:
            assert bits(item["raw"]) == want
            item = {k: v for k, v in item.items() if k != "raw"}
        assert item == answer
        valid += 1
        questions += len(ref["answers"])
        candidates += len(want)
    assert valid == len(internal)
    return {"valid": valid, "errors": len(expected) - valid, "questions": questions, "fp32": candidates}


def observe(model, api, batch):
    """Count completed calls, retaining only CPU results and scalar evidence."""
    ex = model.experts
    original = model._run
    runs, results = [], []

    def run(items, pool):
        layers = []
        shared = pool is not None
        method = "shared_layer" if shared else "layer"
        layer, transfer = getattr(ex, method), ex.transfer
        copies = uploaded = 0

        def trace_layer(index, *args):
            if shared:
                assert args[-1] is pool and len(args[0]) == len(items)
            out = layer(index, *args)
            layers.append(index)
            return out

        def trace_copy(index, ids, host, dest, threads):
            nonlocal copies, uploaded
            if shared:
                assert dest.untyped_storage().data_ptr() == pool.data_ptr()
            transfer(index, ids, host, dest, threads)
            copies += 1
            uploaded += host.nbytes

        start = ex.serial
        with patch.object(ex, method, trace_layer), patch.object(ex, "transfer", trace_copy):
            output = original(items, pool)
        assert layers == list(range(40))
        if shared:
            assert copies == ex.serial - start and uploaded == ex.uploaded
        runs.append(
            {
                "width": len(items),
                "shared": shared,
                "layers": len(layers),
                "copies": copies,
                "bytes": uploaded,
            }
        )
        results.extend(output)
        return output

    with patch.object(model, "_run", run):
        public = getattr(model, api)(batch)
    return public, results, runs


def route(status, runs, valid, q4):
    assert all(r["layers"] == 40 for r in runs)
    sharing = status.get("sharing", [])
    if status.get("requested") == "large-base":
        assert q4 and status["base"] == 128 and not sharing
        assert len(runs) == valid and all(not r["shared"] and r["width"] == 1 for r in runs)
        return "serial"
    candidate = q4 and valid > 1
    if any(r["shared"] for r in runs):
        assert candidate and len(runs) == 1 and runs[0]["width"] == valid
        assert runs[0]["copies"] > 0 and runs[0]["bytes"] > 0
        assert sharing == ["shared"]
        recent = status["requested"] == "large-recent"
        assert status["recent"] == (76 if recent else 0)
        assert status["reason"] == (None if recent else "shared")
        return "shared"
    assert len(runs) == valid and all(r["width"] == 1 for r in runs)
    if not candidate:
        assert not sharing
        return "serial"
    reasons = {"shared_space", "shared_headroom", "shared_oom"}
    if status["requested"] == "large-recent":
        reasons.update(("large_space", "large_headroom", "large_oom", "standard_oom"))
    assert sharing == [status["reason"]] and status["reason"] in reasons
    return "fallback"


def check_standard(reference, standard):
    assert list(reference) == list(standard)
    for key, item in reference.items():
        assert item == standard[key]
        if "error" not in item:
            assert bits(item["raw"]) == bits(standard[key]["raw"])


def exercise(model, torch, standard=None):
    from torifuda import experts

    requests = panel(model)
    reference = singles(model, requests)
    large_base = model.cache_status["requested"] == "large-base"
    if large_base:
        check_standard(reference, standard)
        emit(standard_match=True, inputs=len(reference))
    emit(single=reference, gpu=model.gpu, format=model.format, cpu=model.cpu_isa)
    q4 = model.format == "q4"
    missing = []
    for api in ("classify_many", "decide_many"):
        for name, keys in CASES.items():
            forced = name == "decline"
            status = model.cache_status
            if forced and (
                not q4 or large_base or (status["requested"] == "large-recent" and status["recent"] != 76)
            ):
                emit(api=api, skipped=name, reason="no eligible shared pool")
                continue
            batch = [requests[k] for k in keys]
            expected = [reference[k] for k in keys]
            # Every case fits one group, including the eight valid inputs.
            assert sum(r.get("usage", {}).get("input_tokens", 0) for r in expected) <= 4096
            control = patch.object(experts, "room_for", return_value=0) if forced else nullcontext()
            with control:
                public, internal, runs = observe(model, api, batch)
            counts = compare(expected, public, internal, api == "classify_many")
            status = model.cache_status
            path = route(status, runs, counts["valid"], q4)
            if name == "long":
                assert status["reason"] == "long_input" and status["recent"] == 0
            if name == "short":
                assert status["reason"] != "long_input"
            if forced:
                assert path == "fallback" and status["reason"] == "shared_space"
            elif path == "fallback":
                missing.append([api, name, status["reason"]])
            emit(
                api=api,
                case=name,
                path=path,
                forced=forced,
                runs=runs,
                cache=status,
                free=torch.cuda.mem_get_info()[0],
                allocated=torch.cuda.memory_allocated(),
                reserved=torch.cuda.memory_reserved(),
                **counts,
            )
    stats = torch.cuda.memory_stats()
    emit(
        unshared=missing,
        peak=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        retries=stats["num_alloc_retries"],
        ooms=stats["num_ooms"],
    )
    return missing


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--format", choices=("q4", "bf16"), required=True)
    parser.add_argument(
        "--expert-cache", choices=("standard", "large-recent", "large-base"), default="standard"
    )
    parser.add_argument("--cpu-isa", choices=ISA_CHOICES, default="auto")
    parser.add_argument("--require-sharing", action="store_true", help="fail on any unforced Q4 fallback")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run with Python assertions enabled")
    if args.format != "q4" and (args.require_sharing or args.expert_cache != "standard"):
        parser.error("sharing and larger caches require Q4")
    if args.expert_cache == "large-base" and args.require_sharing:
        parser.error("large-base always runs sequentially")

    check_environment()
    check_cpu(args.cpu_isa)
    check_cpu(args.cpu_isa, build._read_record()["cpu_paths"])
    torch = cuda.load_torch()
    from torifuda.runtime import classifier

    standard = None
    if args.expert_cache == "large-base":
        from torifuda.experts import check_startup_cache

        check_startup_cache("large-base", torch.cuda.mem_get_info()[0])
        with classifier(args.source, format="q4", cpu_isa=args.cpu_isa) as base:
            assert base.cache_status["requested"] == "standard"
            standard = singles(base, panel(base))
            emit(standard=standard)
    with classifier(
        args.source, format=args.format, cpu_isa=args.cpu_isa, expert_cache=args.expert_cache
    ) as model:
        assert model.format == args.format and model.cache_status["requested"] == args.expert_cache
        missing = exercise(model, torch, standard)
    if args.require_sharing and missing:
        raise SystemExit("Q4 sharing required. See unshared groups above.")


if __name__ == "__main__":
    main()
