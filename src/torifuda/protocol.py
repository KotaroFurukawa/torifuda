"""One shared state, joint questions. Input failures must leave the model usable."""

import base64
import binascii
import io
import json
import math
import re
import struct
import warnings
import zlib

from PIL import Image, ImageOps

from .verify import PINS

MODEL = PINS["model"]
LINE_LIMIT = 16 << 20
IMAGE_LIMIT = 10 << 20
PIXELS = 24_000_000
CONTEXT = 4096
BUDGET = 384
MAX_STATE_DEPTH = 1000
MAX_QUESTIONS = 64
MAX_CHOICES = 128
MAX_LEVELS = 64
MIME = {"PNG": "data:image/png;base64,", "JPEG": "data:image/jpeg;base64,"}


class Invalid(ValueError):
    """Only static error codes cross the CLI boundary."""


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise Invalid("duplicate_key")
    return result


def nonfinite(_):
    raise Invalid("invalid_json")


def parse(data):
    try:
        obj = json.loads(data.decode("utf-8"), object_pairs_hook=unique, parse_constant=nonfinite)
        json.dumps(obj, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except Invalid:
        raise
    except (ValueError, RecursionError) as exc:
        raise Invalid("invalid_json") from exc
    if not isinstance(obj, dict):
        raise Invalid("invalid_request")
    return obj


def nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def check_json(value):
    # The same state is checked before inference and again from a deeper
    # call stack when building the result. Its validity must not depend on
    # how many Python frames are available. Count only open containers.
    stack = [iter((value,))]
    while stack:
        try:
            item = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        if isinstance(item, (dict, list)):
            if len(stack) > MAX_STATE_DEPTH:
                raise Invalid("invalid_request")
            if isinstance(item, dict):
                if not all(isinstance(key, str) for key in item):
                    raise Invalid("invalid_request")
                item = item.values()
            stack.append(iter(item))
        elif isinstance(item, float):
            if not math.isfinite(item):
                raise Invalid("invalid_request")
        elif item is not None and not isinstance(item, (int, str)):
            raise Invalid("invalid_request")


def validate(request):
    if (
        not isinstance(request, dict)
        or request.keys() - {"model", "state", "questions", "images"}
        or request.get("model") != MODEL
        or not isinstance(request.get("state"), (str, dict, list))
    ):
        raise Invalid("invalid_request")
    questions = request.get("questions")
    if not isinstance(questions, dict) or not 1 <= len(questions) <= MAX_QUESTIONS:
        raise Invalid("invalid_question")
    check_json(request["state"])
    images = request.get("images", [])
    if not isinstance(images, list) or len(images) > 1:
        raise Invalid("invalid_images")
    return {name: options(name, question) for name, question in questions.items()}


def options(name, question):
    if (
        not nonblank(name)
        or not isinstance(question, dict)
        or question.keys() - {"type", "instructions", "criteria"}
        or question.get("type") not in ("choice", "score", "noul")
        or not nonblank(question.get("instructions", name))
    ):
        raise Invalid("invalid_question")
    if question["type"] == "noul":
        criteria = question.get("criteria", {})
        if (
            not isinstance(criteria, dict)
            or criteria.keys() - {"true", "false"}
            or not all(map(nonblank, criteria.values()))
        ):
            raise Invalid("invalid_choices")
        # Unspecified descriptions are supplied by the pinned schema itself.
        return {key: criteria.get(key, "") for key in ("true", "false")}
    choices = question.get("criteria")
    if question["type"] == "score":
        if (
            not isinstance(choices, list)
            or not 2 <= len(choices) <= MAX_LEVELS
            or not all(map(nonblank, choices))
        ):
            raise Invalid("invalid_choices")
        return {str(i): label for i, label in enumerate(choices)}
    if (
        not isinstance(choices, dict)
        or not 2 <= len(choices) <= MAX_CHOICES
        or not all(nonblank(k) and nonblank(v) for k, v in choices.items())
    ):
        raise Invalid("invalid_choices")
    return choices


def image_url(path):
    try:
        if not path.is_file():
            raise Invalid("invalid_image_file")
        if path.stat().st_size > IMAGE_LIMIT:
            raise Invalid("image_too_large")
        with path.open("rb") as stream:
            data = stream.read(IMAGE_LIMIT + 1)
    except OSError as exc:
        raise Invalid("invalid_image_file") from exc
    if len(data) > IMAGE_LIMIT:
        raise Invalid("image_too_large")
    for fmt, magic in (("PNG", b"\x89PNG\r\n\x1a\n"), ("JPEG", b"\xff\xd8")):
        if data.startswith(magic):
            return MIME[fmt] + base64.b64encode(data).decode("ascii")
    raise Invalid("invalid_image")


def _image_header(uri):
    if not isinstance(uri, str):
        raise Invalid("invalid_image")
    for fmt, prefix in MIME.items():
        if uri.startswith(prefix):
            break
    else:
        raise Invalid("invalid_image")
    if len(uri) - len(prefix) > 4 * ((IMAGE_LIMIT + 2) // 3):
        raise Invalid("image_too_large")
    return fmt, len(prefix)


_BASE64 = re.compile(r"([A-Za-z0-9+/]+)=*")


def _preflight(request):
    """Check one CLI snapshot. Full validation still runs at the model boundary."""
    validate(request)
    for uri in request.get("images", []):
        _, start = _image_header(uri)
        match = _BASE64.fullmatch(uri, start)
        if not match:
            raise Invalid("invalid_image")
        digits = match.end(1) - start
        # Python 3.12 accepts trailing padding after complete four-character groups.
        remainder = digits % 4
        if remainder == 1 or (remainder and len(uri) - match.end(1) != 4 - remainder):
            raise Invalid("invalid_image")
        if digits * 3 // 4 > IMAGE_LIMIT:
            raise Invalid("image_too_large")


def read_image(uri, *, measure_only=False):
    """Check an image. For batch admission, return byte and pixel counts before RGB decoding."""
    fmt, start = _image_header(uri)
    try:
        data = base64.b64decode(uri[start:], validate=True)
    except (binascii.Error, ValueError) as exc:
        raise Invalid("invalid_image") from exc
    if len(data) > IMAGE_LIMIT:
        raise Invalid("image_too_large")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with Image.open(io.BytesIO(data), formats=[fmt]) as image:
                if image.format != fmt or getattr(image, "n_frames", 1) != 1 or "loop" in image.info:
                    raise Invalid("invalid_image")
                if image.width * image.height > PIXELS or max(image.size) > 200 * min(image.size):
                    raise Invalid("image_dimensions")
                pixels = image.width * image.height
                if measure_only:
                    return len(data), pixels
                image.verify()
            with Image.open(io.BytesIO(data), formats=[fmt]) as image:
                return ImageOps.exif_transpose(image).convert("RGB")
    except Invalid:
        raise
    except (
        OSError,
        SyntaxError,
        ValueError,
        TypeError,
        IndexError,
        KeyError,
        ArithmeticError,
        struct.error,
        zlib.error,
        Warning,
        Image.DecompressionBombError,
    ) as exc:
        raise Invalid("invalid_image") from exc


def grid(image, budget=BUDGET):
    # Preserve the 32-pixel merge grid and round down when shrinking.
    w, h = image.size
    nw, nh = max(1, round(w / 32)), max(1, round(h / 32))
    if nw * nh > budget:
        factor = math.sqrt(budget / (h * w))
        nh, nw = max(1, int(h * factor)), max(1, int(w * factor))
    elif nw * nh < 64:
        factor = math.sqrt(64 / (h * w))
        nh, nw = math.ceil(h * factor), math.ceil(w * factor)
    while nh * nw > budget:
        if nh >= nw:
            nh -= 1
        else:
            nw -= 1
    return nh, nw


def option_order(kind, choices):
    return sorted(choices) if kind == "choice" else list(choices)


def result(request, raw, tokens, cells):
    fields = validate(request)
    if (
        list(raw) != list(fields)
        or not 0 <= cells <= BUDGET
        or not cells < tokens <= CONTEXT
        or bool(cells) != bool(request.get("images"))
    ):
        raise RuntimeError("Unexpected decision output")
    answers = {
        name: answer(request["questions"][name]["type"], choices, raw[name])
        for name, choices in fields.items()
    }
    usage = {"input_tokens": tokens, "image_tokens": cells, "output_tokens": 0}
    return {"model": MODEL, "answers": answers, "usage": usage}


def answer(kind, choices, raw):
    if (
        list(raw) != option_order(kind, choices)
        or not all(math.isfinite(p) and 0 <= p <= 1 for p in raw.values())
        or abs(math.fsum(raw.values()) - 1) > 1e-6
    ):
        raise RuntimeError("Unexpected option scores")
    if kind == "noul":
        return {"type": kind, "noul": round(raw["true"], 4)}
    probabilities = {key: round(raw[key], 4) for key in choices}
    if kind == "score":
        return {
            "type": kind,
            "score": round(sum(i * raw[key] for i, key in enumerate(choices)), 4),
            "confidence": round(max(raw.values()), 4),
            "legend": choices,
            "probabilities": probabilities,
        }
    # Encoding sorts choice IDs. Only a true tie is broken by the supplied order.
    winner = max(choices, key=raw.__getitem__)
    return {
        "type": "choice",
        "choice": winner,
        "confidence": round(raw[winner], 4),
        "probabilities": probabilities,
    }
