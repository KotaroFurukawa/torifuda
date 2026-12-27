"""Vocabulary, merged patch order and single-image vision transformer."""

# KotaroFurukawa adapted the tokenizer integration for Torifuda in 2026.
# Tokenizer passes the unchanged Qwen4Tokenizer.pat_str pattern directly to
# tiktoken. The pattern comes from Cloudflare/clef-2, tokenization_qwen4.py at
# 0fe0dd34811ce7402715d7f37ea48ae3147394df. Copyright 2026 Alibaba Cloud.
# Apache-2.0 applies to the pattern. See LICENSES/clef-2-LICENSE.txt.

import base64
import json
import re
from types import SimpleNamespace

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F
from PIL import Image

from .protocol import CONTEXT, Invalid, grid, option_order, read_image, validate


class Tokenizer:
    def __init__(self, root):
        # The release uses Qwen4's tiktoken vocabulary. Read the local ranks
        # directly, including reserved entries not in the added token list.
        ranks = {}
        with (root / "tiktoken.model").open("rb") as vocab:
            for line in vocab:
                token, rank = line.split()
                ranks[base64.b64decode(token)] = int(rank)
        known = json.loads((root / "tokenizer_config.json").read_bytes())["added_tokens_decoder"]
        specials = {
            known[str(i)]["content"] if str(i) in known else f"<|reserved_token_{i}|>": i
            for i in range(len(ranks), 248320)
        }
        self.max_bytes = max(map(len, ranks)) * CONTEXT
        self.reserved = re.compile("|".join(map(re.escape, specials)))
        self.encode = tiktoken.Encoding(
            name="clef2",
            mergeable_ranks=ranks,
            special_tokens=specials,
            pat_str=(
                r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
                r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            ),
        )
        if self.encode.n_vocab != 248320 or specials["<|image_pad|>"] != 248056:
            raise ValueError("vocabulary")

    def tokenize_segment(self, text, allow_special=False):
        return self.encode.encode(text, allowed_special="all" if allow_special else set())

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=self.tokenize_segment(text, True))


class Processor:
    def __init__(self, root):
        self.tokenizer = Tokenizer(root)

    def __call__(self, input_ids, images, videos, return_tensors):
        dims = [grid(im) for im in images]
        sizes = iter(h * w for h, w in dims)
        expanded = []
        for token in input_ids:
            expanded.extend([token] * (next(sizes) if token == 248056 else 1))
        return {
            "input_ids": torch.tensor([expanded]),
            "image_grid_thw": torch.tensor([[1, 2 * h, 2 * w] for h, w in dims]),
        }


def positions(ids, dims):
    pos = np.arange(len(ids), dtype=np.int32)[:, None].repeat(3, axis=1)
    start = 0
    for h, w in dims:
        start = ids.index(248056, start)
        stop = start + h * w
        if any(i != 248056 for i in ids[start:stop]):
            raise ValueError("invalid image token run")
        pos[start:stop] = pos[start]
        pos[start:stop, 1] += np.repeat(np.arange(h, dtype=np.int32), w)
        pos[start:stop, 2] += np.tile(np.arange(w, dtype=np.int32), h)
        pos[stop:] -= h * w - max(h, w)
        start = stop
    return torch.from_numpy(pos)


def resize(image, dims):
    h, w = dims
    size = (32 * w, 32 * h)
    return image if image.size == size else image.resize(size, Image.Resampling.BICUBIC)


def patches(weights, image, dims):
    # Qwen4 vision tower. Keep the patch/merge order used by Strata's
    # ling32_vision.cpp, with BF16 linear layers and CUDA SDPA.
    h, w = dims
    im = resize(image, dims)
    rgb = torch.from_numpy(np.array(im)).cuda().float().div_(127.5).sub_(1)
    pixels = rgb.view(h, 2, 16, w, 2, 16, 3).permute(0, 3, 1, 4, 6, 2, 5)
    pixels = pixels.reshape(-1, 3, 1, 16, 16).expand(-1, -1, 2, -1, -1)
    n = 4 * h * w

    def merged(x):
        return x.view(h, 2, w, 2, -1).transpose(1, 2).reshape(n, -1)

    def param(name):
        return weights["model.visual." + name]

    x = F.linear(
        pixels.reshape(n, -1).bfloat16(),
        param("patch_embed.proj.weight").flatten(1),
        param("patch_embed.proj.bias"),
    )
    pos = param("pos_embed.weight").float().T.reshape(1, 1152, 48, 48)
    pos = F.interpolate(pos, size=(h * 2, w * 2), mode="bilinear", align_corners=True)
    x = x + merged(pos[0].permute(1, 2, 0).contiguous()).bfloat16()
    y, xcoord = torch.meshgrid(
        torch.arange(2 * h, device="cuda"), torch.arange(2 * w, device="cuda"), indexing="ij"
    )
    coords = merged(torch.stack((y, xcoord), dim=-1))
    freq = 10000 ** (-torch.arange(18, device="cuda", dtype=torch.float32) / 18)
    theta = (coords[:, :, None] * freq).view(n, 1, 36)
    return x, theta


def encode(schema, processor, request):
    questions = validate(request)
    try:
        fields = [schema.render(request["state"])]
    except (RecursionError, ValueError) as exc:
        raise Invalid("invalid_request") from exc
    for name, choices in questions.items():
        fields.extend(
            (name, request["questions"][name].get("instructions", name), *choices, *choices.values())
        )
    remaining = processor.tokenizer.max_bytes
    for field in fields:
        try:
            remaining -= len(field.encode("utf-8"))
            if remaining < 0:
                raise Invalid("too_many_tokens")
        except UnicodeEncodeError as exc:
            raise Invalid("invalid_request") from exc
        if processor.tokenizer.reserved.search(field):
            raise Invalid("reserved_token")
    images = [read_image(uri) for uri in request.get("images", [])]
    dims = [grid(image) for image in images]
    # Ask for one token more than the limit so the reference encoder cannot
    # silently truncate a request that we accept.
    record = {"state": request["state"], "questions": request["questions"], "images": images}
    try:
        encoded = schema.encode_record(
            processor.tokenizer, record, max_length=CONTEXT + 1, processor=processor
        )
    except RecursionError as exc:
        # encode_record renders state again inside the reference encoder.
        raise Invalid("invalid_request") from exc
    except ValueError as exc:
        if str(exc).startswith("schema requires "):
            raise Invalid("too_many_tokens") from exc
        raise
    if len(encoded.input_ids) > CONTEXT:
        raise Invalid("too_many_tokens")
    if encoded.input_ids.count(248056) != sum(h * w for h, w in dims):
        raise RuntimeError("Unexpected image positions")
    for q, (name, choices) in zip(encoded.questions, questions.items(), strict=True):
        kind = request["questions"][name]["type"]
        if (
            q.question_id != name
            or q.question_type != schema.QUESTION_TYPES[kind]
            or list(q.option_ids) != option_order(kind, choices)
        ):
            raise RuntimeError("Unexpected schema positions")
    return encoded, images, dims


def vision(weights, image, dims):
    x, theta = patches(weights, image, dims)
    n = x.size(0)
    cos, sin = theta.cos(), theta.sin()

    def param(name):
        return weights["model.visual." + name]

    def proj(x, name):
        return F.linear(x, param(name + ".weight"), param(name + ".bias"))

    def norm(x, name):
        return F.layer_norm(x, (1152,), param(name + ".weight"), param(name + ".bias"), 1e-6)

    def rotate(x):
        a, b = x.float().chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).bfloat16()

    for i in range(27):
        name = f"blocks.{i}."
        qkv = proj(norm(x, name + "norm1"), name + "attn.qkv").view(n, 3, 16, 72)
        q, k, v = qkv.unbind(dim=1)
        q, k = rotate(q), rotate(k)
        q, k, v = [a.view(1, n, 16, 72).transpose(1, 2) for a in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
        x = x + proj(y.reshape(n, -1), name + "attn.proj")
        mid = proj(norm(x, name + "norm2"), name + "mlp.linear_fc1")
        x = x + proj(F.gelu(mid, approximate="tanh"), name + "mlp.linear_fc2")
    z = norm(x, "merger.norm").view(n // 4, 4608)
    return proj(F.gelu(proj(z, "merger.linear_fc1")), "merger.linear_fc2")
