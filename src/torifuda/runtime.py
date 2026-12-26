"""Independent 4K prefills on a non-default CUDA stream. No text generation."""

from __future__ import annotations

import json
import threading
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from . import inputs, kernels
from .experts import Experts, check_startup_cache
from .kernels import Kernels, ptr
from .protocol import CONTEXT, Invalid, result
from .system import CleanupNote, SetupError, cache_slots, check_cpu, check_environment, check_gpu
from .verify import authorize, load_schema
from .weights import BASE, ModelFiles

_OWNER = threading.Lock()
# Protected by _OWNER. Keep only the two PyTorch stream wrappers across owners.
_STREAMS = None
_RESTART = False
# Only populated if shutdown cannot confirm completion of native transfers.
_UNDRAINED = None


def _check_torch_settings():
    # Native buffers use a fixed ABI. Check the effective device, including local device contexts.
    if torch.get_default_dtype() != torch.float32:
        raise SetupError("Torifuda requires the PyTorch default dtype to be float32")
    if torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"):
        raise SetupError("Disable outer PyTorch CPU and CUDA autocast when using Torifuda")
    if torch.empty(0).device.type != "cpu":
        raise SetupError("Torifuda requires CPU as the PyTorch default device")


def _ensure_usable():
    if _RESTART:
        raise SetupError("Resource release uncertain. Restart the process before using Torifuda")


def _block():
    global _RESTART, _STREAMS
    _RESTART = True
    _STREAMS = None


def _streams():
    global _STREAMS
    if _STREAMS is None:
        # A stream can be issued again when Torch's pool wraps, including
        # when another thread acquires streams between these two calls.
        compute = torch.cuda.Stream()
        copy = torch.cuda.Stream()
        if compute == copy:
            raise SetupError("Expected distinct compute and transfer streams")
        _STREAMS = compute, copy
    return _STREAMS


def linear(x, weight):
    return F.linear(x.bfloat16(), weight).float()


def _attempt(first, stage, function, *args, mixer=None):
    """Run every cleanup step, even after an error or an interrupt."""
    try:
        function(*args)
    except BaseException as exc:  # noqa: BLE001 - propagate the first error after cleanup
        # A wrapper can raise after clef_close has already returned success.
        if mixer is None or mixer.state != "closed":
            _block()
        if first is None:
            first = exc
        # The caller's exception may have its own, non-list __notes__.
        try:
            BaseException.add_note(first, CleanupNote(f"Torifuda cleanup failed ({stage})"))
        except TypeError:
            pass
    return first


@contextmanager
def _on_stream(stream):
    stack = ExitStack()
    try:
        stack.enter_context(torch.cuda.stream(stream))
        stack.enter_context(torch.inference_mode())
        yield
    except BaseException as exc:
        _attempt(exc, "stream exit", stack.close)
        raise
    else:
        error = _attempt(None, "stream exit", stack.close)
        if error is not None:
            raise error


@contextmanager
def classifier(source, *, trust=False, warm=False, format="bf16", cpu_isa="auto", expert_cache="standard"):
    """Own the process-wide mixer state until the caller exits the context."""
    if not _OWNER.acquire(blocking=False):
        raise SetupError("Only one classifier may be active per process")
    try:
        _ensure_usable()
        cache_slots(format, expert_cache)
        check_environment()
        check_cpu(cpu_isa)
        _check_torch_settings()
        gpu = check_gpu(torch)
        check_startup_cache(expert_cache, gpu["free"])
        root = authorize(source, trust, format=format)
        model = _Classifier()
        model.gpu = {key: gpu[key] for key in ("name", "capability", "build_target")}
        ready = False
        try:
            model.stream, model.copy_stream = _streams()
            with _on_stream(model.stream):
                model.load(root, format, cpu_isa, expert_cache)
                if warm:
                    model.files.warm()
            ready = model.active = True
            yield model
        except BaseException as exc:
            if not ready:
                model.failed_frames = exc.__traceback__.tb_next
            model.close(exc)
            raise
        else:
            model.close()
        finally:
            # Also fail closed on an interruption outside a cleanup call.
            if not model.finished:
                _block()
    finally:
        _OWNER.release()


@dataclass
class _Sequence:
    h: torch.Tensor
    lexical: torch.Tensor
    positions: torch.Tensor | None
    cells: int
    pending: Future


@dataclass
class _Route:
    x: torch.Tensor
    xb: torch.Tensor
    raw: torch.Tensor
    weights: torch.Tensor
    ids: torch.Tensor


class _Classifier:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = self.finished = False
        self._sharing = []
        self.stream = self.copy_stream = self.k = self.executor = self.cpu_pool = None
        self.experts = None
        self.failed_frames = None

    @property
    def cache_status(self):
        """Per-layer capacity and any sharing decisions in the last call."""
        with self.lock:
            if not self.active:
                raise RuntimeError("Classifier closed")
            status = self.experts.status()
            if self._sharing:
                status["sharing"] = self._sharing.copy()
            return status

    def load(self, root, format, cpu_isa, expert_cache):
        # Reject stale libraries before reading model code or moving weights.
        libraries = kernels.load(cpu_isa)
        self.cpu_isa = libraries[1].cpu_isa
        self.schema = load_schema(root)
        self.files = ModelFiles(root, format)
        self.format = format
        self.w = self.files.dense
        self.processor = inputs.Processor(root)
        config = json.loads((root / "joint_head_config.json").read_bytes())
        head = self.schema.JointSchemaHead(**config)
        state = load_file(root / "joint_head.safetensors", device="cuda")
        head.load_state_dict(state, strict=True, assign=True)
        del state
        self.head = head.to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
        self.k = Kernels(libraries=libraries)
        self.k.checked("init_v2", CONTEXT, CONTEXT)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.cpu_pool = ThreadPoolExecutor(max_workers=1)
        self.experts = Experts(self.files, self.k, self.cpu_pool, self.copy_stream, expert_cache)
        torch.cuda.synchronize()

    def _drain(self):
        global _UNDRAINED
        try:
            torch.cuda.synchronize()
        except BaseException:
            # _attempt blocks future owners. Keep both ends of an unconfirmed
            # native transfer out of the allocators until process exit.
            if self.experts is not None and self.experts.pending is not None:
                _UNDRAINED = self.experts
            raise
        if self.experts is not None:
            self.experts.pending = None

    def close(self, primary=None):
        with self.lock:
            self.active = False
            first = primary
            if self.cpu_pool is not None:
                first = _attempt(first, "CPU pool", self.cpu_pool.shutdown)
            if self.executor is not None:
                first = _attempt(first, "gather pool", self.executor.shutdown)
            # Both streams may still read model tensors and pinned host buffers.
            # Initialization can fail before the native mixer is available.
            if self.stream is not None:
                first = _attempt(first, "CUDA sync", self._drain)
            if self.k is not None:
                if self.k.state == "active":
                    first = _attempt(first, "native close", self.k.checked, "close", mixer=self.k)
                if self.k.state not in ("idle", "closed"):
                    _block()
                    if first is None:
                        first = SetupError("Native release uncertain. Restart the process")
            # A retained exception can own a partial Experts instance or inference
            # temporaries. Only clear our completed calls, never the caller's body.
            if self.failed_frames is not None:
                first = _attempt(first, "traceback", traceback.clear_frames, self.failed_frames)
            self.failed_frames = self.stream = self.copy_stream = self.k = None
            self.executor = self.cpu_pool = None
            self.files = self.w = self.head = self.experts = self.processor = self.schema = None
            first = _attempt(first, "empty cache", torch.cuda.empty_cache)
            self.finished = True
            if primary is None and first is not None:
                raise first

    def decide(self, request):
        """Return model, answers and usage for one request without CLI metadata."""
        return self.classify(request)[0]

    def decide_many(self, requests):
        """Return one decide response or {"error": code} per input, in order."""
        items = self.classify_many(requests)
        for item in items:
            item.pop("raw", None)
        return items

    @contextmanager
    def _execution(self):
        with self.lock:
            if not self.active:
                raise RuntimeError("Classifier closed")
            _ensure_usable()
            # Some dispatch decisions are latched on the first prefill.
            check_environment()
            _check_torch_settings()
            with _on_stream(self.stream):
                yield

    def count_tokens(self, request):
        """Validate and encode the same input as classify, without running a prefill."""
        with self._execution():
            encoded, _, dims = inputs.encode(self.schema, self.processor, request)
            return {"input_tokens": len(encoded.input_ids), "image_tokens": sum(h * w for h, w in dims)}

    def classify(self, request):
        with self._execution():
            item = inputs.encode(self.schema, self.processor, request)
            self._sharing.clear()
            with self._inference():
                return self.infer(request, *item)

    @contextmanager
    def _inference(self):
        try:
            yield
        except BaseException as exc:
            self.active = False
            self.failed_frames = exc.__traceback__
            raise

    def classify_many(self, requests):
        """Like decide_many, with unrounded probabilities in each successful entry."""
        # Snapshot at most one extra item to detect overflow, even for list subclasses.
        batch = list.__getitem__(requests, slice(9)) if isinstance(requests, list) else []
        if not 1 <= len(batch) <= 8:
            raise ValueError("Expected a list of 1 to 8 requests")
        with self._execution():
            self._sharing.clear()
            results = [None] * len(batch)
            for group, tokens in self._groups(batch, results):
                with self._inference():
                    items = [item for _, item in group]
                    decisions = self._group(items, tokens)
                    for (index, _), (response, raw) in zip(group, decisions, strict=True):
                        results[index] = {**response, "raw": raw}
                del items, group
            return results

    def _group(self, items, tokens):
        if len(items) == 1:
            return [self.infer(*items[0])]
        recent = self.experts.requested == "large-recent"
        if recent:
            # Use the first actual request for admission, just like infer.
            self.experts.prepare(len(items[0][1].input_ids))
        pool = self.experts.shared_pool(tokens)
        if pool is not None:
            self._sharing.append("shared")
            # A caller can clear exception frames before leaving the context.
            # Only a successful _run (including _answer's sync) or drain can
            # release the target of a transfer interrupted before event.record.
            self.experts.pending = pool
            results = self._run(items, pool)
            self.experts.pending = None
            return results
        fallback = self.experts.reason
        self._sharing.append(fallback)
        if recent:
            # Already prepared. Do not try a failed allocation twice for
            # this request. Subsequent requests follow normal serial policy.
            first = self._run(items[:1], None)
            return first + [self.infer(*item, fallback=fallback) for item in items[1:]]
        return [self.infer(*item, fallback=fallback) for item in items]

    def _groups(self, requests, results):
        recent = self.experts.requested == "large-recent"
        share = self.format == "q4" and (recent or self.experts.requested == "standard") and len(requests) > 1
        group = []
        tokens = 0
        for index, request in enumerate(requests):
            try:
                encoded, images, dims = inputs.encode(self.schema, self.processor, request)
            except Invalid as exc:
                results[index] = {"error": str(exc)}
                continue
            if not share or (recent and len(encoded.input_ids) > 768):
                if group:
                    yield group, tokens
                    group, tokens = [], 0
                yield [(index, (request, encoded, images, dims))], 0
                del images
                continue
            # Keep at most one full-resolution decode. All queued images
            # already have the exact grid used by the single vision tower.
            images = [inputs.resize(image, dim) for image, dim in zip(images, dims, strict=True)]
            n = len(encoded.input_ids)
            if tokens + n > CONTEXT:
                yield group, tokens
                group, tokens = [], 0
            group.append((index, (request, encoded, images, dims)))
            tokens += n
        if group:
            yield group, tokens

    def infer(self, request, encoded, images, dims, *, fallback=None):
        self.experts.prepare(len(encoded.input_ids), fallback=fallback)
        return self._run([(request, encoded, images, dims)], None)[0]

    def _start(self, encoded, images, dims):
        ids = encoded.input_ids
        indices = torch.tensor(ids, dtype=torch.int32)
        pending = self.executor.submit(self.gather, indices)
        x = self.files.embed.index_select(0, indices).cuda()
        lexical = self.files.output.index_select(0, indices).cuda()
        positions = None
        cells = 0
        if images:
            positions = inputs.positions(ids, dims).cuda()
            offset = ids.index(248056)
            height, width = dims[0]
            cells = height * width
            x[offset : offset + cells] = inputs.vision(self.w, images[0], dims[0])
        torch.cuda.synchronize()
        return _Sequence(x.float().repeat(1, 4), lexical, positions, cells, pending)

    def _run(self, items, pool):
        sequences = [self._start(encoded, images, dims) for _, encoded, images, dims in items]
        for layer in range(40):
            base = BASE + f"{layer}."
            for seq in sequences:
                if layer == 1:
                    history = torch.zeros((18, 8192), device="cuda", dtype=torch.float32)
                    self.ple(seq.h, seq.pending.result().cuda(non_blocking=True), history)
                self.attention(seq.h, base, seq.positions, layer % 4 == 3)
            self.mlp(layer, sequences, base, pool)
        return [
            self._answer(request, encoded, seq)
            for (request, encoded, _, _), seq in zip(items, sequences, strict=True)
        ]

    def _answer(self, request, encoded, seq):
        n = len(encoded.input_ids)
        lexical, cells = seq.lexical, seq.cells
        last = self.mixing(seq.h, "model.language_model.hyper_connection_mixer.", final=True)
        del seq.h
        torch.cuda.synchronize()
        # The head uses the sequence positions to index only the lexical rows
        # referenced by this request.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rows = torch.arange(n, device="cuda")[None]
            (logits,) = self.head(last.bfloat16()[None], rows, torch.ones_like(rows), [encoded], lexical)
        raw = {
            q.question_id: dict(zip(q.option_ids, scores.float().softmax(-1).tolist(), strict=True))
            for q, scores in zip(encoded.questions, logits, strict=True)
        }
        return result(request, raw, n, cells), raw

    @torch.inference_mode()
    def gather(self, ids):
        n = ids.numel()
        rows = torch.empty((n, 16), dtype=torch.int32)
        self.k.checked("rows", n, ptr(ids), *map(ptr, self.files.hash_params), ptr(rows))
        if rows.numpy().max() >= 128 * 1250028 or rows.numpy().min() < 0:
            raise ValueError("n-gram index")
        emb = torch.empty((n, 2048), dtype=torch.bfloat16, pin_memory=True)
        self.k.host.clef_gather(n, ptr(rows), ptr(self.files.tables), ptr(emb))
        return emb

    def ple(self, h, emb, hist):
        n = h.size(0)
        p = BASE + "1.ple."
        w = self.w
        self.k(
            "ple",
            n,
            h,
            linear(emb, w[p + "key_proj.weight"]),
            linear(emb, w[p + "value_proj.weight"]),
            w[p + "norm_key.weight"],
            w[p + "norm_query.weight"],
            w[p + "norm_conv.weight"],
            w[p + "conv1d.weight"],
            torch.empty((2 * n, 8192), device="cuda", dtype=torch.float32),
            hist,
        )

    def mixing(self, h, p, final=False):
        n = h.size(0)
        w = self.w
        hn = torch.empty_like(h)
        self.k("norm", n, h, w[p + "hc_norm.weight"], hn)
        hb = hn.bfloat16()
        down = F.linear(hb, w[p + "input_mix_weight_down.weight"])
        # The projection already rounds to BF16. Widen inside the mixer to
        # avoid a separate FP32 tensor of 4 * 2048 elements per token.
        up = F.linear(F.silu(down * 0.25), w[p + "input_mix_weight_up.weight"])
        x = torch.empty((n, 2048), device="cuda", dtype=torch.float32)
        self.k("mix_bf16", n, up, hn, x)
        if final:
            return x
        return x, linear(hb, w[p + "block_inject_weight.weight"])

    def attention(self, h, base, positions, full):
        x, raw = self.mixing(h, base + "attn_hyper_connection.")
        xb = x.bfloat16()
        p = base + ("self_attn." if full else "linear_attn.")
        n = x.size(0)
        out = torch.empty((n, 4096), device="cuda", dtype=torch.float32)
        w = self.w

        def proj(name):
            return linear(xb, w[p + name + ".weight"])

        if full:
            kind = "attn"
            params = (
                w[p + "q_norm.weight"],
                w[p + "k_norm.weight"],
                w[p + "indexer.q_layernorm.weight"],
                w[p + "indexer.k_layernorm.weight"],
            )
            z = (proj("q_proj"), proj("k_proj"), proj("v_proj"), proj("indexer.index_qk_proj"))
        else:
            kind = "gdn"
            params = (w[p + "conv1d.weight"], w[p + "A_log"], w[p + "dt_bias"], w[p + "norm.weight"])
            z = (proj("in_proj_qkv"), proj("in_proj_z"), proj("in_proj_a"), proj("in_proj_b"))
        args = (positions, *params) if full else params
        # Offset zero resets the recurrent state on each layer and request.
        self.k(kind, n, *args, *z, out)
        y = linear(out, w[p + ("o_proj.weight" if full else "out_proj.weight")])
        self.k("inject", n, h, y, raw)

    def _route(self, h, base):
        x, raw = self.mixing(h, base + "mlp_hyper_connection.")
        n = x.size(0)
        xb = x.bfloat16()
        w = self.w
        p = base + "mlp."
        routes = torch.empty((n, 8), device="cuda", dtype=torch.int32)
        rw = torch.empty((n, 8), device="cuda", dtype=torch.float32)
        self.k("route", n, linear(xb, w[p + "gate.weight"]), routes, rw)
        return _Route(x, xb, raw, rw, routes)

    def _shared_expert(self, x, xb, base):
        p = base + "mlp."
        w = self.w
        sh = p + "shared_expert."
        hidden = F.silu(F.linear(xb, w[sh + "gate_proj.weight"])) * F.linear(xb, w[sh + "up_proj.weight"])
        shared = linear(hidden, w[sh + "down_proj.weight"])
        gate = F.linear(x, w[p + "shared_expert_gate.weight"])
        return shared, gate

    def mlp(self, layer, sequences, base, pool):
        parts = [self._route(seq.h, base) for seq in sequences]
        # Coalesce only the route IDs on their way to the CPU planner.
        routes = parts[0].ids if pool is None else torch.cat([p.ids for p in parts])
        host = self.experts.stage_routes(routes)
        shared = [self._shared_expert(p.x, p.xb, base) for p in parts]
        if pool is None:
            outputs = [self.experts.layer(layer, parts[0].xb, host)]
        else:
            outputs = self.experts.shared_layer(layer, [p.xb for p in parts], host, pool)
        for seq, part, (common, gate), routed in zip(sequences, parts, shared, outputs, strict=True):
            self.k("merge", seq.h.size(0), routed, part.weights, common, gate, part.raw, seq.h)
