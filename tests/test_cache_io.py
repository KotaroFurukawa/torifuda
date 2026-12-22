"""Drive the CLI with real pipes and real cache transitions, without CUDA."""

import fcntl
import json
import os
import select
import subprocess
import sys
import threading
import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from test_http import decide, sample

from torifuda import cli, cuda
from torifuda.protocol import MODEL, validate
from torifuda.system import Q4_CACHES

LIMIT = 10


@contextmanager
def process(*args):
    read, write = os.pipe()
    with (
        os.fdopen(read, "rb", buffering=0) as errors,
        os.fdopen(write, "wb", buffering=0) as writer,
        subprocess.Popen(
            [sys.executable, "-B", *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=writer,
            bufsize=0,
        ) as proc,
    ):
        try:
            yield proc, errors, writer
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=LIMIT)


def after_ready(errors, writer, mode):
    # The parent holds a duplicate writer so it can fill the actual stderr
    # pipe after reading ready but before submitting any input.
    with writer:
        if mode == "closed":
            errors.close()
        if mode == "full":
            padding = b"." * fcntl.fcntl(writer, fcntl.F_GETPIPE_SZ)
            os.set_blocking(writer.fileno(), False)
            try:
                if writer.write(padding) != len(padding) or writer.write(b"x") is not None:
                    raise AssertionError("stderr pipe not full")
            finally:
                os.set_blocking(writer.fileno(), True)
            return padding
        return b""


def initial(cache):
    base, limit = Q4_CACHES[cache]
    return {
        "requested": cache,
        "base": base,
        "short_limit": limit,
        "recent": 0,
        "reason": "not_started",
        "optional_ooms": 0,
    }


def runtime_module():
    # Only installed in a fresh child.
    for name in ("torch", "torch.nn", "torch.nn.functional", "safetensors", "safetensors.torch", "tiktoken"):
        sys.modules[name] = MagicMock()
    from torifuda import runtime

    return runtime


@contextmanager
def classifier(cache, predict):
    # Exercise locking, grouping, admission, error propagation and close.
    from torifuda import experts, runtime

    def encode(_, __, request):
        validate(request)
        n = int(request["state"].split("-")[-1]) or 769
        return SimpleNamespace(input_ids=range(n)), [], []

    def run(items, pool):
        assert model.lock.locked()
        return [predict(request, ex.status(), pool is not None) for request, *_ in items]

    experts.torch.cuda.mem_get_info.return_value = (1 << 40, 1 << 40)
    model = runtime._Classifier()
    model.active = True
    model.cpu_isa, model.format, model.gpu = "mock", "q4", {"capability": "8.9"}
    model.schema = model.processor = None
    model._run = run
    ex = model.experts = experts.Experts(Mock(q4=True), Mock(), Mock(), Mock(), cache)
    # First large allocation falls back. After a long input it fits, then
    # shared admission fails once before succeeding on the next group.
    if cache == "large-recent":
        experts.room_for = Mock(side_effect=[0, 1 << 40, 0, 1 << 40])
    experts.extra_available = lambda q4: True
    runtime.inputs.encode = encode
    runtime._check_torch_settings = runtime.check_environment = lambda: None
    runtime._on_stream = lambda stream: nullcontext()
    try:
        yield model
    finally:
        model.close()
        assert model.finished and not model.lock.locked()


def child(command, cache):
    baseline = len(os.listdir("/proc/self/fd"))
    seen = []

    def predict(request, status, shared):
        n = int(request["state"])
        seen.append((n, status["recent"], status["reason"], shared))
        response = decide(request)
        response["usage"]["input_tokens"] = n
        return response, response.pop("raw")

    def factory(*args, expert_cache, **kwargs):
        return classifier(expert_cache, predict)

    options = ["--batch-size", "2"] if command == "batch" else []
    with (
        patch.object(cli, "check_environment"),
        patch.object(cli, "check_cpu"),
        patch.object(cli, "libraries", return_value=[]),
        patch.object(cuda, "load_torch"),
        patch.object(runtime_module(), "classifier", factory),
    ):
        result = cli.main([command, "--source", ".", "--format", "q4", "--expert-cache", cache, *options])
    assert threading.active_count() == 1
    assert len(os.listdir("/proc/self/fd")) == baseline
    assert [n for n, *_ in seen] == [768, 769, 768, 31, 32, 33, 34, 35]
    large = cache == "large-recent"
    assert seen[:3] == [
        (768, 16, "large_space" if large else None, False),
        (769, 0, "long_input", False),
        (768, 76 if large else 16, None, False),
    ]
    if large and command == "batch":
        assert [shared for *_, shared in seen[3:]] == [False, False, True, True, False]
        assert seen[3][2] == "shared_space" and seen[5][2] is None
    return result


class CachePipeTests(unittest.TestCase):
    def check_cli(self, command, cache, mode):
        lines, expected = [], []
        for i, n in enumerate((768, 769, 768, 31, 32, 33, 34, 35)):
            key = str(i)
            lines.append(sample(state=str(n), id=key))
            answer = decide({"model": MODEL})
            answer["usage"]["input_tokens"] = n
            expected.append({"id": key, **answer})
            if i < 3:
                lines.append(b"{" if i == 1 else sample(id="bad", questions={}))
                error = {"error": "invalid_json"} if i == 1 else {"id": "bad", "error": "invalid_question"}
                expected.append({"line": len(lines), **error})
        with process(__file__, command, cache) as (proc, errors, writer):
            self.assertTrue(select.select([errors], [], [], LIMIT)[0])
            self.assertEqual(
                json.loads(errors.readline()),
                {
                    "ready": True,
                    "libraries": [],
                    "cpu_isa": "mock",
                    "format": "q4",
                    "gpu": {"capability": "8.9"},
                    "expert_cache": initial(cache),
                },
            )
            padding = after_ready(errors, writer, mode)
            # communicate drains stdout only. Leave stderr alone through exit.
            out, _ = proc.communicate(b"\n".join(lines), timeout=LIMIT)
            if not errors.closed:
                self.assertEqual(errors.read(), padding)
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(list(map(json.loads, out.splitlines())), expected)

    def test_decide_and_batch(self):
        for command in ("decide", "batch"):
            for cache in Q4_CACHES:
                for mode in ("normal", "full", "closed"):
                    with self.subTest(command=command, cache=cache, mode=mode):
                        self.check_cli(command, cache, mode)


if __name__ == "__main__":
    sys.exit(child(*sys.argv[1:]))
