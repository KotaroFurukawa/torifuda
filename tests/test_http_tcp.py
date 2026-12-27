"""Loopback regressions. Each test controls its own child and fake classifier."""

import base64
import errno
import json
import os
import select
import signal
import socket
import sys
import threading
import time
import unittest
from collections import OrderedDict
from contextlib import contextmanager
from http.client import HTTPResponse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_cache_io import after_ready, classifier, initial, process, runtime_module
from test_http import decide, sample

from torifuda import cli, cuda, http

LIMIT = 20


def child(mode, port, cache):
    """Run the CLI with the real listener, handlers, queue and signal handlers."""
    owner = threading.get_ident()
    baseline = len(os.listdir("/proc/self/fd"))

    def event(name):
        os.write(1, f"{name}\n".encode())

    def await_stop():
        end = time.monotonic() + LIMIT
        while not server.stopping:
            if time.monotonic() >= end:
                raise TimeoutError
            time.sleep(0.01)

    class Queue(OrderedDict):
        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            event("queued")

    server = None

    class Observed(http.Server):
        def server_bind(self):
            nonlocal server
            super().server_bind()
            server = self
            self.pending = Queue()
            event(self.server_port)

        def take(self):
            if mode == "waiting":
                await_stop()
            return super().take()

        def process_request_thread(self, *args):
            if mode == "connections":
                event("accepted")
            super().process_request_thread(*args)

    def predict(request):
        assert threading.get_ident() == owner
        index = int(request["state"].removeprefix("private-"))
        event(f"start {index}")
        if index == 0:
            if not select.select([0], [], [], LIMIT)[0] or os.read(0, 1) != b"+":
                raise TimeoutError
            if mode == "failure":
                event("failed")
                raise RuntimeError("private")
        event(f"done {index}")
        return decide(request)

    def load_torch():
        if mode == "importing":
            event("importing")
            await_stop()

    def infer(request, status, shared):
        response = predict(request)
        response["usage"]["input_tokens"] = int(request["state"].split("-")[-1]) or 769
        return response, response.pop("raw")

    @contextmanager
    def factory(*args, expert_cache, **kwargs):
        assert threading.get_ident() == owner
        if mode == "loading":
            event("loading")
            await_stop()
        try:
            if cache:
                assert expert_cache == cache
                with classifier(cache, infer) as model:
                    count = model.count_tokens

                    def observed_count(request):
                        event("count")
                        return count(request)

                    model.count_tokens = observed_count
                    yield model
                return
            yield SimpleNamespace(
                decide=predict,
                decide_many=lambda rows: [predict(row) for row in rows],
                count_tokens=lambda request: {"input_tokens": 99, "image_tokens": 0},
                cpu_isa="mock",
                format="bf16",
                gpu={"capability": "8.9"},
                cache_status={"requested": "standard"},
            )
        finally:
            assert threading.get_ident() == owner
            event("closed")

    if mode == "timeout":
        http.WAIT_SECONDS = 0.8
    if mode == "idle":
        http.Handler.timeout = 0.3
    expire = http.Handler.expire

    def timed_out(handler):
        event("upload deadline")
        expire(handler)

    runtime = runtime_module() if cache else SimpleNamespace(classifier=None)
    options = ["--format", "q4", "--expert-cache", cache] if cache else []
    with (
        patch.object(http.Handler, "expire", timed_out),
        patch.object(http, "Server", Observed),
        patch.object(cli, "check_cpu"),
        patch.object(cli, "check_environment"),
        patch.object(cuda, "load_torch", load_torch),
        patch.dict(sys.modules, {"torifuda.runtime": runtime}),
        patch.object(runtime, "classifier", factory),
    ):
        result = cli.main(["serve", "--source", ".", "--port", port, *options])
    assert server.socket.fileno() == -1 and not server.pending
    assert all(server.slots.acquire(False) for _ in range(http.CONNECTIONS))
    assert threading.active_count() == 1
    assert len(os.listdir("/proc/self/fd")) == baseline
    return result


class LoopbackTests(unittest.TestCase):
    def test_image_capabilities(self):
        with self.running("stop"):
            model = self.get("/v1/models")["data"][0]
            self.assertIn("vision", model["capabilities"])
            self.assertEqual(model["modalities"], {"vision": True})
            self.assertEqual(self.get("/props")["modalities"], model["modalities"])
            self.assertEqual(model["architecture"]["input_modalities"], ["text", "image"])
            self.assertEqual(model["architecture"]["output_modalities"], ["text"])
            self.proc.terminate()

    def test_allowed_methods(self):
        with self.running("stop"):
            for path in (*http.READ_PATHS, *http.POST_PATHS, "/unknown"):
                allowed = "GET" if path in http.READ_PATHS else "POST"
                for method in ("GET", "POST", "DELETE", "HEAD"):
                    if path != "/unknown" and method == allowed:
                        continue
                    with self.subTest(path=path, method=method), self.connect() as sock:
                        host = f"localhost:{self.address[1]}"
                        sock.sendall(f"{method} {path} HTTP/1.1\r\nHost: {host}\r\n\r\n".encode())
                        with HTTPResponse(sock, method=method) as reply:
                            reply.begin()
                            self.assertEqual(reply.status, 404 if path == "/unknown" else 405)
                            self.assertEqual(
                                reply.getheader("Allow"), None if path == "/unknown" else allowed
                            )
                            reply.read()
                        self.assertEqual(sock.recv(1), b"")
            self.proc.terminate()

    def line(self, stream):
        self.assertTrue(select.select([stream], [], [], LIMIT)[0], "child timed out")
        return stream.readline().decode().strip()

    def expect(self, event):
        self.assertEqual(self.line(self.proc.stdout), event)

    @contextmanager
    def running(self, mode, port=0, *, cache="", pipe="normal"):
        with process(__file__, mode, str(port), cache) as (self.proc, errors, writer):
            line = self.line(self.proc.stdout)
            if not line:
                writer.close()
                self.fail(self.line(errors))
            bound = int(line)
            self.address = http.HOST, bound
            self.assertEqual(port or bound, bound)
            if mode not in ("importing", "loading"):
                message = self.line(errors)
                self.assertTrue(message.startswith("{"), message)
                self.assertEqual(
                    json.loads(message),
                    {
                        "ready": True,
                        "port": bound,
                        "cpu_isa": "mock",
                        "format": "q4" if cache else "bf16",
                        "gpu": {"capability": "8.9"},
                        "expert_cache": initial(cache) if cache else {"requested": "standard"},
                    },
                )
            padding = after_ready(errors, writer, pipe)
            yield
            if mode != "importing":
                self.expect("closed")
            failed = mode == "failure"
            if failed and padding:
                # The HTTP failure and model close must precede draining.
                # The final, mandatory CLI error still needs a reader.
                self.assertEqual(errors.read(len(padding)), padding)
                padding = b""
            self.assertEqual(self.proc.wait(timeout=LIMIT), int(failed))
            self.assertEqual(self.proc.stdout.read(), b"")
            if not errors.closed:
                self.assertEqual(
                    errors.read(), b"torifuda: serve failed (RuntimeError)\n" if failed else padding
                )
            self.refused()

    def refused(self):
        with socket.socket() as sock:
            sock.settimeout(LIMIT)
            self.assertEqual(sock.connect_ex(self.address), errno.ECONNREFUSED)

    def connect(self):
        return self.enterContext(socket.create_connection(self.address, timeout=LIMIT))

    def post(self, body, missing=0, *, path=http.DECIDE):
        sock = self.connect()
        headers = (
            f"POST {path} HTTP/1.1\r\nHost: localhost:{self.address[1]}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body) + missing}\r\n\r\n"
        )
        sock.sendall(headers.encode() + body)
        return sock

    def response(self, sock, status, error=None):
        with HTTPResponse(sock) as reply:
            reply.begin()
            self.assertEqual((reply.status, reply.will_close), (status, True))
            data = reply.read()
        if error:
            self.assertEqual(json.loads(data), {"error": error})
        elif status == 200:
            self.assertEqual(json.loads(data)["answers"], {"q": {"choice": "a"}})
        else:
            self.assertEqual(data, b"")
        self.assertEqual(sock.recv(1), b"")
        sock.close()

    def queue(self, index):
        sock = self.post(sample(state=f"private-{index}"))
        self.expect("queued")
        return sock

    def hold(self):
        current = self.queue(0)
        self.expect("start 0")
        return current, [self.queue(i) for i in range(1, 5)]

    def release(self):
        self.proc.stdin.write(b"+")

    def get(self, path):
        sock = self.connect()
        sock.settimeout(3)
        sock.sendall(f"GET {path} HTTP/1.1\r\nHost: localhost:{self.address[1]}\r\n\r\n".encode())
        with HTTPResponse(sock) as reply:
            reply.begin()
            self.assertEqual(reply.status, 200)
            data = reply.read()
            self.assertNotIn(b"private", data)
            self.assertNotIn(os.getcwd().encode(), data)
            self.assertEqual(reply.getheader("Cache-Control"), "no-store")
            if path == "/metrics":
                self.assertIn("text/plain", reply.getheader("Content-Type"))
                return {
                    k: float(v)
                    for line in data.decode().splitlines()
                    if not line.startswith("#")
                    for k, v in [line.split()]
                }
            return json.loads(data)

    def test_readiness_and_counts_during_inference(self):
        with self.running("stop"):
            current, waiting = self.hold()
            self.assertEqual(self.get("/health"), {"status": "ok"})
            self.assertEqual(self.get("/props")["context_tokens"], 4096)
            model = self.get("/v1/models")["data"][0]
            self.assertIn("decisions", model["capabilities"])
            metrics = self.get("/metrics")
            self.assertEqual(metrics["torifuda_running"], 1)
            self.assertEqual(metrics["torifuda_waiting"], 4)
            self.release()
            self.expect("done 0")
            self.response(current, 200)
            for i, sock in enumerate(waiting, 1):
                self.expect(f"start {i}")
                self.expect(f"done {i}")
                self.response(sock, 200)
            bad = self.post(b"{}")
            self.expect("queued")
            self.response(bad, 400, "invalid_request")
            metrics = self.get("/metrics")
            self.assertEqual(metrics["torifuda_completed_total"], 5)
            self.assertEqual(metrics["torifuda_failed_total"], 1)
            self.assertEqual(metrics["torifuda_duration_seconds_count"], 6)
            self.assertGreater(metrics["torifuda_duration_seconds_sum"], 0)
            self.assertEqual(metrics["torifuda_running"], 0)
            self.proc.terminate()

    def batch(self, *indices):
        rows = [json.loads(sample(state=f"private-{i}")) if i is not None else {} for i in indices]
        return self.post(json.dumps({"requests": rows}).encode(), path=http.BATCH)

    def test_deep_state_rejection_and_recovery(self):
        deep = sample().replace(b'"private"', b"[" * 1001 + b"0" + b"]" * 1001)
        with self.running("stop"):
            for path in (http.COUNT, http.DECIDE):
                sock = self.post(deep, path=path)
                self.expect("queued")
                self.response(sock, 400, "invalid_request")
            data = b'{"requests":[' + deep + b"," + sample(state="private-2") + b"]}"
            sock = self.post(data, path=http.BATCH)
            for event in ("queued", "start 2", "done 2"):
                self.expect(event)
            with HTTPResponse(sock) as reply:
                reply.begin()
                self.assertEqual(reply.status, 200)
                bad, good = json.loads(reply.read())["results"]
                self.assertEqual(bad, {"error": "invalid_request"})
                self.assertIn("answers", good)
            sock.close()
            self.response(self.queue(3), 200)
            self.expect("start 3")
            self.expect("done 3")
            self.proc.terminate()

    def test_batch_fifo_and_metrics(self):
        with self.running("stop"):
            self.assertEqual(self.get("/props")["max_batch_size"], 8)
            current = self.batch(0, None, 1)
            self.expect("queued")
            self.expect("start 0")
            single = self.queue(2)
            self.assertEqual(self.get("/metrics")["torifuda_waiting"], 1)
            self.release()
            for event in ("done 0", "start 1", "done 1", "start 2", "done 2"):
                self.expect(event)
            with HTTPResponse(current) as reply:
                reply.begin()
                self.assertEqual(reply.status, 200)
                first, error, last = json.loads(reply.read())["results"]
                self.assertEqual(error, {"error": "invalid_request"})
                self.assertEqual(first, last)
                self.assertNotIn("raw", first)
            self.response(single, 200)
            bad = self.batch()
            self.expect("queued")
            self.response(bad, 400, "invalid_batch")
            metrics = self.get("/metrics")
            self.assertEqual(metrics["torifuda_completed_total"], 2)
            self.assertEqual(metrics["torifuda_failed_total"], 1)
            self.assertEqual(metrics["torifuda_batch_items_completed_total"], 2)
            self.assertEqual(metrics["torifuda_batch_items_failed_total"], 1)
            self.proc.terminate()

    def test_batch_disconnect_and_queue_limit(self):
        with self.running("stop"):
            current = self.batch(0, 1)
            self.expect("queued")
            self.expect("start 0")
            current.close()
            waiting = [self.queue(i) for i in range(2, 6)]
            self.response(self.batch(6), 503, "unavailable")
            self.release()
            for event in ("done 0", "start 1", "done 1"):
                self.expect(event)
            for i, sock in enumerate(waiting, 2):
                self.expect(f"start {i}")
                self.expect(f"done {i}")
                self.response(sock, 200)
            self.proc.terminate()

    def test_batch_running_timeout_and_pending_expiry(self):
        with self.running("timeout"):
            current = self.batch(0, 1)
            self.expect("queued")
            self.expect("start 0")
            expired = self.batch(2, 3)
            self.expect("queued")
            for sock in (current, expired):
                self.response(sock, 504, "decision_timeout")
            self.release()
            for event in ("done 0", "start 1", "done 1"):
                self.expect(event)
            retry = self.queue(4)
            self.expect("start 4")
            self.expect("done 4")
            self.response(retry, 200)
            metrics = self.get("/metrics")
            self.assertEqual(metrics["torifuda_completed_total"], 2)
            self.assertEqual(metrics["torifuda_failed_total"], 0)
            self.assertEqual(metrics["torifuda_batch_items_completed_total"], 2)
            self.assertEqual(metrics["torifuda_batch_items_failed_total"], 0)
            self.proc.terminate()

    def test_batch_rejections_and_all_invalid_items(self):
        with self.running("stop"):
            incomplete = self.post(b"{}", missing=1, path=http.BATCH)
            incomplete.shutdown(socket.SHUT_WR)
            self.response(incomplete, 400, "incomplete_body")
            self.response(self.post(b"", http.LINE_LIMIT + 1, path=http.BATCH), 413, "body_too_large")
            self.assertEqual(self.get("/metrics")["torifuda_duration_seconds_count"], 0)
            for data, error in [
                (b'{"requests":[{"state":1,"state":2}]}', "duplicate_key"),
                (b'{"requests":[1e999]}', "invalid_json"),
                (b'{"requests":["\\ud800"]}', "invalid_json"),
                (b'{"requests":[', "invalid_json"),
                (json.dumps({"requests": [None] * 9}).encode(), "invalid_batch"),
            ]:
                sock = self.post(data, path=http.BATCH)
                self.expect("queued")
                self.response(sock, 400, error)
            body = b'{"requests":[null,{}]}'.ljust(http.LINE_LIMIT)
            sock = self.post(body, path=http.BATCH)
            self.expect("queued")
            with HTTPResponse(sock) as reply:
                reply.begin()
                self.assertEqual(reply.status, 200)
                self.assertEqual(json.loads(reply.read()), {"results": [{"error": "invalid_request"}] * 2})
            metrics = self.get("/metrics")
            self.assertEqual(metrics["torifuda_failed_total"], 5)
            self.assertEqual(metrics["torifuda_completed_total"], 1)
            self.assertEqual(metrics["torifuda_batch_items_failed_total"], 2)
            self.assertEqual(metrics["torifuda_batch_items_completed_total"], 0)
            self.assertEqual(metrics["torifuda_duration_seconds_count"], 6)
            self.proc.terminate()

    def test_disconnected_waiting_batch_keeps_fifo_position(self):
        with self.running("stop"):
            first = self.queue(0)
            self.expect("start 0")
            abandoned = self.batch(1, None, 2)
            self.expect("queued")
            abandoned.close()
            last = self.queue(3)
            self.assertEqual(self.get("/metrics")["torifuda_waiting"], 2)
            self.release()
            self.expect("done 0")
            for i in (1, 2, 3):
                self.expect(f"start {i}")
                self.expect(f"done {i}")
            self.response(first, 200)
            self.response(last, 200)
            metrics = self.get("/metrics")
            self.assertEqual(metrics["torifuda_completed_total"], 3)
            self.assertEqual(metrics["torifuda_batch_items_completed_total"], 2)
            self.assertEqual(metrics["torifuda_batch_items_failed_total"], 1)
            self.proc.terminate()

    def test_stop_drains_batch_and_rejects_waiting_jobs(self):
        with self.running("stop"):
            active = self.batch(0, 1)
            self.expect("queued")
            self.expect("start 0")
            queued = self.batch(2, 3)
            self.expect("queued")
            single = self.queue(4)
            self.proc.terminate()
            for sock in (queued, single):
                self.response(sock, 503, "unavailable")
            self.release()
            for event in ("done 0", "start 1", "done 1"):
                self.expect(event)
            with HTTPResponse(active) as reply:
                reply.begin()
                self.assertEqual(reply.status, 200)
                expected = http.systemone(SimpleNamespace(decide=decide), sample())
                self.assertEqual(json.loads(reply.read()), {"results": [expected, expected]})
        with self.running("stop", self.address[1]):
            self.response(self.queue(5), 200)
            self.expect("start 5")
            self.expect("done 5")
            self.proc.terminate()

    def test_batch_image_total_is_one_failed_job(self):
        data = (Path(__file__).resolve().parents[1] / "examples/red.png").read_bytes()
        data = data.ljust(http.IMAGE_LIMIT // 2 + 1, b"x")
        uri = "data:image/png;base64," + base64.b64encode(data).decode()
        row = json.loads(sample(images=[uri], state="private-1"))
        body = json.dumps({"requests": [row, row]}).encode()
        self.assertLess(len(body), http.LINE_LIMIT)
        with self.running("stop"):
            sock = self.post(body, path=http.BATCH)
            self.expect("queued")
            self.response(sock, 400, "batch_images_too_large")
            metrics = self.get("/metrics")
            self.assertEqual(metrics["torifuda_failed_total"], 1)
            self.assertEqual(metrics["torifuda_duration_seconds_count"], 1)
            for name in ("completed_total", "batch_items_completed_total", "batch_items_failed_total"):
                self.assertEqual(metrics["torifuda_" + name], 0)
            self.response(self.queue(2), 200)
            self.expect("start 2")
            self.expect("done 2")
            self.proc.terminate()

    def test_timeout_after_first_item_discards_all_results(self):
        with self.running("timeout"):
            sock = self.batch(1, 0, 2)
            for event in ("queued", "start 1", "done 1", "start 0"):
                self.expect(event)
            self.response(sock, 504, "decision_timeout")
            self.assertEqual(self.get("/metrics")["torifuda_running"], 1)
            self.release()
            for event in ("done 0", "start 2", "done 2"):
                self.expect(event)
            self.response(self.queue(3), 200)
            self.expect("start 3")
            self.expect("done 3")
            metrics = self.get("/metrics")
            self.assertEqual(metrics["torifuda_completed_total"], 2)
            self.assertEqual(metrics["torifuda_batch_items_completed_total"], 3)
            self.proc.terminate()

    def test_mixed_fifo_through_classifier(self):
        for cache in ("standard", "large-base", "large-recent"):
            with self.subTest(cache=cache), self.running("stop", cache=cache):
                first = self.queue(0)
                self.expect("start 0")
                count = self.post(sample(state="private-42"), path=http.COUNT)
                self.expect("queued")
                batch = self.batch(768, None, 769, 768, 31)
                self.expect("queued")
                last = self.queue(17)
                self.release()
                self.expect("done 0")
                self.expect("count")
                for n in (768, 769, 768, 31, 17):
                    self.expect(f"start {n}")
                    self.expect(f"done {n}")
                self.response(first, 200)
                with HTTPResponse(count) as reply:
                    reply.begin()
                    self.assertEqual(reply.status, 200)
                    self.assertEqual(
                        json.loads(reply.read())["usage"], {"input_tokens": 42, "image_tokens": 0}
                    )
                with HTTPResponse(batch) as reply:
                    reply.begin()
                    self.assertEqual(reply.status, 200)
                    results = json.loads(reply.read())["results"]
                    self.assertEqual(results[1], {"error": "invalid_request"})
                    self.assertEqual(
                        [item["usage"]["input_tokens"] for item in results if "error" not in item],
                        [768, 769, 768, 31],
                    )
                    self.assertEqual(len(results), 5)
                self.response(last, 200)
                metrics = self.get("/metrics")
                self.assertEqual(metrics["torifuda_completed_total"], 4)
                self.assertEqual(metrics["torifuda_batch_items_completed_total"], 4)
                self.assertEqual(metrics["torifuda_batch_items_failed_total"], 1)
                self.proc.terminate()

    def test_batch_failure_stops_without_retry(self):
        with self.running("failure"):
            current = self.batch(0, 1)
            self.expect("queued")
            self.expect("start 0")
            waiting = self.batch(2)
            self.expect("queued")
            self.release()
            self.expect("failed")
            self.response(current, 500, "decision_failed")
            self.response(waiting, 503, "unavailable")

    def test_count_does_not_decide(self):
        with self.running("stop"):
            sock = self.connect()
            body = sample(files=[])
            headers = (
                f"POST {http.COUNT} HTTP/1.1\r\nHost: localhost:{self.address[1]}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
            )
            sock.sendall(headers.encode() + body)
            self.expect("queued")
            with HTTPResponse(sock) as reply:
                reply.begin()
                self.assertEqual(reply.status, 200)
                self.assertEqual(json.loads(reply.read())["usage"], {"input_tokens": 99, "image_tokens": 0})
            self.proc.terminate()

    def test_stop_during_import_skips_model_load(self):
        with self.running("importing"):
            self.expect("importing")
            self.proc.terminate()

    def test_startup_signals_and_restart(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.running("loading"):
                self.expect("loading")
                self.refused()
                with socket.socket() as sock:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    with self.assertRaises(OSError) as conflict:
                        sock.bind(self.address)
                    self.assertEqual(conflict.exception.errno, errno.EADDRINUSE)
                self.proc.send_signal(sig)
            with self.running("idle", self.address[1]):
                self.proc.send_signal(sig)

    def test_fixed_port_loading_and_immediate_restart(self):
        with self.running("idle"):
            self.proc.terminate()
        port = self.address[1]
        for _ in range(2):
            with self.running("loading", port):
                self.expect("loading")
                self.refused()
                with http.Server(port) as other, self.assertRaises(OSError) as conflict:
                    other.server_bind()
                self.assertEqual(conflict.exception.errno, errno.EADDRINUSE)
                self.proc.terminate()
            with self.running("restart", port):
                self.response(self.queue(2), 200)
                self.expect("start 2")
                self.expect("done 2")
                self.proc.terminate()

    def test_waiting_stop(self):
        with self.running("waiting"):
            waiting = self.queue(1)
            self.proc.terminate()
            self.response(waiting, 503, "unavailable")

    def test_stop_drains_only_running_and_rejects_new_work(self):
        with self.running("stop"):
            self.check_stop()

    def check_stop(self):
        current, waiting = self.hold()
        self.proc.terminate()
        for sock in waiting:
            self.response(sock, 503, "unavailable")
        self.response(self.connect(), 503)
        self.release()
        self.expect("done 0")
        self.response(current, 200)

    def test_full_fifo_and_disconnect(self):
        with self.running("fifo"):
            current, waiting = self.hold()
            self.response(self.post(sample()), 503, "unavailable")
            current.close()
            waiting[0].close()
            self.release()
            self.expect("done 0")
            for i, sock in enumerate(waiting, 1):
                self.expect(f"start {i}")
                self.expect(f"done {i}")
                if i != 1:
                    self.response(sock, 200)
            self.proc.send_signal(signal.SIGINT)

    def test_running_and_queued_timeouts_free_slots(self):
        with self.running("timeout"):
            self.check_timeout()

    def check_timeout(self):
        current, waiting = self.hold()
        for sock in [current, *waiting]:
            self.response(sock, 504, "decision_timeout")
        retry = self.queue(5)
        self.release()
        for event in ("done 0", "start 5", "done 5"):
            self.expect(event)
        self.response(retry, 200)
        self.proc.terminate()

    def test_failure(self):
        with self.running("failure"):
            self.check_failure()

    def check_failure(self):
        current, waiting = self.hold()
        self.release()
        self.expect("failed")
        self.response(current, 500, "decision_failed")
        for sock in waiting:
            self.response(sock, 503, "unavailable")

    def test_cache_changes_stop_and_restart(self):
        port = 0
        for cache in ("standard", "large-base", "large-recent"):
            for pipe in ("normal", "full", "closed"):
                with self.subTest(cache=cache, pipe=pipe), self.running("stop", port, cache=cache, pipe=pipe):
                    port = self.address[1]
                    for n in (768, 769, 768):
                        self.response(self.queue(n), 200)
                        self.expect(f"start {n}")
                        self.expect(f"done {n}")
                    self.check_stop()

    def test_full_pipe_timeout_and_failure(self):
        with self.running("timeout", cache="large-recent", pipe="full"):
            self.check_timeout()
        with self.running("failure", self.address[1], cache="large-recent", pipe="full"):
            self.check_failure()

    def test_ninth_connection(self):
        with self.running("connections"):
            held = []
            for _ in range(8):
                held.append(self.connect())
                self.expect("accepted")
            self.response(self.connect(), 503)
            for sock in held:
                sock.close()
            self.proc.terminate()

    def test_idle_timeout_early_eof_and_recovery(self):
        with self.running("idle"):
            self.response(self.post(b"{", 2), 408, "upload_timeout")
            short = self.post(b"{", 2)
            short.shutdown(socket.SHUT_WR)
            self.response(short, 400, "incomplete_body")
            bad = self.post(b"{}")
            self.expect("queued")
            self.response(bad, 400, "invalid_request")
            good = self.queue(1)
            self.expect("start 1")
            self.expect("done 1")
            self.response(good, 200)
            self.proc.terminate()
        with self.running("restart", self.address[1]):
            self.response(self.queue(2), 200)
            self.expect("start 2")
            self.expect("done 2")
            self.proc.terminate()

    def test_default_upload_deadline(self):
        with self.running("upload"):
            start = time.monotonic()
            slow = self.post(b"{", 2)
            time.sleep(1)
            slow.sendall(b" ")
            self.response(slow, 408, "upload_timeout")
            self.expect("upload deadline")
            self.assertGreaterEqual(time.monotonic() - start, 10)
            self.proc.terminate()


if __name__ == "__main__":
    sys.exit(child(*sys.argv[1:]))
