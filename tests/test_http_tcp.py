"""Loopback regressions. Each test controls its own child and fake classifier."""

import errno
import json
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import unittest
from collections import OrderedDict
from contextlib import contextmanager
from http.client import HTTPResponse
from types import SimpleNamespace
from unittest.mock import patch

from test_http import decide, sample

from torifuda import cli, cuda, http

LIMIT = 20


def child(mode, port):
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

    @contextmanager
    def factory(*args, **kwargs):
        assert threading.get_ident() == owner
        if mode == "loading":
            event("loading")
            await_stop()
        try:
            yield SimpleNamespace(
                decide=predict,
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

    with (
        patch.object(http.Handler, "expire", timed_out),
        patch.object(http, "Server", Observed),
        patch.object(cli, "check_cpu"),
        patch.object(cli, "check_environment"),
        patch.object(cuda, "load_torch", load_torch),
        patch.dict(sys.modules, {"torifuda.runtime": SimpleNamespace(classifier=factory)}),
    ):
        result = cli.main(["serve", "--source", ".", "--port", port])
    assert server.socket.fileno() == -1 and not server.pending
    assert all(server.slots.acquire(False) for _ in range(http.CONNECTIONS))
    assert threading.active_count() == 1
    assert len(os.listdir("/proc/self/fd")) == baseline
    return result


class LoopbackTests(unittest.TestCase):
    def line(self, stream):
        self.assertTrue(select.select([stream], [], [], LIMIT)[0], "child timed out")
        return stream.readline().decode().strip()

    def expect(self, event):
        self.assertEqual(self.line(self.proc.stdout), event)

    @contextmanager
    def running(self, mode, port=0):
        with subprocess.Popen(
            [sys.executable, "-B", __file__, mode, str(port)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        ) as self.proc:
            try:
                bound = int(self.line(self.proc.stdout))
                self.address = http.HOST, bound
                self.assertEqual(port or bound, bound)
                if mode not in ("importing", "loading"):
                    message = self.line(self.proc.stderr)
                    self.assertTrue(message.startswith("{"), message)
                    self.assertEqual(
                        json.loads(message),
                        {
                            "ready": True,
                            "port": bound,
                            "cpu_isa": "mock",
                            "format": "bf16",
                            "gpu": {"capability": "8.9"},
                            "expert_cache": {"requested": "standard"},
                        },
                    )
                yield
                out, err = self.proc.communicate(timeout=LIMIT)
                failed = mode == "failure"
                self.assertEqual(err, b"torifuda: serve failed (RuntimeError)\n" if failed else b"")
                self.assertEqual(out, b"" if mode == "importing" else b"closed\n")
                self.assertEqual(self.proc.returncode, int(failed))
                self.refused()
            finally:
                if self.proc.poll() is None:
                    self.proc.kill()
                    self.proc.wait(timeout=LIMIT)

    def refused(self):
        with socket.socket() as sock:
            sock.settimeout(LIMIT)
            self.assertEqual(sock.connect_ex(self.address), errno.ECONNREFUSED)

    def connect(self):
        return self.enterContext(socket.create_connection(self.address, timeout=LIMIT))

    def post(self, body, missing=0):
        sock = self.connect()
        headers = (
            f"POST /v1/systemone HTTP/1.1\r\nHost: localhost:{self.address[1]}\r\n"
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
            current, waiting = self.hold()
            self.release()
            self.expect("failed")
            self.response(current, 500, "decision_failed")
            for sock in waiting:
                self.response(sock, 503, "unavailable")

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
