"""Exercise request framing without opening network sockets."""

import io
import json
import threading
import unittest
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import redirect_stderr
from unittest.mock import Mock, patch

from torifuda import http
from torifuda.protocol import MODEL, Invalid


def sample(**kw):
    request = {
        "questions": {"q": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}}},
        "state": "private",
    }
    return json.dumps(request | kw).encode()


def decide(request):
    return {
        "model": request["model"],
        "answers": {"q": {"choice": "a"}},
        "usage": {"input_tokens": 99, "image_tokens": 0, "output_tokens": 0},
        "raw": {"q": {"a": 1.0}},
    }


class HTTPTests(unittest.TestCase):
    def setUp(self):
        with patch.object(
            http.HTTPServer, "__init__", lambda server, addr, _: setattr(server, "server_port", addr[1])
        ):
            self.server = http.Server(8000)

    def send(
        self,
        body=b"{}",
        path="/v1/systemone",
        mime="application/json",
        extra="",
        method="POST",
        stream=io.BytesIO,
    ):
        headers = (
            f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:8000\r\nContent-Type: {mime}\r\n"
            f"Content-Length: {len(body)}\r\n{extra}\r\n"
        )
        sock = Mock()
        sock.makefile.return_value = stream(headers.encode() + body)
        out, err = io.BytesIO(), io.StringIO()
        sock.sendall.side_effect = out.write
        with redirect_stderr(err):
            http.Handler(sock, ("127.0.0.1", 1234), self.server)
        self.assertEqual(err.getvalue(), "")
        header, payload = out.getvalue().split(b"\r\n\r\n")
        self.assertNotIn(b"private", header + payload)
        self.assertIn(b"Connection: close", header)
        return int(header.split()[1]), json.loads(payload)

    def test_systemone(self):
        model = Mock(decide=Mock(side_effect=decide))
        for alias in (*http.ALIASES, None):
            data = sample(model=alias) if alias else sample()
            response = http.systemone(model, data)
            self.assertEqual(set(response), {"model", "answers", "usage"})
            self.assertEqual(response["model"], alias or MODEL)
            self.assertEqual(model.decide.call_args.args[0]["model"], MODEL)
            self.assertEqual(response["usage"], {"input_tokens": 99, "output_tokens": 0})
        for data in (sample(model="other"), sample(id="no"), sample(raw=True), sample(path="no")):
            with self.assertRaises(Invalid):
                http.systemone(model, data)

    def test_http(self):
        with patch.object(self.server, "submit", return_value=(200, {"ok": True})) as submit:
            self.assertEqual(self.send(sample()), (200, {"ok": True}))
            self.assertEqual(self.send(path="/private")[0], 404)
            self.assertEqual(self.send(method="GET")[0], 405)
            self.assertEqual(self.send(mime="text/plain")[0], 415)
            self.assertEqual(self.send(extra="Origin: http://private\r\n")[0], 403)
            self.assertEqual(self.send(extra="Host: private\r\n")[0], 403)
            self.assertEqual(self.send(extra="Content-Length: 2\r\n")[0], 411)
            self.assertEqual(self.send(extra="Transfer-Encoding: chunked\r\n")[0], 400)
            with patch.object(http, "LINE_LIMIT", 1):
                self.assertEqual(self.send()[0], 413)
            submit.assert_called_once_with(sample())

    def test_body_timeout_and_early_eof(self):
        self.assertEqual((http.IO_SECONDS, http.Handler.timeout), (10, 10))

        class Idle(io.BytesIO):
            def read(self, size):
                raise TimeoutError

        def short(data):
            return io.BytesIO(data[:-1])

        timeout = 408, {"error": "upload_timeout"}
        with patch.object(self.server, "submit") as submit:
            self.assertEqual(self.send(stream=Idle), timeout)
            self.assertEqual(self.send(stream=short), (400, {"error": "incomplete_body"}))
            for stream in (short, io.BytesIO):
                with patch.object(http, "monotonic", side_effect=[1, 11]):
                    self.assertEqual(self.send(stream=stream), timeout)
            submit.assert_not_called()

    def test_expired_slots_are_reusable(self):
        self.assertEqual((http.WAIT_SECONDS, http.WAITING, http.CONNECTIONS), (120, 4, 8))
        with patch.object(http, "WAIT_SECONDS", 0):
            for _ in range(http.WAITING + 1):
                self.assertEqual(self.send()[0], 504)
                self.assertFalse(self.server.pending)
            body = Mock()
            ref = weakref.ref(body)
            self.assertEqual(self.server.submit(body), http.TIMED_OUT)
            del body
            self.assertIsNone(ref())
        self.server.stopping = True
        model = Mock()
        self.server.dispatch(model)
        self.assertEqual(self.send()[0], 503)
        model.decide.assert_not_called()

    def test_stop_during_wait_or_dequeue(self):
        server = self.server
        pop = server.pending.popitem

        def wake(**kw):
            server.pending[reply] = sample(), float("inf")
            server.stopping = before_pop

        def stop_after_pop(**kw):
            job = pop(**kw)
            server.stopping = True
            return job

        for before_pop in (True, False):
            server.stopping = False
            reply = Future()
            model = Mock()
            with (
                patch.object(server.work, "wait", wake),
                patch.object(server.pending, "popitem", stop_after_pop),
            ):
                server.dispatch(model)
            self.assertEqual(reply.result(0), http.BUSY)
            self.assertFalse(server.pending)
            model.decide.assert_not_called()

    def test_owner_checks_expiry_before_late_handler_removes_job(self):
        server = self.server
        clock = Mock(return_value=10)
        test = self

        class LateHandler(Future):
            def result(self, timeout):
                test.assertEqual(timeout, 120)
                clock.return_value += timeout
                with test.assertRaises(TimeoutError):
                    super().result(0)
                test.assertIsNone(server.take())
                test.assertEqual(super().result(0), http.TIMED_OUT)
                raise TimeoutError

        with patch.object(http, "Future", LateHandler), patch.object(http, "monotonic", clock):
            self.assertEqual(server.submit(sample()), http.TIMED_OUT)
        self.assertFalse(server.pending)

    def test_owner_starts_once_before_deadline_and_drains(self):
        server = self.server
        reply = Future()
        server.pending[reply] = sample(), 130
        clock = Mock(return_value=129)

        def finish(request):
            clock.return_value = 131
            server.stopping = True
            return decide(request)

        model = Mock(decide=Mock(side_effect=finish))
        with patch.object(http, "monotonic", clock):
            server.dispatch(model)
        model.decide.assert_called_once()
        self.assertEqual(reply.result(0), http.TIMED_OUT)

    def test_expired_full_queue_does_not_block_admission(self):
        old = [Future() for _ in range(http.WAITING)]
        for reply in old:
            self.server.pending[reply] = sample(), 10
        with patch.object(http, "monotonic", return_value=10), patch.object(http, "WAIT_SECONDS", 0):
            self.assertEqual(self.server.submit(sample()), http.TIMED_OUT)
        for reply in old:
            self.assertEqual(reply.result(0), http.TIMED_OUT)
        self.assertFalse(self.server.pending)

    def test_serial_and_fatal(self):
        owner = threading.get_ident()
        calls = []

        def predict(request):
            calls.append(threading.get_ident())
            if request["state"] == "fail":
                raise RuntimeError("private")
            return decide(request)

        def client():
            try:
                for data, status in ((b"{}", 400), (sample(), 200), (sample(state="fail"), 500)):
                    self.assertEqual(self.send(data)[0], status)
            finally:
                self.server.stopping = True

        with ThreadPoolExecutor(max_workers=1) as client_thread:
            done = client_thread.submit(client)
            with self.assertRaisesRegex(RuntimeError, "private"):
                self.server.dispatch(Mock(decide=predict))
            done.result()
        self.assertEqual(calls, [owner, owner])
        self.assertEqual(self.send()[0], 503)
