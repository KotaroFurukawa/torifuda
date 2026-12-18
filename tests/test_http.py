"""Exercise request framing without opening network sockets."""

import io
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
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

    def send(self, body=b"{}", path="/v1/systemone", mime="application/json", extra="", method="POST"):
        headers = (
            f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:8000\r\nContent-Type: {mime}\r\n"
            f"Content-Length: {len(body)}\r\n{extra}\r\n"
        )
        sock = Mock()
        sock.makefile.return_value = io.BytesIO(headers.encode() + body)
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

    def test_wait_limits(self):
        with patch.object(http, "WAIT_SECONDS", 0):
            for _ in range(http.WAITING):
                self.assertEqual(self.send()[0], 504)
            self.assertEqual(self.send()[0], 503)
        self.server.stopping.set()
        model = Mock()
        self.server.dispatch(model)
        self.assertTrue(self.server.pending.empty())
        self.assertEqual(self.send()[0], 503)
        model.decide.assert_not_called()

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
                self.server.stopping.set()

        with ThreadPoolExecutor(max_workers=1) as client_thread:
            done = client_thread.submit(client)
            with self.assertRaisesRegex(RuntimeError, "private"):
                self.server.dispatch(Mock(decide=predict))
            done.result()
        self.assertEqual(calls, [owner, owner])
        self.assertEqual(self.send()[0], 503)
