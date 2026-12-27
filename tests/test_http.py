"""Exercise request framing without opening network sockets."""

import errno
import gc
import io
import json
import signal
import socket
import threading
import unittest
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, redirect_stderr
from unittest.mock import Mock, patch

from torifuda import http
from torifuda.protocol import MODEL, Invalid, result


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
        self.sock = self.enterContext(patch.object(http.socket, "socket")).return_value
        self.sock.getsockname.return_value = (http.HOST, 8000)
        self.enterContext(patch.object(http.socket, "getfqdn", return_value="localhost"))
        self.server = self.enterContext(http.Server(8000))
        self.server.server_bind()

    def test_reuse_only_after_address_conflict(self):
        # A fresh port must be exclusive from bind time, including on kernels
        # where changing SO_REUSEADDR later does not prevent a second bind.
        reuse = (socket.SOL_SOCKET, socket.SO_REUSEADDR)
        self.assertFalse(any(call.args == (*reuse, 1) for call in self.sock.setsockopt.call_args_list))
        attempts = []
        self.sock.reset_mock()

        def bind(address):
            attempts.append((address, self.sock.setsockopt.call_args))
            if len(attempts) == 1:
                raise OSError(errno.EADDRINUSE, "occupied")

        self.sock.bind.side_effect = bind
        with http.Server(8000) as server:
            server.server_bind()
            self.assertEqual(len(attempts), 2)
            self.assertEqual(attempts[0], ((http.HOST, 8000), None))
            self.assertEqual(attempts[1][0], (http.HOST, 8000))
            self.assertEqual(attempts[1][1].args, (*reuse, 1))
            self.sock.setsockopt.assert_called_with(*reuse, 0)
            self.sock.listen.assert_not_called()

    def test_port_conflict_precedes_factory(self):
        self.sock.bind.side_effect = OSError
        factory = Mock()
        with self.assertRaises(OSError):
            http.serve(factory, 8000)
        factory.assert_not_called()
        self.sock.listen.assert_not_called()
        self.sock.close.assert_called_once()

    def test_stop_during_startup(self):
        def warm(stopping):
            self.assertFalse(stopping())
            signal.raise_signal(signal.SIGTERM)
            self.assertTrue(stopping())

        @contextmanager
        def load():
            if stage == "load":
                signal.raise_signal(signal.SIGINT)
            yield model
            closed.append(True)

        def factory():
            if stage == "import":
                signal.raise_signal(signal.SIGTERM)
            return load()

        for stage in ("import", "load", "warm", "listen"):
            closed = []
            model = Mock(cache_status={})
            if stage == "warm":
                model.files.warm.side_effect = warm
            if stage == "listen":
                self.sock.listen.side_effect = lambda *_: signal.raise_signal(signal.SIGINT)
            old = [signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)]
            with redirect_stderr(io.StringIO()) as err:
                http.serve(factory, 8000, warm=True)
            self.assertEqual(err.getvalue(), "")
            self.assertEqual(old, [signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)])
            self.assertEqual(closed, [] if stage == "import" else [True])
            self.assertEqual(model.files.warm.call_count, int(stage in ("warm", "listen")))
            self.assertEqual(self.sock.listen.call_count, int(stage == "listen"))
            model.decide.assert_not_called()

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

    def test_mixed_client_payload(self):
        # The same joint request was sent by three unmodified SDKs. Preserve
        # the caller's ID order even when choice encoding sorts the options.
        questions = {
            "z-team": {
                "type": "choice",
                "instructions": "Which team?",
                "criteria": {"z": "Support", "a": "Billing"},
            },
            "確認": {"type": "noul", "instructions": "A refund is requested."},
            "01-level": {
                "type": "score",
                "instructions": "How urgent?",
                "criteria": ["Routine", "Urgent", "Emergency"],
            },
        }
        data = {"state": {"item": "book", "message": "Refund requested today."}, "questions": questions}
        raw = {
            "z-team": {"a": 0.50001, "z": 0.49999},
            "確認": {"true": 0.125, "false": 0.875},
            "01-level": {"0": 0.5, "1": 0.3, "2": 0.2},
        }
        model = Mock(decide=lambda req: result(req, raw, 193, 0))
        for supplied in ({}, {"model": "jev-latest"}):
            reply = http.systemone(model, json.dumps(data | supplied).encode())
            self.assertEqual(reply["model"], supplied.get("model", MODEL))
            answers = reply["answers"]
            self.assertEqual(list(answers), list(questions))
            self.assertEqual(list(answers["z-team"]["probabilities"].items()), [("z", 0.5), ("a", 0.5)])
            self.assertEqual(answers["z-team"]["choice"], "a")
            self.assertEqual(answers["確認"], {"type": "noul", "noul": 0.125})
            self.assertEqual(answers["01-level"]["score"], 0.7)
            self.assertEqual(answers["01-level"]["legend"]["2"], "Emergency")
            self.assertEqual(reply["usage"], {"input_tokens": 193, "output_tokens": 0})

    def test_files_and_count(self):
        usage = {"input_tokens": 99, "image_tokens": 64}
        model = Mock(decide=Mock(side_effect=decide), count_tokens=Mock(return_value=usage))
        uri = "data:image/png;base64,AQ=="
        for arg in ("images", "files"):
            request = sample(**{arg: [uri]}, model="jev-latest")
            counted = http.systemone(model, request, count=True)
            self.assertEqual(counted, {"model": "jev-latest", "usage": usage})
            answer = http.systemone(model, request)
            self.assertEqual(answer["usage"]["input_tokens"], counted["usage"]["input_tokens"])
            self.assertEqual(model.count_tokens.call_args, model.decide.call_args)
            canonical = model.decide.call_args.args[0]
            self.assertEqual(canonical["images"], [uri])
            self.assertNotIn("files", canonical)
        for args in ({"images": [], "files": []}, {"files": [uri, uri]}, {"files": uri}):
            for count in (True, False):
                with self.assertRaisesRegex(Invalid, "invalid_images"):
                    http.systemone(model, sample(**args), count=count)
        self.assertEqual(model.decide.call_count, 2)
        self.assertEqual(model.count_tokens.call_count, 2)

    def test_batch_has_no_separate_transport_allowance(self):
        with patch.object(self.server, "submit") as submit:
            for extra, status in [
                ("Origin: null", 403),
                ("Host: localhost:8000", 403),
                ("Content-Encoding: gzip", 400),
                ("Transfer-Encoding: chunked", 400),
                ("Content-Length: 0", 411),
            ]:
                self.assertEqual(self.send(path=http.BATCH, extra=extra + "\r\n")[0], status)
            with patch.object(http, "LINE_LIMIT", 1):
                self.assertEqual(self.send(path=http.BATCH)[0], 413)
            submit.assert_not_called()

    def test_operations_boundaries(self):
        for path in http.READ_PATHS:
            self.assertEqual(self.send(path=path)[0], 405)
            for extra, status in [
                ("Origin: null", 403),
                ("Host: localhost:8000", 403),
                ("Content-Encoding: gzip", 400),
                ("Transfer-Encoding: chunked", 400),
                ("Content-Length: 0", 400),
            ]:
                self.assertEqual(self.send(b"", path=path, method="GET", extra=extra + "\r\n")[0], status)
            self.assertEqual(self.send(path=path, method="GET")[0], 400)
            self.assertEqual(self.send(b"", path=path, method="GET"), http.BUSY)
        self.assertEqual(self.send(b"", path="/health?private", method="GET")[0], 404)
        self.assertEqual(self.send(b"", path=http.COUNT, method="GET")[0], 405)
        self.assertEqual(self.send(path=http.COUNT, extra="Origin: null\r\n")[0], 403)
        with patch.object(http, "LINE_LIMIT", 1):
            self.assertEqual(self.send(path=http.COUNT)[0], 413)
        self.server.properties = {}
        self.server.stopping = True
        self.assertEqual(self.send(b"", path="/health", method="GET"), http.BUSY)

    def test_http(self):
        with patch.object(self.server, "submit", return_value=(200, {"ok": True})) as submit:
            self.assertEqual(self.send(sample()), (200, {"ok": True}))
            self.assertEqual(self.send(path="/private")[0], 404)
            self.assertEqual(self.send(method="GET")[0], 405)
            self.assertEqual(self.send(mime="text/plain")[0], 415)
            self.assertEqual(self.send(mime="multipart/form-data"), (415, {"error": "expected_json"}))
            self.assertEqual(
                self.send(extra="Content-Encoding: zstd\r\n"), (400, {"error": "unsupported_encoding"})
            )
            self.assertEqual(self.send(extra="Origin: http://private\r\n")[0], 403)
            self.assertEqual(self.send(extra="Host: private\r\n")[0], 403)
            self.assertEqual(self.send(extra="Content-Length: 2\r\n")[0], 411)
            self.assertEqual(self.send(extra="Transfer-Encoding: chunked\r\n")[0], 400)
            with patch.object(http, "LINE_LIMIT", 1):
                self.assertEqual(self.send()[0], 413)
            submit.assert_called_once_with(sample())

    def test_upload_timer_lifetime(self):
        references = []

        class ObservedTimer(threading.Timer):
            def start(self):
                references.extend((weakref.ref(self), weakref.ref(self.function.__self__)))
                super().start()

        class Late(io.BytesIO):
            def read(self, size):
                raise TimeoutError

        if gc.isenabled():
            gc.disable()
            self.addCleanup(gc.enable)
        with (
            patch.object(threading, "Timer", ObservedTimer),
            patch.object(self.server, "submit", return_value=(200, {})),
        ):
            for status, options in [
                (200, {}),
                (404, {"path": "/missing"}),
                (400, {"stream": lambda data: io.BytesIO(data[:-1])}),
                (408, {"stream": Late}),
            ]:
                with self.subTest(status=status):
                    references.clear()
                    self.assertEqual(self.send(**options)[0], status)
                    self.assertEqual(len(references), 2)
                    self.assertTrue(all(ref() is None for ref in references))

    def test_upload_cleanup_on_exception(self):
        handler = object.__new__(http.Handler)
        calls = []

        class Timer:
            def __init__(self, delay, callback):
                pass

            def start(self):
                calls.append("start")

            def cancel(self):
                calls.append("cancel")

            def join(self):
                calls.append("join")

        with (
            patch.object(threading, "Timer", Timer),
            patch.object(http.BaseHTTPRequestHandler, "handle", side_effect=BrokenPipeError),
            self.assertRaises(BrokenPipeError),
        ):
            handler.handle()
        self.assertEqual(calls, ["start", "cancel", "join"])
        self.assertIsNone(handler.upload)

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

    def test_completed_and_timed_out_jobs_release_image_and_body(self):
        import base64
        from pathlib import Path

        class Body(bytearray):
            pass

        class ImageURL(str):
            pass

        refs = []
        server = self.server
        parse = http.parse

        def observe(data):
            envelope = parse(data)
            images = envelope["requests"][0]["images"]
            images[0] = ImageURL(images[0])
            refs.append(weakref.ref(images[0]))
            return envelope

        class Model:
            def decide_many(self, rows):
                server.stopping = True
                return [decide(row) for row in rows]

        raw = (Path(__file__).resolve().parents[1] / "examples/red.png").read_bytes()
        uri = "data:image/png;base64," + base64.b64encode(raw).decode()
        for finish, expected in ((1, 200), (121, 504)):
            refs.clear()
            server.stopping = False
            reply = Future()
            data = Body(b'{"requests":[' + sample(images=[uri]) + b"]}")
            refs.append(weakref.ref(data))
            server.pending[reply] = http.BatchRequest(data), 120
            del data
            with (
                patch.object(http, "parse", observe),
                patch.object(http, "monotonic", side_effect=[0, finish]),
            ):
                server.dispatch(Model())
            self.assertEqual(reply.result()[0], expected)
            self.assertEqual(len(refs), 2)
            self.assertTrue(all(ref() is None for ref in refs))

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
