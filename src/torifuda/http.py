"""Local SystemOne adapter. Only the owner thread touches the classifier."""

import errno
import json
import signal
import socket
import sys
import threading
from collections import OrderedDict
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import PackageNotFoundError, version
from socketserver import ThreadingMixIn
from time import monotonic, perf_counter
from typing import NamedTuple

from .protocol import (
    BUDGET,
    CONTEXT,
    IMAGE_LIMIT,
    LINE_LIMIT,
    MAX_CHOICES,
    MAX_LEVELS,
    MAX_QUESTIONS,
    MODEL,
    PIXELS,
    Invalid,
    parse,
    read_image,
    validate,
)

HOST = "127.0.0.1"
ALIASES = (MODEL, "jev-latest", "openjev-latest")
IO_SECONDS = 10
WAIT_SECONDS = 120
WAITING = 4
CONNECTIONS = 8


READ_PATHS = ("/health", "/v1/models", "/props", "/metrics")
DECIDE = "/v1/systemone"
COUNT = "/v1/systemone/count_tokens"
BATCH = "/v1/systemone/batch"
POST_PATHS = (DECIDE, COUNT, BATCH)
MAX_BATCH = 8


class CountRequest(NamedTuple):
    body: bytes


class BatchRequest(NamedTuple):
    body: bytes


def _normalize(request):
    if not isinstance(request, dict):
        raise Invalid("invalid_request")
    name = request.get("model", MODEL)
    if name not in ALIASES:
        raise Invalid("invalid_model")
    request["model"] = MODEL
    if "files" in request:
        if "images" in request:
            raise Invalid("invalid_images")
        request["images"] = request.pop("files")
    validate(request)
    return name


def _response(name, answer):
    usage = answer["usage"]
    return {
        "model": name,
        "answers": answer["answers"],
        "usage": {key: usage[key] for key in ("input_tokens", "output_tokens")},
    }


def systemone(model, data, *, count=False):
    request = parse(data)
    name = _normalize(request)
    if count:
        return {"model": name, "usage": model.count_tokens(request)}
    return _response(name, model.decide(request))


def batch(model, data):
    envelope = parse(data)
    requests = envelope.get("requests")
    if (
        envelope.keys() != {"requests"}
        or not isinstance(requests, list)
        or not 1 <= len(requests) <= MAX_BATCH
    ):
        raise Invalid("invalid_batch")

    results = [None] * len(requests)
    valid = []
    positions = []
    total_bytes = total_pixels = 0
    for index, request in enumerate(requests):
        try:
            name = _normalize(request)
            for uri in request.get("images", []):
                size, pixels = read_image(uri, measure_only=True)
                total_bytes += size
                total_pixels += pixels
        except Invalid as exc:
            results[index] = {"error": str(exc)}
            continue
        if total_bytes > IMAGE_LIMIT or total_pixels > PIXELS:
            raise Invalid("batch_images_too_large")
        valid.append(request)
        positions.append((index, name))

    if valid:
        # The classifier partitions by encoded length and owns serial fallback.
        for (index, name), item in zip(positions, model.decide_many(valid), strict=True):
            results[index] = {"error": item["error"]} if "error" in item else _response(name, item)
    return {"results": results}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = IO_SECONDS

    def log_message(self, *args):
        pass  # Even the path and request line may contain user input.

    def send_error(self, code, message=None, explain=None):
        if code == 501:  # BaseHTTPRequestHandler has no handler for this method.
            if not self.local_request():
                return
            if self.path not in (*READ_PATHS, *POST_PATHS):
                return self.reply(404, {"error": "unknown_path"})
            code = 405
        self.reply(code, {"error": "invalid_http"})

    def reply(self, code, body):
        self.close_connection = True
        if isinstance(body, bytes):
            mime = "text/plain; version=0.0.4; charset=utf-8"
            data = body
        else:
            mime = "application/json"
            data = json.dumps(body, allow_nan=False, separators=(",", ":")).encode()
        self.send_response_only(code)
        if code == 405:
            self.send_header("Allow", "GET" if self.path in READ_PATHS else "POST")
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def handle(self):
        # socket.settimeout is an idle timeout. Also bound the entire upload.
        self.deadline = monotonic() + IO_SECONDS
        self.expired = False
        timer = threading.Timer(IO_SECONDS, self.expire)
        timer.start()
        self.upload = timer
        try:
            super().handle()
        finally:
            try:
                timer.cancel()
                timer.join()
            finally:
                # Timer retains the bound expire callback after joining.
                self.upload = None

    def expire(self):
        self.expired = True
        try:
            self.connection.shutdown(socket.SHUT_RD)
        except OSError:
            pass

    def local_request(self):
        headers = self.headers
        hosts = headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0].lower() not in self.server.hosts or "Origin" in headers:
            self.reply(403, {"error": "local_only"})
            return False
        if "Transfer-Encoding" in headers or "Content-Encoding" in headers:
            self.reply(400, {"error": "unsupported_encoding"})
            return False
        return True

    def do_GET(self):
        if not self.local_request():
            return
        if self.path in POST_PATHS:
            return self.reply(405, {"error": "invalid_http"})
        if self.path not in READ_PATHS:
            return self.reply(404, {"error": "unknown_path"})
        if self.headers.get_all("Content-Length", []) not in ([], ["0"]):
            return self.reply(400, {"error": "unexpected_body"})
        self.upload.cancel()
        if self.expired or monotonic() >= self.deadline:
            return self.reply(408, {"error": "upload_timeout"})
        self.reply(*self.server.describe(self.path))

    def do_POST(self):
        headers = self.headers
        if not self.local_request():
            return
        if self.path in READ_PATHS:
            return self.reply(405, {"error": "invalid_http"})
        if self.path not in POST_PATHS:
            return self.reply(404, {"error": "unknown_path"})
        if len(headers.get_all("Content-Type", [])) != 1 or headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "expected_json"})
        lengths = headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal():
            return self.reply(411, {"error": "length_required"})
        if len(lengths[0]) > 10 or int(lengths[0]) > LINE_LIMIT:
            return self.reply(413, {"error": "body_too_large"})
        size = int(lengths[0])
        try:
            data = self.rfile.read(size)
        except TimeoutError:
            return self.reply(408, {"error": "upload_timeout"})
        self.upload.cancel()
        # SHUT_RD can look like EOF. A late timer can also leave a full body.
        if self.expired or monotonic() >= self.deadline:
            return self.reply(408, {"error": "upload_timeout"})
        if len(data) != size:
            return self.reply(400, {"error": "incomplete_body"})
        # All operations use the same owner, FIFO and deadline.
        if self.path == COUNT:
            data = CountRequest(data)
        elif self.path == BATCH:
            data = BatchRequest(data)
        self.reply(*self.server.submit(data))


BUSY = (503, {"error": "unavailable"})
TIMED_OUT = (504, {"error": "decision_timeout"})


class Server(ThreadingMixIn, HTTPServer):
    """Bound both sockets and buffered bodies. Bind only to IPv4 loopback."""

    # Setting SO_REUSEADDR even briefly before the first bind can leave
    # a fresh port shareable during model loading on some Linux kernels.
    allow_reuse_address = False

    def __init__(self, port):
        self.slots = threading.BoundedSemaphore(CONNECTIONS)
        self.pending = OrderedDict()
        self.work = threading.Condition()
        self.stopping = False
        self.failed = False
        self.properties = None
        self.running = self.succeeded = self.errors = 0
        self.seconds = 0.0
        self.batch_completed = self.batch_failed = 0
        super().__init__((HOST, port), Handler, bind_and_activate=False)

    def describe(self, path):
        # No model access here. The owner can be busy inside a CUDA call.
        with self.work:
            if self.stopping or self.properties is None:
                return BUSY
            if path == "/health":
                return 200, {"status": "ok"}
            if path == "/props":
                return 200, self.properties
            if path == "/v1/models":
                return 200, {
                    "object": "list",
                    "data": [
                        {
                            "id": MODEL,
                            "object": "model",
                            "capabilities": ["decisions", "vision"],
                            "modalities": self.properties["modalities"],
                            "architecture": {
                                "input_modalities": ["text", "image"],
                                "output_modalities": ["text"],
                            },
                        }
                    ],
                }
            metrics = (
                ("running", "gauge", self.running),
                ("waiting", "gauge", len(self.pending)),
                ("completed_total", "counter", self.succeeded),
                ("failed_total", "counter", self.errors),
                ("batch_items_completed_total", "counter", self.batch_completed),
                ("batch_items_failed_total", "counter", self.batch_failed),
                ("duration_seconds_sum", "counter", self.seconds),
                ("duration_seconds_count", "counter", self.succeeded + self.errors),
            )
        text = "".join(f"# TYPE torifuda_{k} {t}\ntorifuda_{k} {v}\n" for k, t, v in metrics)
        return 200, text.encode("ascii")

    def server_bind(self):
        try:
            super().server_bind()
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE or not self.server_address[1]:
                raise
            # A fixed-port restart can still have connections in TIME_WAIT.
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            super().server_bind()
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
        self.hosts = {f"{name}:{self.server_port}" for name in (HOST, "localhost")}
        if self.server_port == 80:
            self.hosts.update((HOST, "localhost"))

    def handle_error(self, request, client_address):
        # A closed peer is routine. Never print request data or tracebacks.
        if not isinstance(sys.exception(), OSError):
            self.failed = True
            self.reject_pending()

    def process_request(self, request, client_address):
        if self.stopping or not self.slots.acquire(blocking=False):
            try:
                request.settimeout(0.1)
                request.sendall(b"HTTP/1.1 503 Busy\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def submit(self, data):
        reply = Future()
        with self.work:
            now = monotonic()
            # A timed-out handler may still be waiting to reacquire this lock.
            for waiting in list(self.pending):
                if now >= self.pending[waiting][1]:
                    del self.pending[waiting]
                    waiting.set_result(TIMED_OUT)
            if self.stopping or len(self.pending) >= WAITING:
                return BUSY
            deadline = now + WAIT_SECONDS
            self.pending[reply] = data, deadline
            self.work.notify()
        try:
            return reply.result(timeout=max(0, deadline - monotonic()))
        except TimeoutError:
            with self.work:
                self.pending.pop(reply, None)  # Never cancel a running decision.
            return TIMED_OUT

    def take(self):
        with self.work:
            if not self.pending and not self.stopping:
                self.work.wait(timeout=0.1)
            if not self.pending or self.stopping:
                return None
            reply, (data, deadline) = self.pending.popitem(last=False)
            # This final check under the queue lock commits the owner to run.
            now = monotonic()
            if self.stopping:
                reply.set_result(BUSY)
            elif now >= deadline:
                reply.set_result(TIMED_OUT)
            else:
                self.running = 1
                return data, reply, deadline

    def reject_pending(self):
        with self.work:
            self.stopping = True
            while self.pending:
                reply, _ = self.pending.popitem()
                reply.set_result(BUSY)
            self.work.notify()

    def service_actions(self):
        # The listener can reject waiters even while the owner drains CUDA.
        if self.stopping:
            self.reject_pending()

    def dispatch(self, model):
        try:
            while not self.stopping:
                job = self.take()
                if job is None:
                    continue
                data, reply, deadline = job
                started = perf_counter()
                ok = False
                try:
                    if isinstance(data, CountRequest):
                        response = 200, systemone(model, data.body, count=True)
                    elif isinstance(data, BatchRequest):
                        response = 200, batch(model, data.body)
                    else:
                        response = 200, systemone(model, data)
                    ok = True
                except Invalid as exc:
                    response = 400, {"error": str(exc)}
                except BaseException:
                    self.stopping = True
                    failure = 500, {"error": "decision_failed"}
                    reply.set_result(TIMED_OUT if monotonic() >= deadline else failure)
                    raise
                finally:
                    with self.work:
                        self.running = 0
                        self.succeeded += int(ok)
                        self.errors += int(not ok)
                        self.seconds += perf_counter() - started
                        if ok and isinstance(data, BatchRequest):
                            items = response[1]["results"]
                            failed = sum("error" in item for item in items)
                            self.batch_completed += len(items) - failed
                            self.batch_failed += failed
                            del items
                    del data, job
                reply.set_result(TIMED_OUT if monotonic() >= deadline else response)
                del reply, response
        finally:
            self.reject_pending()

    def run(self, model, ready):
        def listen():
            try:
                self.serve_forever(0.1)
            except Exception:  # noqa: BLE001 - never forward request data
                self.failed = True
                self.reject_pending()

        try:
            package_version = version("torifuda")
        except PackageNotFoundError:
            package_version = None
        cache = getattr(model, "cache_status", {})
        self.properties = {
            "version": package_version,
            "model": MODEL,
            "aliases": list(ALIASES[1:]),
            "format": getattr(model, "format", None),
            "cpu_isa": getattr(model, "cpu_isa", None),
            "expert_cache": {k: cache[k] for k in ("requested", "base", "short_limit") if k in cache},
            "context_tokens": CONTEXT,
            "max_questions": MAX_QUESTIONS,
            "max_choices": MAX_CHOICES,
            "max_score_levels": MAX_LEVELS,
            "modalities": {"vision": True},
            "max_images": 1,
            "max_image_tokens": BUDGET,
            "max_image_bytes": IMAGE_LIMIT,
            "max_pixels": PIXELS,
            "max_body_bytes": LINE_LIMIT,
            "max_batch_size": MAX_BATCH,
            "queue_capacity": WAITING,
            "max_connections": CONNECTIONS,
            "upload_seconds": IO_SECONDS,
            "timeout_seconds": WAIT_SECONDS,
        }
        # Linux checks reuse again at listen() after a same-port restart.
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_activate()
        if self.stopping:
            return
        listener = threading.Thread(target=listen)
        listener.start()
        try:
            if not self.stopping:
                ready(self.server_port)
            self.dispatch(model)
        finally:
            self.reject_pending()
            self.shutdown()
            listener.join()
        if self.failed:
            raise RuntimeError("HTTP listener failed")


def serve(factory, port, *, warm=False):
    server = Server(port)

    def stop(*_):
        # Signal delivery can interrupt the owner inside any lock.
        server.stopping = True

    def ready(bound):
        message = {
            "ready": True,
            "port": bound,
            "cpu_isa": model.cpu_isa,
            "format": model.format,
            "gpu": model.gpu,
            "expert_cache": model.cache_status,
        }
        if not server.stopping:
            print(json.dumps(message), file=sys.stderr, flush=True)

    old = {}
    try:
        with server:
            for sig in (signal.SIGINT, signal.SIGTERM):
                old[sig] = signal.signal(sig, stop)
            server.server_bind()
            if server.stopping:
                return
            session = factory()  # Load Torch before entering the classifier context.
            if server.stopping:
                return
            with session as model:
                if warm and not server.stopping:
                    model.files.warm(lambda: server.stopping)
                if not server.stopping:
                    server.run(model, ready)
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)
