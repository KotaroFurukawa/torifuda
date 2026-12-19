"""Local SystemOne adapter. Only the owner thread touches the classifier."""

import json
import queue
import signal
import socket
import sys
import threading
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

from .protocol import LINE_LIMIT, MODEL, Invalid, parse, validate

HOST = "127.0.0.1"
ALIASES = (MODEL, "jev-latest", "openjev-latest")
IO_SECONDS = 10
WAIT_SECONDS = 120
WAITING = 4
CONNECTIONS = 8


def systemone(model, data):
    request = parse(data)
    name = request.get("model", MODEL)
    if name not in ALIASES:
        raise Invalid("invalid_model")
    request["model"] = MODEL
    validate(request)
    answer = model.decide(request)
    usage = answer["usage"]
    return {
        "model": name,
        "answers": answer["answers"],
        "usage": {key: usage[key] for key in ("input_tokens", "output_tokens")},
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = IO_SECONDS

    def log_message(self, *args):
        pass  # Even the path and request line may contain user input.

    def send_error(self, code, message=None, explain=None):
        self.reply(405 if code == 501 else code, {"error": "invalid_http"})

    def reply(self, code, body):
        self.close_connection = True
        data = json.dumps(body, allow_nan=False, separators=(",", ":")).encode()
        self.send_response_only(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def handle(self):
        # socket.settimeout is an idle timeout. Also bound the entire upload.
        timer = threading.Timer(IO_SECONDS, self.expire)
        self.upload = timer
        timer.start()
        try:
            super().handle()
        finally:
            timer.cancel()

    def expire(self):
        try:
            self.connection.shutdown(socket.SHUT_RD)
        except OSError:
            pass

    def do_POST(self):
        headers = self.headers
        if self.path != "/v1/systemone":
            return self.reply(404, {"error": "unknown_path"})
        hosts = headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0].lower() not in self.server.hosts or "Origin" in headers:
            return self.reply(403, {"error": "local_only"})
        if "Transfer-Encoding" in headers or "Content-Encoding" in headers:
            return self.reply(400, {"error": "unsupported_encoding"})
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
        if len(data) != size:
            return self.reply(400, {"error": "incomplete_body"})
        status, body = self.server.submit(data)
        self.reply(status, body)


BUSY = (503, {"error": "unavailable"})


class Server(ThreadingMixIn, HTTPServer):
    """Bound both sockets and buffered bodies. Bind only to IPv4 loopback."""

    def __init__(self, port):
        self.slots = threading.BoundedSemaphore(CONNECTIONS)
        self.pending = queue.Queue(WAITING)
        self.stopping = threading.Event()
        self.failed = False
        self.admission = threading.Lock()
        super().__init__((HOST, port), Handler)
        self.hosts = {f"{name}:{self.server_port}" for name in (HOST, "localhost")}
        if self.server_port == 80:
            self.hosts.update((HOST, "localhost"))

    def handle_error(self, request, client_address):
        # A closed peer is routine. Never print request data or tracebacks.
        if not isinstance(sys.exception(), OSError):
            self.failed = True
            self.stopping.set()

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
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
        with self.admission:
            if self.stopping.is_set():
                return BUSY
            try:
                self.pending.put_nowait((data, reply))
            except queue.Full:
                return BUSY
        try:
            return reply.result(timeout=WAIT_SECONDS)
        except TimeoutError:
            reply.cancel()  # A running CUDA operation must drain on its owner.
            return 504, {"error": "decision_timeout"}

    def dispatch(self, model):
        try:
            while not self.stopping.is_set():
                try:
                    data, reply = self.pending.get(timeout=0.1)
                except queue.Empty:
                    continue
                if not reply.set_running_or_notify_cancel():
                    continue
                try:
                    response = systemone(model, data)
                except Invalid as exc:
                    reply.set_result((400, {"error": str(exc)}))
                except BaseException:
                    reply.set_result((500, {"error": "decision_failed"}))
                    raise
                else:
                    reply.set_result((200, response))
                finally:
                    del data, reply
        finally:
            with self.admission:
                self.stopping.set()
                while not self.pending.empty():
                    _, reply = self.pending.get_nowait()
                    if reply.set_running_or_notify_cancel():
                        reply.set_result(BUSY)

    def run(self, model, ready):
        def listen():
            try:
                self.serve_forever(0.1)
            except Exception:  # noqa: BLE001 - never forward request data
                self.failed = True
                self.stopping.set()

        listener = threading.Thread(target=listen)
        listener.start()
        try:
            ready(self.server_port)
            self.dispatch(model)
        finally:
            self.shutdown()
            listener.join()
        if self.failed:
            raise RuntimeError("HTTP listener failed")


def serve(factory, port):
    with Server(port) as server:

        def stop(*_):
            server.stopping.set()

        def ready(bound):
            print(
                json.dumps({"ready": True, "port": bound, "cpu_isa": model.cpu_isa, "format": model.format}),
                file=sys.stderr,
                flush=True,
            )

        old = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            with factory() as model:
                if not server.stopping.is_set():
                    server.run(model, ready)
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)
