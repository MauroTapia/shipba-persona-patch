"""HTTP transport between stages: bearer-token auth, keep-alive, retries.

Endpoints served by every non-first stage::

    GET  /health   -> JSON (stage info + downstream health, recursively)
    POST /step     -> SBC1 frame in (h, labels), SBC1 frame out (grad_h, loss)
    POST /forward  -> SBC1 frame in (h), SBC1 frame out (h or next token)  [inference]
    POST /admin    -> JSON in (op: save|load|zero_grad), JSON out

Every request must carry ``Authorization: Bearer <token>``; otherwise 401.

Retries: each request carries a ``req_id``. A server remembers the last few
responses by ``req_id``, so a client retry after a dropped connection gets
the cached answer instead of a second optimizer step.
"""

from __future__ import annotations

import hmac
import http.client
import json
import socket
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from . import protocol

MAX_BODY = 1 << 31
RETRY_STATUS = {502, 503, 504, 520, 521, 522, 523, 524, 530}


class AuthError(RuntimeError):
    """The next stage rejected our token (HTTP 401)."""


class RemoteError(RuntimeError):
    """The next stage answered with a non-retryable error."""

    def __init__(self, status: int, body: bytes):
        self.status = status
        self.body = body
        try:
            detail = json.loads(body)
        except Exception:
            detail = body[:300]
        super().__init__(f"HTTP {status}: {detail}")


def new_req_id() -> str:
    return uuid.uuid4().hex[:16]


class Client:
    """Keep-alive HTTP client for one downstream stage."""

    def __init__(self, url: str, token: str, timeout: float = 600.0, retries: int = 4, backoff: float = 1.0):
        u = urlsplit(url.rstrip("/"))
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError(f"bad URL {url!r}; expected http(s)://host[:port]")
        self.url = url.rstrip("/")
        self.scheme, self.host, self.port = u.scheme, u.hostname, u.port
        self.base_path = u.path.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self._conn: http.client.HTTPConnection | None = None
        self._lock = threading.Lock()

    def _connect(self) -> http.client.HTTPConnection:
        if self._conn is None:
            cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
            self._conn = cls(self.host, self.port, timeout=self.timeout)
        return self._conn

    def _reset(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
        self._conn = None

    def request(self, method: str, path: str, body: bytes | None = None, ctype: str = protocol.CONTENT_TYPE) -> bytes:
        headers = {"Authorization": f"Bearer {self.token}", "User-Agent": "split-lora"}
        if body is not None:
            headers["Content-Type"] = ctype
        last: Exception | None = None
        with self._lock:
            for attempt in range(self.retries + 1):
                try:
                    conn = self._connect()
                    conn.request(method, self.base_path + path, body=body, headers=headers)
                    r = conn.getresponse()
                    data = r.read()
                    if r.status == 200:
                        return data
                    if r.status == 401:
                        raise AuthError(f"{self.url}{path}: 401 unauthorized (wrong or missing --token)")
                    if r.status in RETRY_STATUS and attempt < self.retries:
                        last = RemoteError(r.status, data)
                        self._reset()
                    else:
                        raise RemoteError(r.status, data)
                except (AuthError, RemoteError):
                    raise
                except (OSError, http.client.HTTPException, socket.timeout) as exc:
                    last = exc
                    self._reset()
                    if attempt >= self.retries:
                        break
                time.sleep(self.backoff * (2**attempt))
        raise ConnectionError(f"{self.url}{path}: gave up after {self.retries + 1} attempts: {last!r}")

    def health(self) -> dict:
        return json.loads(self.request("GET", "/health"))

    def step(self, frame: bytes) -> bytes:
        return self.request("POST", "/step", frame)

    def forward(self, frame: bytes) -> bytes:
        return self.request("POST", "/forward", frame)

    def admin(self, obj: dict) -> dict:
        return json.loads(self.request("POST", "/admin", json.dumps(obj).encode(), "application/json"))


class ReplayCache:
    """Last N responses keyed by req_id (makes client retries idempotent)."""

    def __init__(self, size: int = 8):
        self.size = size
        self._d: OrderedDict[str, bytes] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str | None) -> bytes | None:
        if not key:
            return None
        with self._lock:
            return self._d.get(key)

    def put(self, key: str | None, value: bytes) -> None:
        if not key:
            return
        with self._lock:
            self._d[key] = value
            while len(self._d) > self.size:
                self._d.popitem(last=False)


Handler = Callable[[bytes], bytes]


class StageHTTPServer:
    """Wraps a ThreadingHTTPServer; routes to callables given by the stage node."""

    def __init__(self, node: Any, token: str, host: str = "127.0.0.1", port: int = 0):
        if not token:
            raise ValueError("a non-empty --token is required")
        self.node = node
        self.token = token
        self.httpd = ThreadingHTTPServer((host, port), self._handler_cls())
        self.httpd.daemon_threads = True
        self.thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self.httpd.server_address[1])

    def url(self, host: str | None = None) -> str:
        return f"http://{host or '127.0.0.1'}:{self.port}"

    def start(self) -> "StageHTTPServer":
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def _handler_cls(self) -> type[BaseHTTPRequestHandler]:
        srv = self
        expected = f"Bearer {self.token}".encode()

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True  # Nagle + delayed ACK cost ~100 ms per round trip

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code: int, obj: dict) -> None:
                self._send(code, json.dumps(obj, default=str).encode())

            def _authorized(self) -> bool:
                got = self.headers.get("Authorization", "").encode()
                if hmac.compare_digest(got, expected):
                    return True
                # drain the body so keep-alive stays in sync
                n = int(self.headers.get("Content-Length", "0") or 0)
                if 0 < n <= MAX_BODY:
                    self.rfile.read(n)
                self._json(401, {"error": "unauthorized"})
                return False

            def do_GET(self) -> None:
                if not self._authorized():
                    return
                if self.path.rstrip("/") in ("/health", ""):
                    self._json(200, srv.node.health())
                else:
                    self._json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                if not self._authorized():
                    return
                n = int(self.headers.get("Content-Length", "0") or 0)
                if n <= 0 or n > MAX_BODY:
                    self._json(400, {"error": "bad_length"})
                    return
                body = self.rfile.read(n)
                try:
                    if self.path == "/step":
                        self._send(200, srv.node.handle_step(body), protocol.CONTENT_TYPE)
                    elif self.path == "/forward":
                        self._send(200, srv.node.handle_forward(body), protocol.CONTENT_TYPE)
                    elif self.path == "/admin":
                        self._json(200, srv.node.handle_admin(json.loads(body)))
                    else:
                        self._json(404, {"error": "not_found"})
                except MismatchError as exc:
                    self._json(409, {"error": "mismatch", "detail": str(exc)})
                except (protocol.ProtocolError, KeyError, ValueError) as exc:
                    self._json(400, {"error": "bad_request", "detail": repr(exc)})
                except AuthError as exc:
                    self._json(424, {"error": "downstream_unauthorized", "detail": str(exc)})
                except (ConnectionError, RemoteError) as exc:
                    self._json(424, {"error": "downstream_failed", "detail": str(exc)})
                except Exception as exc:  # keep the server alive; report the failure
                    self._json(500, {"error": "internal", "detail": repr(exc)})

        return H


class MismatchError(ValueError):
    """Chain misconfiguration (wrong layer boundary or model fingerprint)."""
