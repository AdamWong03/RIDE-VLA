"""Small newline-delimited JSON TCP server/client used by TimeSync and Jetson link."""

from __future__ import annotations

import json
import socket
import socketserver
import threading
import time
from typing import Any, Callable, Optional


class LinkError(RuntimeError):
    pass


class JsonLineClient:
    """Persistent TCP JSON-line client with reconnect-on-failure and strict line limits."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        timeout_s: float = 2.0,
        connect_timeout_s: float = 2.0,
        client_id: str = "client",
        max_line_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self.connect_timeout_s = float(connect_timeout_s)
        self.client_id = client_id
        self.max_line_bytes = int(max_line_bytes)
        self._sock: Optional[socket.socket] = None
        self._rfile = None
        self._lock = threading.RLock()

    def _close_locked(self) -> None:
        for obj in (self._rfile, self._sock):
            try:
                if obj is not None:
                    obj.close()
            except Exception:
                pass
        self._rfile = None
        self._sock = None

    def _connect_locked(self) -> None:
        if self._sock is not None:
            return
        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.connect_timeout_s)
            sock.settimeout(self.timeout_s)
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            self._sock = sock
            self._rfile = sock.makefile("rb")
        except Exception as exc:
            self._close_locked()
            raise LinkError(f"cannot connect to {self.host}:{self.port}: {type(exc).__name__}: {exc}") from exc

    def request(self, obj: dict[str, Any]) -> dict[str, Any]:
        data = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            self._connect_locked()
            assert self._sock is not None and self._rfile is not None
            try:
                self._sock.sendall(data)
                line = self._rfile.readline(self.max_line_bytes)
            except Exception as exc:
                self._close_locked()
                raise LinkError(f"link request failed: {type(exc).__name__}: {exc}") from exc
            if not line:
                self._close_locked()
                raise LinkError("connection closed by peer")
            if len(line) >= self.max_line_bytes:
                self._close_locked()
                raise LinkError("response exceeds max_line_bytes")
            try:
                resp = json.loads(line.decode("utf-8"))
            except Exception as exc:
                raise LinkError(f"invalid JSON response: {exc}") from exc
            if not isinstance(resp, dict):
                raise LinkError("response is not a JSON object")
            if resp.get("ok") is False and resp.get("error"):
                # application-level failure is returned to caller; transport stays open
                return resp
            return resp

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def __enter__(self) -> "JsonLineClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class _RequestHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        server: "JsonLineServer" = self.server  # type: ignore[assignment]
        while not server._stop_event.is_set():
            try:
                line = self.rfile.readline(server.max_line_bytes)
            except Exception:
                break
            if not line:
                break
            recv_mono_ns = time.monotonic_ns()
            if len(line) >= server.max_line_bytes:
                response = {"ok": False, "error": "request_too_large"}
            else:
                try:
                    req = json.loads(line.decode("utf-8"))
                    if not isinstance(req, dict):
                        raise ValueError("request must be a JSON object")
                    response = server.handler(req, {"recv_mono_ns": recv_mono_ns, "peer": self.client_address})
                except Exception as exc:
                    response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if not isinstance(response, dict):
                response = {"ok": False, "error": "handler returned non-dict"}
            try:
                response.setdefault("ok", True)
                payload = (json.dumps(response, ensure_ascii=False, separators=(",", ":"), default=str) + "\n").encode("utf-8")
                self.wfile.write(payload)
                self.wfile.flush()
            except Exception:
                break


class _ThreadingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class JsonLineServer:
    """Threaded TCP JSON-line server; ``handler(request, ctx) -> response``."""

    def __init__(
        self,
        host: str,
        port: int,
        handler: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
        *,
        name: str = "json-line",
        max_line_bytes: int = 64 * 1024 * 1024,
        on_request: Optional[Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], None]] = None,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.handler = handler
        self.name = name
        self.max_line_bytes = int(max_line_bytes)
        self.on_request = on_request
        self._stop_event = threading.Event()
        self._server: Optional[_ThreadingTCPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._serve_lock = threading.Lock()

    def _wrapped(self, req: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        resp = self.handler(req, ctx)
        if self.on_request is not None:
            try:
                self.on_request(req, resp, ctx)
            except Exception:
                pass
        return resp

    def start_background(self, port: Optional[int] = None) -> "JsonLineServer":
        with self._serve_lock:
            if self._server is not None:
                return self
            bind_port = self.port if port is None else int(port)
            srv = _ThreadingTCPServer((self.host, bind_port), _RequestHandler)
            srv.handler = self._wrapped  # type: ignore[attr-defined]
            srv.max_line_bytes = self.max_line_bytes  # type: ignore[attr-defined]
            srv._stop_event = self._stop_event  # type: ignore[attr-defined]
            self._server = srv
            self.port = int(srv.server_address[1])
            self._thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, name=f"srv-{self.name}", daemon=True)
            self._thread.start()
            return self

    def serve_forever(self) -> None:
        self.start_background()
        srv = self._server
        assert srv is not None
        try:
            while not self._stop_event.is_set():
                time.sleep(0.2)
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop_event.set()
        srv = self._server
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
            self._server = None
        t = self._thread
        if t is not None:
            t.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "JsonLineServer":
        return self.start_background()

    def __exit__(self, *exc: Any) -> None:
        self.stop()
