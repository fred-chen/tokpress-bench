"""Minimal sgl-router stand-in for tests.

Replicates the parts of the PD-disaggregation router that kvpress must see:
  * GET  /server_info   -> {"router_manager": true, ...}   (a stub, no engine)
  * GET  /workers       -> the prefill/decode worker list
  * GET  /metrics       -> 404 (the router does not expose Prometheus)
  * everything else     -> proxied to the single mock worker, SSE included.

Requests must go through the router (direct worker sends are rejected in PD
mode), while cache state must be read from the prefill worker -- exactly the
split kvpress is expected to handle.
"""
from __future__ import annotations

import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class RouterStub:
    def __init__(self, worker_port: int, pd: bool = True) -> None:
        self.worker_port = worker_port
        handler = _make_handler(worker_port, pd)
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        daemon=True)
        self._thread.start()

    @property
    def endpoint(self) -> str:
        return "http://127.0.0.1:%d" % self.port

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _make_handler(worker_port: int, pd: bool):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:  # silence
            pass

        # -- router-owned endpoints ------------------------------------
        def _router_reply(self, payload, status=200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _workers(self):
            base = "http://127.0.0.1:%d" % worker_port
            if pd:
                return {"workers": [
                    {"id": "w0", "url": base, "worker_type": "prefill",
                     "is_healthy": True},
                    {"id": "w1", "url": base, "worker_type": "decode",
                     "is_healthy": True},
                ]}
            return {"workers": [
                {"id": "w0", "url": base, "worker_type": "regular",
                 "is_healthy": True}]}

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/server_info", "/get_server_info"):
                self._router_reply({"router_manager": True,
                                    "routers_count": 1, "workers_count": 2
                                    if pd else 1})
            elif path == "/workers":
                self._router_reply(self._workers())
            elif path == "/metrics":
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._proxy()

        def do_POST(self) -> None:  # noqa: N802
            self._proxy()

        # -- passthrough ------------------------------------------------
        def _proxy(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            headers = {k: v for k, v in self.headers.items()
                       if k.lower() not in ("host", "content-length",
                                            "connection")}
            conn = http.client.HTTPConnection("127.0.0.1", worker_port,
                                              timeout=300)
            try:
                conn.request(self.command, self.path, body=body,
                             headers=headers)
                resp = conn.getresponse()
                ctype = resp.getheader("Content-Type", "application/json")
                if "text/event-stream" in ctype:
                    self.send_response(resp.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(b"%x\r\n" % len(chunk) + chunk
                                         + b"\r\n")
                    self.wfile.write(b"0\r\n\r\n")
                else:
                    data = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            finally:
                conn.close()

    return Handler
