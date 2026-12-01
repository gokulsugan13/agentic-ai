"""Small HTTP endpoint for asynchronous human-in-the-loop workflow approvals (Challenge 11)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from desk.workflows.refund_graph import DurableRefundWorkflow


class ApprovalWebhookServer:
    """Minimal HTTP endpoint accepting POST /approve/<run_id> decisions."""

    def __init__(self, engine: DurableRefundWorkflow, host: str = "127.0.0.1", port: int = 0) -> None:
        self.engine = engine
        self._httpd = self._build(host, port)
        self.host, self.port = self._httpd.server_address[:2]
        self._thread: threading.Thread | None = None

    def _build(self, host: str, port: int) -> ThreadingHTTPServer:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                if not self.path.startswith("/approve/"):
                    self.send_response(404)
                    self.end_headers()
                    return
                run_id = self.path[len("/approve/") :].strip("/")
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                try:
                    status = outer.engine.resume_approval(
                        run_id,
                        decision=body["decision"],
                        approver=body.get("approver", "manager:web"),
                        edited_amount=body.get("edited_amount"),
                        note=body.get("note", ""),
                    )
                    raw = json.dumps(status.__dict__).encode("utf-8")
                    self.send_response(200)
                except Exception as exc:
                    raw = json.dumps({"error": str(exc)}).encode("utf-8")
                    self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        return ThreadingHTTPServer((host, port), Handler)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start_background(self) -> None:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
