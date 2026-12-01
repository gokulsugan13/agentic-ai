"""Multi-user production Desk HTTP/SSE service, webhooks, feedback loop, and Admin UI (Challenge 15)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from desk.service.gateway import AIGateway
from desk.service.jobs import DurableJobQueue
from desk.service.release import ReleaseManager
from desk.service.tenant import DEFAULT_TENANT_TOKENS, IdentityContext, TenantIsolatedMemoryStore, TenantIsolatedVectorStore
from desk.workflows import DurableRefundWorkflow


class _HighConcurrencyHTTPServer(ThreadingHTTPServer):
    request_queue_size = 128
    allow_reuse_address = True
    daemon_threads = True


class DeskProductionService:
    """Stateless HTTP API service fronting Gateway, Tenant Stores, Job Queue, Workflows, and Release Manager."""

    def __init__(
        self,
        work_dir: Path,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        tokens: dict[str, IdentityContext] | None = None,
    ) -> None:
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.tokens = tokens or DEFAULT_TENANT_TOKENS

        self.gateway = AIGateway(self.work_dir / "gateway.db")
        self.vectors = TenantIsolatedVectorStore(self.work_dir / "tenant_vectors.db")
        self.memories = TenantIsolatedMemoryStore(self.work_dir / "tenant_memory.db")
        self.jobs = DurableJobQueue(self.work_dir / "jobs.db", self.work_dir / "sandboxes")
        self.releases = ReleaseManager(self.work_dir / "releases.json")
        self.workflows = DurableRefundWorkflow(workflow_db=self.work_dir / "workflows.db", outbox_dir=self.work_dir / "outbox")
        self.feedback_path = self.work_dir / "feedback_eval_dataset.jsonl"

        self._httpd = self._build(host, port)
        self.host, self.port = self._httpd.server_address[:2]
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _authenticate(self, headers: Any) -> IdentityContext | None:
        auth = headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return None
        tok = auth[len("Bearer ") :].strip()
        return self.tokens.get(tok)

    def _build(self, host: str, port: int) -> ThreadingHTTPServer:
        svc = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return {}
                return json.loads(self.rfile.read(length).decode("utf-8"))

            def _send_json(self, code: int, payload: Any) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/healthz":
                    self._send_json(200, {"status": "ok", "version": svc.releases.status()["active_version"]})
                    return

                if self.path == "/admin":
                    html = (
                        "<html><body><h1>Desk Admin</h1>"
                        f"<pre>{json.dumps({'metrics': svc.gateway.observability_metrics(), 'costs': svc.gateway.per_tenant_cost_report()}, indent=2)}</pre>"
                        "</body></html>"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return

                ident = svc._authenticate(self.headers)
                if ident is None:
                    self._send_json(401, {"error": "Unauthorized"})
                    return

                if self.path == "/v1/metrics":
                    self._send_json(200, svc.gateway.observability_metrics())
                    return

                if self.path == "/v1/costs":
                    self._send_json(200, {"tenants": svc.gateway.per_tenant_cost_report()})
                    return

                if self.path.startswith("/v1/jobs/") and self.path.endswith("/events"):
                    job_id = self.path[len("/v1/jobs/") : -len("/events")].strip("/")
                    job = svc.jobs.get_job(job_id, tenant_id=ident.tenant_id)
                    if job is None:
                        self._send_json(404, {"error": "Job not found for tenant"})
                        return
                    events = svc.jobs.get_events(job_id)
                    sse_body = "".join(f"data: {json.dumps(ev)}\n\n" for ev in events).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse_body)))
                    self.end_headers()
                    self.wfile.write(sse_body)
                    return

                if self.path.startswith("/v1/jobs/"):
                    job_id = self.path[len("/v1/jobs/") :].strip("/")
                    job = svc.jobs.get_job(job_id, tenant_id=ident.tenant_id)
                    if job is None:
                        self._send_json(404, {"error": "Job not found for tenant"})
                        return
                    self._send_json(200, job)
                    return

                self._send_json(404, {"error": "Not found"})

            def do_POST(self) -> None:
                ident = svc._authenticate(self.headers)
                if ident is None:
                    self._send_json(401, {"error": "Unauthorized"})
                    return

                body = self._read_json()

                if self.path == "/v1/chat/stream":
                    prompt = body.get("message", "")
                    task_type = body.get("task_type", "plan")
                    try:
                        gw_resp = svc.gateway.complete(ident, prompt, task_type=task_type)
                    except PermissionError as exc:
                        self._send_json(403, {"error": str(exc)})
                        return
                    except Exception as exc:
                        self._send_json(503, {"error": str(exc)})
                        return

                    # Emit SSE token chunks + usage footer
                    events = [f"data: {json.dumps({'token': w + ' '})}\n\n" for w in gw_resp.text.split(" ")]
                    events.append(
                        f"data: {json.dumps({'done': True, 'provider': gw_resp.provider_used, 'model': gw_resp.model_used, 'cost_usd': gw_resp.cost_usd})}\n\n"
                    )
                    raw = "".join(events).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                if self.path == "/v1/jobs":
                    if not ident.has_scope("write"):
                        self._send_json(403, {"error": "Missing write scope for job submission"})
                        return
                    job_id = svc.jobs.submit(
                        ident,
                        body.get("task_type", "quarterly_audit"),
                        body.get("payload", {}),
                        total_steps=int(body.get("total_steps", 4)),
                    )
                    self._send_json(202, {"job_id": job_id, "status": "QUEUED"})
                    return

                if self.path.startswith("/v1/webhooks/approvals/"):
                    if not ident.has_scope("write"):
                        self._send_json(403, {"error": "Missing write scope for approval webhook"})
                        return
                    run_id = self.path[len("/v1/webhooks/approvals/") :].strip("/")
                    try:
                        st = svc.workflows.resume_approval(
                            run_id,
                            decision=body["decision"],
                            approver=f"{ident.user_id}@{ident.tenant_id}",
                            edited_amount=body.get("edited_amount"),
                        )
                        self._send_json(200, st.__dict__)
                    except Exception as exc:
                        self._send_json(400, {"error": str(exc)})
                    return

                if self.path == "/v1/feedback":
                    rec = {
                        "tenant_id": ident.tenant_id,
                        "user_id": ident.user_id,
                        "question": body.get("question", ""),
                        "response": body.get("response", ""),
                        "thumbs_up": bool(body.get("thumbs_up", True)),
                    }
                    with svc.feedback_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    self._send_json(201, {"recorded": True})
                    return

                self._send_json(404, {"error": "Not found"})

        return _HighConcurrencyHTTPServer((host, port), Handler)

    def start_background(self) -> None:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is not None:
            self._httpd.shutdown()
            self._thread.join(timeout=2)
            self._thread = None
        self._httpd.server_close()
        self.gateway.close()
