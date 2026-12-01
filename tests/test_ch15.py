"""Tests for Challenge 15: Capstone — Desk in production."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from desk.config import DeskConfig
from desk.service import DEFAULT_TENANT_TOKENS, DeskProductionService


class TestChallenge15(unittest.TestCase):
    def _post(self, url: str, token: str, payload: dict) -> tuple[int, str]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read().decode("utf-8")

    def _get(self, url: str, token: str) -> tuple[int, str]:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"}, method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read().decode("utf-8")

    def test_load_test_50_concurrent_sessions_provider_failover_and_per_tenant_costs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = DeskProductionService(Path(tmp) / "svc")
            svc.start_background()
            try:
                # 1. 50 concurrent SSE chat sessions (target: 0 errors, p95 < 500ms)
                def _call_session(idx: int) -> tuple[int, float]:
                    tok = "tok-tenant-a-ops" if idx % 2 == 0 else "tok-tenant-b-ops"
                    task_type = "classify" if idx % 2 == 0 else "plan"
                    t0 = time.perf_counter()
                    code, body = self._post(
                        f"{svc.base_url}/v1/chat/stream",
                        tok,
                        {"message": f"Check order MS-10422 session {idx}", "task_type": task_type},
                    )
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                    self.assertIn('"done": true', body)
                    return code, lat_ms

                with ThreadPoolExecutor(max_workers=25) as pool:
                    results = list(pool.map(_call_session, range(50)))

                self.assertEqual(len(results), 50)
                self.assertTrue(all(code == 200 for code, _ in results))
                latencies = sorted(lat for _, lat in results)
                p95 = latencies[int(0.95 * len(latencies))]
                self.assertLess(p95, 500.0)

                # 2. Chaos test: kill primary provider -> failover to fallback with ZERO user-visible errors
                svc.gateway.set_provider_health("primary", False)
                code_fb, body_fb = self._post(
                    f"{svc.base_url}/v1/chat/stream",
                    "tok-tenant-a-ops",
                    {"message": "Unique failover query after primary outage", "task_type": "plan"},
                )
                self.assertEqual(code_fb, 200)
                self.assertIn('"provider": "fallback"', body_fb)

                # 3. Per-tenant cost report & production metrics + Admin UI + Feedback loop
                _, cost_raw = self._get(f"{svc.base_url}/v1/costs", "tok-admin")
                tenants = {row["tenant_id"]: row for row in json.loads(cost_raw)["tenants"]}
                self.assertIn("tenant_a", tenants)
                self.assertIn("tenant_b", tenants)
                self.assertGreater(tenants["tenant_a"]["total_cost_usd"], 0.0)

                _, met_raw = self._get(f"{svc.base_url}/v1/metrics", "tok-admin")
                metrics = json.loads(met_raw)
                self.assertEqual(metrics["success_rate"], 1.0)
                self.assertEqual(metrics["alerts"], [])

                with urllib.request.urlopen(f"{svc.base_url}/admin", timeout=5) as adm:
                    self.assertEqual(adm.status, 200)
                    self.assertIn("Desk Admin", adm.read().decode("utf-8"))

                fb_code, _ = self._post(
                    f"{svc.base_url}/v1/feedback",
                    "tok-tenant-a-ops",
                    {"question": "MS-10422?", "response": "shipped", "thumbs_up": True},
                )
                self.assertEqual(fb_code, 201)
                self.assertTrue(svc.feedback_path.is_file())
            finally:
                svc.stop()

    def test_long_job_survives_worker_crash_and_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = DeskProductionService(Path(tmp) / "svc")
            svc.start_background()
            try:
                code, raw = self._post(
                    f"{svc.base_url}/v1/jobs",
                    "tok-tenant-a-ops",
                    {"task_type": "quarterly_audit", "payload": {"quarter": "Q4"}, "total_steps": 4},
                )
                self.assertEqual(code, 202)
                job_id = json.loads(raw)["job_id"]

                # Worker 1 crashes at step 3 (after checkpointing steps 1 and 2!)
                with self.assertRaises(RuntimeError):
                    svc.jobs.process_one("worker-1", crash_at_step=3, step_sleep_s=0.005)

                mid_job = svc.jobs.get_job(job_id)
                self.assertEqual(mid_job["status"], "RUNNING")
                self.assertEqual(mid_job["checkpoint_step"], 2)

                # Worker 2 restarts, requeues orphaned job, resumes from step 2, and completes!
                requeued = svc.jobs.requeue_orphaned_jobs()
                self.assertEqual(requeued, 1)
                finished_id = svc.jobs.process_one("worker-2", step_sleep_s=0.005)
                self.assertEqual(finished_id, job_id)

                done_job = svc.jobs.get_job(job_id)
                self.assertEqual(done_job["status"], "COMPLETED")
                self.assertEqual(done_job["result"]["completed_by"], "worker-2")

                _, ev_sse = self._get(f"{svc.base_url}/v1/jobs/{job_id}/events", "tok-tenant-a-ops")
                self.assertIn("step_checkpoint", ev_sse)
                self.assertIn("completed", ev_sse)

                # Tenant B cannot access Tenant A's job
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    self._get(f"{svc.base_url}/v1/jobs/{job_id}", "tok-tenant-b-ops")
                self.assertEqual(ctx.exception.code, 404)
            finally:
                svc.stop()

    def test_tenant_a_cannot_retrieve_tenant_b_docs_or_memories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = DeskProductionService(Path(tmp) / "svc")
            try:
                id_a = DEFAULT_TENANT_TOKENS["tok-tenant-a-ops"]
                id_b = DEFAULT_TENANT_TOKENS["tok-tenant-b-ops"]

                svc.vectors.upsert("tenant_a", "a-secret-doc", "Tenant A confidential contract rate ₹999 for valves.")
                svc.vectors.upsert("tenant_b", "b-secret-doc", "Tenant B confidential shipping schedule BlueDart.")

                svc.memories.write(id_a, "preferred_courier", "TCI Express Secret A")
                svc.memories.write(id_b, "preferred_courier", "Safexpress Secret B")

                # Tenant A searching for Tenant B's terms gets zero Tenant B docs/memories
                res_a_docs = svc.vectors.search(id_a, "Tenant B confidential shipping BlueDart")
                self.assertTrue(all(d["tenant_id"] == "tenant_a" for d in res_a_docs))
                self.assertFalse(any("b-secret-doc" == d["doc_id"] for d in res_a_docs))

                res_b_mem = svc.memories.read(id_b)
                self.assertEqual(len(res_b_mem), 1)
                self.assertEqual(res_b_mem[0]["value"], "Safexpress Secret B")
            finally:
                svc.stop()

    def test_model_routing_and_eval_gate_blocks_bad_release_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = DeskProductionService(Path(tmp) / "svc")
            try:
                # Model routing check
                self.assertEqual(svc.gateway.select_model("classify"), ("small_fast", "gpt-4o-mini"))
                self.assertEqual(svc.gateway.select_model("plan"), ("strong_planner", "gpt-4o"))

                cfg = DeskConfig("mock", "mock-desk-v1", "", None, 10.0, 3)
                bad_rel = svc.releases.deploy_release("v1.1.0-bad", prompt_variant="bad", min_pass_rate=0.85, config=cfg)
                self.assertFalse(bad_rel["deployed"])
                self.assertTrue(bad_rel["blocked_by_eval_gate"])
                self.assertEqual(svc.releases.status()["active_version"], "v1.0.0")

                good_rel = svc.releases.deploy_release("v1.1.0", prompt_variant="good", min_pass_rate=0.85, config=cfg)
                self.assertTrue(good_rel["deployed"])
                self.assertEqual(svc.releases.status()["active_version"], "v1.1.0")

                rb = svc.releases.rollback()
                self.assertEqual(rb["active_version"], "v1.0.0")
            finally:
                svc.stop()


if __name__ == "__main__":
    unittest.main()
