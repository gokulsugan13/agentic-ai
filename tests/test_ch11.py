"""Tests for Challenge 11: Durable workflows with human in the loop."""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import unittest
import urllib.request
from pathlib import Path

from desk.config import DeskConfig
from desk.workflows import ApprovalWebhookServer, DurableRefundWorkflow

ROOT = Path(__file__).resolve().parent.parent


class TestChallenge11(unittest.TestCase):
    def _mock_cfg(self) -> DeskConfig:
        return DeskConfig("mock", "mock-desk-v1", "", None, 10.0, 3)

    def _make_engine(self, tmp_dir: Path) -> tuple[DurableRefundWorkflow, Path]:
        orders_copy = tmp_dir / "orders.db"
        shutil.copy2(ROOT / "data" / "orders.db", orders_copy)
        wf_db = tmp_dir / "workflows.db"
        eng = DurableRefundWorkflow(
            workflow_db=wf_db,
            orders_db=orders_copy,
            rag_db=tmp_dir / "rag.db",
            outbox_dir=tmp_dir / "outbox",
            config=self._mock_cfg(),
        )
        return eng, orders_copy

    def test_pause_kill_restart_approve_via_web_executes_exactly_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            eng1, orders_copy = self._make_engine(tmp_dir)
            st = eng1.start_refund("MS-10422", "Damaged valve claim", requested_amount=7500.0, run_id="wf-hitl-1")
            self.assertEqual(st.status, "WAITING_APPROVAL")
            self.assertEqual(st.route, "human_approval")

            # Simulate worker restart by discarding eng1 and creating eng2 on the same SQLite DBs
            del eng1
            eng2 = DurableRefundWorkflow(
                workflow_db=tmp_dir / "workflows.db",
                orders_db=orders_copy,
                rag_db=tmp_dir / "rag.db",
                outbox_dir=tmp_dir / "outbox",
                config=self._mock_cfg(),
            )
            web = ApprovalWebhookServer(eng2)
            web.start_background()
            try:
                req = urllib.request.Request(
                    f"{web.base_url}/approve/wf-hitl-1",
                    data=json.dumps({"decision": "approve", "approver": "manager:priya.nair"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    done = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(done["status"], "COMPLETED")
                self.assertEqual(done["final_amount"], 7500.0)
            finally:
                web.stop()

            # Verify exactly 1 refund inserted in orders.db & idempotent replay creates 0 duplicates
            with sqlite3.connect(orders_copy) as conn:
                cnt = conn.execute("SELECT COUNT(*) FROM refunds WHERE order_id = 'MS-10422'").fetchone()[0]
            self.assertEqual(cnt, 1)
            replay = eng2._step_execute_refund_idempotent("wf-hitl-1", {"order_id": "MS-10422", "customer_id": "CUST-KAVERI"}, 7500.0, "manager:priya.nair", "test")
            self.assertTrue(replay["idempotent_replay"])

            timeline = eng2.format_timeline("wf-hitl-1")
            self.assertIn("interrupt_for_approval", timeline)
            self.assertIn("human_approval", timeline)
            self.assertIn("execute_refund", timeline)
            self.assertIn("notify_customer", timeline)

    def test_ten_runs_produce_identical_step_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            step_orders: list[list[str]] = []
            for i in range(10):
                sub = tmp_dir / f"r{i}"
                sub.mkdir()
                eng, _ = self._make_engine(sub)
                oid = f"MS-{10010 + i}"
                st = eng.start_refund(oid, "Opened item return", requested_amount=3000.0)
                self.assertEqual(st.status, "COMPLETED")
                step_orders.append(st.step_order)
            for order in step_orders:
                self.assertEqual(order, step_orders[0])
            self.assertEqual(
                step_orders[0],
                ["classify", "fetch_order", "parallel_fraud_and_policy", "compute_amount", "route", "execute_refund", "notify_customer"],
            )

    def test_edit_the_amount_and_stretch_escalation_and_replay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            eng, _ = self._make_engine(tmp_dir)
            st = eng.start_refund("MS-10422", "Opened item partial return", requested_amount=8000.0, run_id="wf-edit-1")
            self.assertEqual(st.status, "WAITING_APPROVAL")
            # 10% restocking fee applied in compute_amount -> 7200.0; manager edits down to 6200.0
            self.assertEqual(st.computed_amount, 7200.0)
            done = eng.resume_approval("wf-edit-1", decision="edit", edited_amount=6200.0, approver="manager:arjun")
            self.assertEqual(done.status, "COMPLETED")
            self.assertEqual(done.final_amount, 6200.0)

            # Stretch: replay a waiting run with modified prompt tag & escalate overdue runs
            st_wait = eng.start_refund("MS-10423", "Opened item partial return", requested_amount=8000.0, run_id="wf-wait-2")
            self.assertEqual(st_wait.status, "WAITING_APPROVAL")
            rep = eng.replay_with_prompt("wf-wait-2", "prompt_v2_strict")
            self.assertEqual(rep.status, "WAITING_APPROVAL")

            # Stretch: escalate overdue runs
            escalated = eng.escalate_overdue(max_wait_hours=0.0)
            self.assertIn(rep.run_id, escalated)


if __name__ == "__main__":
    unittest.main()
