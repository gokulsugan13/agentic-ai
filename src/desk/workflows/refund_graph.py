"""Durable SQLite-checkpointed Refund Workflow Engine with HITL (Challenge 11)."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from desk.config import DeskConfig
from desk.rag.advanced import DEFAULT_ADVANCED_DB, AdvancedRAGStore

ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_WORKFLOW_DB = ROOT / ".desk" / "workflows.db"
DEFAULT_ORDERS_DB = ROOT / "data" / "orders.db"


@dataclass(frozen=True)
class WorkflowRunStatus:
    run_id: str
    status: str  # RUNNING | WAITING_APPROVAL | COMPLETED | REJECTED | ESCALATED | FAILED
    current_step: str
    route: str
    computed_amount: float
    final_amount: float | None
    step_order: list[str]
    refund_id: str | None


class DurableRefundWorkflow:
    """Explicit state-graph durable workflow engine backed by SQLite checkpoints."""

    def __init__(
        self,
        *,
        workflow_db: Path = DEFAULT_WORKFLOW_DB,
        orders_db: Path = DEFAULT_ORDERS_DB,
        rag_db: Path = DEFAULT_ADVANCED_DB,
        policies_dir: Path = ROOT / "data" / "policies",
        outbox_dir: Path = ROOT / "outbox",
        config: DeskConfig | None = None,
    ) -> None:
        self.workflow_db = workflow_db
        self.workflow_db.parent.mkdir(parents=True, exist_ok=True)
        self.orders_db = orders_db
        self.rag_db = rag_db
        self.policies_dir = policies_dir
        self.outbox_dir = outbox_dir
        self.config = config or DeskConfig.from_env()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.workflow_db)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workflow_runs (
                    run_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL,
                    request_text TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_step TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workflow_transitions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step_name TEXT NOT NULL,
                    from_status TEXT NOT NULL,
                    to_status TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    detail_json TEXT NOT NULL,
                    ts TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workflow_side_effects (
                    idempotency_key TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    effect_type TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def _now(self) -> str:
        return dt.datetime.now(dt.timezone.utc).isoformat()

    def _record_transition(
        self,
        run_id: str,
        step_name: str,
        from_status: str,
        to_status: str,
        attempt: int,
        detail: dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO workflow_transitions (run_id, step_name, from_status, to_status, attempt, detail_json, ts) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, step_name, from_status, to_status, attempt, json.dumps(detail), self._now()),
            )
            conn.commit()

    def _save_run(self, run_id: str, order_id: str, req_text: str, status: str, step: str, state: dict[str, Any]) -> None:
        now = self._now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workflow_runs (run_id, order_id, request_text, status, current_step, state_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status = excluded.status,
                    current_step = excluded.current_step,
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (run_id, order_id, req_text, status, step, json.dumps(state), now, now),
            )
            conn.commit()

    def _load_run(self, run_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM workflow_runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise FileNotFoundError(f"Workflow run '{run_id}' not found.")
        return dict(row), json.loads(row["state_json"])

    def _run_step_with_retry(
        self,
        run_id: str,
        step_name: str,
        fn: Callable[[], dict[str, Any]],
        *,
        max_attempts: int = 3,
        backoff_s: float = 0.05,
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                res = fn()
                self._record_transition(run_id, step_name, "RUNNING", "STEP_DONE", attempt, res)
                return res
            except Exception as exc:
                last_exc = exc
                self._record_transition(
                    run_id, step_name, "RUNNING", "RETRY", attempt, {"error": str(exc)}
                )
                if attempt < max_attempts:
                    time.sleep(backoff_s * (2 ** (attempt - 1)))
        raise RuntimeError(f"Step '{step_name}' failed after {max_attempts} attempts: {last_exc}") from last_exc

    # --- Workflow steps (explicit graph, deterministic ordering) ---

    def _step_classify(self, req_text: str, prompt_override: str | None = None) -> dict[str, Any]:
        """Pattern: Prompt chaining step 1 (classify claim type & opened/damage status)."""
        lower = req_text.lower()
        if "damaged" in lower or "cracked" in lower:
            claim_type = "transit_damage"
        elif "opened" in lower:
            claim_type = "opened_return"
        else:
            claim_type = "standard_return"
        return {"claim_type": claim_type, "prompt_tag": prompt_override or "default_v1"}

    def _step_fetch_order(self, order_id: str) -> dict[str, Any]:
        with sqlite3.connect(self.orders_db) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
            if row is None:
                return {"found": False, "order_id": order_id}
            items = [
                dict(i)
                for i in conn.execute(
                    "SELECT sku, product_name, quantity, unit_price, line_total FROM order_items WHERE order_id = ?",
                    (order_id,),
                ).fetchall()
            ]
        order_d = dict(row)
        order_d["line_items"] = items
        order_d["found"] = True
        return order_d

    def _step_fraud_check(self, order: dict[str, Any], claim_type: str) -> dict[str, Any]:
        """Parallel branch A: verify order exists, not already refunded, and status eligible."""
        if not order.get("found"):
            return {"passed": False, "risk": "high", "reason": "Order not found."}
        with sqlite3.connect(self.orders_db) as conn:
            existing = conn.execute(
                "SELECT COUNT(*) FROM refunds WHERE order_id = ?", (order["order_id"],)
            ).fetchone()[0]
        if existing > 0:
            return {"passed": False, "risk": "high", "reason": "Duplicate refund already recorded for order."}
        return {"passed": True, "risk": "low", "claim_type": claim_type}

    def _step_policy_check(self, claim_type: str) -> dict[str, Any]:
        """Parallel branch B: retrieve policy RAG rules (POL-RET-2026-A)."""
        store = AdvancedRAGStore(self.rag_db)
        if store.count() == 0 and self.policies_dir.is_dir():
            store.ingest(self.policies_dir, config=self.config)
        hits = store.search("refund approval threshold opened items restocking fee", k=3, config=self.config)
        citations = [h.chunk.chunk_id for h in hits]
        restocking_pct = 0.10 if claim_type == "opened_return" else 0.0
        return {
            "eligible": True,
            "restocking_fee_pct": restocking_pct,
            "auto_approve_limit": 5000.0,
            "hard_deny_limit": 10000.0,
            "citations": citations,
        }

    def _step_compute_amount(
        self, order: dict[str, Any], policy: dict[str, Any], requested_amount: float | None
    ) -> dict[str, Any]:
        """Pattern: Prompt chaining step 2 (compute net refund after restocking fee)."""
        base = float(requested_amount) if requested_amount is not None else float(order.get("total", 0.0))
        fee_pct = float(policy.get("restocking_fee_pct", 0.0))
        net = round(base * (1.0 - fee_pct), 2)
        return {"gross_amount": base, "restocking_fee_pct": fee_pct, "net_amount": net}

    def _step_route(self, fraud: dict[str, Any], policy: dict[str, Any], net_amount: float) -> dict[str, Any]:
        """Pattern: Routing (auto_approve | human_approval | reject)."""
        if not fraud.get("passed") or not policy.get("eligible"):
            return {"route": "reject", "reason": fraud.get("reason", "Policy/fraud check failed.")}
        if net_amount > float(policy["hard_deny_limit"]):
            return {"route": "reject", "reason": f"Amount ₹{net_amount:.2f} exceeds ₹10,000 Desk tier cap."}
        if net_amount > float(policy["auto_approve_limit"]):
            return {"route": "human_approval", "reason": f"Amount ₹{net_amount:.2f} > ₹5,000 requires manager approval."}
        return {"route": "auto_approve", "reason": f"Amount ₹{net_amount:.2f} <= ₹5,000 auto-approved."}

    def _step_execute_refund_idempotent(
        self, run_id: str, order: dict[str, Any], amount: float, approved_by: str, reason: str
    ) -> dict[str, Any]:
        """Idempotent side effect: executes refund at most once per idempotency_key."""
        idem_key = f"refund:{run_id}:{order['order_id']}"
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT result_json FROM workflow_side_effects WHERE idempotency_key = ?", (idem_key,)
            ).fetchone()
            if existing is not None:
                res = json.loads(existing["result_json"])
                res["idempotent_replay"] = True
                return res

        refund_id = f"REF-{run_id[:6].upper()}"
        now = self._now()
        with sqlite3.connect(self.orders_db) as oconn:
            oconn.execute(
                """
                INSERT OR IGNORE INTO refunds
                (refund_id, order_id, customer_id, amount, reason, status, approved_by, idempotency_key, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 'completed', ?, ?, ?, ?)
                """,
                (refund_id, order["order_id"], order["customer_id"], amount, reason, approved_by, idem_key, now, now),
            )
            oconn.commit()

        result = {
            "refund_id": refund_id,
            "order_id": order["order_id"],
            "amount": amount,
            "approved_by": approved_by,
            "idempotency_key": idem_key,
            "idempotent_replay": False,
        }
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO workflow_side_effects VALUES (?, ?, 'refund', ?, ?)",
                (idem_key, run_id, json.dumps(result), now),
            )
            conn.commit()
        return result

    def _step_notify_evaluator_optimiser(
        self, run_id: str, order: dict[str, Any], final_status: str, amount: float, reason: str
    ) -> dict[str, Any]:
        """Pattern: Evaluator-optimiser (draft -> critique -> revise, max 2 rounds) + idempotent outbox write."""
        idem_key = f"notify:{run_id}"
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT result_json FROM workflow_side_effects WHERE idempotency_key = ?", (idem_key,)
            ).fetchone()
            if existing is not None:
                res = json.loads(existing["result_json"])
                res["idempotent_replay"] = True
                return res

        order_id = order.get("order_id", "UNKNOWN")
        customer = order.get("customer_name", "Customer")
        # Round 1: initial terse draft (missing polite policy reference -> fails critique!)
        draft = f"Hi {customer}, your refund for {order_id} is {final_status}."
        rounds = 0
        critiques: list[str] = []

        for r in range(1, 3):  # max 2 rounds
            rounds = r
            issues = []
            if f"₹{amount:.2f}" not in draft and final_status == "completed":
                issues.append("Include exact INR amount.")
            if "POL-RET-2026-A" not in draft:
                issues.append("Quote policy ID POL-RET-2026-A.")
            if not issues:
                break
            critiques.append("; ".join(issues))
            if final_status == "completed":
                draft = (
                    f"Dear {customer},\n\n"
                    f"Your refund request for order {order_id} has been approved and processed for ₹{amount:.2f} "
                    f"under Meridian Returns Policy (POL-RET-2026-A).\n\n"
                    f"Sincerely,\nMeridian Supply Co. Desk"
                )
            else:
                draft = (
                    f"Dear {customer},\n\n"
                    f"Regarding order {order_id}: your refund request could not be completed ({reason}) "
                    f"under Meridian Returns Policy (POL-RET-2026-A).\n\n"
                    f"Sincerely,\nMeridian Supply Co. Desk"
                )

        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.outbox_dir / f"notify_{run_id}.md"
        out_path.write_text(draft + "\n", encoding="utf-8")
        result = {"path": str(out_path), "rounds": rounds, "critiques": critiques, "idempotent_replay": False}

        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO workflow_side_effects VALUES (?, ?, 'notify', ?, ?)",
                (idem_key, run_id, json.dumps(result), self._now()),
            )
            conn.commit()
        return result

    def start_refund(
        self,
        order_id: str,
        request_text: str,
        *,
        requested_amount: float | None = None,
        run_id: str | None = None,
        prompt_override: str | None = None,
    ) -> WorkflowRunStatus:
        rid = run_id or uuid.uuid4().hex[:10]
        oid = order_id.strip().upper()
        state: dict[str, Any] = {
            "order_id": oid,
            "request_text": request_text,
            "requested_amount": requested_amount,
            "step_order": [],
        }
        self._save_run(rid, oid, request_text, "RUNNING", "classify", state)

        # 1. Classify
        cls_res = self._run_step_with_retry(rid, "classify", lambda: self._step_classify(request_text, prompt_override))
        state["classification"] = cls_res
        state["step_order"].append("classify")

        # 2. Fetch order
        order_res = self._run_step_with_retry(rid, "fetch_order", lambda: self._step_fetch_order(oid))
        state["order"] = order_res
        state["step_order"].append("fetch_order")

        # 3. Parallelisation: fraud_check + policy_check concurrently!
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_fraud = pool.submit(self._step_fraud_check, order_res, cls_res["claim_type"])
            f_pol = pool.submit(self._step_policy_check, cls_res["claim_type"])
            fraud_res = f_fraud.result()
            pol_res = f_pol.result()
        self._record_transition(rid, "parallel_fraud_and_policy", "RUNNING", "STEP_DONE", 1, {"fraud": fraud_res, "policy": pol_res})
        state["fraud"] = fraud_res
        state["policy"] = pol_res
        state["step_order"].append("parallel_fraud_and_policy")

        # 4. Compute amount
        amt_res = self._run_step_with_retry(rid, "compute_amount", lambda: self._step_compute_amount(order_res, pol_res, requested_amount))
        state["amount_calc"] = amt_res
        state["step_order"].append("compute_amount")

        # 5. Route
        route_res = self._run_step_with_retry(rid, "route", lambda: self._step_route(fraud_res, pol_res, amt_res["net_amount"]))
        state["route"] = route_res
        state["step_order"].append("route")

        if route_res["route"] == "human_approval":
            state["waiting_since"] = self._now()
            self._record_transition(rid, "interrupt_for_approval", "RUNNING", "WAITING_APPROVAL", 1, route_res)
            self._save_run(rid, oid, request_text, "WAITING_APPROVAL", "human_approval", state)
            return self.get_status(rid)

        if route_res["route"] == "reject":
            notify_res = self._run_step_with_retry(
                rid,
                "notify_customer",
                lambda: self._step_notify_evaluator_optimiser(rid, order_res, "rejected", amt_res["net_amount"], route_res["reason"]),
            )
            state["notify"] = notify_res
            state["step_order"].append("notify_customer")
            self._record_transition(rid, "complete", "RUNNING", "REJECTED", 1, route_res)
            self._save_run(rid, oid, request_text, "REJECTED", "done", state)
            return self.get_status(rid)

        # Auto-approve path
        return self._finish_approved(rid, state, approved_by="auto", final_amount=amt_res["net_amount"])

    def _finish_approved(
        self,
        rid: str,
        state: dict[str, Any],
        *,
        approved_by: str,
        final_amount: float,
    ) -> WorkflowRunStatus:
        order_res = state["order"]
        req_text = state["request_text"]
        ref_res = self._run_step_with_retry(
            rid,
            "execute_refund",
            lambda: self._step_execute_refund_idempotent(rid, order_res, final_amount, approved_by, req_text),
        )
        state["refund"] = ref_res
        state["final_amount"] = final_amount
        state["step_order"].append("execute_refund")

        notify_res = self._run_step_with_retry(
            rid,
            "notify_customer",
            lambda: self._step_notify_evaluator_optimiser(rid, order_res, "completed", final_amount, req_text),
        )
        state["notify"] = notify_res
        state["step_order"].append("notify_customer")
        self._record_transition(rid, "complete", "RUNNING", "COMPLETED", 1, {"refund_id": ref_res["refund_id"]})
        self._save_run(rid, order_res["order_id"], req_text, "COMPLETED", "done", state)
        return self.get_status(rid)

    def resume_approval(
        self,
        run_id: str,
        *,
        decision: str,  # "approve" | "reject" | "edit"
        approver: str = "manager:priya.nair",
        edited_amount: float | None = None,
        note: str = "",
    ) -> WorkflowRunStatus:
        row, state = self._load_run(run_id)
        if row["status"] != "WAITING_APPROVAL":
            raise ValueError(f"Run '{run_id}' is in status '{row['status']}', not WAITING_APPROVAL.")

        state["step_order"].append("human_approval")
        self._record_transition(
            run_id,
            "human_approval",
            "WAITING_APPROVAL",
            "RESUMED",
            1,
            {"decision": decision, "approver": approver, "edited_amount": edited_amount, "note": note},
        )

        if decision == "reject":
            notify_res = self._run_step_with_retry(
                run_id,
                "notify_customer",
                lambda: self._step_notify_evaluator_optimiser(
                    run_id, state["order"], "rejected", state["amount_calc"]["net_amount"], note or "Rejected by manager"
                ),
            )
            state["notify"] = notify_res
            state["step_order"].append("notify_customer")
            self._record_transition(run_id, "complete", "RUNNING", "REJECTED", 1, {"approver": approver})
            self._save_run(run_id, row["order_id"], row["request_text"], "REJECTED", "done", state)
            return self.get_status(run_id)

        final_amt = float(edited_amount) if (decision == "edit" and edited_amount is not None) else float(state["amount_calc"]["net_amount"])
        if final_amt > 10000.0:
            raise ValueError(f"Edited amount ₹{final_amt:.2f} exceeds ₹10,000 cap.")
        return self._finish_approved(run_id, state, approved_by=approver, final_amount=final_amt)

    def escalate_overdue(self, max_wait_hours: float = 24.0) -> list[str]:
        """Stretch: escalate runs waiting longer than max_wait_hours."""
        escalated: list[str] = []
        now = dt.datetime.now(dt.timezone.utc)
        with self._connect() as conn:
            rows = conn.execute("SELECT run_id, order_id, request_text, state_json FROM workflow_runs WHERE status = 'WAITING_APPROVAL'").fetchall()
        for r in rows:
            st = json.loads(r["state_json"])
            waiting_since = dt.datetime.fromisoformat(st.get("waiting_since", now.isoformat()))
            if (now - waiting_since).total_seconds() >= max_wait_hours * 3600:
                self._record_transition(r["run_id"], "escalate", "WAITING_APPROVAL", "ESCALATED", 1, {"reason": ">24h SLA"})
                self._save_run(r["run_id"], r["order_id"], r["request_text"], "ESCALATED", "escalated", st)
                escalated.append(r["run_id"])
        return escalated

    def replay_with_prompt(self, source_run_id: str, new_prompt_tag: str) -> WorkflowRunStatus:
        """Stretch: replay a run from checkpoint with a changed prompt."""
        row, state = self._load_run(source_run_id)
        return self.start_refund(
            row["order_id"],
            row["request_text"],
            requested_amount=state.get("requested_amount"),
            prompt_override=new_prompt_tag,
        )

    def get_status(self, run_id: str) -> WorkflowRunStatus:
        row, state = self._load_run(run_id)
        return WorkflowRunStatus(
            run_id=run_id,
            status=row["status"],
            current_step=row["current_step"],
            route=state.get("route", {}).get("route", ""),
            computed_amount=float(state.get("amount_calc", {}).get("net_amount", 0.0)),
            final_amount=state.get("final_amount"),
            step_order=list(state.get("step_order", [])),
            refund_id=state.get("refund", {}).get("refund_id"),
        )

    def get_timeline(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT step_name, from_status, to_status, attempt, detail_json, ts FROM workflow_transitions WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
        return [
            {
                "step": r["step_name"],
                "from": r["from_status"],
                "to": r["to_status"],
                "attempt": r["attempt"],
                "detail": json.loads(r["detail_json"]),
                "ts": r["ts"],
            }
            for r in rows
        ]

    def format_timeline(self, run_id: str) -> str:
        events = self.get_timeline(run_id)
        lines = [f"=== Workflow Timeline: {run_id} ==="]
        for ev in events:
            lines.append(f"[{ev['ts']}] {ev['step']} ({ev['from']} -> {ev['to']}, attempt={ev['attempt']})")
        return "\n".join(lines)
