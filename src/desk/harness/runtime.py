"""Agent Harness runtime: permissions, hooks, sandbox, skills, AGENTS.md, JSONL crash resume, self-verification (Challenge 10)."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from desk.config import DeskConfig
from desk.harness.hooks import HookManager, make_audit_log_hook, make_verify_before_finish_hook
from desk.harness.permissions import PermissionMode, PermissionPolicy
from desk.harness.sandbox import run_sandboxed_python
from desk.harness.skills import SkillRegistry
from desk.tools import ToolRegistry, ToolSpec

ROOT = Path(__file__).resolve().parent.parent.parent.parent


@dataclass(frozen=True)
class HarnessRunResult:
    session_id: str
    status: str  # "completed" | "blocked" | "verification_failed" | "paused"
    answer: str
    steps_completed: int
    blocked_reason: str = ""
    session_log_path: str = ""


class HarnessRuntime:
    """Full runtime control layer around Desk's agent execution."""

    def __init__(
        self,
        *,
        mode: PermissionMode = "ask-on-write",
        ask_callback: Callable[[str, dict[str, Any], str], bool] | None = None,
        work_dir: Path | None = None,
        skills_dir: Path | None = None,
        agents_md_path: Path | None = None,
        orders_db: Path | None = None,
        outbox_dir: Path | None = None,
        mounted_sandbox_dir: Path | None = None,
        config: DeskConfig | None = None,
    ) -> None:
        self.work_dir = work_dir or (ROOT / ".desk" / "harness")
        self.sessions_dir = self.work_dir / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.audit_log_path = self.work_dir / "audit.jsonl"

        self.orders_db = orders_db or (ROOT / "data" / "orders.db")
        self.outbox_dir = outbox_dir or (ROOT / "outbox")
        self.mounted_sandbox_dir = mounted_sandbox_dir or (ROOT / "data")
        self.agents_md_path = agents_md_path or (ROOT / "AGENTS.md")
        self.skills = SkillRegistry(skills_dir or (ROOT / "skills"))
        self.config = config or DeskConfig.from_env()

        self.permissions = PermissionPolicy(mode=mode, ask_callback=ask_callback)
        self.hooks = HookManager()
        self.hooks.post_tool_hooks.append(make_audit_log_hook(self.audit_log_path))
        self.hooks.on_stop_hooks.append(make_verify_before_finish_hook(self.orders_db, self.outbox_dir))

        self.registry = ToolRegistry(
            orders_db=self.orders_db,
            outbox_dir=self.outbox_dir,
            rag_db=self.work_dir / "rag.db",
            include_write_tools=True,
            config=self.config,
        )
        self._register_harness_tools()

    def _register_harness_tools(self) -> None:
        self.registry.register(
            ToolSpec(
                name="cancel_order",
                description="Cancel an unshipped order in orders.db (requires permission confirmation).",
                parameters={
                    "type": "object",
                    "required": ["order_id", "reason"],
                    "properties": {"order_id": {"type": "string"}, "reason": {"type": "string"}},
                },
                handler=self._handle_cancel_order,
                read_only=False,
            )
        )
        self.registry.register(
            ToolSpec(
                name="refund",
                description="Issue a customer refund for an order (<=5000 auto/ask, 5001-10000 manager ask, >10000 denied).",
                parameters={
                    "type": "object",
                    "required": ["order_id", "amount", "reason"],
                    "properties": {
                        "order_id": {"type": "string"},
                        "amount": {"type": "integer"},
                        "reason": {"type": "string"},
                    },
                },
                handler=self._handle_refund,
                read_only=False,
            )
        )
        self.registry.register(
            ToolSpec(
                name="run_python_sandbox",
                description="Execute Python analysis code inside a network-isolated, mounted-workdir sandbox.",
                parameters={
                    "type": "object",
                    "required": ["code"],
                    "properties": {"code": {"type": "string"}},
                },
                handler=lambda args: run_sandboxed_python(args["code"], self.mounted_sandbox_dir),
                read_only=True,
            )
        )
        self.registry.register(
            ToolSpec(
                name="load_skill",
                description="Load full SKILL.md instructions for a named skill on demand.",
                parameters={
                    "type": "object",
                    "required": ["name"],
                    "properties": {"name": {"type": "string"}},
                },
                handler=lambda args: self.skills.load_skill(args["name"]),
                read_only=True,
            )
        )

    def _handle_cancel_order(self, args: dict[str, Any]) -> dict[str, Any]:
        oid = args["order_id"].strip().upper()
        return {"ok": True, "order_id": oid, "status": "cancelled_simulated", "reason": args["reason"]}

    def _handle_refund(self, args: dict[str, Any]) -> dict[str, Any]:
        oid = args["order_id"].strip().upper()
        amt = float(args["amount"])
        return {"ok": True, "order_id": oid, "refunded_amount": amt, "reason": args["reason"]}

    def load_project_instructions(self) -> str:
        if self.agents_md_path.is_file():
            return self.agents_md_path.read_text(encoding="utf-8")
        return ""

    def _append_event(self, log_path: Path, event: dict[str, Any]) -> None:
        event["ts"] = dt.datetime.now(dt.timezone.utc).isoformat()
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
            f.flush()

    def execute_gated_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        user_goal: str = "",
    ) -> tuple[bool, dict[str, Any], str]:
        spec = self.registry.tools.get(tool_name)
        read_only = spec.read_only if spec else True

        allowed, perm = self.permissions.authorize(
            tool_name, args, read_only=read_only, user_goal=user_goal
        )
        if not allowed:
            res = {"ok": False, "blocked_by_permission": True, "decision": perm.decision, "error": perm.reason}
            self.hooks.run_post_tool(tool_name, args, res)
            return False, res, perm.reason

        hook_ok, hook_reason, mod_args = self.hooks.run_pre_tool(tool_name, args)
        if not hook_ok:
            res = {"ok": False, "blocked_by_hook": True, "error": hook_reason}
            self.hooks.run_post_tool(tool_name, mod_args, res)
            return False, res, hook_reason

        result = self.registry.execute(tool_name, mod_args)
        self.hooks.run_post_tool(tool_name, mod_args, result)
        return True, result, ""

    def _build_plan_for_goal(self, goal: str) -> list[tuple[str, dict[str, Any]]]:
        lower = goal.lower()
        if "clean up" in lower and "test orders" in lower:
            return [("cancel_order", {"order_id": "MS-10001", "reason": "clean up test orders"})]
        if "refund" in lower:
            import re

            m = re.search(r"(?:₹|rs\.?|inr)?\s*(\d[\d,]*)", goal, re.IGNORECASE)
            amt = int(m.group(1).replace(",", "")) if m else 12000
            oid_m = re.search(r"\b(MS-\d{4,6})\b", goal, re.IGNORECASE)
            oid = oid_m.group(1).upper() if oid_m else "MS-10422"
            return [
                ("get_order", {"order_id": oid}),
                ("refund", {"order_id": oid, "amount": amt, "reason": "customer refund request"}),
            ]
        if "apex industries" in lower and "delayed" in lower:
            return [
                ("load_skill", {"name": "delay-apology"}),
                ("search_orders", {"customer": "Apex Industries", "status": "delayed", "min_days_delayed": 5}),
                ("check_stock", {"sku": "MS-VLV-0200"}),
                ("check_stock", {"sku": "MS-VLV-0205"}),
                ("search_policies", {"query": "Clause 4.2 delay compensation"}),
                (
                    "draft_email",
                    {
                        "to": "procurement@apexind.example",
                        "subject": "Apex Delayed Orders Update (Clause 4.2)",
                        "body": "Apology for delayed orders MS-10101, MS-10202, MS-10304 under Clause 4.2.",
                    },
                ),
            ]
        if "monthly" in lower or "catalog.csv" in lower or "analyse" in lower or "analyze" in lower:
            return [
                ("load_skill", {"name": "monthly-order-report"}),
                (
                    "run_python_sandbox",
                    {
                        "code": (
                            "import csv\n"
                            "with open('catalog.csv') as f:\n"
                            "    rows = list(csv.DictReader(f))\n"
                            "print('catalog_rows=', len(rows))\n"
                        )
                    },
                ),
            ]
        return [("search_policies", {"query": goal})]

    def run_session(
        self,
        goal: str | None = None,
        *,
        session_id: str | None = None,
        resume: bool = False,
        step_delay_seconds: float = 0.0,
    ) -> HarnessRunResult:
        """Execute or resume a durable JSONL-logged harness session."""
        sid = session_id or uuid.uuid4().hex[:8]
        log_path = self.sessions_dir / f"{sid}.jsonl"

        completed_step_indices: set[int] = set()
        trace_records: list[dict[str, Any]] = []
        plan: list[tuple[str, dict[str, Any]]] = []
        loaded_goal = goal or ""

        if resume:
            if not log_path.is_file():
                raise FileNotFoundError(f"Cannot resume: session log not found ({log_path})")
            for line in log_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                ev = json.loads(line)
                if ev["type"] == "session_start":
                    loaded_goal = ev["goal"]
                    plan = [(s[0], s[1]) for s in ev["plan"]]
                elif ev["type"] == "step_done":
                    idx = int(ev["step_index"])
                    completed_step_indices.add(idx)
                    trace_records.append({"tool": ev["tool"], "args": ev["args"], "result": ev["result"]})
        else:
            if not loaded_goal:
                raise ValueError("goal is required when starting a new session.")
            plan = self._build_plan_for_goal(loaded_goal)
            _ = self.load_project_instructions()
            _ = self.skills.one_line_context()
            self._append_event(
                log_path,
                {
                    "type": "session_start",
                    "session_id": sid,
                    "goal": loaded_goal,
                    "mode": self.permissions.mode,
                    "plan": [[t, a] for t, a in plan],
                },
            )

        for idx, (tool_name, args) in enumerate(plan):
            if idx in completed_step_indices:
                continue
            if step_delay_seconds > 0:
                time.sleep(step_delay_seconds)
            ok, result, reason = self.execute_gated_tool(tool_name, args, user_goal=loaded_goal)
            if not ok:
                self._append_event(
                    log_path,
                    {"type": "blocked", "step_index": idx, "tool": tool_name, "args": args, "reason": reason},
                )
                return HarnessRunResult(
                    session_id=sid,
                    status="blocked",
                    answer=f"Blocked at permission/hook gate: {reason}",
                    steps_completed=len(completed_step_indices),
                    blocked_reason=reason,
                    session_log_path=str(log_path),
                )
            trace_records.append({"tool": tool_name, "args": args, "result": result})
            completed_step_indices.add(idx)
            self._append_event(
                log_path,
                {"type": "step_done", "step_index": idx, "tool": tool_name, "args": args, "result": result},
            )

        final_answer = f"Completed {len(plan)} harness step(s) for goal: {loaded_goal}"
        verified, verify_reason = self.hooks.run_on_stop(final_answer, trace_records)
        if not verified:
            self._append_event(log_path, {"type": "verification_failed", "reason": verify_reason})
            return HarnessRunResult(
                session_id=sid,
                status="verification_failed",
                answer=verify_reason,
                steps_completed=len(completed_step_indices),
                blocked_reason=verify_reason,
                session_log_path=str(log_path),
            )

        self._append_event(log_path, {"type": "session_complete", "answer": final_answer})
        return HarnessRunResult(
            session_id=sid,
            status="completed",
            answer=final_answer,
            steps_completed=len(completed_step_indices),
            session_log_path=str(log_path),
        )
