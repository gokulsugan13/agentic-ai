"""Pre-tool, post-tool, and on-stop lifecycle hooks (Challenge 10)."""

from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass
class HookOutcome:
    blocked: bool = False
    reason: str = ""
    modified_args: dict[str, Any] | None = None


class HookManager:
    """Dispatches pre_tool, post_tool, and on_stop hooks."""

    def __init__(self) -> None:
        self.pre_tool_hooks: list[Callable[[str, dict[str, Any]], HookOutcome | None]] = []
        self.post_tool_hooks: list[Callable[[str, dict[str, Any], dict[str, Any]], None]] = []
        self.on_stop_hooks: list[Callable[[str, list[dict[str, Any]]], HookOutcome | None]] = []

    def run_pre_tool(self, tool_name: str, args: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        cur_args = dict(args)
        for fn in self.pre_tool_hooks:
            out = fn(tool_name, cur_args)
            if out is None:
                continue
            if out.modified_args is not None:
                cur_args = out.modified_args
            if out.blocked:
                return False, out.reason or "Blocked by pre-tool hook.", cur_args
        return True, "", cur_args

    def run_post_tool(self, tool_name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
        for fn in self.post_tool_hooks:
            fn(tool_name, args, result)

    def run_on_stop(self, final_answer: str, trace: list[dict[str, Any]]) -> tuple[bool, str]:
        for fn in self.on_stop_hooks:
            out = fn(final_answer, trace)
            if out is not None and out.blocked:
                return False, out.reason or "Blocked by on-stop verification hook."
        return True, ""


def make_audit_log_hook(audit_log_path: Path) -> Callable[[str, dict[str, Any], dict[str, Any]], None]:
    """Post-tool hook appending every tool execution to a JSONL audit log."""
    audit_log_path.parent.mkdir(parents=True, exist_ok=True)

    def _hook(tool_name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
        entry = {
            "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
            "tool": tool_name,
            "arguments": args,
            "ok": bool(result.get("ok", True)),
        }
        with audit_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    return _hook


def make_verify_before_finish_hook(
    orders_db: Path,
    outbox_dir: Path,
) -> Callable[[str, list[dict[str, Any]]], HookOutcome | None]:
    """On-stop hook: checks any drafted email in outbox/ references real order IDs in orders.db."""

    def _hook(final_answer: str, trace: list[dict[str, Any]]) -> HookOutcome | None:
        draft_paths = [
            Path(step["result"]["path"])
            for step in trace
            if step.get("tool") == "draft_email" and step.get("result", {}).get("ok") and step["result"].get("path")
        ]
        if not draft_paths:
            return HookOutcome(blocked=False)

        with sqlite3.connect(orders_db) as conn:
            known_orders = {r[0] for r in conn.execute("SELECT order_id FROM orders").fetchall()}

        for path in draft_paths:
            if not path.is_file():
                return HookOutcome(blocked=True, reason=f"Verification failed: draft file missing ({path}).")
            txt = path.read_text(encoding="utf-8")
            refs = set(re.findall(r"\bMS-\d{4,6}\b", txt))
            if not refs:
                return HookOutcome(
                    blocked=True,
                    reason=f"Verification failed: draft email {path.name} does not reference any MS-* order ID.",
                )
            unknown = refs - known_orders
            if unknown:
                return HookOutcome(
                    blocked=True,
                    reason=f"Verification failed: draft email {path.name} references non-existent order ID(s): {sorted(unknown)}.",
                )
        return HookOutcome(blocked=False)

    return _hook
