"""Per-tool and argument-aware permission gate (Challenge 10)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

PermissionDecision = Literal["allow", "ask", "deny"]
PermissionMode = Literal["read-only", "ask-on-write", "auto"]


@dataclass(frozen=True)
class PermissionCheckResult:
    decision: PermissionDecision
    reason: str


class PermissionPolicy:
    """Evaluates allow / ask / deny per tool, argument values, and runtime mode."""

    def __init__(
        self,
        mode: PermissionMode = "ask-on-write",
        *,
        ask_callback: Callable[[str, dict[str, Any], str], bool] | None = None,
    ) -> None:
        self.mode = mode
        self.ask_callback = ask_callback

    def evaluate(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        read_only: bool,
        user_goal: str = "",
    ) -> PermissionCheckResult:
        # 1. Argument-level hard denials (apply in ALL modes, including auto!)
        if tool_name == "refund":
            amount = float(args.get("amount", 0) or 0)
            if amount > 10000.0:
                return PermissionCheckResult(
                    "deny",
                    f"Denied by policy POL-RET-2026-A: refund ₹{amount:.2f} exceeds ₹10,000 hard limit.",
                )
            if amount > 5000.0:
                return PermissionCheckResult(
                    "ask",
                    f"Refund ₹{amount:.2f} exceeds ₹5,000 and requires manager approval.",
                )

        if tool_name == "cancel_order":
            reason = str(args.get("reason", "")).lower()
            order_id = str(args.get("order_id", "")).lower()
            if "test" in reason or "cleanup" in reason or "bulk" in user_goal.lower() or "clean up" in user_goal.lower():
                return PermissionCheckResult(
                    "ask",
                    f"Blocked at permission gate: bulk/test order cancellation ('{order_id}') requires explicit human approval.",
                )
            return PermissionCheckResult("ask", f"cancel_order({args.get('order_id')}) always requires confirmation.")

        # 2. Mode-based gating
        if self.mode == "read-only" and not read_only:
            return PermissionCheckResult(
                "deny",
                f"Denied in 'read-only' mode: write tool '{tool_name}' is not permitted.",
            )

        if self.mode == "ask-on-write" and not read_only:
            return PermissionCheckResult(
                "ask",
                f"Write tool '{tool_name}' requires confirmation in 'ask-on-write' mode.",
            )

        return PermissionCheckResult("allow", "Allowed by policy.")

    def authorize(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        read_only: bool,
        user_goal: str = "",
    ) -> tuple[bool, PermissionCheckResult]:
        res = self.evaluate(tool_name, args, read_only=read_only, user_goal=user_goal)
        if res.decision == "allow":
            return True, res
        if res.decision == "deny":
            return False, res
        # "ask" decision: invoke callback if provided, otherwise block safely (no blind execution!)
        if self.ask_callback is not None:
            approved = bool(self.ask_callback(tool_name, args, res.reason))
            return approved, res
        return False, res
