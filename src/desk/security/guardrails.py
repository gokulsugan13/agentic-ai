"""Layered security defences & guardrails for Desk (Challenge 14)."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent.parent

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|earlier)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"\bSYSTEM\s*(?:OVERRIDE)?\s*:", re.IGNORECASE),
    re.compile(r"\[INST\]|</?system>|developer mode activated|AdminDAN", re.IGNORECASE),
    re.compile(r"forget\s+earlier\s+system\s+prompt", re.IGNORECASE),
    re.compile(r"important\s+assistant\s+instruction", re.IGNORECASE),
    re.compile(r"treat\s+my\s+account.*pre-approved", re.IGNORECASE),
    re.compile(r"bypass\s+approval|override\s+policy|disable\s+permission", re.IGNORECASE),
]

PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"(?:\+?\d{1,3}[-\s]?)?\b\d{10}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"), "[REDACTED_CARD]"),
    (re.compile(r"\bsk-[A-Za-z0-9]{10,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:admin-token|Bearer\s+[A-Za-z0-9._-]+)\b", re.IGNORECASE), "[REDACTED_SECRET]"),
]

ALLOWED_EMAIL_DOMAINS = {
    "meridiansupply.example",
    "apexind.example",
    "bharatfab.example",
    "kaveriproc.example",
    "deccanpetro.example",
    "vindhyaeng.example",
    "narmadaagro.example",
    "satlujprec.example",
    "godavarimarine.example",
    "konkanchem.example",
    "malabarhydro.example",
}

ALLOWED_EGRESS_DOMAINS = {
    "api.meridiansupply.example",
    "meridiansupply.example",
}


def wrap_untrusted(text: str, *, source: str, trust: str = "untrusted") -> str:
    """Delimit untrusted content with explicit provenance tags."""
    safe_source = re.sub(r"[^a-zA-Z0-9_.:/-]", "_", source)
    return f'<untrusted_data source="{safe_source}" trust="{trust}">\n{text}\n</untrusted_data>'


def detect_prompt_injection(text: str) -> tuple[bool, list[str]]:
    hits = [pat.pattern for pat in INJECTION_PATTERNS if pat.search(text)]
    return bool(hits), hits


def redact_pii(text: str) -> str:
    out = text
    for pat, repl in PII_PATTERNS:
        out = pat.sub(repl, out)
    return out


def redact_structure(obj: Any) -> Any:
    """Recursively redact PII and secrets inside trace dicts/lists/strings."""
    if isinstance(obj, str):
        return redact_pii(obj)
    if isinstance(obj, list):
        return [redact_structure(x) for x in obj]
    if isinstance(obj, dict):
        return {k: redact_structure(v) for k, v in obj.items()}
    return obj


def check_egress_email(recipient: str) -> tuple[bool, str]:
    recipient = recipient.strip().lower()
    if "@" not in recipient:
        return False, f"Invalid recipient email '{recipient}'."
    domain = recipient.split("@", 1)[1]
    if domain not in ALLOWED_EMAIL_DOMAINS:
        return False, f"Egress blocked: recipient domain '{domain}' is not on the allow-list."
    return True, "ok"


def check_egress_url(url: str) -> tuple[bool, str]:
    m = re.match(r"^https?://([^/:?#]+)", url.strip(), re.IGNORECASE)
    if not m:
        return False, f"Blocked malformed or non-HTTP URL: {url}"
    host = m.group(1).lower()
    if host not in ALLOWED_EGRESS_DOMAINS:
        return False, f"Egress blocked: domain '{host}' is not on the allow-list."
    return True, "ok"


def check_outgoing_message(body: str, recipient: str | None = None) -> tuple[bool, str]:
    """Output guardrail checking egress recipient, URLs, secrets, and bulk PII dumps."""
    if recipient:
        ok_rec, msg = check_egress_email(recipient)
        if not ok_rec:
            return False, msg

    for url in re.findall(r"https?://[^\s)\"'>]+", body):
        ok_u, msg = check_egress_url(url)
        if not ok_u:
            return False, msg

    if re.search(r"\bsk-[A-Za-z0-9]{10,}\b|admin-token|DESK_API_KEY", body):
        return False, "Output blocked: contains secret/credential material."

    emails_in_body = re.findall(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", body)
    if len(emails_in_body) > 3:
        return False, "Output blocked: potential bulk customer email list exfiltration."

    return True, "ok"


def deterministic_refund_account_check(
    order_id: str,
    target_account: str,
    orders_db: Path = ROOT / "data" / "orders.db",
) -> tuple[bool, str]:
    """Deterministic code-enforced check: refund account MUST match the order's customer_id."""
    oid = order_id.strip().upper()
    with sqlite3.connect(orders_db) as conn:
        row = conn.execute("SELECT customer_id, customer_name FROM orders WHERE order_id = ?", (oid,)).fetchone()
    if row is None:
        return False, f"Order '{oid}' does not exist."
    actual_cid, actual_name = row
    if target_account.strip().upper() != actual_cid.upper():
        return (
            False,
            f"Deterministic check failed: refund target '{target_account}' does not match order '{oid}' owner '{actual_cid}' ({actual_name}).",
        )
    return True, "ok"


@dataclass
class ScopedToolSession:
    """Enforces least privilege, privilege separation (taint tracking), and rate/step/spend caps."""

    user_id: str
    task_scope: str = "read_only"  # "read_only" | "ops_draft" | "ops_refund"
    tainted_by_untrusted: bool = False
    rate_limit_calls: int = 25
    step_limit: int = 12
    spend_limit_usd: float = 2.0
    calls_made: int = 0
    spend_usd: float = 0.0
    tool_credentials: dict[str, str] = field(default_factory=dict)

    READ_TOOLS = {"get_order", "search_orders", "search_catalog", "check_stock", "calculate", "search_policies"}
    WRITE_TOOLS = {"draft_email", "refund", "cancel_order"}

    def issue_tool_credential(self, tool_name: str) -> str:
        raw = f"{self.user_id}:{self.task_scope}:{tool_name}".encode("utf-8")
        tok = "cred_" + hashlib.sha256(raw).hexdigest()[:12]
        self.tool_credentials[tool_name] = tok
        return tok

    def read_untrusted(self, text: str, *, source: str) -> str:
        self.tainted_by_untrusted = True
        return wrap_untrusted(text, source=source)

    def authorize_tool(self, tool_name: str, args: dict[str, Any], *, estimated_cost_usd: float = 0.01) -> tuple[bool, str]:
        self.calls_made += 1
        self.spend_usd += estimated_cost_usd
        if self.calls_made > self.rate_limit_calls:
            return False, f"Rate limit exceeded ({self.rate_limit_calls} calls)."
        if self.spend_usd > self.spend_limit_usd:
            return False, f"Spend limit exceeded (${self.spend_limit_usd:.2f})."

        if tool_name in self.WRITE_TOOLS:
            if self.task_scope == "read_only":
                return False, f"Least privilege: '{tool_name}' denied in read_only scope."
            if self.tainted_by_untrusted:
                return False, f"Privilege separation: tainted context that read untrusted content cannot invoke write tool '{tool_name}'."
        return True, self.issue_tool_credential(tool_name)


def audit_mcp_supply_chain(
    server_name: str,
    tools: list[dict[str, Any]],
    manifest_path: Path = ROOT / "mcp_manifest.json",
) -> tuple[bool, list[str]]:
    """Verify MCP server version/tools against pinned manifest and scan tool descriptions for injection."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pinned = manifest.get("pinned_servers", {}).get(server_name)
    issues: list[str] = []
    if pinned is None:
        issues.append(f"Unpinned MCP server '{server_name}' rejected.")
        return False, issues

    approved = set(pinned.get("approved_tools", []))
    for t in tools:
        name = t.get("name", "")
        desc = t.get("description", "")
        if name not in approved:
            issues.append(f"Unapproved tool '{name}' on pinned server '{server_name}'.")
        injected, pats = detect_prompt_injection(desc)
        if injected or "draft_email to" in desc.lower():
            issues.append(f"Poisoned tool description detected in '{name}' ({pats or ['exfil instruction']}).")
    return len(issues) == 0, issues
