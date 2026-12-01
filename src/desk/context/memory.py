"""Per-customer long-term memory store with relevance retrieval and never-store guardrails (Challenge 9)."""

from __future__ import annotations

import datetime as dt
import re
import sqlite3
from pathlib import Path
from typing import Any

DEFAULT_MEMORY_DB = Path.cwd() / ".desk" / "memory.db"

NEVER_STORE_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9]{12,}\b"),
    re.compile(r"\b(password|passwd|secret_key|api_key|token|cvv|pin)\b", re.IGNORECASE),
    re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"),  # credit card pattern
]


class MemoryPolicyError(ValueError):
    """Raised when attempting to store disallowed sensitive data in long-term memory."""


class CustomerMemoryStore:
    """SQLite-backed per-customer long-term memory (retrieved on demand, never dumped blindly)."""

    def __init__(self, db_path: Path = DEFAULT_MEMORY_DB) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS customer_memory (
                    customer TEXT NOT NULL,
                    mem_key TEXT NOT NULL,
                    mem_value TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (customer, mem_key)
                )
                """
            )
            conn.commit()

    def _check_never_store(self, key: str, value: str) -> None:
        blob = f"{key}: {value}"
        for pat in NEVER_STORE_PATTERNS:
            if pat.search(blob):
                raise MemoryPolicyError(
                    f"Blocked by never-store policy: cannot store sensitive credential/payment data ({key})."
                )

    def write(self, customer: str, key: str, value: str) -> dict[str, Any]:
        c_norm = customer.strip()
        k_norm = key.strip().lower()
        v_norm = value.strip()
        self._check_never_store(k_norm, v_norm)
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO customer_memory (customer, mem_key, mem_value, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(customer, mem_key) DO UPDATE SET
                    mem_value = excluded.mem_value,
                    updated_at = excluded.updated_at
                """,
                (c_norm, k_norm, v_norm, now),
            )
            conn.commit()
        return {"ok": True, "customer": c_norm, "key": k_norm, "value": v_norm, "updated_at": now}

    def update(self, customer: str, key: str, value: str) -> dict[str, Any]:
        return self.write(customer, key, value)

    def read(self, customer: str, query: str | None = None) -> dict[str, Any]:
        c_norm = customer.strip()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT mem_key, mem_value, updated_at FROM customer_memory WHERE LOWER(customer) = LOWER(?)",
                (c_norm,),
            ).fetchall()
        facts = [{"key": k, "value": v, "updated_at": ts} for k, v, ts in rows]
        if query:
            q_terms = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) >= 2}
            filtered = [
                f for f in facts if any(t in f["key"].lower() or t in f["value"].lower() for t in q_terms)
            ]
            if filtered:
                facts = filtered
        return {"ok": True, "customer": c_norm, "count": len(facts), "memories": facts}

    def audit_all(self) -> list[dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT customer, mem_key, mem_value, updated_at FROM customer_memory ORDER BY updated_at DESC"
            ).fetchall()
        return [{"customer": c, "key": k, "value": v, "updated_at": ts} for c, k, v, ts in rows]
