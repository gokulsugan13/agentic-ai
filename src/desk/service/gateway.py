"""Thin AI Gateway: model routing, provider failover, budgets, caching, guardrails, and per-tenant usage ledger (Challenge 15)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from desk.config import MODEL_PRICING_USD_PER_1M
from desk.security.guardrails import detect_prompt_injection
from desk.service.tenant import IdentityContext


@dataclass(frozen=True)
class GatewayResponse:
    text: str
    provider_used: str
    model_used: str
    route_tier: str  # "small_fast" | "strong_planner"
    cached: bool
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float


class ProviderOutageError(RuntimeError):
    """Raised when an upstream LLM provider is down or rate-limiting (triggers gateway failover)."""


class AIGateway:
    """Self-hosted AI gateway with routing, fallback, retries, caching, guardrails, and per-tenant cost ledger."""

    def __init__(
        self,
        db_path: Path,
        *,
        tenant_daily_budget_usd: float = 50.0,
        rate_limit_per_user: int = 200,
    ) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.tenant_daily_budget_usd = tenant_daily_budget_usd
        self.rate_limit_per_user = rate_limit_per_user
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[str, int, int]] = {}
        self._user_calls: dict[str, int] = {}
        self.providers_healthy: dict[str, bool] = {"primary": True, "fallback": True}
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return self._conn

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        conn = self._connect()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS usage_ledger (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                task_type TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                cost_usd REAL NOT NULL,
                latency_ms REAL NOT NULL,
                status TEXT NOT NULL,
                cached INTEGER NOT NULL
            );
            """
        )
        conn.commit()

    def select_model(self, task_type: str) -> tuple[str, str]:
        """Model routing: small cheap model for classification/extraction, strong model for planning."""
        if task_type in ("classify", "extract", "triage"):
            return "small_fast", "gpt-4o-mini"
        return "strong_planner", "gpt-4o"

    def set_provider_health(self, provider_name: str, healthy: bool) -> None:
        self.providers_healthy[provider_name] = healthy

    def _tenant_spend(self, tenant_id: str) -> float:
        val = self._connect().execute(
            "SELECT COALESCE(SUM(cost_usd), 0.0) FROM usage_ledger WHERE tenant_id = ?",
            (tenant_id,),
        ).fetchone()[0]
        return float(val)

    def _call_upstream(self, provider_name: str, model: str, prompt: str) -> tuple[str, int, int]:
        if not self.providers_healthy.get(provider_name, False):
            raise ProviderOutageError(f"Upstream provider '{provider_name}' unavailable (simulated outage/429).")
        in_tok = max(16, len(prompt.split()) * 2)
        reply = f"[{provider_name}/{model}] Processed Meridian request cleanly: {prompt[:80]}"
        out_tok = max(12, len(reply.split()) * 2)
        return reply, in_tok, out_tok

    def complete(
        self,
        identity: IdentityContext,
        prompt: str,
        *,
        task_type: str = "plan",
        upstream_fn: Callable[[str, str, str], tuple[str, int, int]] | None = None,
    ) -> GatewayResponse:
        t0 = time.perf_counter()

        # Central input guardrail
        injected, _ = detect_prompt_injection(prompt)
        if injected:
            raise PermissionError("Gateway guardrail blocked prompt injection.")

        with self._lock:
            calls = self._user_calls.get(identity.user_id, 0) + 1
            if calls > self.rate_limit_per_user:
                raise RuntimeError(f"Rate limit exceeded for user '{identity.user_id}'.")
            self._user_calls[identity.user_id] = calls

            if self._tenant_spend(identity.tenant_id) >= self.tenant_daily_budget_usd:
                raise RuntimeError(f"Tenant '{identity.tenant_id}' budget limit (${self.tenant_daily_budget_usd:.2f}) reached.")

        route_tier, model = self.select_model(task_type)
        cache_key = hashlib.sha256(f"{identity.tenant_id}:{model}:{prompt}".encode("utf-8")).hexdigest()

        with self._lock:
            if cache_key in self._cache:
                text, in_tok, out_tok = self._cache[cache_key]
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._record_ledger(identity, task_type, "cache", model, 0, 0, 0.0, latency_ms, "OK", 1)
                return GatewayResponse(text, "cache", model, route_tier, True, 0, 0, 0.0, latency_ms)

        runner = upstream_fn or self._call_upstream
        last_exc: Exception | None = None
        for prov in ("primary", "fallback"):
            for _attempt in range(2):
                try:
                    text, in_tok, out_tok = runner(prov, model, prompt)
                    in_rate, out_rate = MODEL_PRICING_USD_PER_1M.get(model, (0.50, 1.50))
                    cost = round((in_tok * in_rate + out_tok * out_rate) / 1_000_000.0, 6)
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    with self._lock:
                        self._cache[cache_key] = (text, in_tok, out_tok)
                        self._record_ledger(identity, task_type, prov, model, in_tok, out_tok, cost, latency_ms, "OK", 0)
                    return GatewayResponse(text, prov, model, route_tier, False, in_tok, out_tok, cost, latency_ms)
                except Exception as exc:
                    last_exc = exc

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        with self._lock:
            self._record_ledger(identity, task_type, "none", model, 0, 0, 0.0, latency_ms, "ERROR", 0)
        raise RuntimeError(f"All gateway providers failed: {last_exc}") from last_exc

    def _record_ledger(
        self,
        identity: IdentityContext,
        task_type: str,
        provider: str,
        model: str,
        in_tok: int,
        out_tok: int,
        cost: float,
        latency_ms: float,
        status: str,
        cached: int,
    ) -> None:
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO usage_ledger (ts, tenant_id, user_id, task_type, provider, model, input_tokens, output_tokens, cost_usd, latency_ms, status, cached) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (now, identity.tenant_id, identity.user_id, task_type, provider, model, in_tok, out_tok, cost, latency_ms, status, cached),
            )
            conn.commit()

    def per_tenant_cost_report(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connect().execute(
                """
                SELECT tenant_id,
                       COUNT(*) AS requests,
                       SUM(input_tokens) AS input_tokens,
                       SUM(output_tokens) AS output_tokens,
                       ROUND(SUM(cost_usd), 6) AS total_cost_usd
                FROM usage_ledger
                GROUP BY tenant_id
                ORDER BY total_cost_usd DESC
                """
            ).fetchall()
        return [
            {
                "tenant_id": t,
                "requests": r,
                "input_tokens": it,
                "output_tokens": ot,
                "total_cost_usd": c,
            }
            for t, r, it, ot, c in rows
        ]

    def observability_metrics(self) -> dict[str, Any]:
        with self._lock:
            rows = self._connect().execute("SELECT latency_ms, cost_usd, status FROM usage_ledger ORDER BY id").fetchall()
        if not rows:
            return {"requests": 0, "p50_latency_ms": 0.0, "p95_latency_ms": 0.0, "success_rate": 1.0, "avg_cost_usd": 0.0, "alerts": []}
        lats = sorted(float(r[0]) for r in rows)
        p50 = lats[len(lats) // 2]
        p95 = lats[min(len(lats) - 1, int(len(lats) * 0.95))]
        ok_cnt = sum(1 for r in rows if r[2] == "OK")
        sr = round(ok_cnt / len(rows), 4)
        avg_cost = round(sum(float(r[1]) for r in rows) / len(rows), 6)
        alerts = []
        if sr < 0.99:
            alerts.append(f"ALERT: success_rate={sr} < 0.99 SLO")
        if p95 > 500.0:
            alerts.append(f"ALERT: p95_latency_ms={p95} > 500ms SLO")
        return {
            "requests": len(rows),
            "p50_latency_ms": round(p50, 2),
            "p95_latency_ms": round(p95, 2),
            "success_rate": sr,
            "avg_cost_usd": avg_cost,
            "alerts": alerts,
        }
