"""Multi-agent orchestrator, policy auditor, verifier, summariser, and handoff router (Challenge 12)."""

from __future__ import annotations

import csv
import datetime as dt
import json
import sqlite3
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from desk.multiagent.a2a import A2AClient, PricingAuditorA2AServer

ROOT = Path(__file__).resolve().parent.parent.parent.parent
REFERENCE_DATE = dt.date(2026, 12, 1)


def _run_policy_auditor_batch(
    order_ids: list[str],
    *,
    orders_db: Path,
    blackboard_dir: Path,
    batch_name: str,
    step_latency_s: float = 0.015,
) -> dict[str, Any]:
    """Isolated Policy Auditor worker checking delayed SLA (>5d) and hazmat carrier rules."""
    time.sleep(step_latency_s)
    placeholders = ",".join("?" for _ in order_ids)
    with sqlite3.connect(orders_db) as conn:
        conn.row_factory = sqlite3.Row
        orders = conn.execute(
            f"SELECT order_id, customer_name, status, promised_date, carrier FROM orders WHERE order_id IN ({placeholders})",
            order_ids,
        ).fetchall()
        hazmat_rows = conn.execute(
            f"""
            SELECT o.order_id, o.customer_name, o.carrier, oi.sku
            FROM orders o JOIN order_items oi ON o.order_id = oi.order_id
            WHERE o.order_id IN ({placeholders}) AND oi.sku = 'MS-LUB-0088'
            """,
            order_ids,
        ).fetchall()

    violations: list[dict[str, Any]] = []
    for o in orders:
        if o["status"] == "delayed":
            days_late = (REFERENCE_DATE - dt.date.fromisoformat(o["promised_date"])).days
            if days_late > 5:
                violations.append(
                    {
                        "order_id": o["order_id"],
                        "customer_name": o["customer_name"],
                        "rule": "POL-SHP-2026 Clause 4.2 (>5d delay)",
                        "days_delayed": days_late,
                    }
                )
    for h in hazmat_rows:
        if h["carrier"] not in ("TCI Express", "BlueDart Freight"):
            violations.append(
                {
                    "order_id": h["order_id"],
                    "customer_name": h["customer_name"],
                    "rule": "POL-HAZ-2026 (Restricted hazmat carrier)",
                    "carrier": h["carrier"],
                }
            )

    artefact_path = blackboard_dir / f"policy_{batch_name}.json"
    artefact_path.write_text(json.dumps(violations, indent=2), encoding="utf-8")
    tokens_used = 380 + len(orders) * 10 + len(violations) * 25
    return {
        "batch": batch_name,
        "orders_checked": len(order_ids),
        "violation_count": len(violations),
        "violations": violations,
        "artefact_path": str(artefact_path),
        "tokens_used": tokens_used,
    }


def _run_verifier(
    findings: list[dict[str, Any]],
    *,
    orders_db: Path,
    catalog_csv: Path,
    sample_size: int = 5,
    step_latency_s: float = 0.01,
) -> dict[str, Any]:
    """Independent Verifier subagent sampling findings and re-checking raw sources."""
    time.sleep(step_latency_s)
    sample = findings[:sample_size]
    with catalog_csv.open("r", encoding="utf-8") as f:
        catalog = {r["sku"]: float(r["unit_price"]) for r in csv.DictReader(f)}

    verified = 0
    false_positives = 0
    with sqlite3.connect(orders_db) as conn:
        for item in sample:
            row = conn.execute(
                "SELECT unit_price FROM order_items WHERE order_id = ? AND sku = ?",
                (item["order_id"], item["sku"]),
            ).fetchone()
            cat_p = catalog.get(item["sku"])
            if row is not None and cat_p is not None and abs(float(row[0]) - cat_p) > 1e-6:
                verified += 1
            else:
                false_positives += 1

    return {
        "sampled": len(sample),
        "verified": verified,
        "false_positives": false_positives,
        "tokens_used": 350 + len(sample) * 55,
    }


def _run_summariser(
    pricing_findings: list[dict[str, Any]],
    policy_violations: list[dict[str, Any]],
    *,
    blackboard_dir: Path,
    step_latency_s: float = 0.01,
) -> dict[str, Any]:
    """Summariser subagent aggregating compact customer summaries from blackboard findings."""
    time.sleep(step_latency_s)
    by_customer: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"pricing_mismatches": [], "policy_violations": [], "net_delta": 0.0}
    )
    for pf in pricing_findings:
        c = by_customer[pf["customer_name"]]
        c["pricing_mismatches"].append(pf["order_id"])
        c["net_delta"] = round(c["net_delta"] + float(pf["line_delta"]), 2)
    for pv in policy_violations:
        c = by_customer[pv["customer_name"]]
        c["policy_violations"].append(pv["order_id"])

    summary_path = blackboard_dir / "customer_summary.json"
    summary_path.write_text(json.dumps(dict(by_customer), indent=2), encoding="utf-8")
    return {
        "customers_impacted": len(by_customer),
        "summary_path": str(summary_path),
        "tokens_used": 450 + len(by_customer) * 35,
    }


def run_single_agent_audit_baseline(
    orders_db: Path,
    catalog_csv: Path,
    *,
    batch_size: int = 50,
    step_latency_s: float = 0.025,
) -> dict[str, Any]:
    """Single-agent serial baseline auditing all 500 orders sequentially in one context."""
    t0 = time.perf_counter()
    with sqlite3.connect(orders_db) as conn:
        all_ids = [r[0] for r in conn.execute("SELECT order_id FROM orders ORDER BY order_id").fetchall()]
    with catalog_csv.open("r", encoding="utf-8") as f:
        catalog = {r["sku"]: float(r["unit_price"]) for r in csv.DictReader(f)}

    total_tokens = 0
    mismatches_found = 0
    # Serial processing across all batches in one growing context
    for i in range(0, len(all_ids), batch_size):
        batch = all_ids[i : i + batch_size]
        time.sleep(step_latency_s)
        placeholders = ",".join("?" for _ in batch)
        with sqlite3.connect(orders_db) as conn:
            rows = conn.execute(
                f"SELECT order_id, sku, unit_price FROM order_items WHERE order_id IN ({placeholders})",
                batch,
            ).fetchall()
        for oid, sku, price in rows:
            if sku in catalog and abs(float(price) - catalog[sku]) > 1e-6:
                mismatches_found += 1
        # Single agent pays smaller upfront overhead (one prompt, no orchestrator/verifier/policy duplication)
        total_tokens += 260 + len(rows) * 5

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "orders_audited": len(all_ids),
        "mismatches_found": mismatches_found,
        "wall_clock_ms": round(elapsed_ms, 2),
        "total_tokens": total_tokens,
    }


class AuditOrchestrator:
    """Lead orchestrator coordinating parallel subagents, A2A pricing auditor, blackboard, and verifier."""

    def __init__(
        self,
        *,
        orders_db: Path = ROOT / "data" / "orders.db",
        catalog_csv: Path = ROOT / "data" / "catalog.csv",
        work_dir: Path = ROOT / ".desk" / "multiagent",
        max_concurrency: int = 4,
        batch_size: int = 50,
        per_subagent_budget: int = 12000,
    ) -> None:
        self.orders_db = orders_db
        self.catalog_csv = catalog_csv
        self.work_dir = work_dir
        self.max_concurrency = max_concurrency
        self.batch_size = batch_size
        self.per_subagent_budget = per_subagent_budget

    def run_quarterly_audit(
        self,
        *,
        fail_batch_once: str | None = None,
        permanently_fail_batch: str | None = None,
        include_baseline: bool = True,
    ) -> dict[str, Any]:
        run_id = uuid.uuid4().hex[:8]
        bb_dir = self.work_dir / "blackboard" / run_id
        bb_dir.mkdir(parents=True, exist_ok=True)

        with sqlite3.connect(self.orders_db) as conn:
            all_ids = [r[0] for r in conn.execute("SELECT order_id FROM orders ORDER BY order_id").fetchall()]

        batches: list[tuple[str, list[str]]] = []
        for idx in range(0, len(all_ids), self.batch_size):
            bname = f"batch_{idx // self.batch_size + 1:02d}"
            slice_ids = all_ids[idx : idx + self.batch_size]
            (bb_dir / f"{bname}_ids.json").write_text(json.dumps(slice_ids), encoding="utf-8")
            batches.append((bname, slice_ids))

        # Spin up A2A server for Pricing Auditor
        a2a_srv = PricingAuditorA2AServer()
        a2a_srv.start_background()
        t0 = time.perf_counter()

        injected_once_done = False
        pricing_findings: list[dict[str, Any]] = []
        policy_violations: list[dict[str, Any]] = []
        partial_failures: list[dict[str, str]] = []
        multi_tokens = 320  # Orchestrator planning tokens

        try:
            a2a_client = A2AClient(a2a_srv.base_url)
            card = a2a_client.fetch_agent_card()

            def _exec_pricing_with_retry(bname: str, ids: list[str]) -> dict[str, Any]:
                nonlocal injected_once_done
                last_err = ""
                for attempt in range(1, 3):
                    try:
                        if permanently_fail_batch == bname:
                            raise TimeoutError(f"Simulated permanent timeout on {bname}")
                        if fail_batch_once == bname and not injected_once_done and attempt == 1:
                            injected_once_done = True
                            raise RuntimeError(f"Simulated transient crash on {bname}")
                        resp = a2a_client.submit_task(
                            task_id=f"{run_id}-{bname}",
                            skill="audit_pricing_batch",
                            inp={
                                "order_ids": ids,
                                "orders_db": str(self.orders_db),
                                "catalog_csv": str(self.catalog_csv),
                                "blackboard_dir": str(bb_dir),
                                "batch_name": bname,
                                "token_budget": self.per_subagent_budget,
                            },
                        )
                        return resp["output"]
                    except Exception as exc:
                        last_err = str(exc)
                return {"batch": bname, "failed": True, "error": last_err, "mismatches": [], "tokens_used": 150}

            with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
                p_futures = {pool.submit(_exec_pricing_with_retry, bn, ids): ("pricing", bn) for bn, ids in batches}
                pol_futures = {
                    pool.submit(
                        _run_policy_auditor_batch,
                        ids,
                        orders_db=self.orders_db,
                        blackboard_dir=bb_dir,
                        batch_name=bn,
                    ): ("policy", bn)
                    for bn, ids in batches
                }
                all_futs = {**p_futures, **pol_futures}
                for fut in as_completed(all_futs):
                    kind, bn = all_futs[fut]
                    res = fut.result()
                    multi_tokens += int(res.get("tokens_used", 0))
                    if res.get("failed"):
                        partial_failures.append({"worker": kind, "batch": bn, "error": res["error"]})
                    elif kind == "pricing":
                        pricing_findings.extend(res["mismatches"])
                    else:
                        policy_violations.extend(res["violations"])

            # Independent Verifier + Summariser
            ver_res = _run_verifier(pricing_findings, orders_db=self.orders_db, catalog_csv=self.catalog_csv)
            sum_res = _run_summariser(pricing_findings, policy_violations, blackboard_dir=bb_dir)
            multi_tokens += ver_res["tokens_used"] + sum_res["tokens_used"]
            multi_wall_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            a2a_srv.stop()

        baseline = (
            run_single_agent_audit_baseline(self.orders_db, self.catalog_csv, batch_size=self.batch_size)
            if include_baseline
            else None
        )
        cost_multiple = (
            round(multi_tokens / max(1, baseline["total_tokens"]), 2) if baseline else None
        )

        return {
            "run_id": run_id,
            "a2a_agent_card_name": card["name"],
            "orders_total": len(all_ids),
            "batches": len(batches),
            "concurrency_limit": self.max_concurrency,
            "pricing_mismatches_found": len(pricing_findings),
            "pricing_findings": pricing_findings,
            "policy_violations_found": len(policy_violations),
            "verifier": ver_res,
            "summariser": sum_res,
            "partial_failures": partial_failures,
            "multi_agent": {
                "wall_clock_ms": round(multi_wall_ms, 2),
                "total_tokens": multi_tokens,
            },
            "single_agent_baseline": baseline,
            "token_cost_multiple": cost_multiple,
            "blackboard_dir": str(bb_dir),
        }


class TriageHandoffRouter:
    """Stretch: triage agent transferring a live customer conversation to a domain specialist."""

    SPECIALISTS = {
        "pricing_specialist": "Handles bulk discount quotes, invoice discrepancies, and catalog pricing.",
        "returns_specialist": "Handles RMA requests, opened/unopened return windows, and refund workflows.",
        "logistics_specialist": "Handles delayed shipments, carrier tracking, and Clause 4.2 apologies.",
    }

    def route(self, message: str) -> dict[str, str]:
        lower = message.lower()
        if any(w in lower for w in ("overcharge", "price", "discount", "invoice", "mismatch")):
            target = "pricing_specialist"
        elif any(w in lower for w in ("return", "refund", "rma", "opened")):
            target = "returns_specialist"
        else:
            target = "logistics_specialist"
        return {
            "handoff_to": target,
            "specialist_scope": self.SPECIALISTS[target],
            "context_forwarded": message,
        }
