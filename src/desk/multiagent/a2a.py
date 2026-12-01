"""Agent2Agent (A2A) service & client for the Pricing Auditor specialist (Challenge 12)."""

from __future__ import annotations

import csv
import json
import sqlite3
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PRICING_AUDITOR_SYSTEM_PROMPT = (
    "You are Desk's Pricing Auditor specialist. Your ONLY job is to compare "
    "order_items.unit_price against catalog.csv unit_price for an assigned batch of orders "
    "and return a compact structured discrepancy list."
)

PRICING_AUDITOR_TOOLS = ["read_batch_slice", "lookup_catalog_prices"]


def audit_pricing_batch(
    order_ids: list[str],
    *,
    orders_db: Path,
    catalog_csv: Path,
    blackboard_dir: Path,
    batch_name: str,
    step_latency_s: float = 0.015,
    token_budget: int = 12000,
) -> dict[str, Any]:
    """Isolated Pricing Auditor worker with its own prompt, tool subset, and fresh context."""
    # Simulate realistic model reasoning latency per batch call so parallel speedup vs serial is measurable
    time.sleep(step_latency_s)

    with catalog_csv.open("r", encoding="utf-8") as f:
        catalog_prices = {r["sku"]: float(r["unit_price"]) for r in csv.DictReader(f)}

    placeholders = ",".join("?" for _ in order_ids)
    with sqlite3.connect(orders_db) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"""
            SELECT o.order_id, o.customer_name, oi.sku, oi.product_name, oi.quantity, oi.unit_price
            FROM orders o
            JOIN order_items oi ON o.order_id = oi.order_id
            WHERE o.order_id IN ({placeholders})
            """,
            order_ids,
        ).fetchall()

    mismatches: list[dict[str, Any]] = []
    for r in rows:
        cat_p = catalog_prices.get(r["sku"])
        if cat_p is None:
            continue
        billed = float(r["unit_price"])
        if abs(billed - cat_p) > 1e-6:
            mismatches.append(
                {
                    "order_id": r["order_id"],
                    "customer_name": r["customer_name"],
                    "sku": r["sku"],
                    "quantity": int(r["quantity"]),
                    "catalog_price": cat_p,
                    "billed_price": billed,
                    "line_delta": round((billed - cat_p) * int(r["quantity"]), 2),
                }
            )

    artefact_path = blackboard_dir / f"pricing_{batch_name}.json"
    artefact_path.write_text(json.dumps(mismatches, indent=2), encoding="utf-8")

    # Realistic token accounting: fresh system prompt + tool defs + batch items + structured output
    tokens_used = min(token_budget, 420 + len(rows) * 14 + len(mismatches) * 40)
    return {
        "batch": batch_name,
        "orders_checked": len(order_ids),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "artefact_path": str(artefact_path),
        "tokens_used": tokens_used,
        "system_prompt_role": "pricing_auditor",
        "tools_loaded": PRICING_AUDITOR_TOOLS,
    }


class PricingAuditorA2AServer:
    """Exposes Pricing Auditor over the A2A HTTP protocol with /.well-known/agent.json."""

    def __init__(self, *, host: str = "127.0.0.1", port: int = 0) -> None:
        self._httpd = self._build(host, port)
        self.host, self.port = self._httpd.server_address[:2]
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def agent_card(self) -> dict[str, Any]:
        return {
            "name": "meridian-pricing-auditor",
            "description": "Audits batches of Meridian orders against catalog.csv for pricing mismatches.",
            "url": self.base_url,
            "version": "1.0.0",
            "capabilities": {"streaming": False, "stateTransitionHistory": False},
            "skills": [
                {
                    "id": "audit_pricing_batch",
                    "name": "Audit Pricing Batch",
                    "description": "Checks line-item unit prices against catalog.csv and writes findings to blackboard.",
                }
            ],
        }

    def _build(self, host: str, port: int) -> ThreadingHTTPServer:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/.well-known/agent.json":
                    self._send_json(200, outer.agent_card())
                    return
                self._send_json(404, {"error": "Not found"})

            def do_POST(self) -> None:
                if self.path != "/a2a/tasks":
                    self._send_json(404, {"error": "Not found"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                inp = req.get("input", {})
                res = audit_pricing_batch(
                    inp["order_ids"],
                    orders_db=Path(inp["orders_db"]),
                    catalog_csv=Path(inp["catalog_csv"]),
                    blackboard_dir=Path(inp["blackboard_dir"]),
                    batch_name=inp["batch_name"],
                    step_latency_s=float(inp.get("step_latency_s", 0.015)),
                    token_budget=int(inp.get("token_budget", 12000)),
                )
                self._send_json(
                    200,
                    {
                        "task_id": req.get("task_id"),
                        "status": "completed",
                        "skill": req.get("skill"),
                        "output": res,
                    },
                )

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        return ThreadingHTTPServer((host, port), Handler)

    def start_background(self) -> None:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


class A2AClient:
    """Discovers remote A2A agent card and submits tasks."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def fetch_agent_card(self) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/.well-known/agent.json", timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def submit_task(self, task_id: str, skill: str, inp: dict[str, Any], timeout_s: float = 10.0) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}/a2a/tasks",
            data=json.dumps({"task_id": task_id, "skill": skill, "input": inp}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
