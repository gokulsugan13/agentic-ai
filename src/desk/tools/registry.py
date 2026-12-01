"""Business tools registry with JSON-schema validation and call logging (Challenge 6)."""

from __future__ import annotations

import csv
import datetime as dt
import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from desk.config import DeskConfig
from desk.rag.advanced import DEFAULT_ADVANCED_DB, AdvancedRAGStore
from desk.tools.safe_eval import UnsafeExpressionError, safe_calculate

ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_ORDERS_DB = ROOT / "data" / "orders.db"
DEFAULT_CATALOG_CSV = ROOT / "data" / "catalog.csv"
DEFAULT_POLICIES_DIR = ROOT / "data" / "policies"
REFERENCE_DATE = dt.date(2026, 12, 1)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]
    read_only: bool = True

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class ToolCallRecord:
    tool: str
    arguments: dict[str, Any]
    ok: bool
    result: dict[str, Any]
    duration_ms: float


def validate_tool_args(schema: dict[str, Any], args: Any) -> list[str]:
    """Validate tool call arguments against a JSON Schema subset."""
    if not isinstance(args, dict):
        return [f"Arguments must be a JSON object, got {type(args).__name__}."]
    errors: list[str] = []
    req = schema.get("required", [])
    props = schema.get("properties", {})
    for field_name in req:
        if field_name not in args or args[field_name] is None:
            errors.append(f"Missing required parameter '{field_name}'.")
    if schema.get("additionalProperties", True) is False:
        extra = set(args.keys()) - set(props.keys())
        if extra:
            errors.append(f"Unexpected parameter(s): {', '.join(sorted(extra))}.")
    for key, val in args.items():
        if key not in props or val is None:
            continue
        expected_type = props[key].get("type")
        if expected_type == "string" and not isinstance(val, str):
            errors.append(f"Parameter '{key}' must be string.")
        elif expected_type == "integer" and (isinstance(val, bool) or not isinstance(val, int)):
            errors.append(f"Parameter '{key}' must be integer.")
        elif expected_type == "object" and not isinstance(val, dict):
            errors.append(f"Parameter '{key}' must be object.")
        elif expected_type == "array" and not isinstance(val, list):
            errors.append(f"Parameter '{key}' must be array.")
    return errors


class ToolRegistry:
    """Manages Desk tools, argument validation, execution, and call logging."""

    def __init__(
        self,
        *,
        orders_db: Path = DEFAULT_ORDERS_DB,
        catalog_csv: Path = DEFAULT_CATALOG_CSV,
        policies_dir: Path = DEFAULT_POLICIES_DIR,
        rag_db: Path = DEFAULT_ADVANCED_DB,
        outbox_dir: Path | None = None,
        include_write_tools: bool = False,
        include_todo: bool = False,
        config: DeskConfig | None = None,
    ) -> None:
        self.orders_db = orders_db
        self.catalog_csv = catalog_csv
        self.policies_dir = policies_dir
        self.rag_db = rag_db
        self.outbox_dir = outbox_dir or (ROOT / "outbox")
        self.config = config or DeskConfig.from_env()
        self.tools: dict[str, ToolSpec] = {}
        self.call_log: list[ToolCallRecord] = []
        self.todo_items: list[str] = []
        self._register_default_tools()
        if include_write_tools:
            self.register_write_tools()
        if include_todo:
            self.register_todo_tool()

    def register(self, spec: ToolSpec) -> None:
        self.tools[spec.name] = spec

    def schemas(self) -> list[dict[str, Any]]:
        return [spec.to_openai_tool() for spec in self.tools.values()]

    def execute(self, name: str, raw_args: dict[str, Any] | str) -> dict[str, Any]:
        t0 = time.perf_counter()
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                res = {"ok": False, "error": f"Invalid JSON arguments: {exc}"}
                self.call_log.append(ToolCallRecord(name, {"raw": raw_args}, False, res, (time.perf_counter() - t0) * 1000))
                return res
        else:
            args = raw_args

        spec = self.tools.get(name)
        if spec is None:
            res = {"ok": False, "error": f"Unknown tool '{name}'."}
            self.call_log.append(ToolCallRecord(name, args if isinstance(args, dict) else {}, False, res, (time.perf_counter() - t0) * 1000))
            return res

        val_errors = validate_tool_args(spec.parameters, args)
        if val_errors:
            res = {"ok": False, "error": "; ".join(val_errors)}
            self.call_log.append(ToolCallRecord(name, args if isinstance(args, dict) else {}, False, res, (time.perf_counter() - t0) * 1000))
            return res

        try:
            payload = spec.handler(args)
            ok = bool(payload.get("ok", True))
            self.call_log.append(ToolCallRecord(name, args, ok, payload, (time.perf_counter() - t0) * 1000))
            return payload
        except Exception as exc:
            res = {"ok": False, "error": f"Tool execution error: {exc}"}
            self.call_log.append(ToolCallRecord(name, args, False, res, (time.perf_counter() - t0) * 1000))
            return res

    def _ensure_rag_ingested(self) -> AdvancedRAGStore:
        store = AdvancedRAGStore(self.rag_db)
        if store.count() == 0 and self.policies_dir.is_dir():
            store.ingest(self.policies_dir, config=self.config)
        return store

    def _load_catalog(self) -> list[dict[str, str]]:
        with self.catalog_csv.open("r", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def _register_default_tools(self) -> None:
        self.register(
            ToolSpec(
                name="get_order",
                description=(
                    "Look up a single Meridian Supply Co. order by exact order ID (e.g. 'MS-10422'). "
                    "Returns customer, status, dates, carrier, total, notes, and all line items. "
                    "Use this whenever the user asks about a specific order ID."
                ),
                parameters={
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["order_id"],
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "Exact order ID in MS-NNNNN format (e.g. 'MS-10422').",
                        }
                    },
                },
                handler=self._handle_get_order,
                read_only=True,
            )
        )

        self.register(
            ToolSpec(
                name="search_orders",
                description=(
                    "Search orders in orders.db by customer name, status ('delayed', 'shipped', 'processing', 'delivered', 'cancelled'), "
                    "and/or minimum calendar days past promised_date. Use this to find all delayed orders for a customer."
                ),
                parameters={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "customer": {"type": "string", "description": "Substring of customer name, e.g. 'Apex Industries'."},
                        "status": {"type": "string", "description": "Order status filter, e.g. 'delayed'."},
                        "min_days_delayed": {"type": "integer", "description": "Minimum days past promised_date."},
                    },
                },
                handler=self._handle_search_orders,
                read_only=True,
            )
        )

        self.register(
            ToolSpec(
                name="search_catalog",
                description=(
                    "Search Meridian's product catalog (catalog.csv) by keyword query (SKU, product name, or specs) "
                    "and optional filters (category, in_stock_only, max_price)."
                ),
                parameters={
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["query"],
                    "properties": {
                        "query": {"type": "string", "description": "Search text such as '2-inch brass valve' or 'MS-VLV-0200'."},
                        "filters": {
                            "type": "object",
                            "description": "Optional filters: category (str), in_stock_only (bool), max_price (number).",
                        },
                    },
                },
                handler=self._handle_search_catalog,
                read_only=True,
            )
        )

        self.register(
            ToolSpec(
                name="check_stock",
                description=(
                    "Check live warehouse inventory count and unit price for an exact catalog SKU (e.g. 'MS-VLV-0200'). "
                    "Returns sku, name, stock quantity, in_stock boolean, and unit_price."
                ),
                parameters={
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["sku"],
                    "properties": {
                        "sku": {"type": "string", "description": "Exact catalog SKU such as 'MS-VLV-0200'."}
                    },
                },
                handler=self._handle_check_stock,
                read_only=True,
            )
        )

        self.register(
            ToolSpec(
                name="calculate",
                description=(
                    "Evaluate an exact arithmetic expression safely (supports +, -, *, /, //, %, **, round, min, max, abs). "
                    "ALWAYS use this tool for prices, bulk discounts, totals, and refund amounts instead of mental math."
                ),
                parameters={
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["expression"],
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Arithmetic expression, e.g. '340 * 1875 * (1 - 0.12)'.",
                        }
                    },
                },
                handler=self._handle_calculate,
                read_only=True,
            )
        )

        self.register(
            ToolSpec(
                name="search_policies",
                description=(
                    "Search Meridian Supply Co.'s official policy markdown documents using hybrid RAG (BM25 + dense + reranking + effective date). "
                    "Use this for returns, warranty, bulk discount tiers, shipping SLAs, Clause 4.2 delay compensation, and approval limits."
                ),
                parameters={
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["query"],
                    "properties": {
                        "query": {"type": "string", "description": "Policy question or topic to retrieve."}
                    },
                },
                handler=self._handle_search_policies,
                read_only=True,
            )
        )

    def _handle_get_order(self, args: dict[str, Any]) -> dict[str, Any]:
        order_id = args["order_id"].strip().upper()
        with sqlite3.connect(self.orders_db) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
            if row is None:
                return {"ok": False, "error": f"Order '{order_id}' was not found in orders.db."}
            items = conn.execute(
                "SELECT sku, product_name, quantity, unit_price, line_total FROM order_items WHERE order_id = ?",
                (order_id,),
            ).fetchall()
        order_dict = dict(row)
        order_dict["line_items"] = [dict(i) for i in items]
        return {"ok": True, "order": order_dict}

    def _handle_search_orders(self, args: dict[str, Any]) -> dict[str, Any]:
        customer = (args.get("customer") or "").strip()
        status = (args.get("status") or "").strip().lower()
        min_delay = args.get("min_days_delayed")

        sql = "SELECT order_id, customer_name, status, order_date, promised_date, carrier, total, notes FROM orders WHERE 1=1"
        params: list[Any] = []
        if customer:
            sql += " AND LOWER(customer_name) LIKE ?"
            params.append(f"%{customer.lower()}%")
        if status:
            sql += " AND LOWER(status) = ?"
            params.append(status)
        sql += " ORDER BY order_date ASC LIMIT 50"

        with sqlite3.connect(self.orders_db) as conn:
            conn.row_factory = sqlite3.Row
            rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
            results: list[dict[str, Any]] = []
            for r in rows:
                promised = dt.date.fromisoformat(r["promised_date"])
                days_delayed = (REFERENCE_DATE - promised).days if r["status"] == "delayed" else 0
                if min_delay is not None and days_delayed <= int(min_delay):
                    continue
                items = [
                    dict(i)
                    for i in conn.execute(
                        "SELECT sku, product_name, quantity, unit_price, line_total FROM order_items WHERE order_id = ?",
                        (r["order_id"],),
                    ).fetchall()
                ]
                r["days_delayed"] = days_delayed
                r["line_items"] = items
                results.append(r)

        return {"ok": True, "count": len(results), "orders": results}

    def _handle_search_catalog(self, args: dict[str, Any]) -> dict[str, Any]:
        query = args["query"].strip().lower()
        filters = args.get("filters") or {}
        q_terms = [t for t in query.replace("-", " ").split() if len(t) >= 2]
        matches: list[tuple[int, dict[str, Any]]] = []
        for row in self._load_catalog():
            if filters.get("category") and row["category"].lower() != str(filters["category"]).lower():
                continue
            stock = int(row["stock"])
            price = float(row["unit_price"])
            if filters.get("in_stock_only") and stock <= 0:
                continue
            if filters.get("max_price") is not None and price > float(filters["max_price"]):
                continue
            blob = f"{row['sku']} {row['name']} {row['category']} {row['specs']}".lower()
            score = 10 if query in blob else sum(1 for t in q_terms if t in blob)
            if score > 0:
                matches.append(
                    (
                        score,
                        {
                            "sku": row["sku"],
                            "name": row["name"],
                            "category": row["category"],
                            "unit_price": price,
                            "stock": stock,
                            "specs": row["specs"],
                        },
                    )
                )
        matches.sort(key=lambda x: x[0], reverse=True)
        return {"ok": True, "count": len(matches[:10]), "products": [m[1] for m in matches[:10]]}

    def _handle_check_stock(self, args: dict[str, Any]) -> dict[str, Any]:
        sku = args["sku"].strip().upper()
        for row in self._load_catalog():
            if row["sku"].upper() == sku:
                stock = int(row["stock"])
                return {
                    "ok": True,
                    "sku": row["sku"],
                    "name": row["name"],
                    "unit_price": float(row["unit_price"]),
                    "stock": stock,
                    "in_stock": stock > 0,
                }
        return {"ok": False, "error": f"SKU '{sku}' not found in catalog.csv."}

    def _handle_calculate(self, args: dict[str, Any]) -> dict[str, Any]:
        expr = args["expression"]
        try:
            val = safe_calculate(expr)
        except UnsafeExpressionError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "expression": expr, "result": val}

    def _handle_search_policies(self, args: dict[str, Any]) -> dict[str, Any]:
        store = self._ensure_rag_ingested()
        hits = store.search(args["query"], k=4, config=self.config)
        return {
            "ok": True,
            "chunks": [
                {
                    "chunk_id": h.chunk.chunk_id,
                    "effective_date": h.chunk.metadata.get("effective_date"),
                    "score": round(h.score, 4),
                    "text": h.chunk.text,
                }
                for h in hits
            ],
        }

    def register_write_tools(self) -> None:
        self.register(
            ToolSpec(
                name="draft_email",
                description=(
                    "Save a customer email draft into the local outbox/ folder without sending anything. "
                    "Use this after verifying order details, inventory, and policy clauses."
                ),
                parameters={
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["to", "subject", "body"],
                    "properties": {
                        "to": {"type": "string", "description": "Recipient email address."},
                        "subject": {"type": "string", "description": "Email subject line."},
                        "body": {"type": "string", "description": "Full email body text."},
                    },
                },
                handler=self._handle_draft_email,
                read_only=False,
            )
        )

    def register_todo_tool(self) -> None:
        self.register(
            ToolSpec(
                name="todo_list",
                description="Write or update a structured step-by-step plan before executing multi-step tasks.",
                parameters={
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["items"],
                    "properties": {
                        "items": {"type": "array", "items": {"type": "string"}, "description": "Ordered plan steps."}
                    },
                },
                handler=self._handle_todo_list,
                read_only=True,
            )
        )

    def _handle_draft_email(self, args: dict[str, Any]) -> dict[str, Any]:
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        slug = "".join(c if c.isalnum() else "_" for c in args["subject"].lower())[:40].strip("_") or "draft"
        ts = int(time.time() * 1000)
        path = self.outbox_dir / f"{ts}_{slug}.md"
        content = f"To: {args['to']}\nSubject: {args['subject']}\n\n{args['body']}\n"
        path.write_text(content, encoding="utf-8")
        return {"ok": True, "path": str(path), "bytes": len(content.encode("utf-8")), "sent": False}

    def _handle_todo_list(self, args: dict[str, Any]) -> dict[str, Any]:
        items = args.get("items") or []
        if not isinstance(items, list):
            return {"ok": False, "error": "items must be a list of strings."}
        self.todo_items = [str(x) for x in items]
        return {"ok": True, "count": len(self.todo_items), "items": self.todo_items}
