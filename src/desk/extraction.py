"""Batch structured email extraction, repair loop, and evaluation (Challenge 3)."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from desk.config import DeskConfig
from desk.llm import call_llm_structured
from desk.schemas import ORDER_REQUEST_JSON_SCHEMA, OrderRequest, validate_order_request

EXTRACTION_SYSTEM_PROMPT = (
    "You are Desk's structured order-intake parser for Meridian Supply Co.\n"
    "Extract the customer email into strict JSON matching the OrderRequest schema.\n"
    "Rules:\n"
    "- intent is the primary intent: order | status | complaint | return | other.\n"
    "- For multi-intent emails, put additional distinct intents in secondary_intents.\n"
    "- Extract every line_item with sku_or_description, positive integer quantity, and unit.\n"
    "- requested_date must be YYYY-MM-DD or null.\n"
    "- urgency must be low | normal | high | critical.\n"
    "- confidence must be between 0.0 and 1.0."
)


@dataclass(frozen=True)
class ExtractionResult:
    email_file: str
    order_request: OrderRequest | None
    attempts: int
    errors: list[str]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    raw_output: str


def extract_email_with_repair(
    email_file: str,
    email_text: str,
    *,
    config: DeskConfig | None = None,
    max_repairs: int = 2,
    transport: Callable | None = None,
) -> ExtractionResult:
    """Extract an email into OrderRequest, re-prompting up to max_repairs on validation failure."""
    cfg = config or DeskConfig.from_env()
    messages: list[dict[str, str]] = [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": f"Email file: {email_file}\n\n{email_text}"},
    ]

    total_in = 0
    total_out = 0
    total_cost = 0.0
    last_errors: list[str] = []
    last_raw = ""

    max_attempts = 1 + max_repairs
    for attempt in range(1, max_attempts + 1):
        resp = call_llm_structured(
            messages,
            schema_name="OrderRequest",
            json_schema=ORDER_REQUEST_JSON_SCHEMA,
            config=cfg,
            temperature=0.0,
            transport=transport,
        )
        total_in += resp.input_tokens
        total_out += resp.output_tokens
        total_cost += resp.estimated_cost_usd
        last_raw = resp.text

        try:
            parsed = json.loads(resp.text)
        except json.JSONDecodeError as exc:
            last_errors = [f"Invalid JSON: {exc}"]
        else:
            order_req, errors = validate_order_request(parsed)
            if order_req is not None:
                return ExtractionResult(
                    email_file=email_file,
                    order_request=order_req,
                    attempts=attempt,
                    errors=[],
                    input_tokens=total_in,
                    output_tokens=total_out,
                    cost_usd=total_cost,
                    raw_output=last_raw,
                )
            last_errors = errors

        if attempt < max_attempts:
            messages.append({"role": "assistant", "content": resp.text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous JSON output failed schema validation with these error(s):\n"
                        + "\n".join(f"- {e}" for e in last_errors)
                        + "\nFix every error and return valid JSON matching OrderRequest."
                    ),
                }
            )

    return ExtractionResult(
        email_file=email_file,
        order_request=None,
        attempts=max_attempts,
        errors=last_errors,
        input_tokens=total_in,
        output_tokens=total_out,
        cost_usd=total_cost,
        raw_output=last_raw,
    )


def batch_extract_emails(
    emails_dir: Path,
    results_path: Path,
    needs_review_path: Path,
    *,
    config: DeskConfig | None = None,
    max_repairs: int = 2,
    transport: Callable | None = None,
) -> dict[str, Any]:
    """Batch-extract all emails in emails_dir to results.jsonl and needs_review.jsonl."""
    cfg = config or DeskConfig.from_env()
    email_files = sorted(emails_dir.glob("*.txt"))

    valid_rows: list[str] = []
    review_rows: list[str] = []
    repaired_count = 0
    total_cost = 0.0
    total_in = 0
    total_out = 0

    for path in email_files:
        text = path.read_text(encoding="utf-8")
        res = extract_email_with_repair(
            path.name,
            text,
            config=cfg,
            max_repairs=max_repairs,
            transport=transport,
        )
        total_cost += res.cost_usd
        total_in += res.input_tokens
        total_out += res.output_tokens

        if res.order_request is not None:
            if res.attempts > 1:
                repaired_count += 1
            row = {
                "email_file": res.email_file,
                "attempts": res.attempts,
                "model": cfg.model,
                "cost_usd": round(res.cost_usd, 6),
                "data": res.order_request.to_dict(),
            }
            valid_rows.append(json.dumps(row))
        else:
            row = {
                "email_file": res.email_file,
                "attempts": res.attempts,
                "model": cfg.model,
                "errors": res.errors,
                "raw_output": res.raw_output,
            }
            review_rows.append(json.dumps(row))

    results_path.write_text("\n".join(valid_rows) + ("\n" if valid_rows else ""), encoding="utf-8")
    needs_review_path.write_text("\n".join(review_rows) + ("\n" if review_rows else ""), encoding="utf-8")

    return {
        "total_emails": len(email_files),
        "validated": len(valid_rows),
        "repaired": repaired_count,
        "needs_review": len(review_rows),
        "input_tokens": total_in,
        "output_tokens": total_out,
        "total_cost_usd": round(total_cost, 6),
        "model": cfg.model,
    }


def _normalize_text(val: str | None) -> str:
    return (val or "").strip().lower()


def _items_match(pred_items: list[dict], exp_items: list[dict]) -> bool:
    if len(pred_items) != len(exp_items):
        return False
    for p, e in zip(pred_items, exp_items):
        if int(p.get("quantity", -1)) != int(e.get("quantity", -2)):
            return False
        if _normalize_text(p.get("unit")) != _normalize_text(e.get("unit")):
            return False
    return True


def audit_extracted_skus(results_path: Path, catalog_path: Path) -> dict[str, Any]:
    """Check extracted SKU-like values against catalog.csv (Challenge 3 Break-It)."""
    with catalog_path.open("r", encoding="utf-8") as f:
        valid_skus = {row["sku"].upper() for row in csv.DictReader(f)}

    sku_pattern = re.compile(r"^MS-[A-Z0-9-]+$", re.IGNORECASE)
    checked_sku_refs: list[dict[str, str]] = []
    missing_skus: list[dict[str, str]] = []

    if results_path.is_file():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            for item in rec["data"].get("line_items", []):
                ref = item["sku_or_description"].strip()
                if sku_pattern.match(ref):
                    entry = {"email_file": rec["email_file"], "sku": ref}
                    checked_sku_refs.append(entry)
                    if ref.upper() not in valid_skus:
                        missing_skus.append(entry)

    return {
        "total_sku_refs": len(checked_sku_refs),
        "nonexistent_sku_count": len(missing_skus),
        "nonexistent_skus": missing_skus,
    }


def evaluate_extraction(
    results_path: Path,
    ground_truth_path: Path,
    catalog_path: Path,
) -> dict[str, Any]:
    """Compute field-level accuracy against hand-labeled ground truth + SKU audit."""
    predictions: dict[str, dict] = {}
    if results_path.is_file():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            predictions[rec["email_file"]] = rec["data"]

    gt_entries = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    fields = ("customer", "intent", "secondary_intents", "line_items", "requested_date", "urgency")
    correct_counts = {f: 0 for f in fields}
    total = len(gt_entries)

    for entry in gt_entries:
        fname = entry["email_file"]
        exp = entry["expected"]
        pred = predictions.get(fname)
        if not pred:
            continue

        if _normalize_text(pred.get("customer")) == _normalize_text(exp.get("customer")):
            correct_counts["customer"] += 1
        if _normalize_text(pred.get("intent")) == _normalize_text(exp.get("intent")):
            correct_counts["intent"] += 1
        if sorted(pred.get("secondary_intents", [])) == sorted(exp.get("secondary_intents", [])):
            correct_counts["secondary_intents"] += 1
        if _items_match(pred.get("line_items", []), exp.get("line_items", [])):
            correct_counts["line_items"] += 1
        if pred.get("requested_date") == exp.get("requested_date"):
            correct_counts["requested_date"] += 1
        if _normalize_text(pred.get("urgency")) == _normalize_text(exp.get("urgency")):
            correct_counts["urgency"] += 1

    per_field_accuracy = {
        f: round(correct_counts[f] / total, 4) if total else 0.0 for f in fields
    }
    overall_acc = round(sum(correct_counts.values()) / (total * len(fields)), 4) if total else 0.0

    sku_audit = audit_extracted_skus(results_path, catalog_path)
    return {
        "evaluated_emails": total,
        "field_accuracy": per_field_accuracy,
        "overall_field_accuracy": overall_acc,
        "sku_audit": sku_audit,
    }
