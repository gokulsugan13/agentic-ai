"""OrderRequest schema, JSON Schema definition, and strict validator (Challenge 3)."""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field
from typing import Any

INTENTS = ("order", "status", "complaint", "return", "other")
URGENCIES = ("low", "normal", "high", "critical")

ORDER_REQUEST_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "customer",
        "intent",
        "secondary_intents",
        "line_items",
        "requested_date",
        "urgency",
        "confidence",
    ],
    "properties": {
        "customer": {"type": "string", "minLength": 1},
        "intent": {"type": "string", "enum": list(INTENTS)},
        "secondary_intents": {
            "type": "array",
            "items": {"type": "string", "enum": list(INTENTS)},
            "description": "Additional intents present in multi-intent emails beyond the primary intent.",
        },
        "line_items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["sku_or_description", "quantity", "unit"],
                "properties": {
                    "sku_or_description": {"type": "string", "minLength": 1},
                    "quantity": {"type": "integer", "minimum": 1},
                    "unit": {"type": "string", "minLength": 1},
                },
            },
        },
        "requested_date": {
            "type": ["string", "null"],
            "description": "ISO YYYY-MM-DD date if mentioned, otherwise null.",
        },
        "urgency": {"type": "string", "enum": list(URGENCIES)},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
}


@dataclass(frozen=True)
class LineItem:
    sku_or_description: str
    quantity: int
    unit: str


@dataclass(frozen=True)
class OrderRequest:
    customer: str
    intent: str
    secondary_intents: list[str] = field(default_factory=list)
    line_items: list[LineItem] = field(default_factory=list)
    requested_date: str | None = None
    urgency: str = "normal"
    confidence: float = 0.9

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_order_request(data: Any) -> tuple[OrderRequest | None, list[str]]:
    """Validate raw parsed JSON against the OrderRequest schema.

    Returns (OrderRequest, []) on success, or (None, [error_messages]) on failure.
    """
    errors: list[str] = []
    if not isinstance(data, dict):
        return None, [f"Root payload must be a JSON object, got {type(data).__name__}."]

    required = set(ORDER_REQUEST_JSON_SCHEMA["required"])
    missing = sorted(required - set(data.keys()))
    if missing:
        errors.append(f"Missing required field(s): {', '.join(missing)}.")
    extra = sorted(set(data.keys()) - required)
    if extra:
        errors.append(f"Unexpected field(s): {', '.join(extra)}.")

    customer = data.get("customer")
    if not isinstance(customer, str) or not customer.strip():
        errors.append("Field 'customer' must be a non-empty string.")

    intent = data.get("intent")
    if intent not in INTENTS:
        errors.append(f"Field 'intent' must be one of {INTENTS}, got {intent!r}.")

    sec = data.get("secondary_intents")
    if not isinstance(sec, list):
        errors.append("Field 'secondary_intents' must be a list of intent strings.")
        sec_clean: list[str] = []
    else:
        sec_clean = []
        for idx, item in enumerate(sec):
            if item not in INTENTS:
                errors.append(f"secondary_intents[{idx}] must be one of {INTENTS}, got {item!r}.")
            elif item == intent:
                errors.append(f"secondary_intents[{idx}] duplicates primary intent {intent!r}.")
            else:
                sec_clean.append(item)

    raw_items = data.get("line_items")
    items_clean: list[LineItem] = []
    if not isinstance(raw_items, list):
        errors.append("Field 'line_items' must be a list.")
    else:
        for idx, raw_item in enumerate(raw_items):
            if not isinstance(raw_item, dict):
                errors.append(f"line_items[{idx}] must be an object.")
                continue
            item_req = {"sku_or_description", "quantity", "unit"}
            item_missing = sorted(item_req - set(raw_item.keys()))
            if item_missing:
                errors.append(f"line_items[{idx}] missing field(s): {', '.join(item_missing)}.")
                continue
            desc = raw_item.get("sku_or_description")
            qty = raw_item.get("quantity")
            unit = raw_item.get("unit")
            if not isinstance(desc, str) or not desc.strip():
                errors.append(f"line_items[{idx}].sku_or_description must be a non-empty string.")
            if isinstance(qty, bool) or not isinstance(qty, int) or qty < 1:
                errors.append(f"line_items[{idx}].quantity must be a positive integer, got {qty!r}.")
            if not isinstance(unit, str) or not unit.strip():
                errors.append(f"line_items[{idx}].unit must be a non-empty string.")
            if not errors:
                items_clean.append(LineItem(sku_or_description=desc.strip(), quantity=qty, unit=unit.strip()))

    req_date = data.get("requested_date")
    if req_date is not None:
        if not isinstance(req_date, str):
            errors.append("Field 'requested_date' must be YYYY-MM-DD string or null.")
        else:
            try:
                dt.date.fromisoformat(req_date)
            except ValueError:
                errors.append(f"Field 'requested_date' must be valid ISO YYYY-MM-DD, got {req_date!r}.")

    urgency = data.get("urgency")
    if urgency not in URGENCIES:
        errors.append(f"Field 'urgency' must be one of {URGENCIES}, got {urgency!r}.")

    conf = data.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0):
        errors.append(f"Field 'confidence' must be a float between 0.0 and 1.0, got {conf!r}.")

    if errors:
        return None, errors

    return (
        OrderRequest(
            customer=customer.strip(),
            intent=intent,
            secondary_intents=sec_clean,
            line_items=items_clean,
            requested_date=req_date,
            urgency=urgency,
            confidence=round(float(conf), 4),
        ),
        [],
    )
