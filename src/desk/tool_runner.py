"""Single-round tool calling runner (Challenge 6 — no frameworks)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from desk.config import DeskConfig
from desk.llm import ToolCallRequest, call_llm_with_tools
from desk.tools import ToolCallRecord, ToolRegistry

TOOL_SYSTEM_PROMPT = (
    "You are Desk, Meridian Supply Co.'s customer-operations assistant.\n"
    "Use the provided tools for live orders, catalog inventory, arithmetic calculations, "
    "and company policies. Never guess an order status or do mental math when a tool is available."
)


@dataclass(frozen=True)
class SingleRoundResult:
    answer: str
    tool_calls: list[ToolCallRecord]
    pending_tool_calls: list[ToolCallRequest]
    input_tokens: int
    output_tokens: int
    cost_usd: float


def run_single_tool_round(
    question: str,
    registry: ToolRegistry,
    *,
    config: DeskConfig | None = None,
    tool_transport: Callable | None = None,
) -> SingleRoundResult:
    """Execute at most ONE round of tool calls, then ask the model for the final answer."""
    cfg = config or DeskConfig.from_env()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": TOOL_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    schemas = registry.schemas()
    start_log_idx = len(registry.call_log)

    turn1 = call_llm_with_tools(messages, schemas, config=cfg, tool_transport=tool_transport)
    total_in = turn1.input_tokens
    total_out = turn1.output_tokens
    total_cost = turn1.estimated_cost_usd

    if not turn1.tool_calls:
        return SingleRoundResult(
            answer=turn1.text,
            tool_calls=registry.call_log[start_log_idx:],
            pending_tool_calls=[],
            input_tokens=total_in,
            output_tokens=total_out,
            cost_usd=total_cost,
        )

    messages.append(
        {
            "role": "assistant",
            "content": turn1.text,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                }
                for tc in turn1.tool_calls
            ],
        }
    )

    for tc in turn1.tool_calls:
        result = registry.execute(tc.name, tc.arguments)
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tc.id,
                "name": tc.name,
                "content": json.dumps(result),
            }
        )

    # Round 2: model must write final response (if it still wants more tools, single-round cannot satisfy it!)
    turn2 = call_llm_with_tools(messages, schemas, config=cfg, tool_transport=tool_transport)
    total_in += turn2.input_tokens
    total_out += turn2.output_tokens
    total_cost += turn2.estimated_cost_usd

    answer = turn2.text
    if not answer and turn2.tool_calls:
        needed = ", ".join(f"{tc.name}({tc.arguments})" for tc in turn2.tool_calls)
        answer = (
            "[Single-round limit reached] Model requested additional follow-up tool calls "
            f"that require a multi-step agent loop: {needed}"
        )

    return SingleRoundResult(
        answer=answer,
        tool_calls=registry.call_log[start_log_idx:],
        pending_tool_calls=turn2.tool_calls,
        input_tokens=total_in,
        output_tokens=total_out,
        cost_usd=total_cost,
    )
