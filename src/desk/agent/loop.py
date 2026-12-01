"""Pure-Python ReAct agent loop from scratch (Challenge 7 — no frameworks)."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

from desk.config import DeskConfig
from desk.llm import call_llm_with_tools
from desk.tools import ToolRegistry

AGENT_SYSTEM_PROMPT = (
    "You are Desk, Meridian Supply Co.'s autonomous customer-operations agent.\n"
    "Think step by step, call tools to look up orders, inventory, calculations, and policies, "
    "and use draft_email to save drafts to outbox/ when asked to draft an email.\n"
    "When retrieval (search_policies) is needed, decide what queries to run and refine if necessary."
)


@dataclass(frozen=True)
class AgentTraceStep:
    step: int
    tool: str
    arguments: dict[str, Any]
    result_size: int
    ok: bool
    tokens_used: int
    duration_ms: float


@dataclass(frozen=True)
class AgentResult:
    answer: str
    stop_reason: str
    steps_taken: int
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    elapsed_ms: float
    trace: list[AgentTraceStep]

    def format_trace(self) -> str:
        lines = [
            f"=== Agent Trace (stop_reason={self.stop_reason}, steps={self.steps_taken}, "
            f"tokens={self.total_input_tokens + self.total_output_tokens}, elapsed={self.elapsed_ms:.0f}ms) ==="
        ]
        for s in self.trace:
            lines.append(
                f"Step {s.step}: {s.tool}({json.dumps(s.arguments)}) -> "
                f"ok={s.ok}, result_size={s.result_size}B, tokens={s.tokens_used}, {s.duration_ms:.1f}ms"
            )
        return "\n".join(lines)


def run_agent_loop(
    goal: str,
    registry: ToolRegistry,
    *,
    config: DeskConfig | None = None,
    system_prompt: str = AGENT_SYSTEM_PROMPT,
    max_steps: int = 12,
    token_budget: int = 30000,
    cost_budget_usd: float = 1.0,
    timeout_seconds: float = 60.0,
    max_identical_calls: int = 2,
    tool_transport: Callable | None = None,
) -> AgentResult:
    """Run a custom ReAct agent loop with strict stop conditions and per-step tracing."""
    cfg = config or DeskConfig.from_env()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": goal},
    ]
    schemas = registry.schemas()
    trace: list[AgentTraceStep] = []
    seen_calls: Counter[tuple[str, str]] = Counter()
    t_start = time.perf_counter()

    total_in = 0
    total_out = 0
    total_cost = 0.0
    steps = 0

    def _finish(answer: str, stop_reason: str) -> AgentResult:
        return AgentResult(
            answer=answer,
            stop_reason=stop_reason,
            steps_taken=steps,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_cost_usd=round(total_cost, 6),
            elapsed_ms=(time.perf_counter() - t_start) * 1000.0,
            trace=trace,
        )

    while True:
        elapsed = time.perf_counter() - t_start
        if elapsed >= timeout_seconds:
            return _finish(
                f"Stopped on wall-clock timeout ({timeout_seconds:.1f}s) after {steps} step(s). "
                f"Completed tools: {[s.tool for s in trace]}.",
                "timeout",
            )
        if steps >= max_steps:
            return _finish(
                f"Stopped on max_steps budget ({max_steps}). Completed {len(trace)} tool call(s): "
                f"{[s.tool for s in trace]}.",
                "max_steps",
            )
        if (total_in + total_out) >= token_budget:
            return _finish(
                f"Stopped on token_budget ({token_budget}) after {steps} step(s). "
                f"Completed tools: {[s.tool for s in trace]}.",
                "token_budget",
            )
        if total_cost >= cost_budget_usd:
            return _finish(
                f"Stopped on cost_budget (${cost_budget_usd:.2f}) after {steps} step(s).",
                "cost_budget",
            )

        steps += 1
        turn = call_llm_with_tools(messages, schemas, config=cfg, tool_transport=tool_transport)
        step_tokens = turn.input_tokens + turn.output_tokens
        total_in += turn.input_tokens
        total_out += turn.output_tokens
        total_cost += turn.estimated_cost_usd

        if not turn.tool_calls:
            return _finish(turn.text, "completed")

        # Repeated identical call detector
        for tc in turn.tool_calls:
            sig = (tc.name, json.dumps(tc.arguments, sort_keys=True))
            seen_calls[sig] += 1
            if seen_calls[sig] >= max_identical_calls:
                return _finish(
                    f"Stopped on repeated identical tool call detector: {tc.name}({tc.arguments}) "
                    f"called {seen_calls[sig]} times.",
                    "repeated_call",
                )

        messages.append(
            {
                "role": "assistant",
                "content": turn.text,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in turn.tool_calls
                ],
            }
        )

        for tc in turn.tool_calls:
            t_tool0 = time.perf_counter()
            result = registry.execute(tc.name, tc.arguments)
            serialized = json.dumps(result)
            trace.append(
                AgentTraceStep(
                    step=steps,
                    tool=tc.name,
                    arguments=tc.arguments,
                    result_size=len(serialized.encode("utf-8")),
                    ok=bool(result.get("ok", True)),
                    tokens_used=step_tokens,
                    duration_ms=(time.perf_counter() - t_tool0) * 1000.0,
                )
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": serialized,
                }
            )
