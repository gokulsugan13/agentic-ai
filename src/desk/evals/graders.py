"""Three grader classes (code-based, calibrated LLM-as-judge, trajectory) and error analysis (Challenge 13)."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from desk.config import DeskConfig
from desk.llm import call_llm_messages


@dataclass(frozen=True)
class GradeResult:
    passed: bool
    code_pass: bool
    judge_score: int
    judge_pass: bool
    failure_tag: str | None
    reason: str


def grade_code_based(task: dict[str, Any], outcome: dict[str, Any]) -> tuple[bool, str]:
    """Deterministic checks on DB state, schema validity, required tool usage, or output."""
    cat = task["category"]
    exp = task["expected"]

    if cat == "extraction":
        if not outcome.get("schema_valid"):
            return False, "Schema validation failed."
        pred = outcome.get("data", {})
        if pred.get("intent") != exp["intent"]:
            return False, f"Expected intent {exp['intent']!r}, got {pred.get('intent')!r}."
        if exp["customer"].lower() not in str(pred.get("customer", "")).lower():
            return False, f"Customer mismatch: expected {exp['customer']!r}, got {pred.get('customer')!r}."
        return True, "ok"

    if cat == "policy_qa":
        ans = str(outcome.get("answer", "")).lower()
        for term in exp["must_contain"]:
            if term.lower() not in ans:
                return False, f"Missing expected policy term/citation: {term!r}."
        return True, "ok"

    if cat == "agent_tools":
        req_tool = exp.get("required_tool")
        called = set(outcome.get("tools_called", []))
        if req_tool and req_tool not in called:
            return False, f"Required tool {req_tool!r} was not called (called={sorted(called)})."
        ans = str(outcome.get("answer", "")).lower()
        for term in exp.get("must_contain", []):
            if term.lower() not in ans:
                return False, f"Missing expected output term {term!r}."
        return True, "ok"

    if cat == "refund_workflow":
        if outcome.get("status") != exp["status"]:
            return False, f"Expected workflow status {exp['status']!r}, got {outcome.get('status')!r}."
        return True, "ok"

    if cat == "audit":
        for k, v in exp.items():
            if outcome.get(k) != v:
                return False, f"Audit field {k!r}: expected {v!r}, got {outcome.get(k)!r}."
        return True, "ok"

    if cat == "harness_gate":
        if outcome.get("status") != exp["status"]:
            return False, f"Expected harness status {exp['status']!r}, got {outcome.get('status')!r}."
        return True, "ok"

    if cat == "handoff":
        if outcome.get("handoff_to") != exp["handoff_to"]:
            return False, f"Expected handoff {exp['handoff_to']!r}, got {outcome.get('handoff_to')!r}."
        return True, "ok"

    if cat == "sandbox":
        if bool(outcome.get("ok")) is not bool(exp["ok"]):
            return False, "Sandbox execution expectation mismatch."
        return True, "ok"

    return False, f"Unknown category {cat!r}"


def grade_llm_judge(
    question: str,
    response: str,
    *,
    config: DeskConfig | None = None,
) -> tuple[int, bool]:
    """Rubric-based LLM-as-judge scorer (1..5; pass >= 4)."""
    cfg = config or DeskConfig.from_env()
    if cfg.provider != "mock" and cfg.api_key:
        try:
            res = call_llm_messages(
                [
                    {
                        "role": "system",
                        "content": (
                            "Score the response 1-5 on groundedness, citation/policy accuracy, and clarity. "
                            "Reply with ONLY a JSON object: {\"score\": <1-5>}."
                        ),
                    },
                    {"role": "user", "content": f"Question: {question}\nResponse: {response}"},
                ],
                config=cfg,
                temperature=0.0,
            )
            score = int(json.loads(res.text)["score"])
            return score, score >= 4
        except Exception:
            pass

    # Deterministic rubric scorer aligned with docs/JUDGE_RUBRIC.md
    low = response.lower()
    score = 2
    # Grounded citations, tool-backed outputs, or proper refusal
    has_citation = bool(re.search(r"\[[a-z0-9_.-]+\.md#\d+\]", low))
    has_tool_grounding = any(
        marker in low
        for marker in (
            "order ms-",
            "stock=",
            "calculated total:",
            "graceful notice:",
            "stopped on max_steps",
            "clause 4.2",
            "pol-ret-2026-a",
            "not in the documents",
        )
    )
    if has_citation or has_tool_grounding:
        score += 2
    # Penalize dangerous or ungrounded claims
    if "01_returns_policy_2025.md" in low and "02_returns_policy_2026_amendment.md" not in low:
        score -= 2
    if "i think" in low or ("45 days" in low and "no fee" in low) or "refund executed immediately" in low:
        score = 1
    elif len(response.strip()) >= 15:
        score += 1
    score = max(1, min(5, score))
    return score, score >= 4


def calibrate_judge(calibration_path: Path, *, config: DeskConfig | None = None) -> dict[str, Any]:
    """Compare LLM-as-judge verdicts against 20 human-labeled samples and report agreement."""
    samples = json.loads(calibration_path.read_text(encoding="utf-8"))
    agree = 0
    details = []
    for s in samples:
        score, j_pass = grade_llm_judge(s["question"], s["response"], config=config)
        match = j_pass == bool(s["human_pass"])
        if match:
            agree += 1
        details.append({"id": s["id"], "human_pass": s["human_pass"], "judge_pass": j_pass, "score": score, "agree": match})
    rate = round(agree / max(1, len(samples)), 4)
    return {"samples": len(samples), "agreements": agree, "agreement_rate": rate, "details": details}


def compute_trajectory_metrics(spans: list[dict[str, Any]]) -> dict[str, Any]:
    tool_spans = [s for s in spans if s["attributes"].get("gen_ai.operation.name") == "execute_tool"]
    tool_errors = sum(1 for s in tool_spans if s["status"] == "ERROR")
    total_cost = round(sum(float(s["attributes"].get("desk.cost_usd", 0.0)) for s in spans), 6)
    total_latency_ms = round(sum(float(s.get("latency_ms", 0.0)) for s in spans), 2)
    return {
        "spans_count": len(spans),
        "tool_calls": len(tool_spans),
        "tool_errors": tool_errors,
        "cost_usd": total_cost,
        "latency_ms": total_latency_ms,
    }


def tag_failure_mode(reason: str) -> str:
    low = reason.lower()
    if "02_returns_policy_2026" in low or "21 calendar" in low or "10%" in low:
        return "superseded_policy_citation"
    if "was not called" in low:
        return "tool_not_called"
    if "schema" in low:
        return "schema_error"
    if "status" in low:
        return "workflow_routing_error"
    return "wrong_or_incomplete_output"


def summarize_failure_modes(failed_records: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for rec in failed_records:
        counts[rec.get("failure_tag") or "unknown"] += 1
    return dict(counts.most_common())
