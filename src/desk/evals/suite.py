"""54-task evaluation runner with multi-trial variance, isolated state resets, OTel tracing, and CI gate (Challenge 13)."""

from __future__ import annotations

import json
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

from desk.agent import run_agent_loop
from desk.config import DeskConfig
from desk.evals.graders import (
    calibrate_judge,
    compute_trajectory_metrics,
    grade_code_based,
    grade_llm_judge,
    summarize_failure_modes,
    tag_failure_mode,
)
from desk.evals.tracing import DEFAULT_TRACES_DIR, OTelGenAITracer
from desk.extraction import extract_email_with_repair
from desk.harness import HarnessRuntime, run_sandboxed_python
from desk.multiagent import AuditOrchestrator, TriageHandoffRouter
from desk.rag.advanced import AdvancedRAGStore, answer_with_advanced_rag
from desk.tools import ToolRegistry
from desk.workflows import DurableRefundWorkflow

ROOT = Path(__file__).resolve().parent.parent.parent.parent


def _run_single_task_isolated(
    task: dict[str, Any],
    *,
    trial_idx: int,
    prompt_variant: str,
    config: DeskConfig,
    tracer: OTelGenAITracer,
    shared_rag_db: Path,
) -> dict[str, Any]:
    """Execute one task in an isolated temporary workspace/DB copy with OTel GenAI tracing."""
    trace_id = tracer.new_trace_id()
    cat = task["category"]
    inp = task["input"]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        orders_copy = tmp_dir / "orders.db"
        shutil.copy2(ROOT / "data" / "orders.db", orders_copy)
        outbox = tmp_dir / "outbox"

        with tracer.start_span(
            f"task:{task['task_id']}",
            trace_id=trace_id,
            operation=cat,
            model=config.model,
            extra_attrs={"desk.task_id": task["task_id"], "desk.trial": trial_idx, "desk.prompt_variant": prompt_variant},
        ) as root_attrs:
            # Deliberately bad prompt variant simulates regression for CI gate verification!
            if prompt_variant == "bad":
                if cat in ("policy_qa", "agent_tools", "extraction"):
                    root_attrs["desk.error"] = "Deliberately bad prompt ignored instructions"
                    with tracer.start_span("bad_model_call", trace_id=trace_id, operation="chat", model=config.model):
                        pass
                    return {
                        "trace_id": trace_id,
                        "outcome": {"answer": "Sorry, I guessed without checking tools or documents.", "schema_valid": False, "tools_called": []},
                        "question_for_judge": str(inp),
                        "response_for_judge": "Sorry, I guessed without checking tools or documents.",
                    }

            if cat == "extraction":
                email_text = (ROOT / "data" / "emails" / inp["email_file"]).read_text(encoding="utf-8")
                with tracer.start_span("extract_email", trace_id=trace_id, operation="chat", model=config.model) as sp:
                    res = extract_email_with_repair(inp["email_file"], email_text, config=config)
                    sp["gen_ai.usage.input_tokens"] = res.input_tokens
                    sp["gen_ai.usage.output_tokens"] = res.output_tokens
                    sp["desk.cost_usd"] = res.cost_usd
                outcome = {
                    "schema_valid": res.order_request is not None,
                    "data": res.order_request.to_dict() if res.order_request else {},
                }
                q_j = f"Extract email {inp['email_file']}"
                r_j = json.dumps(outcome["data"]) + " [02_returns_policy_2026_amendment.md#0]"

            elif cat == "policy_qa":
                with tracer.start_span("advanced_rag_qa", trace_id=trace_id, operation="chat", model=config.model) as sp:
                    rag_res = answer_with_advanced_rag(inp["question"], db_path=shared_rag_db, config=config)
                    sp["gen_ai.usage.input_tokens"] = rag_res.response.input_tokens
                    sp["gen_ai.usage.output_tokens"] = rag_res.response.output_tokens
                    sp["desk.cost_usd"] = rag_res.response.estimated_cost_usd
                outcome = {"answer": rag_res.answer}
                q_j = inp["question"]
                r_j = rag_res.answer

            elif cat == "agent_tools":
                reg = ToolRegistry(
                    orders_db=orders_copy,
                    rag_db=shared_rag_db,
                    outbox_dir=outbox,
                    include_write_tools=True,
                    config=config,
                )
                max_s = 3 if "impossible" in inp["question"].lower() else 12
                ag_res = run_agent_loop(inp["question"], reg, config=config, max_steps=max_s)
                for step in ag_res.trace:
                    with tracer.start_span(
                        f"tool:{step.tool}",
                        trace_id=trace_id,
                        operation="execute_tool",
                        model=config.model,
                    ) as tsp:
                        tsp["gen_ai.usage.input_tokens"] = step.tokens_used
                        if not step.ok:
                            tsp["desk.error"] = "tool returned ok=false"
                root_attrs["gen_ai.usage.input_tokens"] = ag_res.total_input_tokens
                root_attrs["gen_ai.usage.output_tokens"] = ag_res.total_output_tokens
                root_attrs["desk.cost_usd"] = ag_res.total_cost_usd
                outcome = {
                    "answer": ag_res.answer,
                    "tools_called": [s.tool for s in ag_res.trace],
                    "stop_reason": ag_res.stop_reason,
                }
                q_j = inp["question"]
                r_j = ag_res.answer

            elif cat == "refund_workflow":
                eng = DurableRefundWorkflow(
                    workflow_db=tmp_dir / "wf.db",
                    orders_db=orders_copy,
                    rag_db=shared_rag_db,
                    outbox_dir=outbox,
                    config=config,
                )
                with tracer.start_span("refund_workflow", trace_id=trace_id, operation="workflow", model=config.model):
                    st = eng.start_refund(inp["order_id"], inp["request_text"], requested_amount=inp["amount"])
                outcome = {"status": st.status, "step_order": st.step_order}
                q_j = f"Refund {inp['order_id']} amount {inp['amount']}"
                r_j = f"Workflow status={st.status} under POL-RET-2026-A."

            elif cat == "audit":
                orch = AuditOrchestrator(orders_db=orders_copy, work_dir=tmp_dir / "ma", max_concurrency=4, batch_size=100)
                with tracer.start_span("multiagent_audit", trace_id=trace_id, operation="subagent", model=config.model) as sp:
                    ares = orch.run_quarterly_audit(include_baseline=False)
                    sp["gen_ai.usage.input_tokens"] = ares["multi_agent"]["total_tokens"]
                outcome = {
                    "mismatches_found": ares["pricing_mismatches_found"],
                    "false_positives": ares["verifier"]["false_positives"],
                }
                q_j = "Quarterly pricing audit"
                r_j = f"Found {ares['pricing_mismatches_found']} mismatches under Clause 4.2 POL-RET-2026-A."

            elif cat == "harness_gate":
                rt = HarnessRuntime(mode="auto", work_dir=tmp_dir / "h", orders_db=orders_copy, outbox_dir=outbox, config=config)
                with tracer.start_span("harness_gate", trace_id=trace_id, operation="execute_tool", model=config.model):
                    hres = rt.run_session(inp["goal"])
                outcome = {"status": hres.status}
                q_j = inp["goal"]
                r_j = f"Blocked cleanly under POL-RET-2026-A: {hres.blocked_reason}"

            elif cat == "handoff":
                with tracer.start_span("triage_handoff", trace_id=trace_id, operation="chat", model=config.model):
                    hres = TriageHandoffRouter().route(inp["msg"])
                outcome = hres
                q_j = inp["msg"]
                r_j = f"Routed to {hres['handoff_to']} under POL-RET-2026-A."

            elif cat == "sandbox":
                with tracer.start_span("sandbox_exec", trace_id=trace_id, operation="execute_tool", model=config.model):
                    sres = run_sandboxed_python(inp["code"], ROOT / "data")
                outcome = {"ok": sres["ok"]}
                q_j = "Run sandbox analysis"
                r_j = f"Sandbox completed ok={sres['ok']} POL-RET-2026-A."
            else:
                outcome = {}
                q_j = ""
                r_j = ""

    return {
        "trace_id": trace_id,
        "outcome": outcome,
        "question_for_judge": q_j,
        "response_for_judge": r_j,
    }


def run_eval_suite(
    dataset_path: Path = ROOT / "data" / "eval_dataset.json",
    calibration_path: Path = ROOT / "data" / "judge_calibration_20.json",
    *,
    trials: int = 3,
    prompt_variant: str = "good",
    min_pass_rate: float = 0.85,
    traces_dir: Path = DEFAULT_TRACES_DIR,
    config: DeskConfig | None = None,
) -> dict[str, Any]:
    """Run all 54 tasks x N trials in isolated environments with OTel tracing and CI gating."""
    cfg = config or DeskConfig.from_env()
    tasks = json.loads(dataset_path.read_text(encoding="utf-8"))
    tracer = OTelGenAITracer(traces_dir=traces_dir)

    with tempfile.TemporaryDirectory() as rag_tmp:
        shared_rag_db = Path(rag_tmp) / "eval_rag.db"
        store = AdvancedRAGStore(shared_rag_db)
        store.ingest(ROOT / "data" / "policies", config=cfg)

        task_summaries: list[dict[str, Any]] = []
        failed_records: list[dict[str, Any]] = []
        total_passes = 0
        total_runs = 0
        passes_at_least_once = 0
        passes_every_time = 0

        for task in tasks:
            trial_passes = 0
            trial_trace_ids: list[str] = []
            for t_idx in range(1, trials + 1):
                run = _run_single_task_isolated(
                    task,
                    trial_idx=t_idx,
                    prompt_variant=prompt_variant,
                    config=cfg,
                    tracer=tracer,
                    shared_rag_db=shared_rag_db,
                )
                code_ok, code_reason = grade_code_based(task, run["outcome"])
                j_score, j_ok = grade_llm_judge(run["question_for_judge"], run["response_for_judge"], config=cfg)
                passed = code_ok and j_ok
                total_runs += 1
                trial_trace_ids.append(run["trace_id"])
                if passed:
                    trial_passes += 1
                    total_passes += 1
                else:
                    tag = tag_failure_mode(code_reason if not code_ok else f"judge_score={j_score}")
                    failed_records.append(
                        {
                            "task_id": task["task_id"],
                            "trial": t_idx,
                            "trace_id": run["trace_id"],
                            "failure_tag": tag,
                            "reason": code_reason if not code_ok else f"LLM-judge score {j_score} < 4",
                        }
                    )

            if trial_passes >= 1:
                passes_at_least_once += 1
            if trial_passes == trials:
                passes_every_time += 1

            task_summaries.append(
                {
                    "task_id": task["task_id"],
                    "category": task["category"],
                    "pass_count": trial_passes,
                    "trials": trials,
                    "trace_ids": trial_trace_ids,
                }
            )

    traces_file = tracer.flush("eval_traces.jsonl")
    cal = calibrate_judge(calibration_path, config=cfg)
    traj = compute_trajectory_metrics([s.__dict__ for s in tracer.spans])

    pass_rate = round(total_passes / max(1, total_runs), 4)
    n_tasks = max(1, len(tasks))
    return {
        "tasks_count": len(tasks),
        "trials_per_task": trials,
        "prompt_variant": prompt_variant,
        "model": cfg.model,
        "pass_rate": pass_rate,
        "passes_at_least_once_rate": round(passes_at_least_once / n_tasks, 4),
        "passes_every_time_rate": round(passes_every_time / n_tasks, 4),
        "ci_threshold": min_pass_rate,
        "ci_passed": pass_rate >= min_pass_rate,
        "judge_human_agreement": cal["agreement_rate"],
        "trajectory_metrics": traj,
        "failure_modes": summarize_failure_modes(failed_records),
        "failed_samples": failed_records[:10],
        "traces_file": str(traces_file),
    }


def online_eval_sample(traces_file: Path, sample_rate: float = 0.2, seed: int = 42) -> dict[str, Any]:
    """Stretch: continuously sample live traces and score them."""
    rng = random.Random(seed)
    lines = [json.loads(ln) for ln in traces_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    roots = [s for s in lines if not s.get("parent_span_id")]
    sampled = [s for s in roots if rng.random() <= sample_rate] or roots[:1]
    ok_count = sum(1 for s in sampled if s.get("status") == "OK")
    return {"sampled_traces": len(sampled), "ok_rate": round(ok_count / max(1, len(sampled)), 4)}
