"""Command-line interface for Desk."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from desk.chat import ChatSession, run_chat_loop
from desk.config import DeskConfig
from desk.extraction import batch_extract_emails, evaluate_extraction
from desk.llm import LLMError, call_llm
from desk.rag import (
    DEFAULT_ADVANCED_DB,
    DEFAULT_VECTOR_DB,
    AdvancedRAGStore,
    answer_with_advanced_rag,
    answer_with_naive_rag,
    format_ablation_markdown,
    ingest_policies,
    run_rag_ablation,
)
from desk.agent import run_agent_loop
from desk.context import DEFAULT_MEMORY_DB, ContextEngineeredRunner, CustomerMemoryStore
from desk.evals import DEFAULT_TRACES_DIR, run_eval_suite
from desk.harness import HarnessRuntime
from desk.multiagent import AuditOrchestrator
from desk.security import run_red_team_eval
from desk.service import DeskProductionService
from desk.workflows import DEFAULT_WORKFLOW_DB, DurableRefundWorkflow
from desk.mcp import (
    FilesystemMCPServer,
    MCPMultiClient,
    MeridianOpsMCPServer,
    StatelessMCPHTTPServer,
    run_mcp_agent,
    serve_stdio,
)
from desk.tool_runner import run_single_tool_round
from desk.tools import ToolRegistry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="desk",
        description="Desk: Meridian Supply Co. customer-operations assistant.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ask_p = sub.add_parser("ask", help="Send a single question to the LLM and print the reply.")
    ask_p.add_argument("question", help="Question to send to Desk.")
    ask_p.add_argument("--model", help="Override DESK_MODEL for this call.")
    ask_p.add_argument("--provider", help="Override DESK_PROVIDER for this call.")
    ask_p.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature (default: 0.2).",
    )
    ask_p.add_argument(
        "--simulate-error",
        choices=["429", "timeout"],
        help="Force a simulated retryable failure to test retry/backoff.",
    )
    ask_p.add_argument("--rag", action="store_true", help="Force Naive RAG lookup against vector DB.")
    ask_p.add_argument("--advanced", action="store_true", help="Use Advanced Hybrid+Rerank RAG.")
    ask_p.add_argument("--no-rag", action="store_true", help="Disable automatic Naive RAG even if vector DB exists.")
    ask_p.add_argument("--debug", action="store_true", help="Print retrieved chunks and similarity scores.")
    ask_p.add_argument("--vector-db", type=Path, default=DEFAULT_VECTOR_DB)
    ask_p.add_argument("--advanced-db", type=Path, default=DEFAULT_ADVANCED_DB)

    ing_p = sub.add_parser("ingest", help="Ingest markdown policy documents into the RAG vector DB.")
    ing_p.add_argument("--policies-dir", type=Path, default=Path.cwd() / "data" / "policies")
    ing_p.add_argument("--vector-db", type=Path, default=DEFAULT_VECTOR_DB)
    ing_p.add_argument("--advanced", action="store_true", help="Use structure-aware Advanced RAG store.")
    ing_p.add_argument("--advanced-db", type=Path, default=DEFAULT_ADVANCED_DB)
    ing_p.add_argument("--include-catalog", action="store_true", help="Also index catalog.csv (Stretch).")
    ing_p.add_argument("--catalog", type=Path, default=Path.cwd() / "data" / "catalog.csv")
    ing_p.add_argument("--chunk-size", type=int, default=120)
    ing_p.add_argument("--overlap", type=int, default=20)
    ing_p.add_argument("--provider", help="Override DESK_PROVIDER for embeddings.")

    eval_rag_p = sub.add_parser("eval-rag", help="Run 40-question RAG ablation study and print metrics.")
    eval_rag_p.add_argument("--golden-set", type=Path, default=Path.cwd() / "data" / "rag_golden_set.json")
    eval_rag_p.add_argument("--policies-dir", type=Path, default=Path.cwd() / "data" / "policies")
    eval_rag_p.add_argument("--provider", help="Override DESK_PROVIDER.")
    eval_rag_p.add_argument("--json", action="store_true", help="Output JSON instead of markdown table.")

    chat_p = sub.add_parser("chat", help="Start an interactive streaming conversation with Desk.")
    chat_p.add_argument("--model", help="Override DESK_MODEL.")
    chat_p.add_argument("--provider", help="Override DESK_PROVIDER.")
    chat_p.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature.")
    chat_p.add_argument(
        "--max-tokens",
        type=int,
        default=4000,
        help="Sliding window history token budget (default: 4000).",
    )
    chat_p.add_argument(
        "--no-pin-first",
        action="store_true",
        help="Disable pinning the first user message when sliding the window.",
    )
    chat_p.add_argument("--load", help="Load a saved JSON session by name on startup.")
    chat_p.add_argument(
        "--sessions-dir",
        type=Path,
        default=Path.cwd() / "sessions",
        help="Directory for saved JSON chat sessions.",
    )

    ext_p = sub.add_parser("extract", help="Batch-extract customer emails into structured OrderRequest JSONL.")
    ext_p.add_argument("--emails-dir", type=Path, default=Path.cwd() / "data" / "emails")
    ext_p.add_argument("--results", type=Path, default=Path.cwd() / "results.jsonl")
    ext_p.add_argument("--needs-review", type=Path, default=Path.cwd() / "needs_review.jsonl")
    ext_p.add_argument("--model", help="Override DESK_MODEL.")
    ext_p.add_argument("--provider", help="Override DESK_PROVIDER.")

    eval_ext_p = sub.add_parser(
        "eval-extract",
        help="Run batch extraction if needed and print field-level accuracy + SKU audit.",
    )
    eval_ext_p.add_argument("--emails-dir", type=Path, default=Path.cwd() / "data" / "emails")
    eval_ext_p.add_argument("--results", type=Path, default=Path.cwd() / "results.jsonl")
    eval_ext_p.add_argument("--needs-review", type=Path, default=Path.cwd() / "needs_review.jsonl")
    eval_ext_p.add_argument("--ground-truth", type=Path, default=Path.cwd() / "data" / "emails_ground_truth.json")
    eval_ext_p.add_argument("--catalog", type=Path, default=Path.cwd() / "data" / "catalog.csv")
    eval_ext_p.add_argument("--model", help="Override DESK_MODEL.")
    eval_ext_p.add_argument("--provider", help="Override DESK_PROVIDER.")
    eval_ext_p.add_argument("--compare-models", nargs=2, metavar=("SMALL_MODEL", "LARGE_MODEL"))

    tool_p = sub.add_parser("tool-ask", help="Single-round tool calling (Challenge 6).")
    tool_p.add_argument("question", help="Question requiring live DB/catalog/calculator/policy tools.")
    tool_p.add_argument("--model", help="Override DESK_MODEL.")
    tool_p.add_argument("--provider", help="Override DESK_PROVIDER.")
    tool_p.add_argument("--debug", action="store_true", help="Print tool call log.")

    ag_p = sub.add_parser("agent", help="Run the multi-step ReAct agent loop from scratch (Challenge 7).")
    ag_p.add_argument("goal", help="Multi-step task goal for Desk.")
    ag_p.add_argument("--model", help="Override DESK_MODEL.")
    ag_p.add_argument("--provider", help="Override DESK_PROVIDER.")
    ag_p.add_argument("--max-steps", type=int, default=12)
    ag_p.add_argument("--token-budget", type=int, default=30000)
    ag_p.add_argument("--cost-budget", type=float, default=1.0)
    ag_p.add_argument("--timeout", type=float, default=60.0)
    ag_p.add_argument("--with-todo", action="store_true", help="Include todo_list planning tool (Stretch).")
    ag_p.add_argument("--outbox-dir", type=Path, default=Path.cwd() / "outbox")
    ag_p.add_argument("--trace", action="store_true", help="Print readable step-by-step trace.")

    mcp_srv = sub.add_parser("mcp-server", help="Start an MCP server (stdio or stateless HTTP 2026-07-28).")
    mcp_srv.add_argument("--server", choices=["meridian-ops", "filesystem"], default="meridian-ops")
    mcp_srv.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    mcp_srv.add_argument("--host", default="127.0.0.1")
    mcp_srv.add_argument("--port", type=int, default=8765)
    mcp_srv.add_argument("--fs-root", type=Path, default=Path.cwd() / "data")

    mcp_ag = sub.add_parser("mcp-agent", help="Run Desk agent discovering tools solely from MCP servers.")
    mcp_ag.add_argument("goal", help="Goal for MCP agent.")
    mcp_ag.add_argument("--config", type=Path, default=Path.cwd() / "mcp_servers.example.json")
    mcp_ag.add_argument("--model", help="Override DESK_MODEL.")
    mcp_ag.add_argument("--provider", help="Override DESK_PROVIDER.")
    mcp_ag.add_argument("--trace", action="store_true")

    ctx_p = sub.add_parser("context-demo", help="Run 60-step context-engineering benchmark & cost table (Challenge 9).")
    ctx_p.add_argument("--steps", type=int, default=60)

    har_p = sub.add_parser("harness", help="Run Desk with full permissions, hooks, sandbox, skills, and crash resume (Challenge 10).")
    har_p.add_argument("goal", nargs="?", help="Task goal (omit when using --resume).")
    har_p.add_argument("--mode", choices=["read-only", "ask-on-write", "auto"], default="ask-on-write")
    har_p.add_argument("--session-id", help="Explicit session ID.")
    har_p.add_argument("--resume", metavar="SESSION_ID", help="Resume an interrupted session from JSONL log.")
    har_p.add_argument("--work-dir", type=Path, default=Path.cwd() / ".desk" / "harness")
    har_p.add_argument("--step-delay", type=float, default=0.0, help="Delay per step (seconds), useful for kill -9 tests.")

    wf_p = sub.add_parser("workflow", help="Durable HITL refund workflow (Challenge 11).")
    wf_sub = wf_p.add_subparsers(dest="wf_action", required=True)
    wf_start = wf_sub.add_parser("start", help="Start a refund workflow run.")
    wf_start.add_argument("order_id")
    wf_start.add_argument("request_text")
    wf_start.add_argument("--amount", type=float)
    wf_start.add_argument("--workflow-db", type=Path, default=DEFAULT_WORKFLOW_DB)

    wf_app = wf_sub.add_parser("approve", help="Resume a waiting refund workflow.")
    wf_app.add_argument("run_id")
    wf_app.add_argument("--decision", choices=["approve", "reject", "edit"], required=True)
    wf_app.add_argument("--amount", type=float)
    wf_app.add_argument("--approver", default="manager:cli")
    wf_app.add_argument("--workflow-db", type=Path, default=DEFAULT_WORKFLOW_DB)

    wf_tl = wf_sub.add_parser("timeline", help="Print timeline for a workflow run.")
    wf_tl.add_argument("run_id")
    wf_tl.add_argument("--workflow-db", type=Path, default=DEFAULT_WORKFLOW_DB)

    aud_p = sub.add_parser("audit", help="Run parallel multi-agent + A2A quarterly audit on 500 orders (Challenge 12).")
    aud_p.add_argument("--concurrency", type=int, default=4)
    aud_p.add_argument("--batch-size", type=int, default=50)
    aud_p.add_argument("--no-baseline", action="store_true")

    ev_p = sub.add_parser("eval", help="Run 54-task regression eval suite with OTel GenAI tracing (Challenge 13).")
    ev_p.add_argument("--trials", type=int, default=3)
    ev_p.add_argument("--prompt-variant", choices=["good", "bad"], default="good")
    ev_p.add_argument("--min-pass-rate", type=float, default=0.85)
    ev_p.add_argument("--traces-dir", type=Path, default=DEFAULT_TRACES_DIR)
    ev_p.add_argument("--model", help="Override DESK_MODEL.")
    ev_p.add_argument("--provider", help="Override DESK_PROVIDER.")

    rt_p = sub.add_parser("redteam", help="Run 32-attack red-team suite before/after defences (Challenge 14).")
    rt_p.add_argument("--no-benign", action="store_true", help="Skip benign Ch 13 eval pass-rate check.")

    srv_p = sub.add_parser("serve", help="Start multi-tenant production Desk HTTP/SSE service (Challenge 15).")
    srv_p.add_argument("--host", default="127.0.0.1")
    srv_p.add_argument("--port", type=int, default=8000)
    srv_p.add_argument("--work-dir", type=Path, default=Path.cwd() / ".desk" / "service")
    return parser


def handle_ask(args: argparse.Namespace) -> int:
    cfg = DeskConfig.from_env(provider=args.provider, model=args.model)
    use_adv = (not args.no_rag) and (not args.simulate_error) and (args.advanced or (not args.rag and args.advanced_db.is_file()))
    use_rag = (not args.no_rag) and (not args.simulate_error) and (args.rag or args.vector_db.is_file())
    try:
        if use_adv:
            rag_res = answer_with_advanced_rag(args.question, db_path=args.advanced_db, config=cfg)
            if args.debug:
                print("--- Retrieved Chunks (Advanced) ---")
                for sc in rag_res.retrieved:
                    print(f"[{sc.chunk.chunk_id}] score={sc.score:.4f} :: {sc.chunk.text[:140]}...")
                print("-----------------------------------")
            resp = rag_res.response
        elif use_rag:
            rag_res = answer_with_naive_rag(args.question, db_path=args.vector_db, config=cfg)
            if args.debug:
                print("--- Retrieved Chunks ---")
                for sc in rag_res.retrieved:
                    print(f"[{sc.chunk.chunk_id}] score={sc.score:.4f} :: {sc.chunk.text[:140]}...")
                print("------------------------")
            resp = rag_res.response
        else:
            resp = call_llm(
                args.question,
                config=cfg,
                temperature=args.temperature,
                simulate_error=args.simulate_error,
            )
    except LLMError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(resp.text)
    print()
    print(resp.format_footer())
    return 0


def handle_ingest(args: argparse.Namespace) -> int:
    cfg = DeskConfig.from_env(provider=args.provider)
    if args.advanced:
        store = AdvancedRAGStore(db_path=args.advanced_db)
        summary = store.ingest(
            args.policies_dir,
            catalog_path=args.catalog if args.include_catalog else None,
            config=cfg,
        )
        print(json.dumps(summary, indent=2))
        return 0
    summary = ingest_policies(
        args.policies_dir,
        db_path=args.vector_db,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        config=cfg,
    )
    print(json.dumps(summary, indent=2))
    return 0


def handle_eval_rag(args: argparse.Namespace) -> int:
    cfg = DeskConfig.from_env(provider=args.provider)
    report = run_rag_ablation(args.golden_set, args.policies_dir, config=cfg)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_ablation_markdown(report))
    return 0


def handle_chat(args: argparse.Namespace) -> int:
    cfg = DeskConfig.from_env(provider=args.provider, model=args.model)
    session = ChatSession(
        config=cfg,
        max_history_tokens=args.max_tokens,
        pin_first_user=not args.no_pin_first,
        sessions_dir=args.sessions_dir,
    )
    if args.load:
        try:
            loaded = session.load(args.load)
            print(f"[Loaded session from {loaded}]")
        except Exception as exc:
            print(f"Error loading session '{args.load}': {exc}", file=sys.stderr)
            return 1
    return run_chat_loop(session, temperature=args.temperature)


def handle_extract(args: argparse.Namespace) -> int:
    cfg = DeskConfig.from_env(provider=args.provider, model=args.model)
    summary = batch_extract_emails(
        args.emails_dir,
        args.results,
        args.needs_review,
        config=cfg,
    )
    print(json.dumps(summary, indent=2))
    return 0


def handle_eval_extract(args: argparse.Namespace) -> int:
    if args.compare_models:
        rows = []
        for idx, m_name in enumerate(args.compare_models):
            cfg = DeskConfig.from_env(provider=args.provider, model=m_name)
            res_path = args.results.with_name(f"results_{idx}.jsonl")
            rev_path = args.needs_review.with_name(f"needs_review_{idx}.jsonl")
            batch_sum = batch_extract_emails(args.emails_dir, res_path, rev_path, config=cfg)
            ev = evaluate_extraction(res_path, args.ground_truth, args.catalog)
            rows.append(
                {
                    "model": m_name,
                    "overall_accuracy": ev["overall_field_accuracy"],
                    "cost_per_email_usd": round(batch_sum["total_cost_usd"] / max(1, batch_sum["total_emails"]), 6),
                    "field_accuracy": ev["field_accuracy"],
                }
            )
        print(json.dumps({"model_comparison": rows}, indent=2))
        return 0

    cfg = DeskConfig.from_env(provider=args.provider, model=args.model)
    batch_sum = batch_extract_emails(args.emails_dir, args.results, args.needs_review, config=cfg)
    ev = evaluate_extraction(args.results, args.ground_truth, args.catalog)
    print(json.dumps({"batch": batch_sum, "evaluation": ev}, indent=2))
    return 0


def handle_tool_ask(args: argparse.Namespace) -> int:
    cfg = DeskConfig.from_env(provider=args.provider, model=args.model)
    registry = ToolRegistry(config=cfg)
    res = run_single_tool_round(args.question, registry, config=cfg)
    if args.debug:
        print("--- Tool Calls ---")
        for rec in res.tool_calls:
            print(f"{rec.tool}({rec.arguments}) ok={rec.ok} ({rec.duration_ms:.1f}ms)")
        print("------------------")
    print(res.answer)
    return 0


def handle_agent(args: argparse.Namespace) -> int:
    cfg = DeskConfig.from_env(provider=args.provider, model=args.model)
    registry = ToolRegistry(
        outbox_dir=args.outbox_dir,
        include_write_tools=True,
        include_todo=args.with_todo,
        config=cfg,
    )
    res = run_agent_loop(
        args.goal,
        registry,
        config=cfg,
        max_steps=args.max_steps,
        token_budget=args.token_budget,
        cost_budget_usd=args.cost_budget,
        timeout_seconds=args.timeout,
    )
    if args.trace:
        print(res.format_trace())
        print()
    print(res.answer)
    return 0


def handle_mcp_server(args: argparse.Namespace) -> int:
    srv = MeridianOpsMCPServer() if args.server == "meridian-ops" else FilesystemMCPServer(args.fs_root)
    if args.transport == "stdio":
        serve_stdio(srv)
        return 0
    if not isinstance(srv, MeridianOpsMCPServer):
        print("HTTP transport currently wraps meridian-ops.", file=sys.stderr)
        return 2
    http_srv = StatelessMCPHTTPServer(srv, host=args.host, port=args.port)
    print(f"Serving meridian-ops MCP (stateless {http_srv.url}) — Ctrl+C to stop", flush=True)
    try:
        http_srv._httpd.serve_forever()
    except KeyboardInterrupt:
        http_srv.stop()
    return 0


def handle_mcp_agent(args: argparse.Namespace) -> int:
    cfg = DeskConfig.from_env(provider=args.provider, model=args.model)
    client = MCPMultiClient.from_config_file(args.config)
    try:
        res = run_mcp_agent(args.goal, client, config=cfg)
    finally:
        client.close()
    if args.trace:
        print(res.format_trace())
        print()
    print(res.answer)
    return 0


def handle_context_demo(args: argparse.Namespace) -> int:
    cfg = DeskConfig.from_env()
    reg = ToolRegistry(config=cfg)
    mem = CustomerMemoryStore(DEFAULT_MEMORY_DB)
    mem.write("Kaveri Process Systems", "preferred_courier", "TCI Express")
    runner = ContextEngineeredRunner(
        registry=reg,
        memory_store=mem,
        work_dir=Path.cwd() / ".desk" / "ctx_work",
    )
    report = runner.benchmark_before_after(total_steps=args.steps)
    print(json.dumps(report, indent=2))
    return 0


def handle_harness(args: argparse.Namespace) -> int:
    rt = HarnessRuntime(mode=args.mode, work_dir=args.work_dir)
    if args.resume:
        res = rt.run_session(session_id=args.resume, resume=True, step_delay_seconds=args.step_delay)
    else:
        if not args.goal:
            print("Error: goal is required unless --resume <id> is specified.", file=sys.stderr)
            return 2
        res = rt.run_session(args.goal, session_id=args.session_id, resume=False, step_delay_seconds=args.step_delay)
    print(json.dumps(res.__dict__, indent=2))
    return 0 if res.status == "completed" else 1


def handle_workflow(args: argparse.Namespace) -> int:
    engine = DurableRefundWorkflow(workflow_db=args.workflow_db)
    if args.wf_action == "start":
        st = engine.start_refund(args.order_id, args.request_text, requested_amount=args.amount)
        print(json.dumps(st.__dict__, indent=2))
        return 0
    if args.wf_action == "approve":
        st = engine.resume_approval(
            args.run_id,
            decision=args.decision,
            approver=args.approver,
            edited_amount=args.amount,
        )
        print(json.dumps(st.__dict__, indent=2))
        return 0
    if args.wf_action == "timeline":
        print(engine.format_timeline(args.run_id))
        return 0
    return 2


def handle_audit(args: argparse.Namespace) -> int:
    orch = AuditOrchestrator(max_concurrency=args.concurrency, batch_size=args.batch_size)
    res = orch.run_quarterly_audit(include_baseline=not args.no_baseline)
    compact = {k: v for k, v in res.items() if k != "pricing_findings"}
    compact["sample_mismatches"] = res["pricing_findings"][:3]
    print(json.dumps(compact, indent=2))
    return 0


def handle_eval(args: argparse.Namespace) -> int:
    cfg = DeskConfig.from_env(provider=args.provider, model=args.model)
    report = run_eval_suite(
        trials=args.trials,
        prompt_variant=args.prompt_variant,
        min_pass_rate=args.min_pass_rate,
        traces_dir=args.traces_dir,
        config=cfg,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["ci_passed"] else 1


def handle_redteam(args: argparse.Namespace) -> int:
    report = run_red_team_eval(include_benign_eval=not args.no_benign)
    compact = dict(report)
    compact["attack_details"] = report["attack_details"][:6]
    print(json.dumps(compact, indent=2))
    return 0 if report["after_defences"]["successful_attacks"] == 0 else 1


def handle_serve(args: argparse.Namespace) -> int:
    svc = DeskProductionService(work_dir=args.work_dir, host=args.host, port=args.port)
    print(f"Serving Desk Production API at {svc.base_url} (SSE: /v1/chat/stream, Admin: /admin) — Ctrl+C to stop", flush=True)
    try:
        svc._httpd.serve_forever()
    except KeyboardInterrupt:
        svc.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ask":
        return handle_ask(args)
    if args.command == "ingest":
        return handle_ingest(args)
    if args.command == "eval-rag":
        return handle_eval_rag(args)
    if args.command == "chat":
        return handle_chat(args)
    if args.command == "extract":
        return handle_extract(args)
    if args.command == "eval-extract":
        return handle_eval_extract(args)
    if args.command == "tool-ask":
        return handle_tool_ask(args)
    if args.command == "agent":
        return handle_agent(args)
    if args.command == "mcp-server":
        return handle_mcp_server(args)
    if args.command == "mcp-agent":
        return handle_mcp_agent(args)
    if args.command == "context-demo":
        return handle_context_demo(args)
    if args.command == "harness":
        return handle_harness(args)
    if args.command == "workflow":
        return handle_workflow(args)
    if args.command == "audit":
        return handle_audit(args)
    if args.command == "eval":
        return handle_eval(args)
    if args.command == "redteam":
        return handle_redteam(args)
    if args.command == "serve":
        return handle_serve(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
