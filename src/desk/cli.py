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
from desk.rag import DEFAULT_VECTOR_DB, answer_with_naive_rag, ingest_policies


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
    ask_p.add_argument("--no-rag", action="store_true", help="Disable automatic Naive RAG even if vector DB exists.")
    ask_p.add_argument("--debug", action="store_true", help="Print retrieved chunks and similarity scores.")
    ask_p.add_argument("--vector-db", type=Path, default=DEFAULT_VECTOR_DB)

    ing_p = sub.add_parser("ingest", help="Ingest markdown policy documents into the Naive RAG vector DB.")
    ing_p.add_argument("--policies-dir", type=Path, default=Path.cwd() / "data" / "policies")
    ing_p.add_argument("--vector-db", type=Path, default=DEFAULT_VECTOR_DB)
    ing_p.add_argument("--chunk-size", type=int, default=120)
    ing_p.add_argument("--overlap", type=int, default=20)
    ing_p.add_argument("--provider", help="Override DESK_PROVIDER for embeddings.")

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
    return parser


def handle_ask(args: argparse.Namespace) -> int:
    cfg = DeskConfig.from_env(provider=args.provider, model=args.model)
    use_rag = (not args.no_rag) and (not args.simulate_error) and (args.rag or args.vector_db.is_file())
    try:
        if use_rag:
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
    summary = ingest_policies(
        args.policies_dir,
        db_path=args.vector_db,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        config=cfg,
    )
    print(json.dumps(summary, indent=2))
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


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ask":
        return handle_ask(args)
    if args.command == "ingest":
        return handle_ingest(args)
    if args.command == "chat":
        return handle_chat(args)
    if args.command == "extract":
        return handle_extract(args)
    if args.command == "eval-extract":
        return handle_eval_extract(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
