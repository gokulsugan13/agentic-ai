"""Command-line interface for Desk."""

from __future__ import annotations

import argparse
import sys

from pathlib import Path

from desk.chat import ChatSession, run_chat_loop
from desk.config import DeskConfig
from desk.llm import LLMError, call_llm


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
    return parser


def handle_ask(args: argparse.Namespace) -> int:
    cfg = DeskConfig.from_env(provider=args.provider, model=args.model)
    try:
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


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ask":
        return handle_ask(args)
    if args.command == "chat":
        return handle_chat(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
