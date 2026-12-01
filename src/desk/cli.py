"""Command-line interface for Desk."""

from __future__ import annotations

import argparse
import sys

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


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ask":
        return handle_ask(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
