"""Interactive conversation loop with streaming, JSON sessions, and sliding window (Challenge 2)."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, TextIO

from desk.config import CHAT_SYSTEM_PROMPT, DeskConfig
from desk.llm import LLMError, LLMResponse, stream_llm_chat

DEFAULT_SESSIONS_DIR = Path.cwd() / "sessions"


def estimate_tokens(text: str) -> int:
    """Rough token estimator (~1.3 tokens per word / ~4 chars per token)."""
    words = len(text.split())
    chars = max(1, len(text) // 4)
    return max(words, chars)


def estimate_messages_tokens(messages: list[dict[str, str]]) -> int:
    return sum(estimate_tokens(m["content"]) + 4 for m in messages)


@dataclass
class ChatSession:
    config: DeskConfig
    system_prompt: str = CHAT_SYSTEM_PROMPT
    max_history_tokens: int = 4000
    pin_first_user: bool = True
    sessions_dir: Path = DEFAULT_SESSIONS_DIR
    messages: list[dict[str, str]] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    turns: int = 0

    def __post_init__(self) -> None:
        if not self.messages:
            self.messages = [{"role": "system", "content": self.system_prompt}]

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0
        self.turns = 0

    def apply_sliding_window(self) -> int:
        """Drop oldest unpinned turns until estimated tokens <= max_history_tokens.

        Returns the number of messages dropped.
        """
        dropped = 0
        # Index 0 is system prompt.
        # If pin_first_user is True and we have at least [system, first_user, ...],
        # pin index 1 (first user message) — or [system, first_user, first_assistant] if present.
        pinned_end = 1
        if self.pin_first_user and len(self.messages) >= 2 and self.messages[1]["role"] == "user":
            pinned_end = 2
            if len(self.messages) >= 3 and self.messages[2]["role"] == "assistant":
                pinned_end = 3

        while estimate_messages_tokens(self.messages) > self.max_history_tokens:
            # Always preserve at least the latest user/assistant turn after pinned_end
            if len(self.messages) <= pinned_end + 2:
                break
            # Drop oldest message pair starting at pinned_end
            if (
                len(self.messages) > pinned_end + 1
                and self.messages[pinned_end]["role"] == "user"
                and self.messages[pinned_end + 1]["role"] == "assistant"
            ):
                del self.messages[pinned_end : pinned_end + 2]
                dropped += 2
            else:
                del self.messages[pinned_end]
                dropped += 1
        return dropped

    def send_turn(
        self,
        user_text: str,
        *,
        temperature: float = 0.2,
        on_token: Callable[[str], None] = lambda tok: None,
        stream_transport: Callable | None = None,
    ) -> tuple[LLMResponse, int]:
        self.messages.append({"role": "user", "content": user_text})
        dropped = self.apply_sliding_window()

        resp = stream_llm_chat(
            self.messages,
            config=self.config,
            temperature=temperature,
            on_token=on_token,
            stream_transport=stream_transport,
        )
        self.messages.append({"role": "assistant", "content": resp.text})
        self.total_input_tokens += resp.input_tokens
        self.total_output_tokens += resp.output_tokens
        self.total_cost_usd += resp.estimated_cost_usd
        self.turns += 1
        return resp, dropped

    def _session_path(self, name: str) -> Path:
        safe = "".join(c for c in name.strip() if c.isalnum() or c in ("-", "_"))
        if not safe:
            raise ValueError("Session name must contain alphanumeric, '-' or '_' characters.")
        return self.sessions_dir / f"{safe}.json"

    def save(self, name: str) -> Path:
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        path = self._session_path(name)
        payload = {
            "model": self.config.model,
            "provider": self.config.provider,
            "max_history_tokens": self.max_history_tokens,
            "pin_first_user": self.pin_first_user,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cost_usd": self.total_cost_usd,
            "turns": self.turns,
            "messages": self.messages,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def load(self, name: str) -> Path:
        path = self._session_path(name)
        if not path.is_file():
            raise FileNotFoundError(f"Saved session not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.messages = payload["messages"]
        self.total_input_tokens = int(payload.get("total_input_tokens", 0))
        self.total_output_tokens = int(payload.get("total_output_tokens", 0))
        self.total_cost_usd = float(payload.get("total_cost_usd", 0.0))
        self.turns = int(payload.get("turns", 0))
        return path


def run_chat_loop(
    session: ChatSession,
    *,
    temperature: float = 0.2,
    input_fn: Callable[[str], str] = input,
    output: TextIO | None = None,
    stream_transport: Callable | None = None,
) -> int:
    out = output or sys.stdout
    out.write(
        f"Desk Chat started (provider={session.config.provider}, model={session.config.model}, "
        f"max_history_tokens={session.max_history_tokens}, pin_first={session.pin_first_user})\n"
    )
    out.write("Commands: /reset, /save <name>, /load <name>, /tokens, /help, /quit\n\n")
    out.flush()

    while True:
        try:
            raw = input_fn("you> ")
        except EOFError:
            out.write("\nGoodbye.\n")
            out.flush()
            return 0
        except KeyboardInterrupt:
            out.write("\nInterrupted.\n")
            out.flush()
            return 0

        text = raw.strip()
        if not text:
            continue

        if text in ("/quit", "/exit"):
            out.write("Goodbye.\n")
            out.flush()
            return 0

        if text == "/help":
            out.write("Commands: /reset | /save <name> | /load <name> | /tokens | /quit\n")
            out.flush()
            continue

        if text == "/reset":
            session.reset()
            out.write("[Session reset]\n")
            out.flush()
            continue

        if text == "/tokens":
            out.write(
                f"[turns={session.turns} | total_in={session.total_input_tokens} | "
                f"total_out={session.total_output_tokens} | est_history={estimate_messages_tokens(session.messages)} | "
                f"total_cost=${session.total_cost_usd:.6f}]\n"
            )
            out.flush()
            continue

        if text.startswith("/save"):
            parts = text.split(maxsplit=1)
            if len(parts) < 2:
                out.write("Usage: /save <name>\n")
                out.flush()
                continue
            try:
                saved_path = session.save(parts[1])
                out.write(f"[Saved session to {saved_path}]\n")
            except Exception as exc:
                out.write(f"[Save error: {exc}]\n")
            out.flush()
            continue

        if text.startswith("/load"):
            parts = text.split(maxsplit=1)
            if len(parts) < 2:
                out.write("Usage: /load <name>\n")
                out.flush()
                continue
            try:
                loaded_path = session.load(parts[1])
                out.write(f"[Loaded session from {loaded_path} (turns={session.turns})]\n")
            except Exception as exc:
                out.write(f"[Load error: {exc}]\n")
            out.flush()
            continue

        out.write("desk> ")
        out.flush()

        def on_tok(chunk: str) -> None:
            out.write(chunk)
            out.flush()

        try:
            resp, dropped = session.send_turn(
                text,
                temperature=temperature,
                on_token=on_tok,
                stream_transport=stream_transport,
            )
        except LLMError as exc:
            out.write(f"\n[Error: {exc}]\n")
            out.flush()
            continue

        out.write("\n")
        drop_note = f" | window_dropped={dropped}" if dropped else ""
        out.write(
            f"[turn_in={resp.input_tokens} | turn_out={resp.output_tokens} | "
            f"total_in={session.total_input_tokens} | total_out={session.total_output_tokens} | "
            f"latency={resp.latency_ms:.0f}ms | total_cost=${session.total_cost_usd:.6f}{drop_note}]\n\n"
        )
        out.flush()
