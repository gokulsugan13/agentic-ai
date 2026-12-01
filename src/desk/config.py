"""Configuration and pricing utilities for Desk."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# USD per 1M tokens: (input_per_1m, output_per_1m)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
}

DEFAULT_SYSTEM_PROMPT = (
    "You are Desk, the customer-operations assistant for Meridian Supply Co., "
    "a B2B distributor of industrial supplies. Answer customer and operations "
    "questions clearly, concisely, and professionally."
)

CHAT_SYSTEM_PROMPT = (
    "You are Desk, the customer-operations assistant for Meridian Supply Co., "
    "a B2B distributor of industrial supplies.\n"
    "Role: Help operations staff and customers with orders, product catalog inquiries, "
    "returns, shipping, and company policies.\n"
    "Tone: Concise, accurate, courteous, and B2B-professional.\n"
    "Rule: If you do not know something or do not have verified facts in front of you, "
    "explicitly say \"I don't know\" — never guess or fabricate SKUs, order statuses, or policy rules."
)


def load_dotenv(dotenv_path: Path | None = None) -> None:
    """Load key=value pairs from .env into os.environ without overwriting existing vars."""
    path = dotenv_path or (Path.cwd() / ".env")
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class DeskConfig:
    provider: str
    model: str
    api_key: str
    base_url: str | None
    timeout_seconds: float
    max_retries: int

    @classmethod
    def from_env(
        cls,
        *,
        provider: str | None = None,
        model: str | None = None,
    ) -> DeskConfig:
        load_dotenv()
        resolved_provider = (provider or os.getenv("DESK_PROVIDER") or "openai").strip().lower()

        default_models = {
            "openai": "gpt-4o-mini",
            "openai_compat": "gpt-4o-mini",
            "gemini": "gemini-2.5-flash",
            "anthropic": "claude-3-5-haiku-latest",
            "ollama": "llama3.2",
            "mock": "mock-desk-v1",
        }
        resolved_model = (model or os.getenv("DESK_MODEL") or default_models.get(resolved_provider, "gpt-4o-mini")).strip()

        key_env_map = {
            "openai": "OPENAI_API_KEY",
            "openai_compat": "OPENAI_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
        }
        api_key = os.getenv("DESK_API_KEY") or ""
        if not api_key and resolved_provider in key_env_map:
            api_key = os.getenv(key_env_map[resolved_provider], "")

        base_url = os.getenv("DESK_BASE_URL") or None
        if resolved_provider == "ollama" and not base_url:
            base_url = "http://localhost:11434/v1"

        timeout_seconds = float(os.getenv("DESK_TIMEOUT_SECONDS", "30"))
        max_retries = int(os.getenv("DESK_MAX_RETRIES", "3"))

        return cls(
            provider=resolved_provider,
            model=resolved_model,
            api_key=api_key,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            max_retries=max(1, max_retries),
        )


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost from token counts using known model rates."""
    if model.startswith("mock") or model.startswith("ollama"):
        return 0.0
    in_rate, out_rate = MODEL_PRICING_USD_PER_1M.get(model, (0.50, 1.50))
    return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
