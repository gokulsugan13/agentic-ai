"""Tests for Challenge 1: One call."""

from __future__ import annotations

import contextlib
import io
import os
import unittest
from unittest.mock import patch

from desk.cli import main as cli_main
from desk.config import DeskConfig, estimate_cost_usd
from desk.llm import LLMError, RateLimitError, TimeoutLLMError, call_llm


class TestChallenge01(unittest.TestCase):
    def test_config_reads_env(self) -> None:
        with patch.dict(
            os.environ,
            {
                "DESK_PROVIDER": "openai",
                "DESK_MODEL": "gpt-4o-mini",
                "OPENAI_API_KEY": "sk-test-123",
            },
            clear=False,
        ):
            os.environ.pop("DESK_API_KEY", None)
            cfg = DeskConfig.from_env()
            self.assertEqual(cfg.provider, "openai")
            self.assertEqual(cfg.model, "gpt-4o-mini")
            self.assertEqual(cfg.api_key, "sk-test-123")
            self.assertEqual(cfg.max_retries, 3)

    def test_usage_footer_and_cost(self) -> None:
        cfg = DeskConfig(
            provider="mock",
            model="gpt-4o-mini",
            api_key="x",
            base_url=None,
            timeout_seconds=10.0,
            max_retries=3,
        )
        resp = call_llm(
            "What is a gate valve?",
            config=cfg,
            transport=lambda c, m, t: ("A gate valve isolates flow.", 20, 10),
        )
        footer = resp.format_footer()
        self.assertIn("model=gpt-4o-mini", footer)
        self.assertIn("input_tokens=20", footer)
        self.assertIn("output_tokens=10", footer)
        self.assertIn("latency=", footer)
        self.assertIn("estimated_cost=$", footer)
        self.assertAlmostEqual(resp.estimated_cost_usd, estimate_cost_usd("gpt-4o-mini", 20, 10))

    def test_retry_exponential_backoff_succeeds_on_third_attempt(self) -> None:
        attempts = 0
        sleeps: list[float] = []

        def flaky_transport(cfg, messages, temp):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise RateLimitError("HTTP 429 too many requests")
            return ("Recovered response", 15, 5)

        cfg = DeskConfig("mock", "mock-v1", "", None, 5.0, 3)
        resp = call_llm(
            "Hello",
            config=cfg,
            transport=flaky_transport,
            sleep_fn=sleeps.append,
            base_backoff_seconds=0.5,
        )
        self.assertEqual(attempts, 3)
        self.assertEqual(sleeps, [0.5, 1.0])
        self.assertEqual(resp.text, "Recovered response")

    def test_forced_429_retries_3_times_and_fails_clearly(self) -> None:
        sleeps: list[float] = []
        cfg = DeskConfig("mock", "mock-v1", "", None, 5.0, 3)
        with self.assertRaises(LLMError) as ctx:
            call_llm(
                "Hello",
                config=cfg,
                simulate_error="429",
                sleep_fn=sleeps.append,
                base_backoff_seconds=0.25,
            )
        self.assertEqual(sleeps, [0.25, 0.5])
        self.assertIn("failed after 3 attempt(s)", str(ctx.exception))
        self.assertIn("429", str(ctx.exception))

    def test_timeout_retries_and_fails_clearly(self) -> None:
        attempts = 0
        sleeps: list[float] = []

        def slow_transport(cfg, messages, temp):
            nonlocal attempts
            attempts += 1
            raise TimeoutLLMError("timed out")

        cfg = DeskConfig("mock", "mock-v1", "", None, 1.0, 3)
        with self.assertRaises(LLMError) as ctx:
            call_llm("Hi", config=cfg, transport=slow_transport, sleep_fn=sleeps.append, base_backoff_seconds=0.1)
        self.assertEqual(attempts, 3)
        self.assertEqual(sleeps, [0.1, 0.2])
        self.assertIn("failed after 3 attempt(s)", str(ctx.exception))

    def test_cli_ask_mock_and_flags(self) -> None:
        buf = io.StringIO()
        with patch.dict(os.environ, {"DESK_PROVIDER": "mock"}):
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["ask", "What is a gate valve?", "--model", "mock-fast", "--temperature", "0"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("temp=0.0", out)
        self.assertIn("model=mock-fast", out)
        self.assertIn("estimated_cost=$", out)

    def test_cli_simulated_429_exit_code(self) -> None:
        err_buf = io.StringIO()
        with patch.dict(os.environ, {"DESK_PROVIDER": "mock"}):
            with contextlib.redirect_stderr(err_buf):
                rc = cli_main(["ask", "Test", "--simulate-error", "429"])
        self.assertEqual(rc, 1)
        self.assertIn("failed after 3 attempt(s)", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
