"""Tests for Challenge 2: Conversation."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from desk.chat import ChatSession, run_chat_loop
from desk.config import CHAT_SYSTEM_PROMPT, DeskConfig


class TestChallenge02(unittest.TestCase):
    def _mock_cfg(self) -> DeskConfig:
        return DeskConfig("mock", "mock-desk-v1", "", None, 10.0, 3)

    def test_system_prompt_has_role_tone_and_uncertainty_rule(self) -> None:
        lower = CHAT_SYSTEM_PROMPT.lower()
        self.assertIn("meridian supply co.", lower)
        self.assertIn("i don't know", lower)

    def test_streaming_and_followup_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = ChatSession(config=self._mock_cfg(), sessions_dir=Path(tmp))
            tokens: list[str] = []
            session.send_turn(
                "Check two orders:\n1. MS-10101 delayed\n2. MS-10202 backordered",
                on_token=tokens.append,
            )
            self.assertGreater(len(tokens), 2)

            tokens2: list[str] = []
            resp2, _ = session.send_turn("and what about the second one?", on_token=tokens2.append)
            self.assertIn("MS-10202", resp2.text)
            self.assertEqual(session.turns, 2)
            self.assertGreater(session.total_input_tokens, 0)
            self.assertGreater(session.total_output_tokens, 0)

    def test_save_reset_load_and_continue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = ChatSession(config=self._mock_cfg(), sessions_dir=Path(tmp))
            session.send_turn("My name is Ravi")
            saved = session.save("ravi_session")
            self.assertTrue(saved.is_file())
            raw = json.loads(saved.read_text(encoding="utf-8"))
            self.assertEqual(raw["turns"], 1)

            session.reset()
            self.assertEqual(session.turns, 0)
            self.assertEqual(len(session.messages), 1)
            r_after_reset, _ = session.send_turn("What is my name?")
            self.assertIn("don't know", r_after_reset.text.lower())

            session.load("ravi_session")
            self.assertEqual(session.turns, 1)
            r_after_load, _ = session.send_turn("What is my name?")
            self.assertIn("Ravi", r_after_load.text)

    def test_sliding_window_with_pinned_first_user_stretch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Small budget forces window to slide after a few turns
            session = ChatSession(
                config=self._mock_cfg(),
                max_history_tokens=180,
                pin_first_user=True,
                sessions_dir=Path(tmp),
            )
            session.send_turn("My name is Ravi and I manage Apex Industries procurement.")
            for i in range(1, 8):
                session.send_turn(f"Turn {i}: checking catalog details for industrial brass gate valves and PTFE gaskets.")

            # System prompt + pinned first user message must still be in history
            self.assertEqual(session.messages[0]["role"], "system")
            self.assertIn("Ravi", session.messages[1]["content"])
            resp, _ = session.send_turn("What is my name?")
            self.assertIn("Ravi", resp.text)

    def test_40_turn_break_it_without_pinning_forgets_turn_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = ChatSession(
                config=self._mock_cfg(),
                max_history_tokens=300,
                pin_first_user=False,
                sessions_dir=Path(tmp),
            )
            session.send_turn("Hello Desk, starting an operations review.")
            session.send_turn("Please remember secret code is MERIDIAN-42 for turn 2.")
            for i in range(3, 41):
                session.send_turn(f"Turn {i}: reviewing routine shipment batch {i} and carrier dispatch schedule.")

            resp, dropped = session.send_turn("What was the secret code from turn 2?")
            self.assertGreater(dropped, 0)
            self.assertIn("no longer in my active conversation history", resp.text)

    def test_interactive_loop_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = ChatSession(config=self._mock_cfg(), sessions_dir=Path(tmp))
            inputs = iter([
                "My name is Priya",
                "/save demo",
                "/tokens",
                "/reset",
                "/load demo",
                "What is my name?",
                "/quit",
            ])
            out = io.StringIO()
            rc = run_chat_loop(session, input_fn=lambda _: next(inputs), output=out)
            self.assertEqual(rc, 0)
            transcript = out.getvalue()
            self.assertIn("[Saved session to", transcript)
            self.assertIn("[Session reset]", transcript)
            self.assertIn("[Loaded session from", transcript)
            self.assertIn("Your name is Priya.", transcript)
            self.assertIn("total_in=", transcript)


if __name__ == "__main__":
    unittest.main()
