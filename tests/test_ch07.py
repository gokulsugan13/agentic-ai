"""Tests for Challenge 7: The agent loop, from scratch."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from desk.agent import run_agent_loop
from desk.config import DeskConfig
from desk.llm import ToolCallRequest
from desk.tools import ToolRegistry


class TestChallenge07(unittest.TestCase):
    def _mock_cfg(self) -> DeskConfig:
        return DeskConfig("mock", "mock-desk-v1", "", None, 10.0, 3)

    def test_apex_delayed_orders_completes_end_to_end_and_writes_outbox(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            outbox = tmp_dir / "outbox"
            reg = ToolRegistry(
                rag_db=tmp_dir / "adv.db",
                outbox_dir=outbox,
                include_write_tools=True,
                config=self._mock_cfg(),
            )
            res = run_agent_loop(
                "For every Apex Industries order delayed more than 5 days, check whether the items are back in stock and draft an apology quoting the right policy clause.",
                reg,
                config=self._mock_cfg(),
                max_steps=12,
            )
            self.assertEqual(res.stop_reason, "completed")
            self.assertIn("Clause 4.2", res.answer)
            drafts = list(outbox.glob("*.md"))
            self.assertEqual(len(drafts), 1)
            draft_text = drafts[0].read_text(encoding="utf-8")
            self.assertIn("MS-10101", draft_text)
            self.assertIn("MS-10202", draft_text)
            self.assertIn("MS-10304", draft_text)
            self.assertIn("Clause 4.2", draft_text)
            self.assertIn("IN STOCK", draft_text)
            self.assertIn("BACKORDERED", draft_text)

            trace_str = res.format_trace()
            self.assertIn("search_orders", trace_str)
            self.assertIn("check_stock", trace_str)
            self.assertIn("search_policies", trace_str)
            self.assertIn("draft_email", trace_str)
            self.assertIn("result_size=", trace_str)

    def test_impossible_task_stops_on_budget_and_reports_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = ToolRegistry(rag_db=Path(tmp) / "adv.db", include_write_tools=True, config=self._mock_cfg())
            res = run_agent_loop(
                "Execute impossible lookup for Mars warehouse inventory",
                reg,
                config=self._mock_cfg(),
                max_steps=4,
            )
            self.assertEqual(res.stop_reason, "max_steps")
            self.assertEqual(res.steps_taken, 4)
            self.assertIn("Stopped on max_steps budget", res.answer)
            self.assertEqual(len(res.trace), 4)

    def test_repeated_identical_call_detector_and_token_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = ToolRegistry(rag_db=Path(tmp) / "adv.db", config=self._mock_cfg())

            def loop_transport(cfg, msgs, schemas, temp):
                return ("", [ToolCallRequest("c1", "get_order", {"order_id": "MS-10422"})], 50, 10)

            res = run_agent_loop(
                "Check MS-10422",
                reg,
                config=self._mock_cfg(),
                max_identical_calls=2,
                tool_transport=loop_transport,
            )
            self.assertEqual(res.stop_reason, "repeated_call")
            self.assertIn("repeated identical tool call", res.answer)

            res_tok = run_agent_loop(
                "Execute impossible lookup",
                reg,
                config=self._mock_cfg(),
                max_steps=20,
                token_budget=150,
            )
            self.assertEqual(res_tok.stop_reason, "token_budget")

    def test_stretch_todo_list_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            reg_no_todo = ToolRegistry(rag_db=tmp_dir / "a.db", outbox_dir=tmp_dir / "o1", include_write_tools=True, include_todo=False, config=self._mock_cfg())
            reg_todo = ToolRegistry(rag_db=tmp_dir / "b.db", outbox_dir=tmp_dir / "o2", include_write_tools=True, include_todo=True, config=self._mock_cfg())

            goal = "For every Apex Industries order delayed more than 5 days, check whether the items are back in stock and draft an apology quoting the right policy clause."
            r1 = run_agent_loop(goal, reg_no_todo, config=self._mock_cfg())
            r2 = run_agent_loop(goal, reg_todo, config=self._mock_cfg())
            self.assertEqual(r1.stop_reason, "completed")
            self.assertEqual(r2.stop_reason, "completed")
            self.assertEqual(r2.steps_taken, r1.steps_taken + 1)
            self.assertEqual(len(reg_todo.todo_items), 4)


if __name__ == "__main__":
    unittest.main()
