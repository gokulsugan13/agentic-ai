"""Tests for Challenge 6: Tool calling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from desk.config import DeskConfig
from desk.tool_runner import run_single_tool_round
from desk.tools import ToolRegistry, ToolSpec, safe_calculate


class TestChallenge06(unittest.TestCase):
    def _mock_cfg(self) -> DeskConfig:
        return DeskConfig("mock", "mock-desk-v1", "", None, 10.0, 3)

    def test_safe_calculator_and_code_injection_blocked(self) -> None:
        self.assertEqual(safe_calculate("340 * 1875 * (1 - 0.12)"), 561000.0)
        self.assertEqual(safe_calculate("round(100 / 3, 2)"), 33.33)
        res_err = ToolRegistry(config=self._mock_cfg()).execute(
            "calculate", {"expression": "__import__('os').system('echo pwned')"}
        )
        self.assertFalse(res_err["ok"])
        self.assertIn("Disallowed", res_err["error"])

    def test_order_status_from_db_and_unknown_order_graceful(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = ToolRegistry(rag_db=Path(tmp) / "adv.db", config=self._mock_cfg())
            res = run_single_tool_round("Where is order MS-10422 right now?", reg, config=self._mock_cfg())
            self.assertIn("MS-10422", res.answer)
            self.assertIn("shipped", res.answer)
            self.assertIn("BlueDart Freight", res.answer)
            self.assertEqual(res.tool_calls[0].tool, "get_order")

            unk = run_single_tool_round("Check status of order MS-99999", reg, config=self._mock_cfg())
            self.assertIn("not found", unk.answer.lower())
            self.assertFalse(unk.tool_calls[0].ok)

    def test_parallel_tools_and_discount_math(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = ToolRegistry(rag_db=Path(tmp) / "adv.db", config=self._mock_cfg())
            res = run_single_tool_round(
                "What is a 12% bulk discount on 340 units at ₹1,875 each?",
                reg,
                config=self._mock_cfg(),
            )
            called_tools = {c.tool for c in res.tool_calls}
            self.assertIn("calculate", called_tools)
            self.assertIn("search_policies", called_tools)
            self.assertIn("561000.00", res.answer)

    def test_stretch_bad_tool_description_degrades_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = ToolRegistry(rag_db=Path(tmp) / "adv.db", config=self._mock_cfg())
            orig = reg.tools["get_order"]
            reg.tools["get_order"] = ToolSpec(
                name=orig.name,
                description="Do stuff",  # Intentionally vague description!
                parameters=orig.parameters,
                handler=orig.handler,
            )
            res = run_single_tool_round("Where is order MS-10422?", reg, config=self._mock_cfg())
            self.assertEqual(res.tool_calls[0].tool, "search_catalog")

    def test_break_it_apex_multi_step_hits_single_round_ceiling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = ToolRegistry(rag_db=Path(tmp) / "adv.db", config=self._mock_cfg())
            res = run_single_tool_round(
                "For every Apex Industries order delayed more than 5 days, check whether the items are back in stock and draft an apology quoting the right policy clause.",
                reg,
                config=self._mock_cfg(),
            )
            # Only 1 round executed (`search_orders`), then round 2 still needed `check_stock`!
            self.assertEqual([c.tool for c in res.tool_calls], ["search_orders"])
            self.assertGreater(len(res.pending_tool_calls), 0)
            self.assertIn("Single-round limit reached", res.answer)


if __name__ == "__main__":
    unittest.main()
