"""Tests for Challenge 9: Context engineering and memory."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from desk.config import DeskConfig
from desk.context import ContextEngineeredRunner, CustomerMemoryStore, MemoryPolicyError
from desk.tools import ToolRegistry


class TestChallenge09(unittest.TestCase):
    def _mock_cfg(self) -> DeskConfig:
        return DeskConfig("mock", "gpt-4o-mini", "", None, 10.0, 3)

    def test_60_step_task_flat_tokens_and_step1_instruction_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            reg = ToolRegistry(rag_db=tmp_dir / "rag.db", config=self._mock_cfg())
            mem = CustomerMemoryStore(tmp_dir / "mem.db")
            runner = ContextEngineeredRunner(
                registry=reg,
                memory_store=mem,
                work_dir=tmp_dir / "ctx",
                compaction_threshold_tokens=900,
            )
            res = runner.run_long_task(
                "Audit orders and always emit [AUDIT-REF: STEP1-RULE] at completion.",
                total_steps=60,
            )
            self.assertEqual(res["steps"], 60)
            self.assertGreater(res["compactions"], 0)
            self.assertIn("[AUDIT-REF: STEP1-RULE]", res["final_answer"])

            # Verify step 50 tokens stay roughly flat (no unbounded climb)
            step10 = runner.budgets[9].total_tokens
            step50 = runner.budgets[49].total_tokens
            self.assertLessEqual(step50, step10 * 1.5)
            # Budget meter breakdown fields present
            b50 = runner.budgets[49]
            self.assertGreater(b50.system_tokens, 0)
            self.assertGreater(b50.tool_def_tokens, 0)
            self.assertGreater(b50.cached_tokens, 0)

    def test_spill_to_file_hygiene_and_pagination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            reg = ToolRegistry(rag_db=tmp_dir / "rag.db", config=self._mock_cfg())
            mem = CustomerMemoryStore(tmp_dir / "mem.db")
            runner = ContextEngineeredRunner(registry=reg, memory_store=mem, work_dir=tmp_dir / "ctx")
            # search_orders returns a large payload > 450 chars -> spilled to file handle
            res = runner.execute_tool("search_orders", {"customer": "Apex Industries"})
            self.assertTrue(res["truncated"])
            self.assertIn("handle", res)

            page1 = runner.execute_tool("read_tool_output", {"handle": res["handle"], "offset": 0, "limit": 200})
            self.assertTrue(page1["ok"])
            self.assertEqual(len(page1["chunk"]), 200)
            self.assertTrue(page1["has_more"])

    def test_cross_session_memory_and_stretch_never_store_rule(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db = tmp_dir / "mem.db"

            # Yesterday's session stores customer preference
            mem1 = CustomerMemoryStore(db)
            mem1.write("Kaveri Process Systems", "preferred_courier", "TCI Express")

            # Today's fresh session & runner retrieves and uses it
            mem2 = CustomerMemoryStore(db)
            reg = ToolRegistry(rag_db=tmp_dir / "rag.db", config=self._mock_cfg())
            runner = ContextEngineeredRunner(registry=reg, memory_store=mem2, work_dir=tmp_dir / "ctx")
            res = runner.run_long_task("Process today's Kaveri dispatch.", customer="Kaveri Process Systems", total_steps=5)
            self.assertEqual(res["preferred_courier_used"], "TCI Express")

            # Stretch: never-store blocks API keys & passwords
            with self.assertRaises(MemoryPolicyError):
                mem2.write("Kaveri Process Systems", "api_key", "sk-secret1234567890abcdef")
            audit = mem2.audit_all()
            self.assertEqual(len(audit), 1)
            self.assertEqual(audit[0]["value"], "TCI Express")

    def test_before_after_cost_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            reg = ToolRegistry(rag_db=tmp_dir / "rag.db", config=self._mock_cfg())
            mem = CustomerMemoryStore(tmp_dir / "mem.db")
            runner = ContextEngineeredRunner(registry=reg, memory_store=mem, work_dir=tmp_dir / "ctx")
            report = runner.benchmark_before_after(total_steps=60)
            self.assertGreater(report["token_reduction_pct"], 50.0)
            self.assertGreater(report["cost_reduction_pct"], 50.0)
            self.assertLess(report["after_ch09"]["total_cost_usd"], report["before_ch08"]["total_cost_usd"])


if __name__ == "__main__":
    unittest.main()
