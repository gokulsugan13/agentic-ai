"""Tests for Challenge 5: Advanced RAG, measured."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from desk.config import DeskConfig
from desk.rag import (
    AdvancedRAGStore,
    answer_with_advanced_rag,
    chunk_structure_aware,
    run_rag_ablation,
)

ROOT = Path(__file__).resolve().parent.parent
POLICIES_DIR = ROOT / "data" / "policies"
GOLDEN_PATH = ROOT / "data" / "rag_golden_set.json"
CATALOG_PATH = ROOT / "data" / "catalog.csv"


class TestChallenge05(unittest.TestCase):
    def _mock_cfg(self) -> DeskConfig:
        return DeskConfig("mock", "mock-desk-v1", "", None, 10.0, 3)

    def test_structure_aware_chunking_keeps_tables_whole_and_prepends_headers(self) -> None:
        warranty_txt = (POLICIES_DIR / "03_warranty_policy.md").read_text(encoding="utf-8")
        chunks = chunk_structure_aware(warranty_txt, "03_warranty_policy.md")
        table_chunks = [c for c in chunks if c.metadata.get("has_table")]
        self.assertEqual(len(table_chunks), 1)
        tbl = table_chunks[0].text
        self.assertIn("[Document:", tbl)
        self.assertIn("Effective Date: 2026-01-15", tbl)
        self.assertIn("| Valves |", tbl)
        self.assertIn("| Safety & PPE |", tbl)

    def test_ablation_reaches_at_least_0_85_recall_at_5(self) -> None:
        report = run_rag_ablation(GOLDEN_PATH, POLICIES_DIR, config=self._mock_cfg())
        self.assertEqual(report["golden_questions"], 40)
        steps = report["ablation"]
        self.assertEqual(len(steps), 5)
        baseline = steps[0]
        final = steps[-1]
        self.assertGreaterEqual(final["recall_at_5"], 0.85)
        self.assertGreater(final["recall_at_5"], baseline["recall_at_5"])

    def test_exact_sku_and_contradictory_policy_and_catalog_stretch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "adv.db"
            store = AdvancedRAGStore(db)
            summary = store.ingest(POLICIES_DIR, catalog_path=CATALOG_PATH, config=self._mock_cfg())
            self.assertGreater(summary["total_chunks"], 200)

            sku_ans = answer_with_advanced_rag("MS-VLV-0200", db_path=db, config=self._mock_cfg())
            self.assertIn("MS-VLV-0200", sku_ans.answer)

            ret_ans = answer_with_advanced_rag(
                "What is Meridian's return window and restocking fee for opened items?",
                db_path=db,
                config=self._mock_cfg(),
            )
            self.assertIn("02_returns_policy_2026_amendment.md", ret_ans.answer)
            self.assertIn("21 calendar days", ret_ans.answer)
            self.assertIn("supersedes POL-RET-2025", ret_ans.answer)


if __name__ == "__main__":
    unittest.main()
