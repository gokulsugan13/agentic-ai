"""Tests for Challenge 4: Naive RAG."""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from desk.cli import main as cli_main
from desk.config import DeskConfig
from desk.rag import NaiveRAGStore, answer_with_naive_rag, ingest_policies

POLICIES_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"


class TestChallenge04(unittest.TestCase):
    def _mock_cfg(self) -> DeskConfig:
        return DeskConfig("mock", "mock-desk-v1", "", None, 10.0, 3)

    def test_ingest_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "naive.db"
            s1 = ingest_policies(POLICIES_DIR, db_path=db, config=self._mock_cfg())
            s2 = ingest_policies(POLICIES_DIR, db_path=db, config=self._mock_cfg())
            self.assertEqual(s1["files_ingested"], 12)
            self.assertGreater(s1["chunks_upserted"], 12)
            self.assertEqual(s1["total_chunks_in_store"], s2["total_chunks_in_store"])

    def test_policy_question_has_citation_and_out_of_scope_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "naive.db"
            ingest_policies(POLICIES_DIR, db_path=db, config=self._mock_cfg())

            res = answer_with_naive_rag(
                "What is the reporting window for damaged in transit claims?",
                db_path=db,
                config=self._mock_cfg(),
            )
            self.assertIn("[11_damaged_in_transit_claims.md#", res.answer)
            self.assertIn("48", res.answer)

            oos = answer_with_naive_rag(
                "What is Meridian's parental leave policy for software engineers in Zurich?",
                db_path=db,
                config=self._mock_cfg(),
            )
            self.assertEqual(oos.answer.strip().lower(), "not in the documents")

    def test_cli_ingest_and_ask_debug_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "naive.db"
            with patch.dict(os.environ, {"DESK_PROVIDER": "mock"}):
                buf1 = io.StringIO()
                with contextlib.redirect_stdout(buf1):
                    rc1 = cli_main(["ingest", "--vector-db", str(db)])
                self.assertEqual(rc1, 0)

                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    rc2 = cli_main(
                        [
                            "ask",
                            "What is the hazardous goods carrier restriction?",
                            "--rag",
                            "--debug",
                            "--vector-db",
                            str(db),
                        ]
                    )
                self.assertEqual(rc2, 0)
                out = buf2.getvalue()
                self.assertIn("--- Retrieved Chunks ---", out)
                self.assertIn("score=", out)

    def test_break_it_naive_rag_weaknesses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "naive.db"
            ingest_policies(POLICIES_DIR, db_path=db, chunk_size=120, overlap=20, config=self._mock_cfg())
            store = NaiveRAGStore(db)

            # 1. Exact SKU lookup misses or fails in pure prose-dense search
            sku_res = answer_with_naive_rag("MS-VLV-0200", db_path=db, config=self._mock_cfg())
            # Pure dense search on MS-VLV-0200 lacks keyword BM25, so it fails to match
            self.assertEqual(sku_res.answer, "not in the documents")

            # 2. Fixed-size chunks cut markdown tables in half
            warranty_chunks = [c for c, _ in store.all_chunks() if c.source == "03_warranty_policy.md"]
            self.assertGreater(len(warranty_chunks), 1)

            # 3. Vague follow-up "what about for bulk?" retrieves weakly without history rewrite
            vague_res = answer_with_naive_rag("what about for bulk?", db_path=db, config=self._mock_cfg())
            self.assertEqual(vague_res.answer, "not in the documents")


if __name__ == "__main__":
    unittest.main()
