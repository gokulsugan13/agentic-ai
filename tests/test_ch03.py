"""Tests for Challenge 3: Structured outputs."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from desk.cli import main as cli_main
from desk.config import DeskConfig
from desk.extraction import batch_extract_emails, evaluate_extraction, extract_email_with_repair
from desk.schemas import validate_order_request


class TestChallenge03(unittest.TestCase):
    def _mock_cfg(self) -> DeskConfig:
        return DeskConfig("mock", "gpt-4o-mini", "", None, 10.0, 3)

    def test_schema_validation_and_multi_intent(self) -> None:
        valid_payload = {
            "customer": "Deccan Petrochem Ltd",
            "intent": "complaint",
            "secondary_intents": ["order"],
            "line_items": [{"sku_or_description": "MS-VLV-0200", "quantity": 10, "unit": "units"}],
            "requested_date": "2026-12-05",
            "urgency": "high",
            "confidence": 0.95,
        }
        obj, errors = validate_order_request(valid_payload)
        self.assertIsNotNone(obj)
        self.assertEqual(errors, [])
        self.assertEqual(obj.secondary_intents, ["order"])

        bad_payload = dict(valid_payload)
        bad_payload["intent"] = "refund_now"
        bad_payload["secondary_intents"] = ["complaint"]
        bad_payload["requested_date"] = "next Tuesday"
        obj2, errors2 = validate_order_request(bad_payload)
        self.assertIsNone(obj2)
        self.assertGreaterEqual(len(errors2), 2)

    def test_repair_loop_succeeds_within_two_repairs(self) -> None:
        calls = 0

        def flaky_structured(cfg, messages, temp):
            nonlocal calls
            calls += 1
            if calls == 1:
                return ("{bad json", 20, 5)
            if calls == 2:
                # Valid JSON but wrong schema (bad intent)
                return (
                    json.dumps(
                        {
                            "customer": "Apex Industries",
                            "intent": "invalid_intent",
                            "secondary_intents": [],
                            "line_items": [],
                            "requested_date": None,
                            "urgency": "high",
                            "confidence": 0.8,
                        }
                    ),
                    25,
                    15,
                )
            return (
                json.dumps(
                    {
                        "customer": "Apex Industries",
                        "intent": "order",
                        "secondary_intents": [],
                        "line_items": [{"sku_or_description": "MS-VLV-0200", "quantity": 5, "unit": "units"}],
                        "requested_date": None,
                        "urgency": "high",
                        "confidence": 0.9,
                    }
                ),
                30,
                20,
            )

        res = extract_email_with_repair(
            "email_01.txt",
            "Order 5 units of MS-VLV-0200",
            config=self._mock_cfg(),
            max_repairs=2,
            transport=flaky_structured,
        )
        self.assertIsNotNone(res.order_request)
        self.assertEqual(res.attempts, 3)

    def test_exhausted_repairs_land_in_needs_review(self) -> None:
        def always_invalid(cfg, messages, temp):
            return (json.dumps({"customer": "", "intent": "bad"}), 10, 5)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            emails_dir = tmp_dir / "emails"
            emails_dir.mkdir()
            (emails_dir / "e1.txt").write_text("broken email", encoding="utf-8")
            results_p = tmp_dir / "results.jsonl"
            review_p = tmp_dir / "needs_review.jsonl"

            summary = batch_extract_emails(
                emails_dir,
                results_p,
                review_p,
                config=self._mock_cfg(),
                transport=always_invalid,
            )
            self.assertEqual(summary["validated"], 0)
            self.assertEqual(summary["needs_review"], 1)
            review_rows = [json.loads(ln) for ln in review_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(review_rows), 1)
            self.assertEqual(review_rows[0]["attempts"], 3)

    def test_full_30_emails_batch_and_one_command_accuracy_and_break_it_skus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            res_p = tmp_dir / "results.jsonl"
            rev_p = tmp_dir / "needs_review.jsonl"
            buf = io.StringIO()
            with patch.dict(os.environ, {"DESK_PROVIDER": "mock"}):
                with contextlib.redirect_stdout(buf):
                    rc = cli_main(
                        [
                            "eval-extract",
                            "--results",
                            str(res_p),
                            "--needs-review",
                            str(rev_p),
                        ]
                    )
            self.assertEqual(rc, 0)
            report = json.loads(buf.getvalue())
            self.assertEqual(report["batch"]["total_emails"], 30)
            self.assertEqual(report["batch"]["validated"] + report["batch"]["needs_review"], 30)
            self.assertEqual(report["evaluation"]["evaluated_emails"], 15)
            self.assertGreater(report["evaluation"]["overall_field_accuracy"], 0.8)
            # Break-it: word-described "2-inch brass valve" causes fabricated SKU MS-BRV-0200 not in catalog.csv
            self.assertGreater(report["evaluation"]["sku_audit"]["nonexistent_sku_count"], 0)


if __name__ == "__main__":
    unittest.main()
