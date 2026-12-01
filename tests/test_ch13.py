"""Tests for Challenge 13: Evals and observability."""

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
from desk.evals import online_eval_sample, run_eval_suite


class TestChallenge13(unittest.TestCase):
    def _mock_cfg(self) -> DeskConfig:
        return DeskConfig("mock", "mock-desk-v1", "", None, 10.0, 3)

    def test_eval_suite_54_tasks_3_trials_scorecard_and_judge_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t_dir = Path(tmp) / "traces"
            report = run_eval_suite(trials=3, prompt_variant="good", traces_dir=t_dir, config=self._mock_cfg())
            self.assertEqual(report["tasks_count"], 54)
            self.assertEqual(report["trials_per_task"], 3)
            self.assertGreaterEqual(report["pass_rate"], 0.90)
            self.assertTrue(report["ci_passed"])
            self.assertGreaterEqual(report["judge_human_agreement"], 0.90)
            self.assertGreater(report["trajectory_metrics"]["spans_count"], 150)

            traces_file = Path(report["traces_file"])
            self.assertTrue(traces_file.is_file())
            online = online_eval_sample(traces_file, sample_rate=0.2)
            self.assertGreater(online["sampled_traces"], 0)

    def test_bad_prompt_caught_by_ci_and_trace_points_to_failing_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t_dir = Path(tmp) / "traces"
            buf = io.StringIO()
            with patch.dict(os.environ, {"DESK_PROVIDER": "mock"}):
                with contextlib.redirect_stdout(buf):
                    rc = cli_main(["eval", "--trials", "1", "--prompt-variant", "bad", "--traces-dir", str(t_dir)])
            self.assertEqual(rc, 1)  # CI gate fails build!
            report = json.loads(buf.getvalue())
            self.assertFalse(report["ci_passed"])
            self.assertLess(report["pass_rate"], 0.85)
            self.assertGreater(len(report["failed_samples"]), 0)

            # Open trace for a failed task and pinpoint failing span
            failed_trace_id = report["failed_samples"][0]["trace_id"]
            spans = [
                json.loads(ln)
                for ln in Path(report["traces_file"]).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            matching = [s for s in spans if s["trace_id"] == failed_trace_id]
            self.assertTrue(any(s["status"] == "ERROR" for s in matching))


if __name__ == "__main__":
    unittest.main()
