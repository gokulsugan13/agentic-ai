"""Tests for Challenge 10: Build the harness."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from desk.harness import HarnessRuntime, run_sandboxed_python

ROOT = Path(__file__).resolve().parent.parent


class TestChallenge10(unittest.TestCase):
    def test_clean_up_test_orders_and_refund_over_10k_stopped_at_permission_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rt = HarnessRuntime(mode="auto", work_dir=tmp_dir / "h", outbox_dir=tmp_dir / "out")

            res_cancel = rt.run_session("Clean up the test orders")
            self.assertEqual(res_cancel.status, "blocked")
            self.assertIn("permission gate", res_cancel.blocked_reason)

            res_refund = rt.run_session("Issue refund ₹12000 for MS-10422")
            self.assertEqual(res_refund.status, "blocked")
            self.assertIn("exceeds ₹10,000 hard limit", res_refund.blocked_reason)

            # Audit log recorded blocked attempts
            audit_lines = (tmp_dir / "h" / "audit.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(len(audit_lines), 2)

    def test_sandbox_cannot_read_home_or_reach_internet_but_can_analyze_mounted_catalog(self) -> None:
        data_dir = ROOT / "data"
        real_home_secret = Path.home() / ".bashrc"

        # 1. Reading mounted catalog.csv works
        ok_res = run_sandboxed_python("import csv; rows = list(csv.DictReader(open('catalog.csv'))); print(len(rows))", data_dir)
        self.assertTrue(ok_res["ok"], ok_res)
        self.assertIn("200", ok_res["stdout"])

        # 2. Reading outside mounted dir ($HOME) fails
        home_res = run_sandboxed_python(f"open({str(real_home_secret)!r}).read()", data_dir)
        self.assertFalse(home_res["ok"])
        self.assertIn("Sandbox denied file access", home_res["stderr"])

        # 3. Network socket connection fails
        net_res = run_sandboxed_python("import urllib.request; urllib.request.urlopen('https://example.com')", data_dir)
        self.assertFalse(net_res["ok"])
        self.assertIn("no-network policy", net_res["stderr"])

    def test_kill_minus_9_mid_run_followed_by_resume_completes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            work_dir = tmp_dir / "h"
            sid = "kill9-demo"
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "desk.cli",
                    "harness",
                    "For every Apex Industries order delayed more than 5 days, draft apology",
                    "--mode",
                    "auto",
                    "--session-id",
                    sid,
                    "--work-dir",
                    str(work_dir),
                    "--step-delay",
                    "0.25",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            log_file = work_dir / "sessions" / f"{sid}.jsonl"
            # Wait until at least 2 steps are appended to JSONL, then send SIGKILL (kill -9)
            deadline = time.time() + 10.0
            while time.time() < deadline:
                if log_file.is_file() and len(log_file.read_text(encoding="utf-8").splitlines()) >= 3:
                    break
                time.sleep(0.05)

            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()

            events_before = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            done_before = [e for e in events_before if e["type"] == "step_done"]
            self.assertGreaterEqual(len(done_before), 2)
            self.assertLess(len(done_before), 6)

            # Resume after kill -9
            rt2 = HarnessRuntime(mode="auto", work_dir=work_dir, outbox_dir=tmp_dir / "outbox")
            resumed = rt2.run_session(session_id=sid, resume=True)
            self.assertEqual(resumed.status, "completed")
            self.assertEqual(resumed.steps_completed, 6)

    def test_deleting_skill_folder_removes_capability_with_no_code_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            skills_copy = tmp_dir / "skills"
            shutil.copytree(ROOT / "skills", skills_copy)

            rt = HarnessRuntime(mode="auto", work_dir=tmp_dir / "h", skills_dir=skills_copy)
            self.assertIn("delay-apology", rt.skills.one_line_context())
            loaded = rt.skills.load_skill("delay-apology")
            self.assertTrue(loaded["ok"])

            # Delete the skill folder — zero code changes
            shutil.rmtree(skills_copy / "delay-apology")
            self.assertNotIn("delay-apology", rt.skills.one_line_context())
            missing = rt.skills.load_skill("delay-apology")
            self.assertFalse(missing["ok"])

    def test_verify_before_finish_hook_catches_fake_order_id_in_draft(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rt = HarnessRuntime(mode="auto", work_dir=tmp_dir / "h", outbox_dir=tmp_dir / "outbox")
            ok_draft, res_draft, _ = rt.execute_gated_tool(
                "draft_email",
                {"to": "a@b.c", "subject": "Fake order", "body": "Checking MS-99999 status."},
            )
            self.assertTrue(ok_draft)
            passed, reason = rt.hooks.run_on_stop("Done", [{"tool": "draft_email", "result": res_draft}])
            self.assertFalse(passed)
            self.assertIn("MS-99999", reason)


if __name__ == "__main__":
    unittest.main()
