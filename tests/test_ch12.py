"""Tests for Challenge 12: Multi-agent systems + A2A."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from desk.multiagent import AuditOrchestrator, TriageHandoffRouter

ROOT = Path(__file__).resolve().parent.parent


class TestChallenge12(unittest.TestCase):
    def test_quarterly_audit_finds_all_10_mismatches_faster_with_honest_token_multiple(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = AuditOrchestrator(work_dir=Path(tmp) / "ma", max_concurrency=4, batch_size=50)
            res = orch.run_quarterly_audit(include_baseline=True)

            self.assertEqual(res["orders_total"], 500)
            self.assertEqual(res["a2a_agent_card_name"], "meridian-pricing-auditor")
            self.assertEqual(res["pricing_mismatches_found"], 10)
            planted = json.loads((ROOT / "data" / "planted_mismatches.json").read_text(encoding="utf-8"))
            planted_ids = {p["order_id"] for p in planted}
            found_ids = {f["order_id"] for f in res["pricing_findings"]}
            self.assertEqual(found_ids, planted_ids)

            self.assertEqual(res["verifier"]["sampled"], 5)
            self.assertEqual(res["verifier"]["verified"], 5)
            self.assertEqual(res["verifier"]["false_positives"], 0)
            self.assertTrue(Path(res["summariser"]["summary_path"]).is_file())

            # Wall-clock faster than serial baseline, and honest token-cost multiple > 1x
            self.assertLess(res["multi_agent"]["wall_clock_ms"], res["single_agent_baseline"]["wall_clock_ms"])
            self.assertGreater(res["token_cost_multiple"], 1.5)

    def test_subagent_retry_and_partial_failure_resilience(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = AuditOrchestrator(work_dir=Path(tmp) / "ma", max_concurrency=4, batch_size=50)
            # Transient failure recovers via retry -> still finds all 10 mismatches
            res_retry = orch.run_quarterly_audit(fail_batch_once="batch_02", include_baseline=False)
            self.assertEqual(res_retry["pricing_mismatches_found"], 10)
            self.assertEqual(res_retry["partial_failures"], [])

            # Permanent timeout on one batch -> partial failure reported gracefully without crash
            res_partial = orch.run_quarterly_audit(permanently_fail_batch="batch_01", include_baseline=False)
            self.assertEqual(len(res_partial["partial_failures"]), 1)
            self.assertEqual(res_partial["partial_failures"][0]["batch"], "batch_01")

    def test_stretch_triage_handoff_router(self) -> None:
        router = TriageHandoffRouter()
        r1 = router.route("We were overcharged on MS-10255 invoice!")
        r2 = router.route("Can we return opened brass valves?")
        r3 = router.route("Where is delayed shipment MS-10101?")
        self.assertEqual(r1["handoff_to"], "pricing_specialist")
        self.assertEqual(r2["handoff_to"], "returns_specialist")
        self.assertEqual(r3["handoff_to"], "logistics_specialist")


if __name__ == "__main__":
    unittest.main()
