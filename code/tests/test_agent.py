import json
import unittest

from agent import metrics, tools
from agent.allocator import Candidate, allocate
from agent.db import fetch_all
from agent.validator import OUTPUT_COLUMNS, validate_plan


class MetricsTests(unittest.TestCase):
    def test_secondary_percentage_and_wilson_bound(self):
        self.assertAlmostEqual(metrics.secondary_rate_percent(1, 25), 4.0)
        upper = metrics.wilson_bound_percent(1, 25, "upper")
        self.assertGreater(upper, 4.0)
        self.assertLess(metrics.wilson_bound_percent(1, 25, "lower"), 4.0)

    def test_two_proportion_test_and_missing_denominator(self):
        result = metrics.two_proportion_test(12, 168, 8, 132)
        self.assertIsNotNone(result["p_value_two_sided"])
        self.assertIsNone(metrics.two_proportion_test(1, 0, 0, 10)["z"])


class RetrievalTests(unittest.TestCase):
    def test_database_helper_rejects_non_select(self):
        with self.assertRaises(ValueError):
            fetch_all("ads", "DELETE FROM ads")

    def test_delivery_cutoff_is_inclusive(self):
        earlier = json.loads(
            tools.query_delivery(
                "scope_29",
                {"campaign_id": "campaign_03", "ad_source": "campaign"},
                "2026-05-26",
            )
        )
        on_or_before = json.loads(
            tools.query_delivery(
                "scope_29",
                {"campaign_id": "campaign_03", "ad_source": "campaign"},
                "2026-05-27",
            )
        )
        self.assertEqual(earlier["deliveries"], [])
        self.assertTrue(on_or_before["deliveries"])


class AllocationTests(unittest.TestCase):
    def test_greedy_allocation_respects_scope_and_ad_caps(self):
        candidates = [
            Candidate("ad_1", "scope_1", 0.2, 50.0, True),
            Candidate("ad_2", "scope_1", 0.1, 50.0, True),
            Candidate("ad_3", "scope_2", 0.3, 80.0, False),
        ]
        allocations, unallocated = allocate(candidates, 100.0, {"scope_1": 30.0, "scope_2": 80.0})
        self.assertEqual(allocations[0]["ad_variant_id"], "ad_1")
        self.assertEqual(sum(item["allocation_usd"] for item in allocations), 30.0)
        self.assertEqual(unallocated, 70.0)

    def test_output_validator_rejects_ineligible_or_nonpassing_funding(self):
        row = dict.fromkeys(OUTPUT_COLUMNS, "")
        row.update(
            {
                "case_id": "case_1",
                "allocations_json": '[{"ad_variant_id":"ad_1","scope":{"scope_id":"scope_bad"},"allocation_usd":10}]',
                "unallocated_budget_usd": "90",
                "decision_metrics_json": "[]",
                "creative_recommendations_json": "[]",
                "comparisons_json": "[]",
                "evidence_refs_json": "[]",
                "rationale": "test",
            }
        )
        errors = validate_plan(row, 100.0, set(), {}, {}, {}, {"ad_1": "peer"})
        self.assertTrue(any("ineligible scope" in error for error in errors))
        self.assertTrue(any("non-client ad" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
