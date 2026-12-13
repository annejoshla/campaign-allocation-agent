import unittest
from unittest.mock import patch

from agent import llm
from agent import run as runner


class NoLLMFallbackTests(unittest.TestCase):
    def test_rate_limit_replans_case_deterministically(self):
        request = {"case_id": "case_test", "budget_usd": "25"}
        validation = {
            "eligible_scope_ids": set(),
            "candidate_caps": {},
            "scope_caps": {},
            "secondary_pass": {},
            "ad_sources": {},
        }
        planned = {"case_id": "case_test", "_validation": validation}
        llm.set_no_llm(False)
        try:
            with patch.object(
                runner.planner,
                "plan_case",
                side_effect=[llm.LLMRateLimitExceeded("429"), planned],
            ) as plan_case:
                with patch.object(runner.validator, "validate_plan", return_value=[]):
                    result = runner._plan_one(request, no_llm=False)
            self.assertEqual(result["case_id"], "case_test")
            self.assertEqual([call.kwargs["stub"] for call in plan_case.call_args_list], [False, True])
            self.assertTrue(llm.is_no_llm())
        finally:
            llm.set_no_llm(False)


if __name__ == "__main__":
    unittest.main()
