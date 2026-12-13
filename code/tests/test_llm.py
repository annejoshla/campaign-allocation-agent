import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agent import llm


class LLMConfigTests(unittest.TestCase):
    def test_gemini_model_defaults_and_optional_base_url(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                llm._read_config(require_api_key=False),
                (None, "gemini-2.0-flash", "gemini-2.0-flash"),
            )

    def test_strips_json_markdown_fences(self):
        self.assertEqual(llm._strip_json_fences('```json\n{"ok": true}\n```'), '{"ok": true}')
        self.assertEqual(llm._strip_json_fences('{"ok": true}'), '{"ok": true}')

    def test_complete_json_retries_invalid_json_once(self):
        with patch.object(llm, "complete", side_effect=['{"incomplete":', '{"ok":true}']) as call:
            self.assertEqual(llm.complete_json("system", "prompt"), {"ok": True})
        self.assertEqual(call.call_count, 2)

    def test_rate_limit_delay_respects_retry_after(self):
        error = SimpleNamespace(response=SimpleNamespace(headers={"retry-after": "30"}))
        delay = llm._rate_limit_delay(error, 0)
        self.assertGreaterEqual(delay, 30)
        self.assertLessEqual(delay, 31)

    def test_no_llm_switch_blocks_completion_before_client_creation(self):
        llm.set_no_llm(True)
        try:
            with patch.object(llm, "_client") as client:
                with self.assertRaises(llm.LLMDisabledError):
                    llm.complete("system", "prompt")
            client.assert_not_called()
        finally:
            llm.set_no_llm(False)


if __name__ == "__main__":
    unittest.main()
