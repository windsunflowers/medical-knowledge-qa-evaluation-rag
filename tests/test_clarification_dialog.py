"""Tests for proactive clarification dialog detection and submission."""
from __future__ import annotations

import unittest

from rag_system.ui.app import _extract_clarification_questions


class ClarificationDetectionTests(unittest.TestCase):
    def test_detects_one_or_two_clarification_questions_without_sources(self):
        self.assertEqual(
            _extract_clarification_questions("主要是哪里疼？\n\n持续多久了？", []),
            ["主要是哪里疼？", "持续多久了？"],
        )
        self.assertEqual(
            _extract_clarification_questions("您目前最明显的不适是什么？", None),
            ["您目前最明显的不适是什么？"],
        )

    def test_ignores_normal_answers_and_error_fallback(self):
        self.assertEqual(
            _extract_clarification_questions("主要是哪里疼？", ["【疾病名称】腹痛"]),
            [],
        )
        self.assertEqual(
            _extract_clarification_questions("暂时无法处理这条消息，请稍后重新发送。", []),
            [],
        )
        self.assertEqual(
            _extract_clarification_questions("问题1？\n问题2？\n问题3？", []),
            [],
        )


if __name__ == "__main__":
    unittest.main()
