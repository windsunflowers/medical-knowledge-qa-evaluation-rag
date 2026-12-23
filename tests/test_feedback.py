"""Tests for explicit answer feedback persistence and Streamlit UI controls."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from rag_system.services.feedback import (
    DISLIKE_REASON_BY_LABEL,
    DISLIKE_REASON_LABELS,
    get_feedback_summary,
    list_feedback,
    sanitize_text,
    save_feedback,
)


class FeedbackStorageTests(unittest.TestCase):
    def test_save_upsert_and_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "feedback.db"

            # 1) Thumbs up
            save_feedback(
                turn_id="t1",
                session_id="s1",
                rating="up",
                rag_model="qwen-plus",
                user_query="痛风挂什么科？我的手机号是13812345678",
                assistant_answer="风湿免疫科、内分泌科",
                cited_diseases=["痛风"],
                db_path=db_path,
            )
            # 2) Thumbs down initially without reason, then updated with reason + comment
            save_feedback(
                turn_id="t2",
                session_id="s1",
                rating="down",
                rag_model="qwen-plus",
                user_query="胃溃疡忌吃什么？",
                assistant_answer="未收录相关信息",
                cited_diseases=["胃溃疡"],
                db_path=db_path,
            )
            reason = DISLIKE_REASON_LABELS[0]
            saved = save_feedback(
                turn_id="t2",
                session_id="s1",
                rating="down",
                rag_model="qwen-plus",
                user_query="胃溃疡忌吃什么？",
                assistant_answer="未收录相关信息",
                cited_diseases=["胃溃疡"],
                reason_label=reason,
                comment="希望列出具体忌口食物",
                db_path=db_path,
            )
            self.assertEqual(saved["reason_code"], DISLIKE_REASON_BY_LABEL[reason]["code"])

            records = list_feedback(db_path=db_path)
            self.assertEqual(len(records), 2)
            by_id = {r["turn_id"]: r for r in records}
            self.assertNotIn("13812345678", by_id["t1"]["user_query"])
            self.assertIn("138****5678", by_id["t1"]["user_query"])
            self.assertEqual(by_id["t2"]["reason_label"], reason)
            self.assertEqual(by_id["t2"]["comment"], "希望列出具体忌口食物")

            summary = get_feedback_summary(db_path=db_path)
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["up"], 1)
            self.assertEqual(summary["down"], 1)
            self.assertEqual(summary["reason_counts"][reason], 1)

            # 3) Clearing rating excludes record from active counts
            save_feedback(turn_id="t1", session_id="s1", rating=None, db_path=db_path)
            summary_after = get_feedback_summary(db_path=db_path)
            self.assertEqual(summary_after["total"], 1)
            self.assertEqual(summary_after["up"], 0)

    def test_sanitize_masks_phone_and_id_card(self):
        masked = sanitize_text("联系13900001234，证件11010119900101123X")
        self.assertIn("139****1234", masked)
        self.assertIn("1101**********23X", masked)


class FeedbackUiTests(unittest.TestCase):
    def test_thumbs_down_expands_reason_tags_and_optional_comment(self):
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "ui_feedback.db"
            script = f"""
import streamlit as st
from pathlib import Path
import rag_system.services.feedback as fb
import rag_system.ui.app as app_ui

db = Path({str(db_path)!r})
orig_save = fb.save_feedback
app_ui.save_feedback = lambda **kw: orig_save(**kw, db_path=db)

st.session_state.setdefault("session_id", "test-sess")
st.session_state.setdefault("messages", [
    {{"role": "user", "content": "胃溃疡不能吃什么？"}},
    {{
        "turn_id": "turn-001",
        "role": "assistant",
        "query": "胃溃疡不能吃什么？",
        "rag_model": "qwen-plus",
        "content": "根据现有知识库未收录该信息。",
        "sources": [],
        "feedback": {{}},
    }},
])
app_ui.render_chat_tab(None, "qwen-plus")
"""
            at = AppTest.from_string(script, default_timeout=30).run()
            self.assertEqual(len(at.exception), 0, str(at.exception))
            # Initially no comment text_input shown before thumbs-down
            self.assertEqual(len(at.text_input), 0)

            # Select thumbs down (value=0) via session_state or widget API
            if hasattr(at, "feedback") and len(at.feedback) > 0:
                at.feedback(key="fb_thumb_turn-001").set_value(0).run()
            else:
                at.session_state["fb_thumb_turn-001"] = 0
                at.run()

            self.assertEqual(len(at.exception), 0, str(at.exception))
            # Comment input & submit button appear after thumbs down
            self.assertEqual(len(at.text_input), 1)
            self.assertEqual(len(at.button), 1)

            # Pick a dislike reason and add an optional comment
            chosen = DISLIKE_REASON_LABELS[0]
            at.session_state["fb_reason_turn-001"] = chosen
            at.text_input(key="fb_comment_turn-001").set_value("缺少忌口食物清单").run()
            at.button(key="fb_submit_turn-001").click().run()
            self.assertEqual(len(at.exception), 0, str(at.exception))

            records = list_feedback(db_path=db_path)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["rating"], "down")
            self.assertEqual(records[0]["reason_label"], chosen)
            self.assertEqual(records[0]["reason_code"], "coverage_or_recall")
            self.assertEqual(records[0]["comment"], "缺少忌口食物清单")


if __name__ == "__main__":
    unittest.main()
