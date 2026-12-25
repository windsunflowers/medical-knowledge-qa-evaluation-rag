import unittest
from unittest.mock import patch

from rag_system.services.emergency import detect_emergency, EMERGENCY_MESSAGE
from rag_system.ui import app


class EmergencyTests(unittest.TestCase):
    def test_recognizes_representative_emergencies(self):
        for query in (
            "家人突然胸痛，喘不上气", "他叫不醒，没有呼吸", "伤口血流不止",
            "突然一侧无力，说不出话", "我不想活了", "我吃了一整瓶安眠药",
            "她呼吸困难", "病人中毒了", "我胸口痛怎么办", "我说不清话",
        ):
            with self.subTest(query=query):
                self.assertTrue(detect_emergency(query))

    def test_ordinary_queries_do_not_trigger_these_rules(self):
        for query in ("水痘应该挂什么科？", "最近不舒服，该怎么办？", "痛风有哪些症状？"):
            with self.subTest(query=query):
                self.assertFalse(detect_emergency(query))

    def test_emergency_bypasses_model_and_retrieval(self):
        messages = [{"role": "user", "content": "突然胸痛，喘不上气"}]
        with patch.object(app.st, "session_state", {}), \
             patch.object(app.st, "rerun") as rerun, \
             patch.object(app, "rag_pipeline_stream") as pipeline:
            app._generate_assistant_response(None, "test", messages)
        pipeline.assert_not_called()
        rerun.assert_called_once()
        self.assertTrue(messages[-1]["is_emergency"])
        self.assertEqual(messages[-1]["content"], EMERGENCY_MESSAGE)
        self.assertIn("120", messages[-1]["content"])


if __name__ == "__main__":
    unittest.main()
