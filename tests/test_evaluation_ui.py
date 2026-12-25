"""Exercise generated-case LLM evaluation without external requests."""
import unittest
from streamlit.testing.v1 import AppTest

SCRIPT = '''
import streamlit as st
from types import SimpleNamespace as NS
import rag_system.ui.evaluation_panel as panel
from rag_system.services.evaluation import LLM_METRICS
st.session_state.setdefault("knowledge_base", NS())
st.session_state.setdefault("chunks", [])
panel._medical_collection = lambda: NS()
def process(case, rag_model, judge_model, resources, kb, collection):
    return {"case_id":case["id"], "query":case["query"], "ground_truth":case["ground_truth"],
            "rag_ans":"回答", "eval_result":{k:{"score":88,"reason":"mock"} for k in LLM_METRICS},
            "status":"ok", "error":None, "retrieved_context":"context", "elapsed_seconds":0.01}
panel.process_single_evaluation = process
panel.load_local_questions = lambda: (
    [{"id":f"MED{i:03}", "query":f"问题{i}", "ground_truth":"参考答案"} for i in range(100)],
    {"benchmark_id":"test-local-100", "version":"test-v1", "dataset_sha256":"test-hash"})
panel.generate_evaluation_dataset = lambda *a, **kw: [
    {"query":"生成题", "ground_truth":"参考答案"},
    {"query":"生成题", "ground_truth":"重复答案"}]
panel.render_evaluation_tab(NS(), "answer-model", "generator-model", "judge-model")
'''

class EvaluationUiTests(unittest.TestCase):
    def test_generated_cases_are_deduplicated_and_evaluated(self):
        app = AppTest.from_string(SCRIPT, default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, str(app.exception))
        self.assertEqual(app.radio(key="llm_case_source").value, "本地 100 题")
        self.assertEqual(len(app.dataframe[0].value), 100)
        app.radio(key="llm_case_source").set_value("模型生成题目").run()
        app.button(key="generate_evaluation_cases").click().run()
        self.assertEqual(len(app.session_state["test_cases"]), 1)
        app.button(key="run_evaluation_llm").click().run()
        self.assertEqual(len(app.exception), 0, str(app.exception))
        report = app.session_state["evaluation_report_llm"]
        self.assertEqual(report["summary"]["success"], 1)
        self.assertEqual(report["summary"]["scores"]["faithfulness"], 88)
        self.assertEqual(report["judge_model"], "judge-model")

    def test_local_question_subset_uses_llm_judge(self):
        app = AppTest.from_string(SCRIPT, default_timeout=30).run()
        app.slider[0].set_value((1, 2)).run()
        app.button(key="run_evaluation_llm").click().run()
        self.assertEqual(len(app.exception), 0, str(app.exception))
        report = app.session_state["evaluation_report_llm"]
        self.assertEqual(report["summary"]["success"], 2)
        self.assertEqual(report["scoring_mode"], "llm")
        self.assertEqual(report["dataset"]["benchmark_id"], "test-local-100")
        app.radio(key="llm_case_source").set_value("模型生成题目").run()
        self.assertTrue(any("历史结果" in item.value for item in app.warning))

if __name__ == "__main__":
    unittest.main()
