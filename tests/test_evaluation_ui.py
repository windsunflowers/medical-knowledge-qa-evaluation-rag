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
panel.generate_evaluation_dataset = lambda *a, **kw: [
    {"query":"生成题", "ground_truth":"参考答案"},
    {"query":"生成题", "ground_truth":"重复答案"}]
panel.render_evaluation_tab(NS(), "answer-model", "generator-model", "judge-model")
'''

class EvaluationUiTests(unittest.TestCase):
    def test_generated_cases_are_deduplicated_and_evaluated(self):
        app = AppTest.from_string(SCRIPT, default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, str(app.exception))
        self.assertEqual(len(app.radio), 0)
        app.button(key="generate_evaluation_cases").click().run()
        self.assertEqual(len(app.session_state["test_cases"]), 1)
        app.button(key="run_evaluation_llm").click().run()
        self.assertEqual(len(app.exception), 0, str(app.exception))
        report = app.session_state["evaluation_report_llm"]
        self.assertEqual(report["summary"]["success"], 1)
        self.assertEqual(report["summary"]["scores"]["faithfulness"], 88)
        self.assertEqual(report["judge_model"], "judge-model")

if __name__ == "__main__":
    unittest.main()
