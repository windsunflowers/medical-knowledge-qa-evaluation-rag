import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rag_system.services.evaluation import LLM_METRICS, process_single_evaluation, summarize_results


class EvaluationServiceTests(unittest.TestCase):
    def test_judge_receives_retrieved_context(self):
        scores = {key: {"score": 80, "reason": "test"} for key in LLM_METRICS}
        case = {"id": "GEN001", "query": "问题", "ground_truth": "参考答案"}
        with patch("rag_system.services.evaluation.rag_pipeline", return_value=("回答", "检索上下文")), \
             patch("rag_system.services.evaluation.evaluate_answer", return_value=scores) as judge:
            result = process_single_evaluation(case, "answer", "judge", None, None, None)
        judge.assert_called_once()
        self.assertEqual(result["retrieved_context"], "检索上下文")
        self.assertEqual(result["eval_result"], scores)

    def test_failed_judge_is_excluded_from_quality_scores(self):
        client = Mock()
        client.chat.completions.create.side_effect = TimeoutError("timeout")
        case = {"id": "GEN001", "query": "问题", "ground_truth": "参考答案"}
        with patch("rag_system.services.evaluation.rag_pipeline", return_value=("回答", "上下文")):
            result = process_single_evaluation(case, "answer", "judge", SimpleNamespace(client_ai=client), None, None)
        self.assertEqual(result["status"], "judge_failed")
        summary = summarize_results([result])
        self.assertEqual(summary["failed"], 1)
        self.assertTrue(all(score is None for score in summary["scores"].values()))
