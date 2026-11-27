import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from baselines.common.search_diagnostics import append_record, phase_evaluation_allowance


class SearchDiagnosticsTests(unittest.TestCase):
    def make_evaluator(self):
        from baselines.common.evaluator import PipelineEvaluator
        from baselines.common.search_evaluator import SearchPipelineEvaluator
        with patch.object(PipelineEvaluator, "__init__", return_value=None):
            evaluator = SearchPipelineEvaluator.__new__(SearchPipelineEvaluator)
            evaluator._executor = Mock()
            evaluator.__init__("unit", "unit", small_n=0)
        evaluator._cache = {}
        return evaluator

    def test_diagnostics_survive_snapshot_and_small_n_changes(self):
        evaluator = self.make_evaluator()
        counts = evaluator.diagnostic_counts
        counts["score_requests"] = 3
        evaluator.diagnostics_path = "events.jsonl"
        snapshot = Mock()
        evaluator._search_snapshot = snapshot
        evaluator.set_small_n(10)
        snapshot.close.assert_called_once()
        self.assertIs(evaluator.diagnostic_counts, counts)
        self.assertEqual(counts["score_requests"], 3)
        self.assertEqual(evaluator.diagnostics_path, "events.jsonl")

    def test_unsampled_evaluator_counts_cache_hits_and_prefixes(self):
        from baselines.common.evaluator import EvaluationResult, PipelineEvaluator
        from baselines.common.pipeline import Pipeline
        evaluator = self.make_evaluator()
        evaluator.scoring_method = "fast_train"
        evaluator.evaluation_count = 0
        pipeline = Pipeline([])
        result = EvaluationResult(success=True, fitness=.7, metrics={})

        def score(candidate, method):
            evaluator._cache[f"fast_train:{candidate.hash()}"] = result
            return result

        with tempfile.TemporaryDirectory() as temp:
            evaluator.diagnostics_path = Path(temp)/"events.jsonl"
            with patch.object(PipelineEvaluator, "evaluate", side_effect=score):
                evaluator.evaluate(pipeline)
                evaluator.evaluate(pipeline)
            with patch.object(PipelineEvaluator, "run_preprocessing",
                              side_effect=RuntimeError("bad prefix")):
                with self.assertRaisesRegex(RuntimeError, "bad prefix"):
                    evaluator.run_preprocessing(pipeline)
            rows = [json.loads(line) for line in evaluator.diagnostics_path.read_text().splitlines()]
        self.assertEqual([row["cache_hit"] for row in rows[:2]], [False, True])
        self.assertEqual(evaluator.diagnostic_counts["score_requests"], 2)
        self.assertEqual(evaluator.diagnostic_counts["score_cache_hits"], 1)
        self.assertEqual(evaluator.diagnostic_counts["prefix_requests"], 1)
        self.assertEqual(rows[2]["error"], "RuntimeError: bad prefix")

    def test_reserve_never_mutates_global_budget(self):
        budget = SimpleNamespace(max_evaluations=100, evaluations_used=7)
        self.assertEqual(phase_evaluation_allowance(budget, 21), 72)
        self.assertEqual((budget.max_evaluations, budget.evaluations_used), (100, 7))
        self.assertEqual(phase_evaluation_allowance(budget, 200), 0)
        self.assertIsNone(phase_evaluation_allowance(None, 21))

    def test_records_are_append_only_and_nonfinite_values_are_null(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"events.jsonl"
            append_record(path, {"fitness": float("-inf"), "losses": [float("nan")]})
            append_record(path, {"fitness": .7})
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows, [{"fitness": None, "losses": [None]}, {"fitness": .7}])


if __name__ == "__main__":
    unittest.main()
