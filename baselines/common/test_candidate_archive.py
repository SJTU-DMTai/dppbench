import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from baselines.common.budget import BudgetExceededError
from baselines.common.candidate_archive import CandidateArchive, ArchivedEvaluator, effective_key
from baselines.common.pipeline import Pipeline, PipelineStep


def candidate(source="s0", op="o1", method="median", table="main"):
    return Pipeline([PipelineStep("HandleMV", params={"method": method}, id=op, prev=[source])],
                    sources=[{"id": source, "table": table}], train_prev=[op])


class CandidateArchiveTest(unittest.TestCase):
    def test_distinct_dags_can_share_model_input_and_prediction(self):
        archive = CandidateArchive()
        evaluator = Mock(metric_key="rmse")
        evaluator.evaluate_for_agent.return_value = (-120., {
            "rmse": 120., "input_fingerprints": {
                "model_input": "same_features_labels_weights",
                "validation_predictions": "same_predictions"}}, None)
        archive.evaluate(candidate(method="median"), evaluator)
        archive.evaluate(candidate(method="mean"), evaluator)
        summary = archive.summary()
        self.assertEqual(summary["distinct_candidates"], 2)
        self.assertEqual(summary["candidates_with_input_fingerprints"], 2)
        self.assertEqual(summary["distinct_model_inputs"], 1)
        self.assertEqual(summary["distinct_validation_predictions"], 1)
        self.assertEqual(summary["input_equivalent_candidates"], 1)
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 2)
        self.assertIn("DATA EQUIVALENCE", archive.feedback())
        self.assertIn('"input_group_size": 2', archive.feedback())

    def test_feedback_groups_equivalent_inputs_without_reusing_scores(self):
        archive = CandidateArchive()
        evaluator = Mock(metric_key="auc")
        evaluator.evaluate_for_agent.side_effect = [
            (.8, {"input_fingerprints": {"model_input": "a", "validation_predictions": "p"}}, None),
            (.9, {"input_fingerprints": {"model_input": "a", "validation_predictions": "p"}}, None),
            (.7, {"input_fingerprints": {"model_input": "b", "validation_predictions": "p"}}, None)]
        for method in ("mean", "median", "mode"):
            record, _ = archive.evaluate(candidate(method=method), evaluator)
        info = archive.input_equivalence(record)
        self.assertEqual(info["same_model_input_count"], 0)
        self.assertEqual(info["same_validation_prediction_count"], 2)
        feedback = archive.feedback()
        self.assertIn("0.9", feedback)
        self.assertIn("0.7", feedback)
        self.assertNotIn('"fitness": 0.8', feedback)
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 3)

    def test_failed_and_missing_fingerprints_do_not_claim_input_equivalence(self):
        archive = CandidateArchive()
        evaluator = Mock(metric_key="auc")
        evaluator.evaluate_for_agent.side_effect = [
            (.8, {}, None), (None, {"input_fingerprints": {"model_input": "a"}}, "failed")]
        archive.evaluate(candidate(), evaluator)
        record, _ = archive.evaluate(candidate(method="mean"), evaluator)
        self.assertEqual(archive.input_equivalence(record), {})
        self.assertEqual(archive.summary()["input_equivalent_candidates"], 0)
        self.assertNotIn("DATA EQUIVALENCE", archive.feedback())

    def test_input_feedback_can_be_disabled_without_changing_evaluation(self):
        archive = CandidateArchive(input_feedback=False)
        evaluator = Mock(metric_key="auc")
        evaluator.evaluate_for_agent.return_value = (.8, {"input_fingerprints": {"model_input": "a"}}, None)
        archive.evaluate(candidate(), evaluator)
        archive.evaluate(candidate(method="mean"), evaluator)
        self.assertNotIn("DATA EQUIVALENCE", archive.feedback())
        self.assertNotIn("input_group_size", archive.feedback())
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 2)

    def test_execution_key_preserves_parameters_sources_edges(self):
        self.assertEqual(effective_key(candidate()), effective_key(candidate("s8", "repair1")))
        self.assertNotEqual(effective_key(candidate()), effective_key(candidate(method="mean")))
        self.assertNotEqual(effective_key(candidate()), effective_key(candidate(table="item")))
        branched = candidate()
        branched.sources.append({"id": "s1", "table": "item"})
        branched.steps[0].prev.append("s1")
        self.assertNotEqual(effective_key(candidate()), effective_key(branched))

    def test_shared_cache_feedback_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = CandidateArchive(folder)
            evaluator = Mock(metric_key="auc")
            evaluator.evaluate_for_agent.side_effect = [(.6, {"auc": .6}, None), (.7, {"auc": .7}, None)]
            wrapped = ArchivedEvaluator(evaluator, archive)
            wrapped.evaluate_for_agent(candidate())
            wrapped.evaluate_for_agent(candidate("s8", "repair1"))
            wrapped.evaluate_for_agent(candidate(method="mean"))
            self.assertEqual(evaluator.evaluate_for_agent.call_count, 2)
            self.assertIn("0.7", archive.feedback())
            self.assertIn("median", archive.feedback())
            archive.save()
            result = json.loads(Path(folder, "candidate_archive.json").read_text())
            self.assertEqual(result["summary"]["duplicate_requests"], 1)
            self.assertEqual(result["summary"]["successful_candidates"], 2)

    def test_failure_cached_but_budget_exception_not_cached(self):
        archive = CandidateArchive()
        evaluator = Mock(metric_key="auc")
        evaluator.evaluate_for_agent.side_effect = [(None, {}, "bad columns"), BudgetExceededError("cap")]
        archive.evaluate(candidate(), evaluator)
        archive.evaluate(candidate("s8", "o8"), evaluator)
        with self.assertRaises(BudgetExceededError):
            archive.evaluate(candidate(method="mean"), evaluator)
        self.assertEqual(len(archive.records), 1)
        self.assertIn("bad columns", archive.feedback())

    def test_observation_mode_does_not_deduplicate_training(self):
        archive = CandidateArchive()
        evaluator = Mock(metric_key="auc")
        evaluator.evaluate_for_agent.return_value = (.6, {}, None)
        archive.evaluate(candidate(), evaluator, reuse=False)
        archive.evaluate(candidate(), evaluator, reuse=False)
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 2)
        self.assertEqual(archive.summary()["duplicate_requests"], 1)


if __name__ == "__main__":
    unittest.main()
