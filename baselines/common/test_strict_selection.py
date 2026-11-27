"""Focused selection-contract tests with real CPU operators, no model checkpoint."""
import random
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from baselines.BAT.action import _parse_chain_safe
from baselines.DeepPrep.test_deepprep_protocol import _ctx
from baselines.DeepPrep.tree_agent import chain_to_steps, ChainParseError
from baselines.common.search_cost import SearchCost, search_cost_scope
from dppbench.operators.feature_engineering.select_feature import (
    SelectFeature, strict_selection_scope,
)


class StrictSelectionTest(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({"x1": [1., 2., 3., 4.], "x2": [2., 3., 1., 4.],
                             "target": [1., 2., 3., 4.]})

    def test_legacy_other_callers_keep_previous_missing_target_behavior(self):
        frame = self.frame()
        op = SelectFeature(method="model", exclude_cols=["target"])
        pd.testing.assert_frame_equal(op.transform(frame), frame)

    def test_missing_label_rejected_before_operator_execution_in_both_parsers(self):
        chain = 'SelectFeature(method="model", exclude_cols=["target"])'
        with self.assertRaisesRegex(ChainParseError, "require target_col"):
            chain_to_steps(chain, _ctx(), random.Random(1), strict_instances=True, strict_selection=True)
        steps, error = _parse_chain_safe(chain, _ctx(), random.Random(1), strict_selection=True)
        self.assertEqual(steps, [])
        self.assertIn("require target_col", error)
        self.assertTrue(chain_to_steps(chain, _ctx(), random.Random(1), strict_instances=True))

    def test_strict_scope_rejects_bad_target_estimator_score_and_count(self):
        cases = [
            dict(method="model"),
            dict(method="model", target_col="target", estimator="invented"),
            dict(method="univariate", target_col="target", score_func="invented"),
            dict(method="model", target_col="target", k=0),
            dict(method="rfe", target_col="target", n_features_to_select=-1),
        ]
        with strict_selection_scope():
            for params in cases:
                with self.subTest(params=params), self.assertRaises(ValueError):
                    SelectFeature(**params)
        self.assertFalse(SelectFeature().strict_)

    def test_missing_input_label_or_features_raises_without_marking_fit_successful(self):
        with strict_selection_scope():
            for frame in (self.frame().drop(columns="target"), self.frame()[["target"]]):
                op = SelectFeature(method="model", target_col="target", k=1)
                with self.assertRaisesRegex(ValueError, "absent|no eligible"):
                    op.transform(frame)
                self.assertFalse(op.fitted_)

    def test_fit_exception_is_not_reported_as_successful_passthrough(self):
        with strict_selection_scope():
            op = SelectFeature(method="model", target_col="target", k=1)
        estimator = Mock()
        estimator.fit.side_effect = RuntimeError("fit error")
        with patch.object(op, "_estimator", return_value=estimator):
            with self.assertRaisesRegex(ValueError, "fit failed.*fit error"):
                op.transform(self.frame())
        self.assertFalse(op.fitted_)
        self.assertIsNone(op.keep_cols_)

    def test_keep_all_is_diagnosed_without_fitting_an_auxiliary_model(self):
        frame = self.frame()
        cost = SearchCost("BAT")
        with strict_selection_scope(), search_cost_scope(cost):
            op = SelectFeature(method="model", target_col="target", k=100)
            with patch.object(op, "_estimator") as estimator:
                pd.testing.assert_frame_equal(op.transform(frame), frame)
                pd.testing.assert_frame_equal(op.transform(frame), frame)
                estimator.assert_not_called()
        self.assertEqual(cost.operations["search/feature_selection"]["fit_calls"], 1)
        self.assertEqual(cost.operations["search/feature_selection"]["unchanged_feature_sets"], 1)

    def test_variance_fits_train_only_then_preserves_validation_columns(self):
        train = pd.DataFrame({"constant": [1., 1., 1.], "x": [1., 2., 3.], "target": [1., 2., 3.]})
        val = pd.DataFrame({"constant": [1., 2.], "x": [1., 1.], "target": [4., 4.]})
        with strict_selection_scope():
            op = SelectFeature(method="variance", target_col="target")
        self.assertEqual(op.transform(train).columns.tolist(), ["x", "target"])
        self.assertEqual(op.transform(val).columns.tolist(), ["x", "target"])
        self.assertEqual(op.keep_cols_, ["x", "target"])

    def test_supervised_selection_fits_once_and_reuses_training_feature_subset(self):
        train = self.frame()
        val = train.copy()
        val["x1"] = [100., 200., 300., 400.]
        estimator = Mock(spec=["fit", "feature_importances_"])
        estimator.fit.return_value = estimator
        estimator.feature_importances_ = [0.1, 0.9]
        with strict_selection_scope():
            op = SelectFeature(method="model", target_col="target", k=1)
        with patch.object(op, "_estimator", return_value=estimator):
            selected_train = op.transform(train)
            selected_val = op.transform(val)
        estimator.fit.assert_called_once()
        pd.testing.assert_frame_equal(estimator.fit.call_args.args[0], train[["x1", "x2"]])
        pd.testing.assert_series_equal(estimator.fit.call_args.args[1], train["target"])
        pd.testing.assert_frame_equal(selected_train, train[["target", "x2"]])
        pd.testing.assert_frame_equal(selected_val, val[["target", "x2"]])

    def test_scope_is_nested_and_restored_after_exception(self):
        with strict_selection_scope():
            self.assertTrue(SelectFeature().strict_)
            with strict_selection_scope(False):
                self.assertFalse(SelectFeature().strict_)
            self.assertTrue(SelectFeature().strict_)
        with self.assertRaises(RuntimeError):
            with strict_selection_scope():
                raise RuntimeError("exit")
        self.assertFalse(SelectFeature().strict_)


if __name__ == "__main__":
    unittest.main()
