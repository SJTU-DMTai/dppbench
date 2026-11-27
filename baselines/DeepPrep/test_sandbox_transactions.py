"""CPU regressions for name collisions and transactional execution feedback."""
import pickle
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import yaml

from baselines.common.budget import BudgetExceededError
from baselines.common.data_ctx import DataContext, TableContext
from baselines.common.pipeline import PipelineStep
from baselines.DeepPrep.sandbox import Sandbox
from dppbench.operators.integration.rename_column import RenameColumn
from dppbench.operators.feature_engineering.select_feature import SelectFeature, strict_selection_scope


class TransactionData:
    def __init__(self):
        self.train_df = pd.DataFrame({"x": [1, 2], "target": [3, 4]})
        self.auxiliary_dfs = {}
        self.col_types = {}
        self.model_cfg = {}
        self.duplicate_result = False

    def run_pre_process(self, path):
        with open(path) as stream:
            config = yaml.safe_load(stream)
        for step in config["dag"]["ops"]:
            self.train_df = RenameColumn(**step["params"]).transform(self.train_df)
        if self.duplicate_result:
            self.train_df.columns = ["target", "target"]


class SandboxTransactionTest(unittest.TestCase):
    def sandbox(self, folder):
        sandbox = Sandbox.__new__(Sandbox)
        sandbox.data = TransactionData()
        sandbox.task_type = "tabular"
        sandbox.seed = 42
        sandbox._tmpdir = folder
        sandbox._ctx = DataContext("tabular", "unit", "main", tables={
            "main": TableContext("main", "primary", dtypes={"x": "int64", "target": "int64"},
                                 configured_target_col="target")})
        return sandbox

    def test_rename_collision_rejected_without_mutating_input(self):
        frame = pd.DataFrame({"_hour_idx": [1, 2], "_hour_ts": [3, 4]})
        original = frame.copy()
        with self.assertRaisesRegex(ValueError, "duplicate columns.*_hour_ts"):
            RenameColumn({"_hour_idx": "_hour_ts"}).transform(frame)
        pd.testing.assert_frame_equal(frame, original)

    def test_rename_swaps_are_atomic_and_missing_sources_still_ignored(self):
        frame = pd.DataFrame({"a": [1], "b": [2]})
        swapped = RenameColumn({"a": "b", "b": "a", "absent": "a"}).transform(frame)
        self.assertEqual(swapped.columns.tolist(), ["b", "a"])
        self.assertEqual(swapped.iloc[0].tolist(), [1, 2])
        pd.testing.assert_frame_equal(RenameColumn({"a": "a"}).transform(frame), frame)

    def test_rename_duplicate_input_rejected(self):
        frame = pd.DataFrame([[1, 2]], columns=["x", "x"])
        with self.assertRaisesRegex(ValueError, "unique input"):
            RenameColumn({"x": "y"}).transform(frame)

    def test_collision_returns_failure_then_valid_revision_succeeds(self):
        with tempfile.TemporaryDirectory() as folder:
            sandbox = self.sandbox(folder)
            sandbox.data.train_df["existing"] = [5, 6]
            original = sandbox.data.train_df.copy()
            failed = sandbox.execute_chain([PipelineStep("RenameColumn", params={"rename_map": {"x": "existing"}})])
            self.assertFalse(failed.success)
            self.assertIn("duplicate columns", failed.error)
            self.assertIsNone(failed.snapshot)
            pd.testing.assert_frame_equal(sandbox.data.train_df, original)
            corrected = sandbox.execute_chain([PipelineStep("RenameColumn", params={"rename_map": {"x": "feature"}})])
            self.assertTrue(corrected.success, corrected.error)
            self.assertEqual(corrected.obs.columns, ["feature", "target", "existing"])
            self.assertEqual(pickle.loads(corrected.snapshot).train_df.columns.tolist(), corrected.obs.columns)

    def test_duplicate_output_from_any_operator_is_rolled_back(self):
        with tempfile.TemporaryDirectory() as folder:
            sandbox = self.sandbox(folder)
            sandbox.data.duplicate_result = True
            original = sandbox.data.train_df.copy()
            result = sandbox.execute_chain([PipelineStep("RenameColumn", params={"rename_map": {"x": "feature"}})])
            self.assertFalse(result.success)
            self.assertIn("duplicate columns", result.error)
            pd.testing.assert_frame_equal(sandbox.data.train_df, original)

    def test_failed_strict_selection_rolls_back_earlier_mutations(self):
        def run_pre_process(data, path):
            data.train_df = RenameColumn({"x": "renamed"}).transform(data.train_df)
            # The preceding mutation must be rolled back when this selector fails.
            SelectFeature(method="model", target_col="missing", k=1).transform(data.train_df)

        with tempfile.TemporaryDirectory() as folder:
            sandbox = self.sandbox(folder)
            original = sandbox.data.train_df.copy()
            with strict_selection_scope(), patch.object(TransactionData, "run_pre_process", run_pre_process):
                result = sandbox.execute_chain([
                    PipelineStep("SelectFeature", params={"method": "model", "target_col": "missing", "k": 1})])
            self.assertFalse(result.success)
            self.assertIn("target_col 'missing' is absent", result.error)
            self.assertIsNone(result.snapshot)
            pd.testing.assert_frame_equal(sandbox.data.train_df, original)

    def test_observation_failure_and_budget_exception_restore_data(self):
        for error in (RuntimeError("profile failed"), BudgetExceededError("cap")):
            with self.subTest(error=error), tempfile.TemporaryDirectory() as folder:
                sandbox = self.sandbox(folder)
                original = sandbox.data.train_df.copy()
                with patch.object(sandbox, "_observe", side_effect=error):
                    if isinstance(error, BudgetExceededError):
                        with self.assertRaises(BudgetExceededError):
                            sandbox.execute_chain([PipelineStep("RenameColumn", params={"rename_map": {"x": "feature"}})])
                    else:
                        result = sandbox.execute_chain([PipelineStep("RenameColumn", params={"rename_map": {"x": "feature"}})])
                        self.assertFalse(result.success)
                        self.assertIn("profile failed", result.error)
                pd.testing.assert_frame_equal(sandbox.data.train_df, original)

    def test_snapshot_failure_is_rolled_back(self):
        with tempfile.TemporaryDirectory() as folder:
            sandbox = self.sandbox(folder)
            initial = sandbox.snapshot()
            with patch.object(sandbox, "snapshot", side_effect=[initial, RuntimeError("snapshot failed")]):
                result = sandbox.execute_chain([PipelineStep("RenameColumn", params={"rename_map": {"x": "feature"}})])
            self.assertFalse(result.success)
            self.assertIn("snapshot failed", result.error)
            pd.testing.assert_frame_equal(sandbox.data.train_df, pickle.loads(initial).train_df)

    def test_restore_failure_does_not_change_cursor_materialized_data(self):
        with tempfile.TemporaryDirectory() as folder:
            sandbox = self.sandbox(folder)
            previous = sandbox.data
            broken = TransactionData()
            broken.train_df.columns = ["x", "x"]
            with self.assertRaisesRegex(ValueError, "duplicate columns"):
                sandbox.restore(pickle.dumps(broken))
            self.assertIs(sandbox.data, previous)

    def test_auxiliary_duplicate_columns_are_reported_explicitly(self):
        with tempfile.TemporaryDirectory() as folder:
            sandbox = self.sandbox(folder)
            sandbox.data.auxiliary_dfs["lookup"] = pd.DataFrame([[1, 2]], columns=["x", "x"])
            with self.assertRaisesRegex(ValueError, "lookup.*duplicate columns"):
                sandbox._observe()
