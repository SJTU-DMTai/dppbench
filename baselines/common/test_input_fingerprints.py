import unittest
from unittest.mock import Mock, patch
import types

import numpy as np
import pandas as pd

from baselines.common.input_fingerprints import frame_fingerprint, evaluate_with_fingerprints


class Model:
    def __init__(self):
        self.calls = 0

    def predict(self, X):
        self.calls += 1
        return X.iloc[:, 0].to_numpy()

    def evaluate(self, X, y, metrics=None):
        prediction = self.predict(X)
        return {"rmse": float(np.sqrt(np.mean((prediction-y)**2)))}


class InputFingerprintTest(unittest.TestCase):
    def test_schema_values_and_row_order_are_distinguished(self):
        frame = pd.DataFrame({"x": [1, 2], "y": [3, 4]})
        self.assertEqual(frame_fingerprint(frame), frame_fingerprint(frame.copy()))
        self.assertNotEqual(frame_fingerprint(frame), frame_fingerprint(frame.iloc[::-1]))
        self.assertNotEqual(frame_fingerprint(frame), frame_fingerprint(frame[["y", "x"]]))
        self.assertNotEqual(frame_fingerprint(frame), frame_fingerprint(frame.astype(float)))
        self.assertEqual(frame_fingerprint(frame), frame_fingerprint(frame.set_axis([9, 8])))

    def test_prediction_capture_has_no_extra_inference_and_restores_method(self):
        model = Model()
        frame = pd.DataFrame({"x": [1., 2.]})
        target = np.array([1., 2.])
        result = evaluate_with_fingerprints(model, frame, target, frame, target, ["rmse"])
        self.assertEqual(model.calls, 1)
        self.assertNotIn("predict", vars(model))
        self.assertEqual(result["rmse"], 0.)
        fp = result["input_fingerprints"]
        self.assertEqual(fp["train_features"], fp["validation_features"])
        self.assertIn("validation_predictions", fp)
        different = evaluate_with_fingerprints(
            model, frame, target, frame, target, ["rmse"], train_weight=np.array([1., 2.]))
        self.assertNotEqual(fp["model_input"], different["input_fingerprints"]["model_input"])

    def test_exception_restores_predict(self):
        model = Model()
        original = model.predict
        model.evaluate = lambda *a, **k: (_ for _ in ()).throw(ValueError("bad target"))
        frame = pd.DataFrame({"x": [1.]})
        with self.assertRaises(ValueError):
            evaluate_with_fingerprints(model, frame, [1.], frame, [1.], ["rmse"])
        self.assertEqual(model.predict, original)

    def test_executor_hook_is_opt_in_and_records_validation_ids(self):
        from baselines.common.executor import TrainingExecutor
        executor = TrainingExecutor.__new__(TrainingExecutor)
        frame = pd.DataFrame({"x": [1., 2.]})
        target = np.array([1., 2.])
        validation = pd.DataFrame({"id": [10, 20], "x": [1., 2.]})
        model = Model()
        executor.record_input_fingerprints = False
        result = executor._evaluate_tabular_validation(
            model, frame, target, frame, target, ["rmse"], validation, "id")
        self.assertNotIn("input_fingerprints", result)
        executor.record_input_fingerprints = True
        result = executor._evaluate_tabular_validation(
            model, frame, target, frame, target, ["rmse"], validation, "id")
        self.assertIn("validation_row_ids", result["input_fingerprints"])
        self.assertEqual(model.calls, 2)

    def test_training_executor_metrics_include_fingerprints_without_test_prediction(self):
        from baselines.common.executor import TrainingExecutor
        frame = pd.DataFrame({"id": [10, 20], "x": [1., 2.], "target": [1., 2.]})
        data = Mock(target_col="target", id_col="id")
        data.split.return_value = {"train": frame, "val": frame, "std_test": frame}
        executor = TrainingExecutor.__new__(TrainingExecutor)
        executor._working_yaml = "unused.yaml"
        executor._evaluate_std_test = False
        executor.record_input_fingerprints = True
        executor.data_name = "unit"
        executor._make_configured_data_instance = lambda: data
        executor._restrict_rec_training = lambda data: None
        executor._execution_profile = lambda data: {}
        executor._apply_fast_overrides = lambda config, model: None
        executor.get_model_config = lambda: {
            "model": "LightGBM", "model_params": {"task": "regression"},
            "train": {"metrics": ["rmse"]}}
        model = Model()
        model.model = object()
        model.fit = Mock(return_value=model)
        fake_models = types.ModuleType("dppbench.models")
        fake_models.LightGBMModel = Mock(return_value=model)
        for name in ("MLP", "TabNet", "TabTransformer", "FTTransformer", "SAINT"):
            setattr(fake_models, name, Mock())
        with patch.dict("sys.modules", {"dppbench.models": fake_models}):
            result = executor._run_tabular_training()
        self.assertTrue(result["success"], result["error"])
        self.assertIn("input_fingerprints", result["metrics"])
        self.assertEqual(model.calls, 1)
        self.assertEqual(model.fit.call_count, 1)
        self.assertNotIn("std_test_rmse", result["metrics"])


if __name__ == "__main__":
    unittest.main()
