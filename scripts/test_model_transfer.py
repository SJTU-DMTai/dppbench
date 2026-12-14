"""Regression coverage for timestamp inputs and held-out isolation in transfer HPO."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from baselines.common.data_loader import DATASET_REGISTRY, import_class
from baselines.common.pipeline import Pipeline
from scripts import final_model_hpo
from scripts import evaluate_model_transfer as transfer


@pytest.mark.parametrize("task", ["citibike_jc_hourly", "nyc_taxi_hourly"])
@pytest.mark.parametrize("model", ["LSTM", "GRU", "Transformer", "MLP", "TabNet", "TabTransformer", "FTTransformer"])
def test_hourly_transfer_hpo(task, model, tmp_path, monkeypatch):
    task_dir = Path(__file__).resolve().parents[1] / "dppbench" / "tasks" / task
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    std_dir = tmp_path / "std_test"
    std_dir.mkdir()
    for name in ("train_frozen.parquet", "std_test.parquet"):
        (std_dir / name).touch()

    cls = import_class(DATASET_REGISTRY[task][1])
    target = cls(data_dir=str(data_dir)).target_col
    timestamps = pd.date_range("2023-01-01", periods=48, freq="h")
    frame = pd.DataFrame({
        "_hour_ts": timestamps,
        "_hour_idx": timestamps.as_unit("s").asi8,
        target: np.arange(48) % 9 + 1,
    })

    def load(data):
        data.train_df = frame.copy()
        data.col_types = {"_hour_ts": "timestamp", "_hour_idx": "numeric", target: "numeric"}

    reads = []

    def read_parquet(path):
        name = Path(path).name
        reads.append(name)
        return (frame.iloc[:40] if name == "train_frozen.parquet" else frame.iloc[40:]).copy()

    monkeypatch.setattr(cls, "load_data", load)
    monkeypatch.setattr(pd, "read_parquet", read_parquet)
    monkeypatch.setattr(final_model_hpo, "candidate_configs", lambda _: [
        {"model_params": {"epochs": 1, "lr": 0.001}},
    ])
    pipeline = Pipeline.from_yaml((task_dir / "prepare.yaml").read_text(encoding="utf-8"))

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        evaluator, summary = final_model_hpo.tune_final_model(
            pipeline, output_dir=tmp_path, task_dir=str(task_dir),
            data_dir=str(data_dir), data_name=task, model_name=model, seed=42,
        )
        try:
            assert reads and set(reads) == {"train_frozen.parquet"}
            assert summary["trials"][0]["metric"] == "rmse"
            assert summary["trials"][0]["success"]
            cfg = evaluator._executor.get_model_config()
            if model in {"LSTM", "GRU", "Transformer"}:
                assert cfg["model_params"]["seq_len"] == 24
            assert cfg["model_params"]["task"] == "regression"
            assert cfg["model_params"]["epochs"] == 1
            result = evaluator.evaluate(pipeline)
            assert result.success, result.error
            assert np.isfinite(result.metrics["std_test_rmse"])
            assert result.metrics["std_test_n_rows"] == 8
        finally:
            evaluator._executor.cleanup()
    finally:
        torch.set_num_threads(previous_threads)
    assert reads.count("std_test.parquet") == 1


def test_transfer_gains_and_incomplete_models():
    rows = []
    for model, score in [('LightGBM', .86), ('MLP', .82), ('TabNet', .78), ('FTTransformer', .85)]:
        shared = dict(task='example', seed=42, source_model='LightGBM', model=model,
                      final_hpo=True, std_test_metric_name='auc')
        rows.append(dict(shared, baseline='Random', pipeline_kind='base', std_test_metric=.8))
        rows.append(dict(shared, baseline='SAGA', pipeline_kind='searched', std_test_metric=score))
    expected = {'example': ['LightGBM', 'MLP', 'TabNet', 'FTTransformer']}
    gains, summary = transfer.transfer_statistics(rows, expected)
    assert summary[0]['tsr'] == 2 / 3
    assert summary[0]['atg'] == pytest.approx((.02 - .02 + .05) / 3)
    assert summary[0]['wtg'] == pytest.approx(-.02)
    assert summary[0]['transfer_std'] > 0
    # The original model's gain is reported but excluded from all three-model statistics.
    assert gains[0]['gain'] == pytest.approx(.06)
    for row in rows:
        row['std_test_metric_name'] = 'rmse'
    gains, summary = transfer.transfer_statistics(rows, expected)
    assert summary[0]['tsr'] == 1 / 3
    assert gains[0]['gain'] == pytest.approx(-.06)
    rows[-1]['error'] = 'failed'
    _, summary = transfer.transfer_statistics(rows, expected)
    assert summary[0]['successful_models'] == 2
    assert summary[0]['tsr'] is None and summary[0]['atg'] is None


def test_transfer_entrypoint_includes_hpo_controls(tmp_path, monkeypatch):
    import csv
    from types import SimpleNamespace
    source = tmp_path / 'source' / 'Random' / 'bike_sharing_LightGBM'
    source.mkdir(parents=True)
    pipeline = source / 'best_pipeline.yaml'
    pipeline.write_text('dag: {sources: [{id: s0, table: main}], ops: [], train: {prev: [s0]}}')
    original = pipeline.read_bytes()
    calls = []

    def child(command, **kwargs):
        calls.append(command)
        assert '--final_hpo' in command and '--skip_build' in command
        assert '--resume_pipeline' in command
        output = Path(command[command.index('--output_csv') + 1])
        with output.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['std_test_metric_name', 'std_test_metric', 'error'])
            writer.writeheader()
            writer.writerow(dict(std_test_metric_name='rmse', std_test_metric=1, error=''))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(transfer.subprocess, 'run', child)
    output = tmp_path / 'output'
    code = transfer.main(['--source_root', str(tmp_path / 'source'),
                          '--baselines', 'Random', '--data_names', 'bike_sharing',
                          '--output_dir', str(output)])
    assert code == 0 and len(calls) == 8
    paths = [command[command.index('--output_csv') + 1] for command in calls]
    assert len(set(paths)) == 8
    assert pipeline.read_bytes() == original
    with (output / 'seed42' / 'transfer_summary.csv').open() as stream:
        summary = list(csv.DictReader(stream))
    assert summary[0]['complete'] == 'True'
    assert float(summary[0]['tsr']) == 0


def test_tabnet_binary_training():
    from dppbench.models import TabNet
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        X = pd.DataFrame({'a': np.arange(33), 'b': np.tile([0, 1, 0], 11)})
        y = np.arange(33) % 2
        model = TabNet(task='binary', epochs=1, batch_size=16)
        model.fit(X, y)
        prediction = model.predict(X)
        assert len(prediction) == 33 and np.isfinite(prediction).all()
        assert np.all((prediction >= 0) & (prediction <= 1))
        assert np.isfinite(model.evaluate(X, y, ['auc'])['auc'])
        assert set(model.feature_importance()) == set(X.columns)
    finally:
        torch.set_num_threads(previous_threads)
