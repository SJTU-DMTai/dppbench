"""Sandbox for the DeepPrep agent.

Materializes intermediate table states, runs operator chains via DPPBench's
prev-only DAG YAML, and produces tag-friendly observation text containing
schema, dtype counts, and sample rows. Crucially it never trains a downstream
model — its execution feedback is purely structural.

Snapshot / restore is implemented with ``pickle.dumps``/``pickle.loads`` over
the underlying ``BaseData`` object, allowing the tree agent to backtrack to
any previously visited node.
"""
from __future__ import annotations

import os
import json
import pickle
import random as _random
import shutil
import sys
import tempfile
import traceback
import yaml
from dataclasses import dataclass, field
from typing import Optional


def categorical_dtype(dtype):
    from pandas.api.types import is_object_dtype, is_string_dtype, pandas_dtype
    import pandas as pd
    try:
        dtype = pandas_dtype(dtype)
        return is_object_dtype(dtype) or is_string_dtype(dtype) or isinstance(dtype, pd.CategoricalDtype)
    except (TypeError, ValueError):
        return False

from baselines.common.pipeline import (
    Pipeline,
    PipelineStep,
    assign_dag_structure,
    check_pipeline,
)
from baselines.common.search_evaluator import subsample_data_inplace
from baselines.common.budget import BudgetExceededError
from baselines.common.utils import get_data_ctx


# ---------------------------------------------------------------------------
# TrainingExecutor lives in ``baselines.common.executor``. Make sure the repo
# root is importable so the package resolves regardless of invocation style.
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from baselines.common.executor import TrainingExecutor  # noqa: E402


@dataclass
class ObsState:
    """Structured representation of a sandbox state."""

    shape: tuple
    columns: list[str]
    dtypes: dict
    head: list[dict]
    null_ratio: float
    text: str
    tables: dict = field(default_factory=dict)
    col_types: dict = field(default_factory=dict)


@dataclass
class ExecutionResult:
    success: bool
    obs: Optional[ObsState] = None
    error: Optional[str] = None
    snapshot: Optional[bytes] = None
    applied_ops: list[str] = field(default_factory=list)


class Sandbox:
    """Stateful sandbox for incremental operator-chain execution.

    The sandbox owns a mutable ``data`` instance produced by the dataset's
    ``Data`` class. Subsampling reuses the common search-time small-N helper
    so its behavior stays aligned with ``SearchPipelineEvaluator``.
    """

    SAMPLE_ROWS = 5
    MAX_COLS_IN_TEXT = 20

    def __init__(
        self,
        task_dir: str,
        data_name: str,
        data_dir: Optional[str] = None,
        small_n: int = 0,
        seed: int = 42,
        model_name: Optional[str] = None,
        rich_profile: bool = False,
    ) -> None:
        self.task_dir = task_dir
        self.data_name = data_name
        self.data_dir = data_dir
        self.small_n = int(small_n) if small_n else 0
        self.seed = int(seed)
        self.rich_profile = rich_profile
        self._executor = TrainingExecutor(task_dir, data_name=data_name, data_dir=data_dir,
                                          seed=self.seed, model_name=model_name)
        self.model_config = self._executor.get_model_config()
        if self._executor.task_type == 'rec':
            self._executor.set_evaluate_std_test(False)
        self._tmpdir = tempfile.mkdtemp(prefix="deepprep_sandbox_")
        self.task_type: str = self._executor.task_type
        self.data = None  # populated by reset()
        self._ctx = None
        self._initial_snapshot: Optional[bytes] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def reset(self) -> ExecutionResult:
        """(Re)load the original data and return the initial observation."""
        cache_key = (self.small_n, self.seed, os.environ.get("DPPBENCH_YELP_SIDE_TABLE_SCOPE", "full"))
        if (self.data_name == "yelp" and self.small_n > 0 and self._initial_snapshot is not None
                and getattr(self, "_yelp_snapshot_key", None) == cache_key):
            obs = self.restore(self._initial_snapshot)
            return ExecutionResult(success=True, obs=obs, snapshot=self._initial_snapshot)
        data = self._executor._make_configured_data_instance()
        if self.data_name == "yelp" and self.small_n > 0:
            data._search_small_n = self.small_n
            data._search_seed = self.seed
        data.load_data()
        self._executor._restrict_rec_training(data)
        # run_pre_process() loads frozen std-test lazily and may replace the
        # sampled training frame with the full frozen frame. Load it first so
        # the sandbox's small-N sample is the frame actually executed.
        if not getattr(data, "_has_std_test", False) and not getattr(data, '_skip_std_test_loading', False):
            data.load_std_test_frozen()
        if self.small_n > 0:
            subsample_data_inplace(data, small_n=self.small_n, seed=self.seed)
        # Fix train/validation partitions before any tree edge (also for RecData).
        prepare = getattr(data, "_prepare_validation", None)
        if callable(prepare):
            prepare()
        self.data = data
        self._ctx = get_data_ctx(self.data_name, self.data, self.task_type)
        self._initial_snapshot = self.snapshot()
        self._yelp_snapshot_key = cache_key
        obs = self._observe()
        return ExecutionResult(success=True, obs=obs, snapshot=self._initial_snapshot)

    def cleanup(self) -> None:
        if self._tmpdir and os.path.isdir(self._tmpdir):
            shutil.rmtree(self._tmpdir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Snapshot / restore
    # ------------------------------------------------------------------
    def snapshot(self) -> bytes:
        if self.data is None:
            raise RuntimeError("Sandbox.snapshot() called before reset().")
        return pickle.dumps(self.data, protocol=pickle.HIGHEST_PROTOCOL)

    def restore(self, snap: bytes) -> ObsState:
        previous = self.data
        self.data = pickle.loads(snap)
        try:
            return self._observe()
        except Exception:
            self.data = previous
            raise

    def _context(self):
        if self.data is None:
            raise RuntimeError("Sandbox context requested before reset().")
        if self._ctx is None:
            self._ctx = get_data_ctx(self.data_name, self.data, self.task_type)
        return self._ctx

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def execute_chain(self, steps: list[PipelineStep], pipeline: Pipeline | None = None) -> ExecutionResult:
        """Apply ``steps`` to the current data state using common DAG APIs.

        On failure, the data state is rolled back to what it was before this
        call. Callers that want operator-level tree nodes should call this with
        one step at a time.
        """
        if self.data is None:
            raise RuntimeError("Sandbox.execute_chain() called before reset().")
        if not steps:
            return ExecutionResult(success=True, obs=self._observe(), applied_ops=[])

        pre_snapshot = self.snapshot()
        before_profile = self._profile_for_delta() if getattr(self, "rich_profile", False) else None
        pipe = pipeline.copy() if pipeline is not None else Pipeline(steps=[PipelineStep.from_dict(s.to_dict()) for s in steps])
        ctx = self._context()
        try:
            if pipeline is None:
                assign_dag_structure(pipe, ctx, _random.Random(self.seed))
            # This DAG executes only the next edge, not the final pipeline.
            # Keep referenced sources; auxiliary tables remain in sandbox data
            # and can be joined by a later edge. Final validation uses all sources.
            referenced = set(pipe.train_prev or [])
            for step in pipe.steps:
                referenced.update(step.prev)
            pipe.sources = [s for s in pipe.sources or [] if s['id'] in referenced]
            report = check_pipeline(pipe, ctx, require_mandatory=False)
            if not report.valid:
                self.data = pickle.loads(pre_snapshot)
                return ExecutionResult(
                    success=False,
                    error="Pipeline precheck failed: " + "; ".join(report.errors),
                    applied_ops=[],
                )
            chain_yaml = pipe.to_yaml()
            chain_path = os.path.join(self._tmpdir, "chain.yaml")
            with open(chain_path, "w", encoding="utf-8") as f:
                f.write(chain_yaml)
            if ctx.task_type == "rec":
                # RecData.run_pre_process finalizes by remapping IDs. Doing
                # that after every tree edge changes join keys prematurely.
                # Execute the same shared DAG/transform logic without training
                # finalization; final benchmark replay still uses run_pre_process.
                self.data.interaction_df = self.data._run_relation_dag(
                    yaml.safe_load(chain_yaml), self.data._relation_dag_available_sources(),
                    self.data._transform_rec_dag_df,
                )
            else:
                self.data.run_pre_process(chain_path)
            # Observation and snapshot creation are part of the execution transaction.
            obs = self._observe()
            if before_profile is not None:
                from .training_profile import profile_delta
                after_profile = self._profile_for_delta()
                before_cols, after_cols = before_profile.pop("columns"), after_profile.pop("columns")
                delta = profile_delta(before_profile, after_profile)
                left_cols, right_cols = set(before_cols), set(after_cols)
                delta.update(added_columns=[c for c in after_cols if c not in left_cols][:32],
                             dropped_columns=[c for c in before_cols if c not in right_cols][:32],
                             operators=[s.op for s in steps])
                obs.text += "\nOperator training delta: " + json.dumps(delta, default=str)
            snapshot = self.snapshot()
        except BudgetExceededError:
            self.data = pickle.loads(pre_snapshot)
            raise
        except Exception as e:
            err = (
                f"{type(e).__name__}: {e}\n"
                f"{traceback.format_exc()[-400:]}"
            )
            err = err.replace(self._tmpdir, "<sandbox>")
            self.data = pickle.loads(pre_snapshot)
            return ExecutionResult(success=False, error=err, applied_ops=[])

        applied = [s.op for s in steps]
        return ExecutionResult(
            success=True,
            obs=obs,
            snapshot=snapshot,
            applied_ops=applied,
        )

    # ------------------------------------------------------------------
    # Observation rendering
    # ------------------------------------------------------------------
    def _primary_df(self):
        if self.task_type in ("tabular", "graph"):
            return getattr(self.data, "train_df", None)
        return getattr(self.data, "interaction_df", None)

    def _observe(self) -> ObsState:
        df = self._primary_df()
        if df is None:
            return ObsState(
                shape=(0, 0), columns=[], dtypes={}, head=[],
                null_ratio=0.0, text="(no primary table available)", tables={},
            )
        self._require_unique_columns(df, "primary")
        df = self._visible_frame(df)
        cols = [str(c) for c in df.columns]
        dtypes = {c: str(df[c].dtype) for c in cols}
        try:
            sample = self._feature_sample(df, 512, 16) if getattr(self, "rich_profile", False) else df
            null_ratio = float(sample.isnull().mean().mean())
        except Exception:
            null_ratio = 0.0
        try:
            sample = self._feature_sample(df, self.SAMPLE_ROWS, self.MAX_COLS_IN_TEXT) if getattr(self, "rich_profile", False) else df
            head = sample.head(self.SAMPLE_ROWS).to_dict(orient="records")
            head = [
                {k: _truncate_value(v) for k, v in row.items()}
                for row in head
            ]
        except Exception:
            head = []
        tables = self._collect_tables()
        text = self._render_text(tables)
        return ObsState(
            shape=tuple(df.shape),
            columns=cols,
            dtypes=dtypes,
            head=head,
            null_ratio=null_ratio,
            text=text,
            tables=tables,
            col_types=dict(getattr(self.data, 'col_types', {})),
        )

    def _collect_tables(self) -> dict:
        named = {}
        if self.task_type in ("tabular", "graph"):
            named["main"] = getattr(self.data, "train_df", None)
            named.update(getattr(self.data, "auxiliary_dfs", {}) or {})
        else:
            named["interaction"] = getattr(self.data, "interaction_df", None)
            named["user"] = getattr(self.data, "user_df", None)
            named["item"] = getattr(self.data, "item_df", None)
        result = {}
        for name, table in named.items():
            if table is None or not hasattr(table, "columns"):
                continue
            self._require_unique_columns(table, name)
            table = self._visible_frame(table)
            cols = [str(c) for c in table.columns]
            dtypes = {c: str(table[c].dtype) for c in cols}
            try:
                sample = self._feature_sample(table, 512, 16) if getattr(self, "rich_profile", False) else table
                null_ratio = float(sample.isnull().mean().mean())
            except Exception:
                null_ratio = 0.0
            try:
                sample = self._feature_sample(table, self.SAMPLE_ROWS, self.MAX_COLS_IN_TEXT) if getattr(self, "rich_profile", False) else table
                rows = sample.head(self.SAMPLE_ROWS).to_dict(orient="records")
                rows = [{k: _truncate_value(v) for k, v in row.items()} for row in rows]
            except Exception:
                rows = []
            result[str(name)] = {
                "shape": tuple(table.shape),
                "columns": cols,
                "dtypes": dtypes,
                "null_ratio": null_ratio,
                "head": rows,
                "training_profile": self._training_profile(table),
            }
            if getattr(self, "rich_profile", False) and len(result) <= 4:
                result[str(name)]["feature_profile"] = self._rich_training_profile(table)
        return result

    def _label_columns(self):
        targets = set()
        for cfg in (getattr(self.data, "model_cfg", {}) or {}, getattr(self, "model_config", {}) or {}):
            target = (cfg.get("feature", {}) or {}).get("target_col")
            if target:
                targets.add(target)
        for target in (getattr(self.data, "target_col", None),
                       getattr(getattr(self, "_ctx", None), "target_col", None)):
            if target:
                targets.add(target)
        return list(targets)

    def _feature_sample(self, frame, rows, columns):
        labels = set(self._label_columns())
        selected = [c for c in frame.columns if c not in labels][:columns]
        return frame.head(rows).loc[:, selected]

    def _rich_training_profile(self, table):
        from .training_profile import profile_features
        ctx = getattr(self, "_ctx", None)
        keys = [getattr(ctx, name, None) for name in ("time_col", "id_col", "user_col", "item_col")]
        for source in getattr(ctx, "tables", {}).values():
            for pair in source.join_keys_to_primary:
                keys.extend((pair.get("primary"), pair.get("secondary")))
        return profile_features(table, exclude_columns=self._label_columns(),
                                key_columns=list(dict.fromkeys(k for k in keys if k)))

    def _profile_for_delta(self):
        from .training_profile import MAX_ROWS
        frame = self._primary_df()
        if frame is None:
            return dict(columns=[], rows=0, features={})
        # Only materialize a bounded row sample for the extra pre-execution profile.
        if "__split__" in frame:
            mask = frame["__split__"].eq("train")
            rows = int(mask.sum())
            positions = mask.to_numpy().nonzero()[0][:MAX_ROWS]
            visible = self._visible_frame(frame.iloc[positions])
        else:
            rows = len(frame)
            visible = self._visible_frame(frame.head(MAX_ROWS))
        result = self._rich_training_profile(visible)
        result["rows"] = rows
        result["columns"] = [str(c) for c in visible if c not in self._label_columns()]
        return result

    @staticmethod
    def _require_unique_columns(frame, table):
        if not frame.columns.is_unique:
            duplicates = frame.columns[frame.columns.duplicated()].unique().tolist()
            raise ValueError(f"Table {table!r} has duplicate columns: {duplicates}; fix the creating operator.")

    @staticmethod
    def _visible_frame(frame):
        """Profile training rows only; never validation or frozen-test rows."""
        if "__split__" in frame.columns:
            frame = frame.loc[frame["__split__"].eq("train")]
        return frame.drop(columns=[c for c in frame.columns
                                  if c == '__split__' or str(c).startswith('__dppbench_')], errors="ignore")

    def _training_profile(self, frame):
        import numpy as np
        types = getattr(self.data, 'col_types', {})
        cfg = getattr(self.data, 'model_cfg', {}) or {}
        configured = (cfg.get('feature', {}).get('seq_cols', {}) or {})
        total_rows = len(frame)
        sampled = getattr(self, "rich_profile", False)
        if sampled:
            from .training_profile import MAX_ROWS, MAX_COLUMNS
            labels = self._label_columns()
            sequences = [c for c in frame if c not in labels and
                         (c in configured or types.get(c) == "categorical_list")][:8]
            features = [c for c in frame if c not in labels][:MAX_COLUMNS]
            frame = frame.head(MAX_ROWS).loc[:, list(dict.fromkeys(features + sequences))]
        missing = frame.isna().mean() if len(frame) else frame.isna().sum().astype(float)
        feature = cfg.get('feature', {})
        target = feature.get('target_col', getattr(self.data, 'target_col', None))
        labels = self._label_columns() if getattr(self, "rich_profile", False) else [target]
        features = [c for c in frame if c not in labels]
        sequences = {}
        for col in frame.columns:
            if col in labels:
                continue
            if col not in configured and types.get(col) != 'categorical_list':
                continue
            lengths = np.fromiter((len(v) if isinstance(v, (list, tuple, np.ndarray)) else 0
                                   for v in frame[col]), dtype=np.int64, count=len(frame))
            sequences[col] = dict(nonempty_ratio=float((lengths > 0).mean()) if len(lengths) else 0.,
                                  length_quantiles=dict(zip(('min', 'p50', 'p90', 'max'),
                                      np.quantile(lengths, [0, .5, .9, 1]).tolist() if len(lengths) else [0.] * 4)))
        top = missing.loc[features].sort_values(ascending=False).head(20)
        result = dict(scope='training_rows_only', rows=total_rows,
                      feature_missing_rates={str(c): float(v) for c, v in top.items() if v > 0},
                      missing_feature_count=int((missing.loc[features] > 0).sum()),
                      sequences=sequences)
        if sampled:
            result.update(statistic_scope="first_training_rows_and_bounded_columns_sample",
                          sampled_rows=len(frame), sampled_feature_count=len(features))
        return result

    def _render_text(self, tables: dict) -> str:
        names = list(tables)
        if getattr(self, "rich_profile", False):
            names = names[:4]
        lines = [f"materialized_tables: {names}"]
        if len(names) < len(tables):
            lines.append(f"additional_tables_omitted_from_profile: {len(tables) - len(names)}")
        for name in names:
            profile = tables[name]
            cols = profile["columns"]
            col_view = cols[: self.MAX_COLS_IN_TEXT]
            more = "" if len(cols) <= self.MAX_COLS_IN_TEXT else f" (+{len(cols) - self.MAX_COLS_IN_TEXT} more)"
            n_rows, n_cols = profile["shape"]
            ratio_name = "sampled_feature_null_ratio" if getattr(self, "rich_profile", False) else "null_ratio_mean"
            lines.append(f"table {name}: rows={n_rows} cols={n_cols} {ratio_name}={profile['null_ratio']:.4f}")
            lines.append(f"  columns ({len(cols)}){more}:")
            for col in col_view:
                lines.append(f"    - {col}: {profile['dtypes'][col]}")
            categorical = [c for c in cols if categorical_dtype(profile['dtypes'][c])]
            if getattr(self, "rich_profile", False):
                categorical = categorical[:self.MAX_COLS_IN_TEXT]
            lines.append(f"  categorical_columns: {categorical}")
            training_profile = profile.get('training_profile', {})
            lines.append(f"  training_profile: {training_profile}")
            if training_profile.get('sequences'):
                lines.append("  Empty histories are valid for events without earlier training observations. "
                             "Use the length distribution, not the first rows, to diagnose sequences.")
            if profile.get("feature_profile"):
                lines.append("  bounded_feature_profile: " + json.dumps(profile["feature_profile"], default=str))
        return "\n".join(lines)


def _truncate_value(v, limit: int = 80):
    s = repr(v)
    if len(s) > limit:
        return s[:limit] + "..."
    return v


__all__ = ["Sandbox", "ObsState", "ExecutionResult"]
