"""Search-time evaluator with optional row-level subsampling.

This module lives in ``baselines.common`` because multiple baselines use the
same search-time evaluator. It wraps :class:`PipelineEvaluator` and adds a
``small_n`` parameter that subsamples loaded data so candidate search loops can
iterate cheaply.

When ``small_n`` is ``None`` or ``0`` the evaluator behaves like the common
``PipelineEvaluator``.
"""
from __future__ import annotations

from typing import Optional
import pickle
import json
import os
import tempfile
import time

from baselines.common.evaluator import EvaluationResult, PipelineEvaluator
from baselines.common.budget import Budget


class SearchPipelineEvaluator(PipelineEvaluator):
    """PipelineEvaluator with optional small-data subsampling."""

    def __init__(
        self,
        task_dir: str,
        data_name: str,
        data_dir=None,
        metric_key: str | None = None,
        verbose: bool = False,
        small_n: Optional[int] = None,
        seed: int = 42,
        device: str = "cpu",
        model_name: Optional[str] = None,
        budget: Budget | None = None,
    ) -> None:
        super().__init__(
            task_dir=task_dir,
            data_name=data_name,
            data_dir=data_dir,
            metric_key=metric_key,
            verbose=verbose,
            device=device,
            model_name=model_name,
            budget=budget,
            seed=seed,
        )
        self.small_n = int(small_n) if small_n else 0
        self.seed = int(seed)
        self._search_snapshot = None
        self._search_snapshot_key = None
        self.diagnostics_path = None
        self.diagnostic_counts = {"score_requests": 0, "score_cache_hits": 0,
                                  "prefix_requests": 0, "prefix_seconds": 0.0}

        # Patch the executor so each `data.load_data()` call subsamples.
        self._orig_make_data_instance = self._executor._make_data_instance
        if self.small_n > 0:
            self._executor._make_data_instance = self._patched_make_data_instance

    def release_search_data(self):
        """Discard snapshot and break the search loader callback cycle."""
        self._discard_search_snapshot()
        self._executor._make_data_instance = self._orig_make_data_instance
        self._executor.clear_data_cache()

    def _discard_search_snapshot(self):
        snapshot = self._search_snapshot
        self._search_snapshot = None
        self._search_snapshot_key = None
        if snapshot is not None:
            snapshot.close()

    @property
    def search_snapshot_bytes(self):
        snapshot = self._search_snapshot
        return os.fstat(snapshot.fileno()).st_size if snapshot is not None else 0

    def evaluate(self, pipeline, scoring_method=None):
        from baselines.common.search_diagnostics import append_record
        method = scoring_method or self.scoring_method
        pipeline_hash = pipeline.hash()
        hit = f"{method}:{pipeline_hash}" in self._cache
        started = time.monotonic()
        result = super().evaluate(pipeline, scoring_method)
        self.diagnostic_counts["score_requests"] += 1
        self.diagnostic_counts["score_cache_hits"] += int(hit)
        append_record(self.diagnostics_path, {
            "event": "score", "hash": pipeline_hash, "cache_hit": hit,
            "success": result.success, "fitness": result.fitness, "error": result.error,
            "seconds": time.monotonic()-started, "scoring_method": method,
            "unique_evaluations": self.n_unique_evaluations,
            "small_n": self.small_n,
            "partition": (result.metrics.get("rec_protocol") or {}).get("partition"),
        })
        return result

    def run_preprocessing(self, pipeline):
        from baselines.common.search_diagnostics import append_record
        started = time.monotonic()
        error = None
        frame = None
        try:
            frame = super().run_preprocessing(pipeline)
            return frame
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            elapsed = time.monotonic()-started
            self.diagnostic_counts["prefix_requests"] += 1
            self.diagnostic_counts["prefix_seconds"] += elapsed
            append_record(self.diagnostics_path, {
                "event": "prefix", "hash": pipeline.hash(), "seconds": elapsed,
                "shape": list(frame.shape) if frame is not None else None, "error": error,
            })

    # ------------------------------------------------------------------
    def set_small_n(self, small_n: Optional[int]) -> None:
        """Toggle subsampling at runtime."""
        new_n = int(small_n) if small_n else 0
        self.small_n = new_n
        self._discard_search_snapshot()
        if new_n > 0:
            self._executor._make_data_instance = self._patched_make_data_instance
        else:
            self._executor._make_data_instance = self._orig_make_data_instance
        # Cache must be invalidated because identical YAMLs may now refer to a
        # different dataset size.
        self._cache.clear()
        self._data_context = None
        self._executor.clear_data_cache()

    # ------------------------------------------------------------------
    def _patched_make_data_instance(self):
        """Return a data instance whose ``load_data()`` subsamples in-place."""
        small_n = self.small_n
        seed = self.seed
        data = self._orig_make_data_instance()
        data._search_small_n = small_n
        data._search_seed = seed
        original_load_data = data.load_data
        original_load_std_test = getattr(data, "load_std_test_frozen", None)

        def patched_load_data(*args, **kwargs):
            if self.data_name == "yelp":
                from pathlib import Path
                from dppbench.rec_partition import BOUNDARY_VERSION, GROUP_VERSION
                directories = {Path(data.data_dir).resolve(), Path(data._std_test_dir(data.data_dir)).resolve()}
                files = sorted({path for directory in directories for path in directory.rglob('*') if path.is_file()})
                fingerprints = tuple((str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                                     for path in files for stat in [path.stat()])
                key = ('prepared_yelp_v1', BOUNDARY_VERSION, GROUP_VERSION, fingerprints,
                       str(Path(data.data_dir).resolve()), small_n, seed,
                       getattr(data, '_search_include_std_test', True),
                       getattr(data, '_rec_training_only', False),
                       os.environ.get("DPPBENCH_YELP_SIDE_TABLE_SCOPE", "full"),
                       json.dumps(data.model_cfg, sort_keys=True), pickle.dumps((args, kwargs)))
                if self._search_snapshot_key != key:
                    from baselines.common.budget import memory_checkpoint
                    self._discard_search_snapshot()
                    memory_checkpoint("yelp.snapshot.before_load")
                    original_load_data(*args, **kwargs)
                    memory_checkpoint("yelp.snapshot.before_partition")
                    # Fix the full frozen boundary before selecting queries; retain full training history.
                    self._executor._restrict_rec_training(data)
                    memory_checkpoint("yelp.snapshot.before_dump")
                    # Keep the serialized copy on disk, not as a second resident bytes object.
                    snapshot = tempfile.TemporaryFile(
                        mode="w+b", dir=os.environ.get("DPPBENCH_SEARCH_SNAPSHOT_DIR"))
                    try:
                        pickle.dump({k: v for k, v in vars(data).items() if not callable(v)},
                                    snapshot, protocol=pickle.HIGHEST_PROTOCOL)
                        snapshot.flush()
                        memory_checkpoint("yelp.snapshot.after_dump")
                    except BaseException:
                        snapshot.close()
                        raise
                    self._search_snapshot = snapshot
                    self._search_snapshot_key = key
                else:
                    from baselines.common.budget import memory_checkpoint
                    # pandas deep copies do not isolate lists in object cells.
                    memory_checkpoint("yelp.snapshot.before_restore")
                    self._search_snapshot.seek(0)
                    data.__dict__.update(pickle.load(self._search_snapshot))
                    memory_checkpoint("yelp.snapshot.after_restore")
                return data.interaction_df, data.user_df, data.item_df
            ret = original_load_data(*args, **kwargs)
            _subsample_data_inplace(data, small_n=small_n, seed=seed)
            return ret

        data.load_data = patched_load_data  # type: ignore[assignment]
        if callable(original_load_std_test):
            def patched_load_std_test(*args, **kwargs):
                if self.data_name == "yelp" and data._has_std_test:
                    return True
                ret = original_load_std_test(*args, **kwargs)
                _subsample_data_inplace(data, small_n=small_n, seed=seed)
                return ret

            data.load_std_test_frozen = patched_load_std_test  # type: ignore[assignment]
        return data


# ---------------------------------------------------------------------------
# Subsampling helpers
# ---------------------------------------------------------------------------
def subsample_data_inplace(data, small_n: int, seed: int) -> None:
    """Public small-N helper shared by search evaluators and sandboxes."""
    _subsample_data_inplace(data, small_n=small_n, seed=seed)


def _subsample_data_inplace(data, small_n: int, seed: int) -> None:
    """Truncate the in-memory DataFrames on ``data`` to ``small_n`` rows.

    Works for both ``TabularData`` (``train_df``/``test_df``/``auxiliary_dfs``)
    and ``RecData`` (``interaction_df``). User/item side tables are kept intact
    because they encode lookup information that the pipeline may rely on.
    """
    if small_n <= 0:
        return
    if getattr(data, '_rec_training_only', False):
        # The executor restores the full frozen pool, fixes validation first,
        # then applies the original TOTAL search-row cap. Never truncate here.
        return

    # ---- Tabular ----
    train_df = getattr(data, "train_df", None)
    from dppbench.dataset import TabularData
    if isinstance(data, TabularData) and not hasattr(data, 'build_graph'):
        # load_data can still contain raw rows, later replaced by frozen data.
        # Defer sampling until _prepare_validation fixes the canonical split.
        data._tabular_search_small_n = int(small_n)
        data._tabular_search_seed = int(seed)
        return
    if train_df is not None:
        if "__split__" in train_df.columns:
            data.train_df = _subsample_split_frame(
                train_df,
                small_n=small_n,
                seed=seed,
                target_col=getattr(data, "target_col", None),
            )
        elif len(train_df) > small_n:
            data.train_df = train_df.sample(
                n=small_n, random_state=seed
            ).reset_index(drop=True)
        test_df = getattr(data, "test_df", None)
        if test_df is not None:
            n_test = max(1, small_n // 2)
            if len(test_df) > n_test:
                data.test_df = test_df.sample(
                    n=n_test, random_state=seed
                ).reset_index(drop=True)

    # ---- Rec ----
    interaction_df = getattr(data, "interaction_df", None)
    if interaction_df is not None and len(interaction_df) > small_n:
        if "__split__" in interaction_df.columns:
            data.interaction_df = _subsample_rec_split_frame(
                interaction_df,
                data=data,
                small_n=small_n,
                seed=seed,
            )
        else:
            data.interaction_df = _subsample_rec_train_frame(
                interaction_df,
                small_n=small_n,
                seed=seed,
            )


def _subsample_split_frame(df, small_n: int, seed: int, target_col: str | None = None):
    """Sample train/std-test partitions separately while preserving both."""
    train = df[df["__split__"] != "std_test"]
    std = df[df["__split__"] == "std_test"]

    if len(train) > small_n:
        train = train.sample(n=small_n, random_state=seed)

    n_std = max(1, small_n // 2)
    if len(std) > n_std:
        if target_col and target_col in std.columns and std[target_col].nunique(dropna=True) > 1:
            pieces = []
            per_class = max(1, n_std // int(std[target_col].nunique(dropna=True)))
            for _, group in std.groupby(target_col, dropna=False):
                pieces.append(group.sample(n=min(len(group), per_class), random_state=seed))
            std = _sample_to_budget(pieces, n_std, seed)
        else:
            std = std.sample(n=n_std, random_state=seed)

    return _restore_order([train, std])


def _subsample_rec_train_frame(df, small_n: int, seed: int):
    """Keep a coherent recent slice for recommendation interactions."""
    time_col = next((c for c in ("timestamp", "time", "ts") if c in df.columns), None)
    if len(df) <= small_n:
        return df.reset_index(drop=True)
    if time_col is not None:
        return df.sort_values(time_col).tail(small_n).reset_index(drop=True)
    return df.sample(n=small_n, random_state=seed).reset_index(drop=True)


def _subsample_rec_split_frame(df, data, small_n: int, seed: int):
    train = df[df["__split__"] != "std_test"]
    std = df[df["__split__"] == "std_test"]

    train = _subsample_rec_train_frame(train, small_n=small_n, seed=seed)

    if len(std) > small_n:
        std = _subsample_rec_std_test_frame(std, data=data, small_n=small_n, seed=seed)

    sampled = _restore_order([train, std])
    _sync_std_test_negatives(data, sampled)
    return sampled


def _subsample_rec_std_test_frame(std, data, small_n: int, seed: int):
    feat_cfg = getattr(data, "model_cfg", {}).get("feature", {}) if getattr(data, "model_cfg", None) else {}
    target_col = feat_cfg.get("target_col")
    label_rule = feat_cfg.get("label_rule", {}) or {}
    positive_label = label_rule.get("positive_label", 1)
    user_col = getattr(data, "_user_id_col", "user_id")

    if target_col not in std.columns or user_col not in std.columns:
        return std.sample(n=small_n, random_state=seed).reset_index(drop=True)

    positives = std[std[target_col] == positive_label]
    if positives.empty:
        return std.sample(n=small_n, random_state=seed).reset_index(drop=True)

    # Frozen rec std-test is usually one positive plus about 100 negatives per
    # user. Sample by positive users first so every search-time test set keeps
    # valid positive/negative groups instead of becoming all-negative by chance.
    positives_per_budget = max(1, small_n // 101)
    n_pos = min(len(positives), positives_per_budget)
    chosen_pos = positives.sample(n=n_pos, random_state=seed)
    chosen_users = set(chosen_pos[user_col].dropna().unique())
    std_for_users = std[std[user_col].isin(chosen_users)]

    if len(std_for_users) <= small_n:
        return std_for_users.reset_index(drop=True)

    selected_pos = std_for_users[std_for_users[target_col] == positive_label]
    selected_neg = std_for_users[std_for_users[target_col] != positive_label]
    n_neg = max(0, small_n - len(selected_pos))
    if len(selected_neg) > n_neg:
        selected_neg = selected_neg.sample(n=n_neg, random_state=seed)
    return _restore_order([selected_pos, selected_neg])


def _sample_to_budget(frames, budget: int, seed: int):
    import pandas as pd

    df = pd.concat(frames, ignore_index=False)
    if len(df) > budget:
        df = df.sample(n=budget, random_state=seed)
    return df


def _restore_order(frames):
    import pandas as pd

    out = pd.concat([f for f in frames if f is not None and len(f) > 0], ignore_index=False)
    return out.sort_index().reset_index(drop=True)


def _sync_std_test_negatives(data, sampled):
    neg_df = getattr(data, "std_test_negatives_df", None)
    if neg_df is None or "__split__" not in sampled.columns:
        return
    feat_cfg = getattr(data, "model_cfg", {}).get("feature", {}) if getattr(data, "model_cfg", None) else {}
    target_col = feat_cfg.get("target_col")
    label_rule = feat_cfg.get("label_rule", {}) or {}
    negative_label = label_rule.get("negative_label", 0)
    if target_col and target_col in sampled.columns:
        negatives = sampled[
            (sampled["__split__"] == "std_test") & (sampled[target_col] == negative_label)
        ].drop(columns="__split__", errors="ignore")
        data.std_test_negatives_df = negatives.reset_index(drop=True)


__all__ = ["SearchPipelineEvaluator", "EvaluationResult", "subsample_data_inplace"]
