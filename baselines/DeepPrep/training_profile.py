"""Bounded, label-free training observations for DeepPrep prompts."""
from __future__ import annotations

MAX_ROWS = 512
MAX_COLUMNS = 16
MAX_KEYS = 8
MAX_SAMPLES = 3


def profile_features(frame, *, target_col=None, key_columns=(), exclude_columns=()):
    import numpy as np
    import pandas as pd
    from pandas.api.types import is_numeric_dtype, is_datetime64_any_dtype

    excluded = set(exclude_columns) | {target_col}
    features = [c for c in frame.columns if c not in excluded]
    keys = [c for c in key_columns if c in features][:MAX_KEYS]
    # Keys and timestamps stay visible even on wide tables.
    dates = [c for c in features if is_datetime64_any_dtype(frame[c].dtype)
             or str(c).lower() in ("date", "datetime", "timestamp", "time")
             or str(c).lower().endswith(("_date", "_ts"))][:MAX_KEYS]
    columns = list(dict.fromkeys(keys + dates + features))[:MAX_COLUMNS]
    sample = frame.head(MAX_ROWS).loc[:, columns]
    stats = {}
    for col in columns:
        series = sample[col]
        entry = dict(dtype=str(series.dtype), missing_rate=float(series.isna().mean()) if len(series) else 0.)
        nonnull = series.dropna()
        try:
            distinct = int(nonnull.nunique())
            entry.update(distinct=distinct, constant=bool(len(nonnull) and distinct == 1))
        except (TypeError, ValueError):
            entry["unhashable_values"] = True
        if is_numeric_dtype(series.dtype):
            if pd.api.types.is_complex_dtype(series.dtype):
                entry["quantiles"] = {}
                entry["quantiles_unavailable"] = "complex values"
            else:
                try:
                    values = pd.to_numeric(nonnull, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                    finite = values[np.isfinite(values)]
                    entry["quantiles"] = dict(zip(("min", "p25", "p50", "p75", "max"),
                                                  np.quantile(finite, [0, .25, .5, .75, 1]).tolist())) if len(finite) else {}
                except (TypeError, ValueError, OverflowError):
                    entry["quantiles"] = {}
                    entry["quantiles_unavailable"] = "unsupported numeric conversion"
        elif not entry.get("unhashable_values"):
            entry["categorical_cardinality"] = entry.get("distinct", 0)
        if col in keys or col in dates:
            values = []
            for value in nonnull.head(MAX_SAMPLES):
                if isinstance(value, (list, tuple, dict, set, np.ndarray)):
                    continue
                # Convert to bounded strings, never serialize arbitrary objects.
                values.append(str(value)[:80])
            entry["samples"] = values
        stats[str(col)] = entry
    return dict(scope="training_rows_only", statistic_scope="first_training_rows_sample",
                rows=len(frame), sampled_rows=len(sample), feature_count=len(features),
                profiled_columns=len(columns), omitted_columns=max(0, len(features) - len(columns)),
                features=stats)


def profile_delta(before, after):
    """Compare real operator states; unchanged profiles are not novel inputs."""
    left, right = before.get("features", {}), after.get("features", {})
    changes = {}
    for col in sorted(left.keys() & right.keys()):
        values = {}
        for key in ("dtype", "missing_rate", "distinct", "constant", "quantiles"):
            if left[col].get(key) != right[col].get(key):
                values[key] = dict(before=left[col].get(key), after=right[col].get(key))
        if values:
            changes[col] = values
        if len(changes) >= 8:
            break
    return dict(training_rows_before=before.get("rows"), training_rows_after=after.get("rows"),
                sampled_statistic_changes=changes)
