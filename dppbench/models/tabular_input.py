import numpy as np
import pandas as pd


def convert_datetime_features(X, datetime_cols=None):
    """Convert DataFrame datetime columns to numeric Unix seconds.

    The output keeps the original column names so downstream feature alignment
    and importance reporting stay stable. Missing timestamps become 0.0.
    """
    if not isinstance(X, pd.DataFrame):
        return X, list(datetime_cols or [])

    out = X.copy()
    if datetime_cols is None:
        datetime_cols = [
            c for c in out.columns
            if pd.api.types.is_datetime64_any_dtype(out[c])
        ]
    else:
        datetime_cols = list(datetime_cols)

    for col in datetime_cols:
        if col not in out.columns:
            continue
        values = pd.to_datetime(out[col], errors="coerce")
        numeric = pd.Series(0.0, index=out.index, dtype=np.float64)
        mask = values.notna()
        if mask.any():
            from dppbench.tabular_contracts import datetime_seconds
            numeric.loc[mask] = datetime_seconds(values.loc[mask])
        out[col] = numeric

    return out, datetime_cols


def sequence_features(frame, datetime_cols=None):
    """Apply the same numeric input conversion to every forecast split."""
    if datetime_cols is None:
        datetime_cols = [
            col for col in frame
            if pd.api.types.is_datetime64_any_dtype(frame[col])
            or (pd.api.types.is_object_dtype(frame[col])
                and pd.api.types.infer_dtype(frame[col], skipna=True) in {"datetime", "datetime64"})
        ]
    numeric, datetime_cols = convert_datetime_features(frame, datetime_cols)
    for col in numeric.columns.difference(datetime_cols, sort=False):
        numeric[col] = pd.to_numeric(numeric[col], errors="coerce")
    return numeric.astype(np.float64).fillna(0.0), datetime_cols
