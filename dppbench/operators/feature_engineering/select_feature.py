import numpy as np
import pandas as pd
from contextlib import contextmanager
from contextvars import ContextVar
from ..base_op import TabularOp


_STRICT_SELECTION = ContextVar("dppbench_strict_feature_selection", default=False)


@contextmanager
def strict_selection_scope(enabled=True):
    token = _STRICT_SELECTION.set(bool(enabled))
    try:
        yield
    finally:
        _STRICT_SELECTION.reset(token)


def selection_parameter_errors(params):
    method = params.get("method", "variance")
    errors = []
    if method != "variance" and not params.get("target_col"):
        errors.append("SelectFeature supervised methods require target_col; exclude_cols is not the label")
    if method == "univariate" and params.get("score_func", "f_classif") not in (
            "f_classif", "f_regression", "chi2"):
        errors.append("SelectFeature score_func must be f_classif/f_regression/chi2")
    if method in ("rfe", "model") and params.get("estimator", "tree") not in (
            "tree", "forest", "linear"):
        errors.append("SelectFeature estimator must be tree/forest/linear")
    count_name = "n_features_to_select" if method == "rfe" else "k"
    if method != "variance":
        try:
            if int(params.get(count_name, 20 if method == "rfe" else 100)) <= 0:
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            errors.append(f"SelectFeature {count_name} must be a positive integer")
    return errors


class SelectFeature(TabularOp):
    """Select or drop features by variance, univariate score, RFE, or model."""

    FIT_ON_TRAIN_ONLY = True
    RANDOM_STATE = 42
    RFE_STEP = 1

    def __init__(self, target_col=None, method="variance", k=100,
                 threshold=0.0, score_func="f_classif",
                 n_features_to_select=20, estimator="tree",
                 exclude_cols=None):
        super().__init__(name="SelectFeature")
        if method not in ("variance", "univariate", "rfe", "model"):
            raise ValueError("method must be variance/univariate/rfe/model")
        self.target_col = target_col
        self.method = method
        self.k = int(k)
        self.threshold = float(threshold)
        self.score_func = score_func
        self.n_features_to_select = int(n_features_to_select)
        self.estimator = estimator
        self.exclude_cols = exclude_cols or []
        self.keep_cols_ = None
        self.fitted_ = False
        self.strict_ = _STRICT_SELECTION.get()
        if self.strict_:
            errors = selection_parameter_errors({
                "target_col": target_col, "method": method, "score_func": score_func,
                "estimator": estimator, "k": k, "n_features_to_select": n_features_to_select,
            })
            if errors:
                raise ValueError("; ".join(errors))

    def get_op_description(self):
        description = """Operator name: SelectFeature

Function description:
Select a feature subset using variance threshold, univariate scores, RFE, or model importance.

Input:
df : pd.DataFrame — Input table accepted by transform; required columns are listed in Parameters.

Parameters:
target_col : str or None — Label column (required for non-variance methods).
method : str — variance/univariate/rfe/model (default 'variance').
k : int — Top-k features for univariate/model (default 100).
threshold : float — Variance threshold (default 0.0).
score_func : str — f_classif/f_regression/chi2 for univariate.
n_features_to_select : int — Target feature count for RFE (default 20).
estimator : str — tree/forest/linear for RFE/model.
exclude_cols : list[str] or None — Columns never dropped.

Output:
pd.DataFrame — Transformed table after applying the operator.

Example:
>>> df = pd.DataFrame({'x1': [1, 1], 'x2': [3, 4], 'label': [0, 1]})
>>> op = SelectFeature(method='variance', threshold=0.0, target_col='label')
>>> op.transform(df)
   x2  label
0   3      0
1   4      1

Example YAML:
dag:
  sources:
  - id: s0
    table: main
  ops:
  - id: o1
    op: SelectFeature
    prev:
    - s0
    params:
      method: variance
      threshold: 0.0
      target_col: label
  train:
    prev:
    - o1
"""
        return description.strip()

    def _candidate_cols(self, df):
        protected = set(self.exclude_cols)
        if self.target_col is not None:
            protected.add(self.target_col)
        return [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c not in protected
        ]

    def _fit_variance(self, df, cols):
        variances = df[cols].var(numeric_only=True, skipna=True)
        drop = {c for c in cols if variances.get(c, 0.0) <= self.threshold}
        return [c for c in df.columns if c not in drop]

    def _estimator(self, is_classif=True):
        if self.estimator in ("tree", "forest"):
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
            cls = RandomForestClassifier if is_classif else RandomForestRegressor
            return cls(n_estimators=50, random_state=self.RANDOM_STATE, n_jobs=-1)
        if is_classif:
            from sklearn.linear_model import LogisticRegression
            return LogisticRegression(max_iter=200, random_state=self.RANDOM_STATE)
        from sklearn.linear_model import LinearRegression
        return LinearRegression()

    def _fit_supervised(self, df, cols):
        if self.target_col not in df.columns:
            if self.strict_:
                raise ValueError(f"SelectFeature target_col {self.target_col!r} is absent from its input")
            return df.columns.tolist()
        if not cols:
            if self.strict_:
                raise ValueError("SelectFeature supervised selection has no eligible numeric features")
            return df.columns.tolist()
        n_keep = min(max(1, self.n_features_to_select if self.method == "rfe" else self.k), len(cols))
        if self.strict_ and n_keep == len(cols):
            # Keeping every eligible feature needs no auxiliary estimator fit.
            return df.columns.tolist()
        x = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        y = df[self.target_col]
        is_classif = y.nunique(dropna=True) <= 20
        try:
            if self.method == "univariate":
                from sklearn.feature_selection import SelectKBest, f_classif, f_regression, chi2
                score_map = {"f_classif": f_classif, "f_regression": f_regression, "chi2": chi2}
                score = score_map.get(self.score_func, f_classif)
                x_use = x.clip(lower=0) if self.score_func == "chi2" else x
                selector = SelectKBest(score_func=score, k=n_keep).fit(x_use, y)
                selected = list(x.columns[selector.get_support()])
            elif self.method == "rfe":
                from sklearn.feature_selection import RFE
                selector = RFE(
                    self._estimator(is_classif=is_classif),
                    n_features_to_select=n_keep,
                    step=self.RFE_STEP,
                ).fit(x, y)
                selected = list(x.columns[selector.get_support()])
            else:
                model = self._estimator(is_classif=is_classif).fit(x, y)
                if hasattr(model, "feature_importances_"):
                    importance = model.feature_importances_
                else:
                    importance = np.abs(getattr(model, "coef_", np.zeros(len(cols)))).ravel()
                order = np.argsort(importance)[::-1][:n_keep]
                selected = [cols[i] for i in order]
        except Exception as exc:
            if self.strict_:
                raise ValueError(f"SelectFeature {self.method} fit failed: {exc}") from exc
            print(f"  [SelectFeature] {self.method} failed, keeping all: {exc}")
            selected = cols
        protected = [c for c in df.columns if c not in cols]
        return protected + selected

    def transform(self, df):
        df = df.copy()
        if not self.fitted_:
            candidates = self._candidate_cols(df)
            if self.method == "variance":
                self.keep_cols_ = self._fit_variance(df, candidates)
            else:
                self.keep_cols_ = self._fit_supervised(df, candidates)
            if self.strict_:
                from baselines.common.search_cost import record_work
                dropped = len(set(df.columns) - set(self.keep_cols_))
                record_work("feature_selection", fit_calls=1,
                            unchanged_feature_sets=int(dropped == 0), dropped_columns=dropped)
                if not dropped:
                    print(f"  [SelectFeature] no columns removed: method={self.method}, "
                          f"eligible_features={len(candidates)}; this is not new feature coverage")
            self.fitted_ = True
        keep = [c for c in self.keep_cols_ if c in df.columns]
        return df[keep]
