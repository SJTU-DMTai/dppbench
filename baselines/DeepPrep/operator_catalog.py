"""DeepPrep operator catalog rendered from shared common metadata."""
from __future__ import annotations

from baselines.common.op_spec import (
    CATALOG,
    OpCategory,
    OpSpec,
    is_mandatory,
    operators_by_category,
    valid_targets_for,
)
from baselines.common.pipeline import get_category_order, get_operator_param_names
from baselines.common.data_ctx import DataContext
from baselines.common.utils import get_available_ops
from .operator_adapter import ORIGINAL_OPERATOR_ALIASES


def operators_for_task(task_type: str, include_custom: bool = False) -> list[str]:
    return [
        spec.op_name
        for spec in get_available_ops(task_type, include_custom=include_custom)
    ]


def mandatory_ops_for_context(ctx: DataContext) -> list[str]:
    """Return the exact mandatory set enforced by the shared legality gate."""
    names = {
        spec.op_name
        for spec in get_available_ops(ctx.task_type)
        if is_mandatory(spec.op_name, ctx.task_type)
    }
    if ctx.secondary_tables:
        names.add("JoinTable")
    return sorted(names)


def _param_space_text(spec: OpSpec) -> str:
    if not spec.param_space:
        return "{}"
    parts = []
    for key, value in spec.param_space.items():
        parts.append(f"{key}={value}")
    return "{" + ", ".join(parts) + "}"


def format_op_descriptions(task_type: str, mandatory_ops: list[str] | None = None, *,
                           rich_guidance: bool = False, target_col=None) -> str:
    """Render common operator metadata for prompt injection.

    The prompt intentionally exposes required params, allowed values, category,
    targets and descriptions so the LLM is less likely to invent parameter
    names or violate the shared operator contract.
    """
    if task_type not in ("tabular", "rec", "graph"):
        raise ValueError(f"Unknown task_type {task_type}")
    by_cat: dict[OpCategory, list[OpSpec]] = {}
    for spec in get_available_ops(task_type):
        by_cat.setdefault(spec.category, []).append(spec)

    lines: list[str] = ["# Operator categories (grouping only; no required order)"]
    lines.append(", ".join(cat.value for cat in get_category_order(task_type)))
    lines.append("")
    lines.append("# Released-checkpoint aliases accepted by the adapter")
    lines.extend(
        f"- {source} -> {target}"
        for source, target in sorted(ORIGINAL_OPERATOR_ALIASES.items())
    )
    lines.append("")
    lines.append("# Operators")
    for cat in get_category_order(task_type):
        specs = by_cat.get(cat, [])
        if not specs:
            continue
        lines.append(f"### {cat.value}")
        for spec in sorted(specs, key=lambda s: s.op_name):
            required_op = spec.op_name in mandatory_ops if mandatory_ops is not None else is_mandatory(spec.op_name, task_type)
            tag = "[mandatory]" if required_op else "[optional]"
            required = ", ".join(spec.required_params) if spec.required_params else "none"
            defaults = ", ".join(spec.default_params.keys()) if spec.default_params else "none"
            targets = ", ".join(valid_targets_for(spec.op_name))
            desc = (spec.nl_description or "").strip().replace("\n", " ")
            if len(desc) > 240:
                desc = desc[:237] + "..."
            lines.append(
                f"- **{spec.op_name}** {tag} task={spec.task_type} "
                f"targets=[{targets}] required=[{required}] defaults=[{defaults}] "
                f"param_space={_param_space_text(spec)}"
            )
            accepted = get_operator_param_names(spec.op_name)
            if accepted is not None:
                lines.append(f"  accepted_keywords={sorted(accepted)}; defaults={spec.default_params}")
            contract = _conditional_contract(spec.op_name, target_col) if rich_guidance else ""
            if contract:
                # Replace the truncated prose, rather than repeating the same contract twice.
                lines.append("  conditional_contract: " + contract)
            elif desc:
                lines.append(f"  description: {desc}")
        lines.append("")
    return "\n".join(lines).strip()


def _conditional_contract(name, target_col):
    label = repr(target_col) if target_col else "'LABEL_COLUMN'"
    contracts = {
        "SelectFeature": (
            "variance uses threshold (0 removes constant numeric features); "
            "univariate/model/rfe require the actual supervised target_col, not exclude_cols. "
            "univariate uses k and score_func=f_classif/f_regression/chi2 (chi2 needs nonnegative input); "
            "model uses k and estimator=tree/forest/linear; rfe uses n_features_to_select and estimator. "
            "Choose a positive count smaller than eligible numeric feature count to remove columns. "
            "k or n_features_to_select >= eligible count is legal keep-all, NOT a new input. "
            "Preserve IDs, join keys and the target. Examples (replace column names with observed columns): "
            f"SelectFeature(method='variance', threshold=0.0, target_col={label}); "
            f"SelectFeature(method='univariate', target_col={label}, k=5, score_func='f_regression')."
        ),
        "HandleMV": (
            "cols=None selects eligible feature columns; cols=[] changes nothing. "
            "Never impute the supervised target; choose observed columns with missing values. "
            "Example: HandleMV(cols=None)."
        ),
        "LabelEncode": (
            "cols=None selects categorical features; cols=[] is a no-op. "
            "Do not encode join keys before joining; use actual materialized column names. "
            "Example: LabelEncode(cols=None)."
        ),
        "JoinTable": (
            "method='key'/'agg' require aux_df='$TABLE_df' and key_col with matching key types. "
            "'key' requires unique auxiliary keys; repeated keys require 'agg'. "
            "method='rec' uses user_df/item_df plus user_col/item_col, not aux_df/key_col. "
            "Join raw keys first, then encode newly joined categorical features."
        ),
        "CreateSequence": (
            "Use actual user_col, item_col, time_col and the configured seq_col/max_len. "
            "Histories are prior training observations, never future/validation/test events; "
            "empty histories can be legitimate. Match seq_col to the model attention configuration."
        ),
        "TransformPower": (
            "log/sqrt use offset and optional output_cols; quantile uses output_distribution=uniform/normal. "
            "Choose observed numeric features, not the target; inspect min/quantiles first. "
            "Example (replace column): TransformPower(cols=['amount'], method='log', offset=1.0)."
        ),
        "ScaleFeature": (
            "Choose numeric features only; feature_range applies to minmax. Scaling alone often does not "
            "help tree models; validate rather than assuming improvement. "
            "Example (replace column): ScaleFeature(cols=['amount'], method='robust')."
        ),
        "DiscretizeFeature": (
            "manual requires boundaries keyed by actual column; uniform/quantile/kmeans use n_bins. "
            "Example (replace column): DiscretizeFeature(cols=['amount'], strategy='quantile', n_bins=5)."
        ),
        "ClipOutlier": (
            "Use actual numeric features and 0 <= lower_quantile < upper_quantile <= 1; never clip the target. "
            "Example (replace column): ClipOutlier(cols=['amount'], lower_quantile=0.01, upper_quantile=0.99)."
        ),
        "CreateFeature": (
            "source_cols must exist; output_col must be a new feature name. "
            "Never derive features from the supervised target. "
            "Example (replace columns): CreateFeature(source_cols=['a', 'b'], output_col='ab_mean', method='mean')."
        ),
    }
    return contracts.get(name, "")


__all__ = [
    "CATALOG",
    "OpCategory",
    "OpSpec",
    "operators_by_category",
    "operators_for_task",
    "mandatory_ops_for_context",
    "format_op_descriptions",
]
