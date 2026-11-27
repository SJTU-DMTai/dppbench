"""Small append-only search records; never persist full data or feature matrices."""
import json
import math
from pathlib import Path


def append_record(path, record):
    if path is None:
        return
    def finite(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {key: finite(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [finite(item) for item in value]
        return value
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(finite(record), allow_nan=False) + "\n")


def phase_evaluation_allowance(budget, reserve):
    """Do not mutate the global budget; reserve cache-miss scoring attempts."""
    if budget is None or budget.max_evaluations is None:
        return None
    return max(0, budget.max_evaluations-budget.evaluations_used-reserve)
