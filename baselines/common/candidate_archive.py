"""Run-local execution-candidate cache and bounded validation feedback."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time

from baselines.common.search_diagnostics import append_record


def archive_enabled():
    return os.environ.get("DPPBENCH_SEARCH_ARCHIVE", "1") != "0"


def effective_key(pipeline):
    # YAML is the execution contract; textual table parameters become DAG edges.
    from baselines.common.pipeline import Pipeline
    pipe = Pipeline.from_yaml(pipeline.to_yaml())
    refs = {source["id"]: "table:" + source["table"] for source in pipe.sources}
    refs.update({step.id: f"op:{index}" for index, step in enumerate(pipe.steps)})
    return json.dumps([
        [(step.op, step.params, [refs.get(ref, ref) for ref in step.prev])
         for step in pipe.steps],
        [refs.get(ref, ref) for ref in pipe.train_prev],
    ], sort_keys=True, default=str)


def model_input_identity(record):
    if record.get("fitness") is None:
        return None
    return (record.get("metrics") or {}).get("input_fingerprints", {}).get("model_input")


class CandidateArchive:
    def __init__(self, output_dir=None, input_feedback=True):
        self.records = {}
        self.input_feedback = input_feedback
        self.requests = 0
        self.duplicates = 0
        self.branch_switches = 0
        self.started = time.monotonic()
        self.output_dir = Path(output_dir) if output_dir else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / "search_diagnostics.jsonl" if self.output_dir else None

    def event(self, event, **fields):
        append_record(self.log_path, dict(event=event, elapsed_seconds=time.monotonic()-self.started, **fields))

    def evaluate(self, pipeline, evaluator, node_id=None, path=None, reuse=True):
        key = effective_key(pipeline)
        duplicate = key in self.records
        self.requests += 1
        self.duplicates += int(duplicate)
        started = time.monotonic()
        if not duplicate or not reuse:
            # Budget exceptions propagate and are never cached as failed candidates.
            fitness, metrics, error = evaluator.evaluate_for_agent(pipeline)
            if fitness is None or not math.isfinite(fitness):
                error = error or "No finite validation fitness returned"
            record = dict(
                effective_hash=hashlib.sha256(key.encode()).hexdigest(),
                pipeline_hash=pipeline.hash(), effective_yaml=pipeline.to_yaml(),
                ops=pipeline.op_names(), fitness=fitness if not error else None,
                metrics=metrics, error=error,
                metric_name=getattr(evaluator, "metric_key", None),
                node_id=node_id, path=path or " --> ".join(
                    f"{step.op}({json.dumps(step.params, sort_keys=True, default=str)})"
                    for step in pipeline.steps), requests=0,
            )
            if duplicate:
                record["requests"] = self.records[key]["requests"]
            self.records[key] = record
        record = self.records[key]
        record["requests"] += 1
        if record["node_id"] is None and node_id is not None:
            record.update(node_id=node_id, path=path)
        equivalence = self.input_equivalence(record) if self.input_feedback else {}
        self.event("candidate", effective_hash=record["effective_hash"], duplicate=duplicate,
                   fitness=record["fitness"], error=record["error"], ops=record["ops"],
                   node_id=node_id, seconds=time.monotonic()-started, input_equivalence=equivalence)
        return record, duplicate

    def input_equivalence(self, record):
        identity = model_input_identity(record)
        if not identity:
            return {}
        prediction = record["metrics"]["input_fingerprints"].get("validation_predictions")
        others = [r for r in self.records.values()
                  if r["effective_hash"] != record["effective_hash"] and r["fitness"] is not None]
        same_input = [r for r in others if model_input_identity(r) == identity]
        same_prediction = [r for r in others if prediction and
                           (r.get("metrics") or {}).get("input_fingerprints", {}).get(
                               "validation_predictions") == prediction]
        return dict(
            model_input=identity, validation_predictions=prediction,
            same_model_input_count=len(same_input),
            same_model_input_as=[r["effective_hash"] for r in same_input[:3]],
            same_validation_prediction_count=len(same_prediction),
            same_validation_predictions_as=[r["effective_hash"] for r in same_prediction[:3]],
        )

    def feedback(self, limit=5):
        valid = sorted((r for r in self.records.values() if r["fitness"] is not None),
                       key=lambda r: r["fitness"], reverse=True)
        failed = [r for r in self.records.values() if r["fitness"] is None]
        best = valid[0]["fitness"] if valid else None
        groups = {}
        for record in valid:
            identity = model_input_identity(record) if self.input_feedback else None
            groups.setdefault(identity or record["effective_hash"], []).append(record)
        representatives = [group[0] for group in groups.values()]
        rows = []
        for record in (representatives[:max(1, limit-1)] + failed[-1:])[:limit]:
            row = dict(
                path=(record["path"] or "")[:1600], ops=record["ops"], fitness=record["fitness"],
                delta_vs_best=record["fitness"]-best if record["fitness"] is not None and best is not None else None,
                error=str(record["error"])[:300] if record["error"] else None,
                effective_hash=record["effective_hash"],
            )
            if self.input_feedback and model_input_identity(record):
                row.update(self.input_equivalence(record))
                row["input_group_size"] = len(groups[model_input_identity(record)])
            rows.append(row)
        input_hint = (
            "\nDATA EQUIVALENCE: candidates sharing model_input have the same observed fit/validation "
            "features, labels, weights and available row IDs. Parameter or spelling changes alone "
            "may leave these inputs unchanged. Propose a legal change that actually changes features "
            "or training rows, using the training profile; preserve the fixed validation partition. "
            "Different inputs with identical prediction "
            "hashes did not change validation predictions in this run. Data hashes do not prove "
            "identical model configurations or scores; each distinct DAG keeps its own evaluation."
            if self.input_feedback and any(model_input_identity(r) for r in valid) else "")
        return ("\nEvaluated candidate archive (validation only, higher fitness is better): "
                + json.dumps(rows, default=str)
                + "\nCompare a meaningful operator or parameter change against these results. "
                  "Repeating a repaired equivalent is not a new experiment; extra length is not a goal."
                + input_hint)

    def summary(self):
        valid = [r for r in self.records.values() if r["fitness"] is not None]
        basic = {"JoinTable", "HandleMV", "LabelEncode", "CreateSequence"}
        return dict(
            score_requests=self.requests, duplicate_requests=self.duplicates,
            duplicate_rate=self.duplicates/self.requests if self.requests else 0.,
            distinct_candidates=len(self.records), successful_candidates=len(valid),
            failed_candidates=len(self.records)-len(valid),
            nonbasic_successful_candidates=sum(not set(r["ops"]) <= basic for r in valid),
            best_validation_fitness=max((r["fitness"] for r in valid), default=None),
            candidates_with_input_fingerprints=sum(bool(r["metrics"].get("input_fingerprints")) for r in valid),
            distinct_model_inputs=len({r["metrics"]["input_fingerprints"]["model_input"] for r in valid
                                       if r["metrics"].get("input_fingerprints", {}).get("model_input")}),
            distinct_validation_predictions=len({
                r["metrics"]["input_fingerprints"]["validation_predictions"] for r in valid
                if r["metrics"].get("input_fingerprints", {}).get("validation_predictions")}),
            input_equivalent_candidates=sum(bool(model_input_identity(r)) for r in valid) -
                len({model_input_identity(r) for r in valid if model_input_identity(r)}),
            branch_switches=self.branch_switches,
            elapsed_seconds=time.monotonic()-self.started,
        )

    def save(self):
        if self.output_dir:
            append_record(self.log_path, dict(event="summary", **self.summary()))
            (self.output_dir / "candidate_archive.json").write_text(
                json.dumps(dict(summary=self.summary(), candidates=list(self.records.values())),
                           indent=2, default=str), encoding="utf-8")


class ArchivedEvaluator:
    """Share one cache across BAT's revision feedback and END scoring."""
    def __init__(self, evaluator, archive):
        self.evaluator = evaluator
        self.archive = archive

    def __getattr__(self, name):
        return getattr(self.evaluator, name)

    def evaluate_for_agent(self, pipeline):
        record, _ = self.archive.evaluate(pipeline, self.evaluator)
        return record["fitness"], copy.deepcopy(record["metrics"]), record["error"]
