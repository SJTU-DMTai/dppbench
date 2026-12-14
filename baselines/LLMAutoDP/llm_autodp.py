"""Group-relative LLM strategy search; a benchmark adaptation, not SFT reproduction.

Reference: https://www.vldb.org/pvldb/vol19/p794-cheng.pdf (section 3.2).
Uses the shared operator space and validation fitness. DPS, PTS, LESS and
processed-prefix caching from the original text/SFT system are not implemented.
Only identical complete candidate evaluations are reused, within a single run.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import yaml

from baselines.common.budget import BudgetExceededError, get_active_budget
from baselines.common.config import default_config_path, load_baseline_config
from baselines.common.pipeline import (
    Pipeline, _strip_df_params, check_pipeline, repair, validate_step_params,
)
from baselines.common.search_evaluator import SearchPipelineEvaluator
from baselines.common.utils import get_available_ops
from baselines.DeepPrep.llm_client import LLMClient
from .dag_lines_grammar import dag_array_grammar, dag_lines_grammar


CONFIG_KEYS = ("llm_backend", "llm_model", "temperature", "max_tokens", "timeout",
               "n_rounds", "n_candidates", "max_pipeline_len", "eval_full", "seed",
               "fast_train")


class ProtocolError(ValueError):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


def _response_json(text):
    if not isinstance(text, str):
        raise ProtocolError("json_syntax", "Expected a text response")
    text = text.strip()
    if text.startswith("<think>"):
        _, end, text = text.partition("</think>")
        if not end:
            raise ProtocolError("suspected_truncation", "Unterminated <think> block")
        text = text.strip()
    text = text.removesuffix("<|im_end|>").strip()
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text, flags=re.I | re.S)
    if fence:
        text = fence[1].strip().removesuffix("<|im_end|>").strip()
    elif re.match(r"```(?:json)?[ \t]*\r?\n", text, flags=re.I) and not text.endswith("```"):
        raise ProtocolError("suspected_truncation", "Unterminated JSON code fence")
    return text


def parse_group(text, limit):
    """Parse one complete JSON group and reject malformed or truncated output."""
    return _parse_group_json(_response_json(text), limit)


def _strict_json_loads(text):
    def unique_object(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ProtocolError("duplicate_json_key", f"Duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    def finite_number(value):
        number = float(value)
        if not math.isfinite(number):
            raise ProtocolError("nonfinite_json_number", f"Non-finite JSON number {value!r}")
        return number

    return json.loads(text, object_pairs_hook=unique_object,
                      parse_float=finite_number, parse_constant=finite_number)


def _parse_group_json(text, limit):
    obj = _strict_json_loads(text)
    if not isinstance(obj, dict) or type(obj.get("stop", False)) is not bool:
        raise ProtocolError("group_schema", "Expected an object with boolean stop")
    _check_fields(obj, {"stop", "candidates"}, "response", "group_schema")
    candidates = obj.get("candidates", [])
    if not isinstance(candidates, list):
        raise ProtocolError("candidate_array", "candidates must be an array")
    if len(candidates) > limit:
        raise ProtocolError("candidate_limit", f"candidates allows at most {limit} entries")
    if obj.get("stop", False):
        if candidates:
            raise ProtocolError("candidate_array", "stop=true requires an empty candidates array")
        return True, []
    if not candidates:
        raise ProtocolError("candidate_array", "Provide at least one candidate or stop=true")
    return False, candidates


def _parse_dag_array(text, count):
    dags = _strict_json_loads(text)
    if not isinstance(dags, list):
        raise ProtocolError("candidate_array", "Expected a bare array of DAGs")
    if not dags:
        return True, []
    if len(dags) != count:
        raise ProtocolError("candidate_limit", f"Expected exactly {count} complete DAGs")
    return False, [{"dag": dag} for dag in dags]


def _parse_dag_lines(text, limit, errors, finish_reason):
    if "\n" not in text and re.fullmatch(r'\{\s*"stop"\s*:\s*true\s*\}', text):
        return True, []
    lines = [(number, line) for number, line in enumerate(text.split("\n"), 1) if line.strip()]
    if not lines:
        raise ProtocolError("candidate_array", "Return at least one complete DAG line")
    if len(lines) > limit:
        raise ProtocolError("candidate_limit", f"Return at most {limit} nonempty DAG lines")
    candidates = []
    first_error = None
    for number, line in lines:
        try:
            candidate = _strict_json_loads(line)
            if not isinstance(candidate, dict) or not isinstance(candidate.get("dag"), dict):
                raise ProtocolError("group_schema", "Each line must contain one object with a dag field")
            _check_fields(candidate, {"dag"}, "candidate")
        except (ValueError, TypeError, RecursionError) as exc:
            first_error = first_error or exc
            reason = finish_reason if number == lines[-1][0] else None
            errors.append({"line": number, **_parse_failure(exc, line, reason)})
        else:
            candidates.append(candidate)
    if not candidates:
        raise first_error
    return False, candidates


def _check_fields(obj, allowed, location, kind="dag_schema"):
    fields = obj.keys() - allowed
    if fields & {"fitness", "score"}:
        raise ProtocolError("model_generated_fitness", f"{location}: the evaluator computes fitness and score")
    if fields:
        raise ProtocolError(kind, f"{location}: unexpected fields {sorted(fields)}")


def decode_pipeline(candidate):
    if not isinstance(candidate, dict) or not isinstance(candidate.get("dag"), dict):
        raise ProtocolError("dag_schema", "Each candidate must contain a dag object")
    _check_fields(candidate, {"dag"}, "candidate")
    dag = candidate["dag"]
    _check_fields(dag, {"sources", "ops", "train"}, "dag")
    if not isinstance(dag.get("sources"), list) or not dag["sources"]:
        raise ProtocolError("dag_schema", "dag.sources must be a nonempty array")
    if not isinstance(dag.get("ops"), list) or not isinstance(dag.get("train"), dict):
        raise ProtocolError("dag_schema", "dag.ops array and dag.train object are required")
    known = set()
    for source in dag["sources"]:
        _check_node(source, {"id", "table"}, "source", known)
        if not re.fullmatch(r"s\d+", source["id"]) or not _nonempty_string(source.get("table")):
            raise ProtocolError("dag_schema", "source requires an s<number> id and a table name")
        known.add(source["id"])
    for node in dag["ops"]:
        _check_node(node, {"id", "op", "prev", "params"}, "operator", known)
        params = node.get("params", {})
        if not _nonempty_string(node.get("op")) or not isinstance(params, dict):
            raise ProtocolError("dag_schema", "operator requires an op name and object-valued params")
        if _strip_df_params(params)[0] != params:
            raise ProtocolError("dag_schema", "Bind input tables through DAG sources and prev, not params")
        _check_predecessors(node, known, f"operator {node['id']}")
        known.add(node["id"])
    _check_fields(dag["train"], {"prev"}, "train")
    _check_predecessors(dag["train"], known, "train")
    if len(dag["train"]["prev"]) != 1:
        raise ProtocolError("dag_dependency", "train.prev must contain exactly one predecessor")
    return Pipeline.from_yaml(yaml.safe_dump({"dag": dag}, sort_keys=False))


def _nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def _check_node(node, allowed, location, known):
    if not isinstance(node, dict) or not _nonempty_string(node.get("id")):
        raise ProtocolError("dag_schema", f"{location} requires a nonempty string id")
    _check_fields(node, allowed, location)
    if node["id"] in known or node["id"] == "train":
        raise ProtocolError("dag_dependency", f"{location} has duplicate or reserved id {node['id']!r}")


def _check_predecessors(node, known, location):
    prev = node.get("prev")
    if not isinstance(prev, list) or not prev or not all(_nonempty_string(ref) for ref in prev):
        raise ProtocolError("dag_schema", f"{location}.prev must be a nonempty array of string ids")
    if set(prev) - known:
        raise ProtocolError("dag_dependency", f"{location}.prev references unknown or later nodes")


def _effective_key(body):
    """Ignore labels while preserving DAG input order and executor sibling ordering."""
    dag = body["dag"]
    sources, ops = dag["sources"], dag["ops"]
    ids = {node["id"]: idx for idx, node in enumerate([*sources, *ops])}
    children = {node["id"]: [] for node in ops}
    for node in ops:
        for parent in node["prev"]:
            if parent in children:
                children[parent].append(node["id"])
    key = (
        [source["table"] for source in sources],
        [(node["op"], [ids[ref] for ref in node["prev"]], node.get("params", {})) for node in ops],
        [ids[ref] for ref in dag["train"]["prev"]],
        [[ids[ref] for ref in sorted(refs)] for refs in children.values()],
    )
    return hashlib.sha256(json.dumps(key, default=str).encode()).hexdigest()


def _parse_failure(exc, clean, finish_reason):
    error = {"error": str(exc), "error_kind": getattr(exc, "kind", "json_syntax")}
    if isinstance(exc, json.JSONDecodeError):
        if clean and (exc.pos >= len(clean.rstrip()) or exc.msg.startswith("Unterminated string")):
            error["error_kind"] = "suspected_truncation"
        error["position"] = {"line": exc.lineno, "column": exc.colno, "offset": exc.pos}
        error["near_error"] = clean[max(0, exc.pos - 20):exc.pos + 20]
    if finish_reason in {"length", "max_tokens"} and error["error_kind"] in {
        "json_syntax", "suspected_truncation"
    }:
        error["error_kind"] = "truncation"
    return error


RETRY_INSTRUCTIONS = {
    "json_syntax": "Return one complete JSON object with the demonstrated nesting and closing delimiters.",
    "truncation": "Use fewer candidates or shorter legal pipelines so the entire object fits.",
    "suspected_truncation": "Check that all strings, arrays and objects are closed. Use fewer candidates if needed.",
    "candidate_array": "Put all candidate objects inside one candidates array. If stop is true, use an empty array.",
    "candidate_limit": "Submit at most the stated candidate_limit.",
    "model_generated_fitness": "Omit all model-generated fitness and score fields. Use only stop and candidates at the top level.",
    "duplicate_json_key": "Use each key only once per JSON object.",
    "nonfinite_json_number": "Use only finite JSON numbers.",
    "group_schema": "Use only the top-level keys stop (boolean) and candidates (array).",
}


def _feedback_record(record):
    fields = ("repair", "error_kind", "feedback")
    result = {name: record[name] for name in fields if record.get(name) is not None}
    result.update({name: record.get(name) for name in (
        "candidate", "fitness", "relative_improvement", "improvement_over_previous_best", "cache_hit"
    )})
    proposed = record["candidate"]
    effective = record.get("effective_pipeline")
    evaluated = record.get("evaluated_pipeline")
    if effective is not None and effective != proposed:
        result["effective_pipeline"] = effective
    if evaluated is not None and evaluated != effective:
        result["evaluated_pipeline"] = evaluated
    if record.get("error"):
        result["error"] = record["error"][:480]
    return result


def _summarize_search(history, audit, best, best_fit):
    anchor, *rounds = history
    calls = [call for call in audit["calls"] if call["counted"]]
    candidates = [candidate for entry in rounds for candidate in entry.get("group", [])]
    failures = Counter(candidate.get("error_kind") for candidate in candidates)
    keys = {candidate["effective_key"] for candidate in candidates if "effective_key" in candidate}
    scored = [candidate for candidate in candidates if candidate.get("evaluator_called")]
    successful = [candidate for candidate in candidates if candidate["fitness"] is not None]
    novel = {candidate["effective_key"] for candidate in successful
             if candidate["effective_key"] != anchor.get("effective_key")}
    anchor_fit = anchor["fitness"]
    best_llm_fit = max((candidate["fitness"] for candidate in successful), default=None)
    improvement = (best_llm_fit - anchor_fit
                   if best_llm_fit is not None and anchor_fit is not None else None)
    selected_anchor = (best is not None and
                       _effective_key(yaml.safe_load(best.to_yaml())) == anchor.get("effective_key"))
    parsed_rounds = sum(entry["status"] == "parsed" for entry in rounds)
    parse_failed_rounds = sum(entry["status"] == "parse_failed" for entry in rounds)
    if novel:
        status = ("anchor_unscored" if anchor_fit is None else
                  "improved_anchor" if improvement > 0 else "novel_without_improvement")
    elif successful and all(candidate.get("effective_key") == anchor.get("effective_key")
                            for candidate in candidates):
        status = "all_candidates_duplicate_anchor"
    elif any(candidate.get("error_kind") == "downstream_scoring" for candidate in candidates):
        status = "scoring_failed"
    elif successful:
        status = "anchor_only_success"
    elif keys:
        status = "valid_candidates_unscored"
    elif candidates:
        status = "all_candidates_invalid"
    elif parse_failed_rounds and not parsed_rounds:
        status = "all_responses_unparseable"
    else:
        status = "no_candidates"
    return {
        "anchor_success": anchor_fit is not None,
        "llm_parse_success": parsed_rounds > 0,
        "llm_candidate_success": bool(successful),
        "llm_novel_candidate_success": bool(novel),
        "llm_improved_anchor": (None if anchor_fit is None else
                                improvement is not None and improvement > 0),
        "selected_anchor": selected_anchor,
        "search_success": bool(novel),
        "search_status": status,
        "search_stats": {
            "llm_calls": len(calls),
            "parsed_rounds": parsed_rounds,
            "parse_failed_rounds": parse_failed_rounds,
            "format_retry_calls": sum(call["format_retry"] for call in calls),
            "rejected_candidate_lines": sum(len(entry.get("rejected_lines", [])) for entry in rounds),
            "underfilled_response_rounds": sum(entry.get("underfilled_response", False) for entry in rounds),
            "rounds_with_multiple_scored_candidates": sum(
                len({candidate["effective_key"] for candidate in entry.get("group", [])
                     if candidate["fitness"] is not None}) >= 2
                for entry in rounds
            ),
            "truncated_responses": sum(entry.get("error_kind") == "truncation" for entry in rounds),
            "suspected_truncated_responses": sum(
                entry.get("error_kind") == "suspected_truncation" for entry in rounds),
            "total_proposed_candidates": len(candidates),
            "candidate_decode_failures": sum(bool(candidate.get("decode_failed")) for candidate in candidates),
            "candidate_validation_failures": failures["operator_or_parameter"] + failures["pipeline_validation"],
            "repair_failures": failures["repair"],
            "unique_raw_candidates": len({json.dumps(candidate["candidate"], sort_keys=True)
                                          for candidate in candidates}),
            "unique_valid_effective_candidates": len(keys),
            "duplicate_effective_candidates": sum(candidate.get("cache_hit") is True for candidate in candidates),
            "anchor_evaluations": int(bool(anchor.get("evaluator_called"))),
            "new_candidate_evaluations": len(scored),
            "successful_candidate_evaluations": sum(candidate["fitness"] is not None for candidate in scored),
            "failed_candidate_evaluations": sum(
                candidate.get("error_kind") == "downstream_scoring" for candidate in scored),
            "budget_interrupted_candidate_evaluations": sum(
                candidate.get("error_kind") == "budget_exhausted" for candidate in scored),
            "cache_hits": sum(candidate.get("cache_hit") is True for candidate in candidates),
            "successful_novel_candidates": len(novel),
            "anchor_fitness": anchor_fit,
            "best_llm_candidate_fitness": best_llm_fit,
            "best_fitness_in_loop": best_fit,
            "best_improvement_over_anchor": improvement,
            "selected_anchor": selected_anchor,
        },
    }


class LLMAutoDP:
    """LLM-AutoDP-Adapted: compare groups against a mandatory-only anchor."""

    def __init__(self, task_dir, data_name, data_dir=None, output_dir=None,
                 seed=None, verbose=True, device="cpu", model_name=None,
                 eval_full=None, max_pipeline_len=None, config_path=None,
                 llm_backend=None, llm_model=None, shared_repair=True, dag_lines=False,
                 constrained_dag_lines=False, constrained_dag_array=None, small_n=0):
        self.shared_repair = shared_repair
        if small_n < 0:
            raise ValueError("small_n must be nonnegative")
        self.small_n = small_n
        self.dag_lines = dag_lines or constrained_dag_lines
        self.constrained_dag_lines = constrained_dag_lines
        self.constrained_dag_array = (not self.dag_lines if constrained_dag_array is None
                                      else constrained_dag_array)
        if self.dag_lines and self.constrained_dag_array:
            raise ValueError("Choose either a DAG array or independent DAG lines")
        self.cfg = load_baseline_config(config_path or default_config_path(__file__), CONFIG_KEYS)
        for key, value in {"seed": seed, "eval_full": eval_full,
                           "max_pipeline_len": max_pipeline_len,
                           "llm_backend": llm_backend, "llm_model": llm_model}.items():
            if value is not None:
                self.cfg[key] = value
        for key in ("n_rounds", "n_candidates", "max_pipeline_len", "max_tokens", "timeout"):
            if not isinstance(self.cfg[key], int) or self.cfg[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if (self.constrained_dag_lines or self.constrained_dag_array) and (
            self.cfg["llm_backend"] != "local" or self.cfg["n_candidates"] < 2
        ):
            raise ValueError("Constrained DAG output requires a local model and n_candidates >= 2")
        self.task_dir, self.data_name, self.data_dir = task_dir, data_name, data_dir
        self.verbose, self.device, self.model_name = verbose, device, model_name
        self.output_dir = Path(output_dir or Path("outputs") / "LLM-AutoDP-Adapted" / data_name)

    def _make_evaluator(self, *, full_data=False):
        evaluator = SearchPipelineEvaluator(
            task_dir=self.task_dir, data_name=self.data_name, data_dir=self.data_dir,
            small_n=0 if full_data else self.small_n, seed=self.cfg["seed"], verbose=self.verbose,
            device=self.device, model_name=self.model_name)
        evaluator.set_evaluate_std_test(False)
        evaluator.set_fast_mode(bool(self.cfg["fast_train"]))
        return evaluator

    def _make_llm(self):
        backend = self.cfg["llm_backend"]
        return LLMClient(backend=backend, model=self.cfg["llm_model"],
                         temperature=self.cfg["temperature"], max_tokens=self.cfg["max_tokens"],
                         timeout=self.cfg["timeout"], capture_generation=True,
                         api_max_retries=0 if backend == "api" else None,
                         enable_thinking=False if backend == "local" else None)

    def _search(self, evaluator, llm, ctx):
        # Start from required preparation alone. Only validation scores select the winner.
        anchor = repair(Pipeline(), ctx.task_type, ctx, rng=random.Random(self.cfg["seed"]))
        catalog = get_available_ops(ctx.task_type)
        allowed_ops = {spec.op_name for spec in catalog}
        history, cache = [], {}
        best, best_fit, best_metrics, best_body = None, None, {}, None
        budget = get_active_budget()

        def score(pipeline, record, *, is_anchor=False):
            nonlocal best, best_fit, best_metrics, best_body
            if any(step.op not in allowed_ops for step in pipeline.steps):
                record.update(error="Operator outside the task whitelist", error_kind="operator_or_parameter")
                return
            if self.shared_repair and not is_anchor:
                from baselines.common.shared_repair import complete_pipeline
                try:
                    pipeline, record["repair"] = complete_pipeline(
                        pipeline, ctx, self.cfg["seed"], self.cfg["max_pipeline_len"])
                except ValueError as exc:
                    record.update(error=str(exc), error_kind="repair")
                    return
            body = yaml.safe_load(pipeline.to_yaml())
            record["effective_pipeline"] = body
            for step in pipeline.steps:
                try:
                    errors = validate_step_params(step.op, step.params, ctx)
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    errors = [str(exc)]
                if errors:
                    record.update(error="; ".join(errors), error_kind="operator_or_parameter")
                    return
            if budget:
                budget.check_resources()
            try:
                report = check_pipeline(pipeline, ctx)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                record.update(error=str(exc), error_kind="pipeline_validation")
                return
            if not report.valid or len(pipeline.steps) > self.cfg["max_pipeline_len"]:
                if budget:
                    budget.check_resources()
                record.update(error="; ".join(report.errors) or "max_pipeline_len exceeded",
                              error_kind="pipeline_validation")
                return
            key = _effective_key(body)
            record.update(effective_key=key, cache_hit=key in cache)
            if key in cache:
                record.update(cache[key])
                record["feedback"] = (
                    "This effective pipeline was already scored. Its validation result is reused "
                    "without another evaluator call. If continuing, try a genuinely different legal "
                    "operator, parameter, feature target, or ordering."
                )
                return
            if budget:
                budget.check_evaluation_available()
            record.update(evaluator_called=True, evaluated_pipeline=body)
            try:
                ev = evaluator.evaluate(pipeline)
            except BudgetExceededError:
                raise
            except Exception as exc:
                record.update(error=str(exc), error_kind="downstream_scoring")
            else:
                if ev.error and "BudgetExceededError" in ev.error:
                    raise BudgetExceededError(ev.error)
                fit = float(ev.fitness) if ev.success and math.isfinite(ev.fitness) else None
                record.update(fitness=fit, error=ev.error if fit is not None else (
                    ev.error or "Evaluator returned no finite successful validation fitness"))
                if fit is None:
                    record["error_kind"] = "downstream_scoring"
                elif best_fit is None or fit > best_fit:
                    best, best_fit, best_metrics, best_body = pipeline.copy(), fit, dict(ev.metrics or {}), body
            cache[key] = {name: record.get(name) for name in
                          ("fitness", "error", "error_kind", "evaluated_pipeline")}

        anchor_entry = {"round": 0, "anchor": yaml.safe_load(anchor.to_yaml()), "fitness": None}
        history.append(anchor_entry)
        audit = {"version": 2, "system": None, "calls": []}
        try:
            score(anchor, anchor_entry, is_anchor=True)
        except BudgetExceededError as exc:
            anchor_entry.update(error=str(exc), error_kind="budget_exhausted")
            return best, best_fit, best_metrics, history, audit, "budget_exhausted"
        r0 = anchor_entry["fitness"]
        example = (anchor_entry["anchor"] if self.dag_lines else
                   {"stop": False, "candidates": [anchor_entry["anchor"]]})
        format_instruction = (
            "Return one compact JSON object per line, each containing only a dag. Use no array "
            "around the objects. Each line must hold one entire candidate. Unless stopping, "
            "submit exactly candidate_target lines in one reply. For a two-line request, "
            "submit two different executable DAGs. Change operators, valid parameters or "
            "dependencies; changing node IDs alone does not count. "
            if self.dag_lines else "Return one JSON object without prose, Markdown, fitness or score. "
        )
        stop_example = '{"stop":true}' if self.dag_lines else '{"stop":true,"candidates":[]}'
        initial_target = 1
        start_instruction = "Start with one legal strategy that differs from the anchor. "
        example_instruction = "This task's anchor illustrates the output structure; propose changes to it. "
        if self.constrained_dag_array:
            initial_target = self.cfg["n_candidates"]
            example = [anchor_entry["anchor"]["dag"]]
            format_instruction = (
                "Return a bare JSON array of DAG objects. Each object has sources, ops and train. "
                "Use the exact candidate_target count for a nonempty array. "
            )
            stop_example = "[]"
            start_instruction = (
                "Propose distinct legal strategies in the same reply. Change operators, parameters "
                "or dependencies; changing IDs alone does not count. "
            )
            example_instruction = "The example illustrates one DAG's structure; use the requested candidate count. "
        system = (
            "You are LLM-AutoDP-Adapted. Propose complete data-preparation pipelines and "
            "revise them using validation fitness relative to the fixed anchor. Higher is "
            "better. Use only listed operators and valid parameters. Preserve target, ID, time, "
            "split, recommendation histories and graph alignment. Never use test data or "
            "change labels. " + format_instruction +
            "Omit prose, Markdown, fitness and score. The evaluator computes fitness. "
            "Use the candidate_limit in the latest request. "
            + start_instruction +
            f"Use at most {self.cfg['max_pipeline_len']} operators per candidate. "
            + example_instruction + f"Example: {json.dumps(example, separators=(',', ':'))}. "
            f"To stop, return only {stop_example} on its own."
        )
        audit["system"] = system
        initial_request = {"context": asdict(ctx), "operators": [asdict(spec) for spec in catalog],
                           "anchor_fitness": r0, "candidate_limit": initial_target}
        if self.dag_lines or self.constrained_dag_array:
            initial_request["candidate_target"] = initial_target
        messages = [{"role": "user", "content": json.dumps(initial_request, default=str)}]
        candidate_limit, retry = initial_target, None
        candidate_target = initial_target
        dag_lines_example = None
        stop_reason = "round_limit"
        duplicate_context = []

        for turn in range(1, self.cfg["n_rounds"] + 1):
            if self.dag_lines and turn > 1:
                candidate_limit = self.cfg["n_candidates"]
                candidate_target = min(2, candidate_limit)
            entry = {"round": turn, "status": "pending"}
            history.append(entry)
            call = None
            before_calls = budget.llm_calls_used if budget else None
            try:
                if budget:
                    budget.check_resources()
                request = list(messages)
                if retry is not None:
                    content = json.loads(request[-1]["content"])
                    retry_request = {**content, "retry": retry}
                    if self.dag_lines:
                        retry_request.update(candidate_limit=candidate_limit, candidate_target=candidate_target)
                        retry_request["retry"] = {**retry, "candidate_limit": candidate_limit}
                    request[-1] = {"role": "user", "content": json.dumps(retry_request)}
                call = {"round": turn, "messages": request, "format_retry": retry is not None,
                        "counted": True}
                if self.dag_lines or self.constrained_dag_array:
                    entry["candidate_target"] = call["candidate_target"] = candidate_target
                audit["calls"].append(call)
                if self.constrained_dag_array:
                    response = llm.chat(request, system=system,
                                        response_grammar=dag_array_grammar(candidate_target))
                elif self.constrained_dag_lines:
                    response = llm.chat(request, system=system,
                                        response_grammar=dag_lines_grammar(candidate_target))
                else:
                    response = llm.chat(request, system=system)
                generation = getattr(llm, "last_generation", None)
                generation = generation if isinstance(generation, dict) else {}
                call.update(raw_output=response, generation=generation)
                clean_response = ""
                line_errors = []
                try:
                    clean_response = _response_json(response)
                    if self.constrained_dag_array:
                        stop, candidates = _parse_dag_array(clean_response, candidate_target)
                    elif self.dag_lines:
                        stop, candidates = _parse_dag_lines(
                            clean_response, candidate_limit, line_errors, generation.get("finish_reason"))
                        if self.constrained_dag_lines and not stop and len(candidates) != candidate_target:
                            kind = ("truncation" if generation.get("finish_reason") == "max_tokens"
                                    else "candidate_limit")
                            raise ProtocolError(kind, f"Expected exactly {candidate_target} complete DAG lines")
                    else:
                        stop, candidates = _parse_group_json(clean_response, candidate_limit)
                except (ValueError, TypeError, RecursionError) as exc:
                    failure = (line_errors[0] if line_errors else
                               _parse_failure(exc, clean_response, generation.get("finish_reason")))
                    entry.update(status="parse_failed", **failure)
                    if self.dag_lines:
                        entry["underfilled_response"] = True
                    retry = {
                        **failure, "candidate_limit": candidate_limit, "example": example,
                        "instruction": (format_instruction if self.dag_lines or self.constrained_dag_array else
                                        RETRY_INSTRUCTIONS[failure["error_kind"]]),
                    }
                    call.update(clean_output=clean_response, retry_feedback=retry)
                    if line_errors:
                        entry["rejected_lines"] = call["rejected_lines"] = line_errors
                    continue
                call["clean_output"] = clean_response
                if line_errors:
                    entry["rejected_lines"] = call["rejected_lines"] = line_errors
                retry = None
                entry.update(status="parsed", stop=stop, group=[
                    {"candidate": candidate, "fitness": None, "processed": False}
                    for candidate in candidates
                ])
                if stop:
                    stop_reason = "llm_stop"
                    break
                if self.dag_lines:
                    entry["underfilled_response"] = len(candidates) < candidate_target

                previous_best = best_fit
                entry["previous_best_fitness"] = previous_best
                for record in entry["group"]:
                    record["processed"] = True
                    try:
                        pipeline = decode_pipeline(record["candidate"])
                    except (ValueError, TypeError, KeyError, AttributeError) as exc:
                        record.update(error=str(exc), error_kind=getattr(exc, "kind", "dag_schema"),
                                      decode_failed=True)
                        continue
                    try:
                        score(pipeline, record)
                    except BudgetExceededError as exc:
                        record.update(error=str(exc), error_kind="budget_exhausted")
                        raise
                    fit = record["fitness"]
                    if (self.dag_lines and dag_lines_example is None and fit is not None
                            and record["effective_key"] != anchor_entry.get("effective_key")):
                        dag_lines_example = "\n".join(
                            json.dumps(body, separators=(",", ":"))
                            for body in (anchor_entry["anchor"], record["evaluated_pipeline"])
                        )
                    record["relative_improvement"] = (
                        fit - r0 if fit is not None and r0 is not None else None)
                    record["improvement_over_previous_best"] = (
                        fit - previous_best if fit is not None and previous_best is not None else None)
                    if record.get("evaluator_called"):
                        duplicate_context.append({"key": record["effective_key"], "fitness": fit,
                                                  "ops": [node["op"] for node in
                                                          record["effective_pipeline"]["dag"]["ops"]]})
                candidate_limit = self.cfg["n_candidates"]
                entry.update(anchor_fitness=r0, previous_best_fitness=previous_best,
                             best_fitness=best_fit, best_pipeline=best_body)
                feedback = {
                    "round": turn, "candidate_limit": candidate_limit, "anchor_fitness": r0,
                    "previous_best_fitness": previous_best, "best_fitness": best_fit,
                    "best_pipeline": best_body, "recent_evaluations": duplicate_context[-8:],
                    "group": [_feedback_record(record) for record in entry["group"]],
                }
                if self.dag_lines or self.constrained_dag_array:
                    if self.dag_lines:
                        candidate_target = min(2, candidate_limit)
                    group_scores = [record["fitness"] for record in entry["group"]
                                    if record["fitness"] is not None]
                    group_best = max(group_scores, default=None)
                    for record, item in zip(entry["group"], feedback["group"]):
                        delta = record["fitness"] - group_best if record["fitness"] is not None else None
                        record["improvement_over_group_best"] = item["improvement_over_group_best"] = delta
                    feedback.update(candidate_target=candidate_target, group_best_fitness=group_best,
                                    rejected_lines=line_errors)
                    if entry.get("underfilled_response"):
                        feedback["candidate_count_feedback"] = (
                            f"Only {len(candidates)} of {entry['candidate_target']} requested DAG "
                            "lines parsed. Return the full requested set in one reply next round."
                        )
                    if candidate_target == 2 and len(candidates) < 2 and dag_lines_example:
                        feedback["two_line_format_example"] = {
                            "note": "These two known DAGs illustrate the two-line layout. "
                                    "Propose two distinct new DAGs instead of copying them.",
                            "lines": dag_lines_example,
                        }
                assistant_output = ("\n".join(json.dumps(item, ensure_ascii=False) for item in candidates)
                                    if self.dag_lines else clean_response)
                call["feedback"] = feedback
                messages.extend([
                    {"role": "assistant", "content": assistant_output},
                    {"role": "user", "content": json.dumps(feedback, default=str)},
                ])
                # Keep the task and last two exchanges. The best and recent scores travel with feedback.
                messages = [messages[0], *messages[1:][-4:]]
                if self.verbose:
                    print(f"[LLM-AutoDP-Adapted] round={turn} best={best_fit}", flush=True)
            except BudgetExceededError as exc:
                stop_reason = "budget_exhausted"
                entry.update(budget_error=str(exc))
                if entry["status"] == "parsed":
                    entry.update(anchor_fitness=r0, best_fitness=best_fit, best_pipeline=best_body)
                if call is not None and "raw_output" not in call:
                    if budget:
                        call["counted"] = budget.llm_calls_used > before_calls
                    generation = getattr(llm, "last_generation", None)
                    if isinstance(generation, dict):
                        call["generation"] = generation
                        if generation.get("finish_reason") != "error":
                            call["raw_output"] = getattr(llm, "last_response", None)
                    call["error"] = str(exc)
                break
            except Exception as exc:
                if call is None or "raw_output" in call:
                    raise
                stop_reason = "llm_error"
                entry.update(status="llm_error", error=str(exc))
                call["error"] = str(exc)
                generation = getattr(llm, "last_generation", None)
                if isinstance(generation, dict):
                    call["generation"] = generation
                break
        return best, best_fit, best_metrics, history, audit, stop_reason

    def run(self):
        started = time.monotonic()
        evaluator = self._make_evaluator()
        try:
            ctx = evaluator._get_data_context()
            best, fit, metrics, history, audit, stop_reason = self._search(evaluator, self._make_llm(), ctx)
        finally:
            evaluator._executor.cleanup()
        final = None
        fatal_generation_error = self.constrained_dag_array and stop_reason == "llm_error"
        if best is not None and self.cfg["eval_full"] and stop_reason != "budget_exhausted" and not fatal_generation_error:
            evaluator = self._make_evaluator(full_data=True)
            try:
                evaluator.set_fast_mode(False)
                final = evaluator.evaluate(best)
            finally:
                evaluator._executor.cleanup()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        pipeline_path = self.output_dir / "best_pipeline.yaml"
        best_yaml = best.to_yaml() if best is not None else None
        if best_yaml is not None:
            pipeline_path.write_text(best_yaml, encoding="utf-8")
        search_summary = _summarize_search(history, audit, best, fit)
        summary = {
            "method": "LLM-AutoDP-Adapted", "original_paper_reproduction": False,
            "data_name": self.data_name, "task_type": ctx.task_type,
            "best_pipeline_yaml": best_yaml,
            "best_pipeline_path": str(pipeline_path.resolve()) if best_yaml is not None else None,
            "best_fitness_in_loop": fit, "best_metrics_in_loop": metrics,
            "best_fitness": final.fitness if final and final.success else None,
            "best_metrics": final.metrics if final else {}, "eval_error": final.error if final else None,
            "is_legal": best is not None, "agent_success": search_summary["search_success"],
            "stop_reason": stop_reason,
            "duration_seconds": time.monotonic() - started,
            "search_small_n": self.small_n,
            **search_summary,
            "response_protocol": ("constrained_dag_array" if self.constrained_dag_array else
                                  "constrained_dag_lines" if self.constrained_dag_lines else
                                  "dag_lines" if self.dag_lines else "group_json"),
            "adaptations": {"DPS": False, "PTS": False, "LESS": False,
                            "processed_prefix_cache": False, "full_candidate_cache": True},
            "config": self.cfg,
        }
        for name, value in (("run_summary.json", summary), ("trajectory.json", history),
                            ("agent_log.json", audit)):
            (self.output_dir / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        if fatal_generation_error:
            raise RuntimeError(f"LLM-AutoDP generation failed: {history[-1]['error']}")
        if best is None:
            raise RuntimeError("LLM-AutoDP produced no successful validation candidate. "
                               f"See {self.output_dir / 'run_summary.json'} ({stop_reason}).")
        return summary
