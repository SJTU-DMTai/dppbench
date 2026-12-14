"""Execution-grounded reasoning-tree inference for DeepPrep.

The model proposes an expansion or submits an ``<answer>`` for a materialized path.
It can propose a bare chain ending in ``</execute>`` or a tagged ``<expand>``.
The environment emits the ``<execute>...</execute>`` block after execution.
"""
from __future__ import annotations

import ast
import copy
import json
import logging
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from baselines.common.llm_quantization import LocalModelInitializationError
from baselines.common.data_ctx import DataContext
from baselines.common.budget import BudgetExceededError
from baselines.common.pipeline import (
    Pipeline,
    PipelineStep,
    assign_dag_structure,
    check_pipeline,
    default_target_for,
    make_step,
    get_operator_param_names,
    validate_step_params,
)
from baselines.common.utils import get_available_ops, get_op

from .llm_client import LLMClient
from .operator_catalog import format_op_descriptions, mandatory_ops_for_context
from .operator_adapter import adapt_operator_instance
from .prompts import (
    render_expansion,
    render_execute,
    render_protocol_error,
    render_system_prompt,
    render_user_initial,
)
from .sandbox import Sandbox, categorical_dtype
from .target_schema import TargetSchema
from .tree_node import SearchNode, SearchTree, canonical_path


logger = logging.getLogger(__name__)

_PLAN_RE = re.compile(r"<plan>(.*?)</plan>", re.DOTALL)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_PLAN_BEFORE_ACTION_RE = re.compile(
    r"\s*(?:<plan>(?:(?!</plan>).)*</plan>|"
    r"(?:<think>|(?!\s*<))(?:(?!</think>).)*</think>)"
    r"\s*<(?:expand|answer)(?=\s|>)",
    re.DOTALL,
)
_STANDALONE_ANSWER_RE = re.compile(
    r"\s*<answer>(?P<path>.*?)</answer>\s*(?:<\|im_end\|>\s*)?",
    re.DOTALL,
)
_ACTIONS = {
    "expand": re.compile(r"<expand(?P<attrs>[^>]*)>(?P<body>.*?)</expand>", re.DOTALL),
    "answer": re.compile(r"<answer(?P<attrs>[^>]*)>(?P<body>.*?)</answer>", re.DOTALL),
    # Legacy tags remain parseable for older saved protocol traces. The
    # DeepPrep agent itself rejects these action kinds.
    "operator": re.compile(r"<operator(?P<attrs>[^>]*)>(?P<body>.*?)</operator>", re.DOTALL),
    "solution": re.compile(r"<solution(?P<attrs>[^>]*)>(?P<body>.*?)</solution>", re.DOTALL),
}
_PARENT_RE = re.compile(r"parent\s*=\s*(['\"])(.*?)\1", re.DOTALL)
_PARENT_BODY_RE = re.compile(r"<parent>(.*?)</parent>", re.DOTALL)
_PIPELINE_BODY_RE = re.compile(r"<pipeline>(.*?)</pipeline>", re.DOTALL)
_BACKTRACK_RE = re.compile(r"<backtrack\s*/?>")
_OP_CALL_RE = re.compile(r"^([A-Za-z_][A-Za-z_0-9]*)\s*(\((.*)\))?$", re.DOTALL)
_NATIVE_CALL = r"[A-Za-z_][A-Za-z_0-9]*(?:[ \t]*\((?:[^()]|\([^()]*\))*\))?"
_NATIVE_EXECUTE_RE = re.compile(
    rf"(?ms)^[ \t]*(?P<chain>{_NATIVE_CALL}(?:\s*-->\s*{_NATIVE_CALL})*)"
    r"\s*</execute>"
)


@dataclass
class ParsedAction:
    kind: str
    chain_str: Optional[str] = None
    think: Optional[str] = None
    plan: Optional[str] = None
    parent_chain: Optional[str] = None
    native_fallback: bool = False


def _extract_reasoning(text: str, regex: re.Pattern) -> Optional[str]:
    match = regex.search(text)
    return match.group(1).strip() if match else None


def parse_response(text: str, *, strict_surface: bool = False) -> ParsedAction:
    plan = _extract_reasoning(text, _PLAN_RE)
    think = _extract_reasoning(text, _THINK_RE)
    if not think and "</think>" in text:
        # Some Qwen chat-template combinations include the opening tag in the
        # prompt, so decoded new tokens contain only its closing tag.
        think = text.split("</think>", 1)[0].strip() or None
    # Released Qwen3 checkpoints may still emit their native thinking block
    # despite protocol instructions. Treat it as the plan for compatibility.
    if not plan and think:
        plan = think
    found = []
    # Tags quoted in reasoning/prose are not actions. Actual tagged actions
    # must start a line (or follow a complete reasoning block).
    if strict_surface:
        from .action_protocol import action_surface
        action_text = action_surface(text)
    else:
        action_text = re.sub(r"<(?:think|plan)>.*?</(?:think|plan)>", "", text, flags=re.DOTALL)
    if "</think>" in action_text:
        action_text = action_text.rsplit("</think>", 1)[-1]
    if re.search(r"<execute(?:\s[^>]*)?>", action_text):
        return ParsedAction("noop", think=think, plan=plan)
    for kind, regex in _ACTIONS.items():
        for match in regex.finditer(action_text):
            prefix = action_text[action_text.rfind('\n', 0, match.start()) + 1:match.start()].strip()
            if prefix and not re.fullmatch(
                r"(?:<(?:expand|answer|operator|solution)[^>]*>.*?</(?:expand|answer|operator|solution)>\s*)+",
                prefix,
            ):
                continue
            attrs = match.group("attrs") or ""
            body = match.group("body").strip()
            parent_match = _PARENT_RE.search(attrs)
            parent_body = _PARENT_BODY_RE.search(body)
            pipeline_body = _PIPELINE_BODY_RE.search(body)
            found.append((
                kind,
                pipeline_body.group(1).strip() if pipeline_body else body,
                (
                    parent_body.group(1).strip()
                    if parent_body
                    else parent_match.group(2).strip() if parent_match else None
                ),
            ))
    if _BACKTRACK_RE.search(action_text):
        found.append(("backtrack", None, None))
    native_actions = list(_NATIVE_EXECUTE_RE.finditer(action_text))
    for native in native_actions:
        found.append(("expand", native.group("chain").strip(), None))
    if len(found) != 1:
        return ParsedAction("noop", think=think, plan=plan)
    kind, body, parent = found[0]
    return ParsedAction(kind, chain_str=body, think=think, plan=plan, parent_chain=parent,
                        native_fallback=bool(native_actions))


def _is_standalone_answer(response: str, action: ParsedAction) -> bool:
    if action.kind != "answer" or not action.chain_str or action.parent_chain is not None:
        return False
    match = _STANDALONE_ANSWER_RE.fullmatch(response)
    return (
        match is not None
        and match["path"].strip() == action.chain_str
        and action.chain_str.lower() not in ("root", "<root>")
    )


def protocol_diagnostic(text: str) -> str:
    text = re.sub(r'<(?:think|plan)>.*?</(?:think|plan)>', '', text, flags=re.DOTALL)
    if '</think>' in text:
        text = text.rsplit('</think>', 1)[-1]
    if re.search(r'^\s*(?:\d+[.)]|[-*])\s+\w+\(', text, re.MULTILINE):
        return 'numbered_or_bulleted_chain: remove leading numbering/bullets; start with the exact operator name.'
    bare_answer = re.search(
        rf"(?ms)^[ \t]*{_NATIVE_CALL}(?:\s*-->\s*{_NATIVE_CALL})*\s*</answer>", text)
    if bare_answer or "</answer>" in text and not re.search(r"<answer(?:\s[^>]*)?>", text):
        return ("missing_opening_answer: use <answer>EXACT EXISTING MATERIALIZED PATH</answer>; "
                "a bare chain ending in </answer> is not an action.")
    if text.count('</execute>') > 1:
        return 'multiple_actions: submit exactly one complete action.'
    if '</execute>' not in text and not re.search(r'</(?:answer|expand|solution|operator)>', text):
        return 'incomplete_action: close the proposed chain or answer using the required ending marker.'
    return ('invalid_action_syntax: use concrete calls joined by --> in the preferred expansion format; '
            'no prose, comma separators or End inside the action.')


def _parse_arg_value(raw: str) -> Any:
    raw = raw.strip()
    try:
        return ast.literal_eval(raw)
    except Exception:
        try:
            return json.loads(raw)
        except Exception:
            return raw.strip("'\"")


def _split_args(value: str) -> list[str]:
    parts, buf = [], []
    depth = 0
    quote: Optional[str] = None
    for char in value:
        if quote:
            buf.append(char)
            if char == quote and (len(buf) < 2 or buf[-2] != "\\"):
                quote = None
        elif char in "'\"":
            quote = char
            buf.append(char)
        elif char in "([{":
            depth += 1
            buf.append(char)
        elif char in ")]}":
            depth -= 1
            buf.append(char)
        elif char == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(char)
    if buf:
        parts.append("".join(buf).strip())
    return [part for part in parts if part]


def _parse_op_call(call: str) -> tuple[str, dict]:
    match = _OP_CALL_RE.match(call.strip())
    if not match:
        raise ValueError(f"Could not parse operator call: {call!r}")
    params = {}
    for item in _split_args(match.group(3) or ""):
        if "=" not in item:
            params.setdefault("__positional__", []).append(_parse_arg_value(item))
            continue
        key, value = item.split("=", 1)
        params[key.strip()] = _parse_arg_value(value)
    return match.group(1), params


@dataclass
class ChainParseError(Exception):
    message: str

    def __str__(self) -> str:
        return self.message


def chain_to_steps(
    chain_str: str,
    ctx: DataContext,
    rng: random.Random,
    *,
    drop_terminate: bool = True,
    strict_instances: bool = False,
    strict_selection: bool = False,
) -> list[PipelineStep]:
    """Parse a concrete operator chain.

    ``strict_instances=True`` is used by DeepPrep and never derives random or
    dataset-dependent parameters. The compatibility default retains the old
    common ``make_step`` behavior for baselines that import this helper.
    """
    valid_ops = {spec.op_name for spec in get_available_ops(ctx.task_type)}
    steps = []
    for raw in [part.strip() for part in chain_str.split("-->") if part.strip()]:
        try:
            op_name, supplied = _parse_op_call(raw)
            op_name, supplied = adapt_operator_instance(op_name, supplied)
        except ValueError as exc:
            raise ChainParseError(str(exc)) from exc
        if op_name == "Terminate":
            if not drop_terminate:
                steps.append(PipelineStep(op="Terminate", target="both", params={}))
            continue
        try:
            spec = get_op(op_name)
        except KeyError as exc:
            raise ChainParseError(f"Unknown operator {op_name!r}.") from exc
        if op_name not in valid_ops:
            raise ChainParseError(f"Operator {op_name!r} is unavailable for {ctx.task_type}.")
        if "__positional__" in supplied:
            raise ChainParseError(
                f"Operator {op_name!r} requires keyword arguments. "
                f"Accepted keywords: {sorted(get_operator_param_names(op_name) or [])}. "
                "Input tables are supplied by the environment; remove positional table arguments."
            )
        if strict_instances:
            params = copy.deepcopy(spec.default_params or {})
            params.update(supplied)
            target = default_target_for(op_name, ctx.task_type)
        else:
            base = make_step(op_name, ctx, rng)
            if base is None:
                raise ChainParseError(f"Operator {op_name!r} cannot be applied in this context.")
            params = dict(base.params or {})
            params.update(supplied)
            target = base.target
        errors = validate_step_params(op_name, params, ctx, strict=True)
        if strict_selection and op_name == "SelectFeature":
            from dppbench.operators.feature_engineering.select_feature import selection_parameter_errors
            errors.extend(selection_parameter_errors(params))
        if errors:
            raise ChainParseError(
                "; ".join(errors)
                + f". {op_name} accepted keywords: {sorted(get_operator_param_names(op_name) or [])}; "
                + f"required: {list(spec.required_params)}; defaults: {spec.default_params}. "
                + "Do not pass df= or table=; the environment supplies the input. "
                + "Return the corrected full path on one line in the preferred expansion format; "
                  "use exact operator names and keyword arguments, and keep numbering and reasoning off that line."
            )
        steps.append(PipelineStep(op=op_name, target=target, params=params))
    if not steps:
        raise ChainParseError("An expansion must contain at least one operator.")
    return steps


@dataclass
class AgentRunResult:
    pipeline: Pipeline
    success: bool
    n_turns: int
    n_errors: int
    transcript: list[dict] = field(default_factory=list)
    tree: dict = field(default_factory=dict)
    solution_attempts: list[dict] = field(default_factory=list)  # compatibility
    termination_reason: str = ''
    no_legal_candidate: bool = False


class TreeAgent:
    def __init__(
        self,
        llm: LLMClient,
        sandbox: Sandbox,
        ctx: DataContext,
        max_explore_turn: int = 5,
        max_chain_len: int = 6,
        max_depth: int = 8,
        max_err_cnt: int = 5,
        verbose: bool = True,
        seed: int = 42,
        downstream_evaluator=None,
        max_solution_attempts: int = 1,
        model_config: dict | None = None,
        shared_repair: bool = False,
        diagnostics_dir=None,
        error_recovery: bool = True,
        input_feedback: bool = True,
        state_consistency: bool = True,
        strict_selection: bool = True,
        repetition_recovery: bool = False,
        action_protocol: bool = False,
        rich_guidance: bool = False,
        strict_response_parse: bool = True,
    ) -> None:
        self.shared_repair = shared_repair
        self.repair_seed = seed
        self.repaired_candidates = {}
        self.llm = llm
        self.sandbox = sandbox
        self.ctx = ctx
        self.target_schema = TargetSchema.from_context(ctx, model_config)
        self.max_explore_turn = int(max_explore_turn)
        self.max_chain_len = int(max_chain_len)
        self.max_depth = int(max_depth)
        self.max_err_cnt = int(max_err_cnt)
        self.verbose = bool(verbose)
        self._rng = random.Random(seed)
        self.tree = SearchTree()
        self.transcript = []
        self.n_errors = 0
        self._validated_pipelines: dict[str, Pipeline] = {}
        self.downstream_evaluator = downstream_evaluator
        self.candidate_scores: dict[str, dict] = {}
        self._effective_scores = {}
        self._duplicate_streak = 0
        self._last_feedback_best = None
        from baselines.common.candidate_archive import CandidateArchive, archive_enabled
        self.input_feedback = input_feedback
        self.state_consistency = state_consistency
        self.strict_selection = strict_selection
        self.repetition_recovery = repetition_recovery
        self.action_protocol = action_protocol
        self.rich_guidance = rich_guidance
        self.strict_response_parse = strict_response_parse
        self.candidate_archive = CandidateArchive(diagnostics_dir, input_feedback=input_feedback) if archive_enabled() else None
        self._last_model_input = None
        self._input_repeat_streak = 0
        self._branch_visits = {}
        self.error_recovery = error_recovery
        self._last_failure = None
        self._failure_streak = 0
        self._failure_counts = {}
        self._reset_messages = False
        self._compact_feedback = None
        self.repeated_feedback_resets = 0

    @staticmethod
    def _effective_key(pipeline):
        from baselines.common.candidate_archive import effective_key
        return effective_key(pipeline)

    def _evaluated_paths_feedback(self) -> str:
        scored = [record for record in self._effective_scores.values() if record["fitness"] is not None]
        if not scored:
            return ""
        best = max(scored, key=lambda record: record["fitness"])
        lines = ["\nAlready scored on the sampled validation split:"]
        for record in scored:
            mark = " (best so far)" if record is best else ""
            metric = record["metric_name"] or "fitness"
            lines.append(f"- {metric}={record['fitness']}{mark}: {record['effective_path']}")
        lines.append("Use these scores to choose a concrete change. A path already listed here is not a new experiment.")
        if len(scored) == 1:
            lines.append("Satisfying the schema only makes a candidate eligible. "
                         "Use a remaining turn to evaluate a distinct alternative before answering.")
        return "\n".join(lines)

    def _downstream_feedback(self, node: SearchNode, allow_recovery=True) -> str:
        pipeline = self._pipeline_for_node(node)
        key = canonical_path(node.accumulated_steps)
        effective_key = self._effective_key(pipeline)
        duplicate = effective_key in self._effective_scores
        archived = None
        if self.candidate_archive is not None:
            archived, duplicate = self.candidate_archive.evaluate(
                pipeline, self.downstream_evaluator, node.node_id, key)
        self._duplicate_streak = self._duplicate_streak + 1 if duplicate else 0
        if key not in self.candidate_scores:
            if archived is not None:
                fitness, metrics, error = archived['fitness'], archived['metrics'], archived['error']
            elif duplicate:
                previous = self._effective_scores[effective_key]
                fitness, metrics, error = previous['fitness'], previous['metrics'], previous['error']
            else:
                fitness, metrics, error = self.downstream_evaluator.evaluate_for_agent(pipeline)
                if fitness is None or not math.isfinite(fitness):
                    error = error or 'No finite validation fitness returned'
            record = dict(path=key, fitness=fitness if not error else None,
                          metric_name=getattr(self.downstream_evaluator, 'metric_key', None),
                          metrics=metrics, error=error, effective_hash=pipeline.hash(),
                          effective_path=canonical_path(self._steps_with_table_refs(pipeline)),
                          evaluated=not duplicate, duplicate_effective_candidate=duplicate)
            record['node_id'] = node.node_id
            if node.node_id in self.repaired_candidates:
                item = self.repaired_candidates[node.node_id]
                record.update(repair=item['diff'], raw_yaml=item['raw_yaml'], effective_yaml=pipeline.to_yaml())
            self.candidate_scores[key] = record
            self._effective_scores.setdefault(effective_key, record)
        record = self.candidate_scores[key]
        from baselines.common.candidate_archive import model_input_identity
        identity = model_input_identity(record) if self.input_feedback else None
        self._input_repeat_streak = (self._input_repeat_streak + 1
                                     if identity and identity == self._last_model_input else 0)
        self._last_model_input = identity
        if self.error_recovery and record['fitness'] is not None:
            self._last_failure = None
            self._failure_streak = 0
        valid = [r for r in self.candidate_scores.values() if r['fitness'] is not None]
        best = max(valid, key=lambda r: r['fitness']) if valid else None
        previous_best = self._last_feedback_best
        current = record['fitness']
        delta = current - previous_best if current is not None and previous_best is not None else None
        self._last_feedback_best = best['fitness'] if best else None
        summary = dict(delta_vs_previous_best=delta, comparison=(
                           'first scored baseline' if previous_best is None else
                           'failed' if current is None else 'improved' if delta > 0 else
                           'tied best' if delta == 0 else 'worse than previous best'),
                       effective_path=record['effective_path'], fitness=record['fitness'],
                       metric=record['metric_name'], error=str(record['error'])[:500] if record['error'] else None,
                       repair_version=record.get('repair', {}).get('version'),
                       added_ops=[s['op'] for s in record.get('repair', {}).get('added', [])],
                       duplicate=duplicate, distinct_effective_candidates=len(self._effective_scores),
                       best_fitness=best['fitness'] if best else None)
        feedback = '\nSampled downstream feedback: ' + json.dumps(summary, default=str)
        feedback += self._evaluated_paths_feedback()
        if self.input_feedback and self.candidate_archive is not None:
            equivalence = self.candidate_archive.input_equivalence(archived)
            feedback += '\nObserved input equivalence: ' + json.dumps(equivalence)
            if equivalence.get("same_model_input_count"):
                feedback += ("\nDATA EQUIVALENT: this DAG has the same observed model input as an earlier "
                             "candidate. Distinct DAGs retain separate evaluations; this adds no new observed input. "
                             "Change an applicable feature transformation or training-row selection, "
                             "not only unused parameters, operator order or no-op column lists. "
                             "Preserve the fixed validation partition.")
        if duplicate:
            feedback += ('\nDUPLICATE: this effective pipeline was already evaluated. Repeating it is not '
                         'a new experiment, including spelling out operators supplied by shared repair.')
        if self._duplicate_streak >= 2:
            feedback += (f'\nThe last {self._duplicate_streak} proposals all reused earlier evaluations. '
                         'For your next experiment, identify a column or statistic in the training profile, '
                         'change one operator or parameter, and execute the revised full path. '
                         'Explain how the change could affect validation fitness.')
        if self.candidate_archive is not None:
            if allow_recovery and self._input_repeat_streak >= 2 and record['fitness'] is not None:
                feedback += self._switch_repeated_branch(node, effective_key, reason="repeated_model_input")
            elif allow_recovery and self._duplicate_streak >= 2 and record['fitness'] is not None:
                feedback += self._switch_repeated_branch(node, effective_key)
        if record['fitness'] is None:
            feedback += self._failure_feedback(
                record['error'] or "No valid validation fitness", key,
                max((item.get('turn', 0) for item in self.transcript), default=0),
                evaluation_attempted=True)
        return feedback

    def _switch_repeated_branch(self, node, current_key, reason="repeated_candidate"):
        records = (self.candidate_archive.records if self.candidate_archive is not None
                   else self._effective_scores)
        choices = [(key, record) for key, record in records.items()
                   if key != current_key and record['fitness'] is not None
                   and record.get('node_id') in self.tree.nodes]
        from baselines.common.candidate_archive import model_input_identity
        current_identity = model_input_identity(records.get(current_key, {}))
        if self.input_feedback and current_identity:
            # Equivalent DAGs are not alternative data branches; unknown fingerprints remain eligible.
            choices = [(key, record) for key, record in choices
                       if model_input_identity(record) != current_identity]
            representatives = {}
            for key, record in sorted(choices, key=lambda item: -item[1]['fitness']):
                identity = model_input_identity(record) or key
                representatives.setdefault(identity, (key, record))
            choices = list(representatives.values())
        choices.sort(key=lambda item: (-item[1]['fitness'], item[1]['effective_hash']))
        if choices:
            key, record = min(choices[:3], key=lambda item: self._branch_visits.get(
                (model_input_identity(item[1]) or item[0]) if self.input_feedback else item[0], 0))
            target = self.tree.nodes[record['node_id']]
            visit_key = (model_input_identity(record) or key) if self.input_feedback else key
        else:
            target = self.tree.nodes[self.tree.root_id]
        # Restore before changing the cursor, so a failed restore cannot fake a switch.
        obs = self.sandbox.restore(target.snapshot)
        self.tree.set_cursor(target.node_id)
        if choices:
            self._branch_visits[visit_key] = self._branch_visits.get(visit_key, 0) + 1
        self._duplicate_streak = 0
        self._input_repeat_streak = 0
        self._last_model_input = None
        if self.candidate_archive is not None:
            self.candidate_archive.branch_switches += 1
            self.candidate_archive.event("branch_switch", from_node=node.node_id,
                                         to_node=target.node_id, reason=reason,
                                         from_model_input=current_identity,
                                         to_model_input=model_input_identity(record) if choices else None,
                                         path=canonical_path(target.accumulated_steps))
        feedback = ("\nBranch switched: " + reason + "."
                    "\nCurrent materialized path: " + canonical_path(target.accumulated_steps)
                    + "\nCurrent observation:\n" + obs.text + "\n" + self._revision_hint())
        if self.repetition_recovery and reason in ("repeated_candidate", "repeated_model_input"):
            best = max((r for r in self.candidate_scores.values() if r["fitness"] is not None),
                       key=lambda r: r["fitness"], default=None)
            instruction = (
                "\nThe repeated chain was scored already. "
                "Test one different feature or training-row transformation, with concrete catalog keywords. "
                "Preserve the fixed validation partition. "
                "After comparing distinct candidates, finish with <answer>EXACT SCORED PATH</answer>."
            )
            variants = self._unscored_parameter_variants(node)
            if variants:
                instruction += "\nPossible one-parameter revisions to test:\n" + "\n".join(variants)
            feedback += instruction
            self._compact_feedback = (
                "Repeated proposal recovery. No new score was invented."
                "\nCurrent materialized path: " + canonical_path(target.accumulated_steps)
                + "\nCurrent observation:\n" + obs.text
                + ("\nBest scored path: " + best["path"] + "\nValidation fitness: " + str(best["fitness"])
                   if best else "")
                + self._evaluated_paths_feedback()
                + instruction
            )
            self._reset_messages = True
            self.repeated_feedback_resets += 1
            if self.candidate_archive is not None:
                self.candidate_archive.event("repeat_feedback_reset", reason=reason,
                                             cursor=target.node_id, best_fitness=best["fitness"] if best else None)
        return feedback

    def _unscored_parameter_variants(self, node: SearchNode) -> list[str]:
        known_paths = set(self.candidate_scores)
        variants = []
        for index, step in enumerate(node.accumulated_steps):
            params = dict(step.params)
            if step.op == "HandleMV" and params.get("action", "impute") == "impute":
                params["method"] = "mean" if params.get("method", "median") == "median" else "median"
            elif step.op == "CreateSequence":
                length = int(params.get("max_len", self.target_schema.seq_max_len))
                params["max_len"] = max(1, length // 2) if length > 1 else 2
            else:
                continue
            if validate_step_params(step.op, params, self.ctx, strict=True):
                continue
            steps = list(node.accumulated_steps)
            steps[index] = copy.copy(step)
            steps[index].params = params
            if canonical_path(steps) not in known_paths:
                variants.append(" --> ".join(
                    canonical_path([item]) if item.params else f"{item.op}()" for item in steps
                ))
        return variants

    def _failure_feedback(self, error, proposal, turn, evaluation_attempted=False):
        if not self.error_recovery:
            return ""
        if evaluation_attempted:
            self.n_errors += 1
        signature = re.sub(r"\s+", " ", (str(error).splitlines() or ["unknown failure"])[0]).strip()
        self._failure_counts[signature] = self._failure_counts.get(signature, 0) + 1
        self._failure_streak = self._failure_streak + 1 if signature == self._last_failure else 1
        self._last_failure = signature
        text = ("\nREJECTED PROPOSAL: " + (
                "this candidate evaluation failed and received NO valid validation score. "
                if evaluation_attempted else "this failed proposal was NOT scored. ") +
                "Earlier validation scores belong only to their recorded successful paths, "
                "not to this proposed extension or any unexecuted operator. "
                "Do not claim the failed chain was validated. Fix the named argument using "
                "the accepted keywords, or choose a different legal transformation.")
        valid = [record for record in self.candidate_scores.values() if record['fitness'] is not None]
        if valid:
            best = max(valid, key=lambda record: record['fitness'])
            text += "\nBest actually scored path: " + best['path']
            text += "\nIts validation fitness: " + str(best['fitness'])
        if self.candidate_archive is not None:
            self.candidate_archive.event("proposal_failure", turn=turn, error=signature,
                                         repeated=self._failure_streak,
                                         total_same_error=self._failure_counts[signature],
                                         proposal=proposal, scored=False,
                                         evaluation_attempted=evaluation_attempted)
        if self._failure_streak >= 2 and self.n_errors < self.max_err_cnt:
            cursor = self.tree.cursor
            text += self._switch_repeated_branch(
                cursor, self._effective_key(self._pipeline_for_node(cursor)), reason="repeated_error")
            text += "\nThe repeated failed proposal is discarded. Start from the restored path above."
            text += self._evaluated_paths_feedback()
            self._reset_messages = True
            self._compact_feedback = None
            self._last_failure = None
            self._failure_streak = 0
        return text

    def _log(self, message: str) -> None:
        if self.verbose:
            print("[DeepPrep.Agent]", message)

    def _record_feedback(self, feedback: str, turn: int) -> None:
        """Persist full feedback and expose failures in the experiment log."""
        self.transcript.append({"role": "environment", "content": feedback, "turn": turn})
        if self.candidate_archive is not None:
            error_text = next((feedback.split(marker, 1)[1][:800]
                               for marker in ("error: ", "Candidate contract errors: ")
                               if marker in feedback), None)
            self.candidate_archive.event("feedback", turn=turn, errors=self.n_errors,
                                         cursor=self.tree.cursor_id, error=error_text)
        # Do not dump data observations or prompts into the main log.
        for marker in ("error: ", "Candidate contract errors: "):
            if marker in feedback:
                message = feedback.split(marker, 1)[1].split("</execute>", 1)[0]
                self._log(f"turn={turn} {marker}{message[:2000]}")
                break

    def _revision_hint(self) -> str:
        steps = self.tree.cursor.accumulated_steps if self.tree.cursor_id is not None else []
        path = canonical_path(steps)
        prefix = f"{path} --> " if path != "root" else ""

        def continuation(example: str) -> str:
            return "Continuation syntax: " + render_expansion(
                prefix + example, action_protocol=self.action_protocol
            )
        remaining = sorted(set(mandatory_ops_for_context(self.ctx)) - set(s.op for s in steps))
        lines = [f"Current materialized path (copy exactly): {path}",
                 f"Mandatory operators still required: {remaining}. These are not optional.",
                 "Keep the exact operator names listed above; do not lowercase or add underscores. "
                 "Use keyword arguments, --> separators, and one complete action; no numbered lists or End operator.",
                 "Write no-argument operators as calls, for example LabelEncode().",
                 "Existing paths are preserved. Extend a path by copying it and appending an operator; "
                 "a standalone operator starts a separate root branch and does not merge previous branches."]
        if path != "root" and self.downstream_evaluator is None:
            lines.append(f"To finish with this existing path, emit <answer>{path}</answer>.")
        for name, params in [('HandleMV', {'cols': None}), ('LabelEncode', {'cols': None})]:
            if name in remaining:
                example = canonical_path([PipelineStep(name, self.ctx.primary_table, params)])
                lines.append(continuation(example))
        lines.append(f'HandleMV must process feature columns only; never include supervised target {self.ctx.target_col!r}. '
                     'LabelEncode(cols=None) selects categorical features; encode join keys only after joining.')
        sequences = self.target_schema.attention_sequences
        if 'CreateSequence' in remaining or sequences:
            for sequence, query in list((sequences or {'item_id_seq': self.ctx.item_col or 'item_id'}).items())[:1]:
                params = dict(user_col=self.ctx.user_col or 'user_id', item_col=query,
                              time_col=self.ctx.time_col or 'timestamp', seq_col=sequence,
                              max_len=self.target_schema.seq_max_len)
                example = canonical_path([PipelineStep('CreateSequence', self.ctx.primary_table, params)])
                lines.append("CreateSequence syntax for this task: " + example)
                if 'CreateSequence' in remaining:
                    lines.append(continuation(example))
            if sequences:
                lines.append("Use at least one configured attention sequence with its categorical query column. "
                             "If the current path used a wrong seq_col, start a revised branch; do not repeat that path.")
        if 'JoinTable' in remaining:
            lines.append("JoinTable remains mandatory; extra joined feature columns are expected, not a schema violation.")
            if self.ctx.task_type == 'rec':
                params = dict(method='rec', user_col=self.ctx.user_col or 'user_id',
                              item_col=self.ctx.item_col or 'item_id', how='left')
                for table in ('user', 'item'):
                    if table in self.ctx.secondary_tables:
                        params[table + '_df'] = '$' + table + '_df'
                example = canonical_path([PipelineStep('JoinTable', 'interaction', params)])
                lines.append("JoinTable syntax for this task: " + example)
                lines.append(continuation(example))
            else:
                for name in self.ctx.secondary_tables:
                    table = self.ctx.tables[name]
                    key = next((key['primary'] for key in table.join_keys_to_primary
                                if key['primary'] == key['secondary']), None)
                    if key is None:
                        continue
                    method = 'key' if table.join_key_unique.get(key) else 'agg'
                    params = dict(method=method, aux_df=f'${name}_df', key_col=key, how='left')
                    example = canonical_path([PipelineStep('JoinTable', self.ctx.primary_table, params)])
                    lines.append("JoinTable syntax for this task: " + example)
                    lines.append(continuation(example))
                lines.append("Use method='agg' for repeated auxiliary keys; method='key' requires unique right keys. "
                             "Encode categorical features after joining if the join introduces new categorical columns.")
            lines.append("JoinTable needs two input table branches, not two preceding operators. "
                         "method='key'/'agg' uses aux_df and key_col; method='rec' uses item_df/user_df. "
                         "A chain without the current path starts a new branch from root.")
        return '\n'.join(lines)

    def _initial_messages(self, observation: str) -> list[dict]:
        summary_lines = [
            f"task_type={self.ctx.task_type} dataset={self.ctx.data_name}",
            f"target_col={self.ctx.target_col} time_col={self.ctx.time_col} id_col={self.ctx.id_col}",
            *([f"user_col={self.ctx.user_col} item_col={self.ctx.item_col}"]
              if self.ctx.task_type == "rec" else []),
            "source_tables:",
        ]
        for table_name in self.ctx.source_tables():
            table = self.ctx.tables.get(table_name)
            if table is None:
                continue
            summary_lines.append(
                f"- {table_name}: role={table.role} shape={table.shape} "
                f"dtypes={dict(list(table.dtypes.items())[:40])} "
                f"categorical_columns={[c for c, dtype in table.dtypes.items() if categorical_dtype(dtype)]} "
                f"join_keys_to_primary={table.join_keys_to_primary}"
            )
        summary = "\n".join(summary_lines)
        mandatory_ops = mandatory_ops_for_context(self.ctx)
        required_ops_text = "\n".join(
            f"- {name}" for name in mandatory_ops
        ) or "- none"
        user = render_user_initial(
            task_type=self.ctx.task_type,
            data_name=self.ctx.data_name,
            summary_text=summary,
            required_ops_text=required_ops_text,
            target_schema_text=self.target_schema.render(),
            op_descriptions=format_op_descriptions(self.ctx.task_type, mandatory_ops=mandatory_ops,
                                                  rich_guidance=self.rich_guidance,
                                                  target_col=self.ctx.target_col),
            obs_text=observation,
            max_chain_len=self.max_chain_len,
            max_explore_turn=self.max_explore_turn,
        ) + '\n' + self._revision_hint()
        system = render_system_prompt(action_protocol=self.action_protocol)
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _parent(self, path: Optional[str]) -> tuple[Optional[SearchNode], Optional[str]]:
        if path is None:
            return None, "The action must specify an exact parent path."
        if path.strip().lower() in ("", "root", "<root>"):
            node = self.tree.find_by_path("root")
        else:
            try:
                steps = chain_to_steps(
                    path, self.ctx, self._rng, strict_instances=True
                )
            except ChainParseError as exc:
                return None, f"Invalid parent path: {exc}"
            node = self.tree.find_by_steps(steps)
        if node is None:
            return None, f"Unknown materialized parent path: {path!r}."
        return node, None

    def _resolve_expansion(self, chain: str) -> tuple[SearchNode, list[PipelineStep]]:
        full_steps = chain_to_steps(
            chain, self.ctx, self._rng, strict_instances=True,
            strict_selection=self.strict_selection,
        )
        for prefix_len in range(len(full_steps), -1, -1):
            parent = self.tree.find_by_steps(full_steps[:prefix_len])
            if parent is None:
                continue
            new_steps = full_steps[prefix_len:]
            if not new_steps:
                self.tree.set_cursor(parent.node_id)
                raise ChainParseError(
                    'Expansion repeats an existing path but appends no new operator. '
                    + 'This path is still materialized; append the missing operators: '
                    + str(sorted(set(mandatory_ops_for_context(self.ctx)) - {s.op for s in full_steps}))
                )
            return parent, new_steps
        raise ChainParseError("Expansion has no materialized root-to-node prefix.")

    def _pipeline_for_node(self, node: SearchNode) -> Pipeline:
        if node.node_id in self.repaired_candidates:
            return self.repaired_candidates[node.node_id]['pipeline'].copy()
        if not node.accumulated_steps:
            return Pipeline(sources=[{'id': 's0', 'table': self.ctx.primary_table}], train_prev=['s0'])
        pipe = Pipeline(steps=copy.deepcopy(node.accumulated_steps))
        if self.shared_repair:
            return Pipeline.from_yaml(pipe.to_yaml())
        assign_dag_structure(pipe, self.ctx, self._rng)
        return pipe

    @staticmethod
    def _steps_with_table_refs(pipeline: Pipeline) -> list[PipelineStep]:
        steps = copy.deepcopy(pipeline.steps)
        source_tables = {s['id']: s['table'] for s in pipeline.sources}
        for step in steps:
            if step.op != 'JoinTable':
                continue
            secondary = [source_tables[r] for r in step.prev[1:] if r in source_tables]
            if step.params.get('method') == 'rec':
                for table in secondary:
                    if table in ('user', 'item'):
                        step.params[table + '_df'] = '$' + table + '_df'
            elif len(secondary) == 1:
                step.params['aux_df'] = '$' + secondary[0] + '_df'
        return steps

    def _materialized_candidate(self, node):
        item = self.repaired_candidates.get(node.node_id)
        if item is None:
            return node
        if item.get('effective_node_id'):
            return self.tree.nodes[item['effective_node_id']]
        steps = self._steps_with_table_refs(item['pipeline'])
        obs = self.sandbox.restore(item['snapshot'])
        if canonical_path(node.accumulated_steps) == canonical_path(steps):
            return node
        candidate = self.tree.add_repaired_candidate(node, steps, item['snapshot'], obs.text)
        item['effective_node_id'] = candidate.node_id
        self.repaired_candidates[candidate.node_id] = item
        self._validated_pipelines[candidate.node_id] = item['pipeline'].copy()
        return candidate

    def _answer_errors(self, node: SearchNode) -> list[str]:
        if self.shared_repair and node.accumulated_steps:
            if node.node_id not in self.repaired_candidates:
                from baselines.common.shared_repair import complete_pipeline
                raw = self._pipeline_for_node(node)
                try:
                    pipe, diff = complete_pipeline(raw, self.ctx, self.repair_seed, self.max_chain_len)
                    report = check_pipeline(pipe, self.ctx)
                    if report.errors:
                        return report.errors
                    saved = self.sandbox.snapshot()
                    try:
                        root = self.tree.find_by_path('root')
                        self.sandbox.restore(root.snapshot)
                        executed = self.sandbox.execute_chain(pipe.steps, pipeline=pipe)
                    finally:
                        self.sandbox.restore(saved)
                    if not executed.success:
                        return ['Shared repair execution failed: ' + str(executed.error)]
                    self.repaired_candidates[node.node_id] = dict(pipeline=pipe, snapshot=executed.snapshot,
                                                                  diff=diff, raw_yaml=raw.to_yaml())
                except ValueError as exc:
                    return ['Shared repair failed: ' + str(exc)]
            obs = self.sandbox.restore(self.repaired_candidates[node.node_id]['snapshot'])
        else:
            obs = self.sandbox.restore(node.snapshot)  # type: ignore[arg-type]
        errors = self.target_schema.validate_observation(obs)
        if self.ctx.task_type == "tabular":
            remaining = [
                c for c, dtype in obs.dtypes.items()
                if categorical_dtype(dtype)
                and c not in (self.ctx.target_col, "__split__")
            ]
            if remaining:
                errors.append(
                    f"Unencoded categorical features: {remaining}. "
                    "Use LabelEncode(cols=None) to select all categorical features automatically."
                )
        report = check_pipeline(self._pipeline_for_node(node), self.ctx)
        errors.extend(report.errors)
        return errors

    def _fallback_pipeline(self) -> Pipeline:
        scored = [r for r in self.candidate_scores.values() if r['fitness'] is not None]
        if scored:
            best = max(scored, key=lambda r: r['fitness'])
            return self._pipeline_for_node(self.tree.find_by_steps(
                chain_to_steps(best['path'], self.ctx, self._rng, strict_instances=True)))
        if self._validated_pipelines:
            return copy.deepcopy(max(self._validated_pipelines.values(), key=lambda p: len(p.steps)))
        candidates = sorted(self.tree.nodes.values(), key=lambda node: node.depth, reverse=True)
        for node in candidates:
            try:
                if not self._answer_errors(node):
                    return self._pipeline_for_node(node)
            except BudgetExceededError:
                break
        return self._pipeline_for_node(self.tree.nodes[self.tree.root_id])  # type: ignore[index]

    def run(self) -> AgentRunResult:
        from dppbench.operators.feature_engineering.select_feature import strict_selection_scope
        with strict_selection_scope(self.strict_selection):
            return self._run()

    def _run(self) -> AgentRunResult:
        try:
            result = self._run_with_budget_recovery()
            if self.candidate_archive is not None:
                self.candidate_archive.event("termination", reason=result.termination_reason,
                                             turns=result.n_turns, success=result.success)
            return result
        finally:
            if self.candidate_archive is not None:
                self.candidate_archive.event("search_end", errors=self.n_errors)
                self.candidate_archive.save()

    def _run_with_budget_recovery(self) -> AgentRunResult:
        try:
            return self._run_search()
        except BudgetExceededError as exc:
            # Evaluating or executing the next candidate must not discard a
            # previously scored pipeline when the shared budget expires.
            if not self.tree.nodes:
                raise
            turns = max((item.get('turn', 0) for item in self.transcript), default=0)
            self.transcript.append({'role': 'environment', 'content': str(exc), 'turn': turns})
            pipeline = self._fallback_pipeline()
            return AgentRunResult(
                pipeline=pipeline,
                success=any(r['fitness'] is not None for r in self.candidate_scores.values()),
                n_turns=turns, n_errors=self.n_errors, transcript=self.transcript,
                tree=self.tree.to_dict(), solution_attempts=list(self.candidate_scores.values()),
                termination_reason='budget_exhausted', no_legal_candidate=not bool(pipeline.steps),
            )

    def _run_search(self) -> AgentRunResult:
        reset = self.sandbox.reset()
        if not reset.success or reset.obs is None or reset.snapshot is None:
            return AgentRunResult(Pipeline(), False, 0, 1)
        self.tree.add_root(reset.snapshot, reset.obs.text)
        messages = self._initial_messages(reset.obs.text)
        if self.downstream_evaluator is not None:
            messages[0]['content'] += (
                '\nSearch objective: maximize sampled validation fitness (higher is better) under the shared budget. '
                'A legal pipeline is an eligible candidate, not proof of optimality. '
                'Use validation fitness and training errors to compare and revise distinct legal paths. '
                'Evaluate a baseline first, then compare distinct feature transformations or parameter choices. '
                'Schema completion makes a candidate eligible for scoring. The search is still open after the first score. '
                'Automatic mandatory completion is not a new experiment. '
                'While budget remains, evaluate at least one distinct alternative before submitting <answer>. '
                'Use the list of scored paths to avoid repeats and answer with the best validated path.'
            )
        final_pipeline = None
        turn = 0

        for turn in range(1, self.max_explore_turn + 1):
            if self.n_errors >= self.max_err_cnt:
                turn -= 1
                break
            if self._reset_messages:
                # Retain the contract and latest real state, not repeated invalid model reasoning.
                latest = ({"role": "user", "content": self._compact_feedback}
                          if self._compact_feedback is not None else messages[-1])
                messages = messages[:2] + [latest]
                self._reset_messages = False
                self._compact_feedback = None
            try:
                response = self.llm.chat(messages)
            except BudgetExceededError as exc:
                self.transcript.append({"role": "environment", "content": str(exc), "turn": turn})
                break
            except LocalModelInitializationError:
                raise
            except Exception as exc:
                self.n_errors += 1
                self._log(f"LLM call failed: {exc}")
                if self.n_errors >= self.max_err_cnt:
                    break
                continue
            messages.append({"role": "assistant", "content": response})
            self.transcript.append({"role": "assistant", "content": response, "turn": turn})
            action = parse_response(response, strict_surface=self.strict_response_parse)
            action_error = None
            if action.kind not in ("expand", "answer"):
                action_error = protocol_diagnostic(response)
            elif not action.native_fallback and not _is_standalone_answer(response, action) and (
                not action.plan or not _PLAN_BEFORE_ACTION_RE.match(response)
            ):
                action_error = (
                    "missing_plan: add a nonempty <plan> or native <think> before the action, "
                    "or submit a standalone <answer> with an existing pipeline path."
                )
                action.kind = "noop"
            if hasattr(self.llm, "record_parse_outcome"):
                self.llm.record_parse_outcome(action)
            if self.candidate_archive is not None:
                self.candidate_archive.event("proposal", turn=turn, kind=action.kind)
            turns_left = self.max_explore_turn - turn

            if action_error:
                self.n_errors += 1
                feedback = render_protocol_error(
                    action_error,
                    turns_left,
                    action_protocol=self.action_protocol,
                )
                feedback += "\n" + self._revision_hint()
                feedback += self._failure_feedback(action_error, response, turn)
                messages.append({"role": "user", "content": feedback})
                self._record_feedback(feedback, turn)
                if self.n_errors >= self.max_err_cnt:
                    break
                continue

            if action.kind == "answer":
                parent, parent_error = self._parent(
                    action.parent_chain or action.chain_str
                )
                if parent_error:
                    self.n_errors += 1
                    feedback = render_protocol_error(
                        parent_error, turns_left, action_protocol=self.action_protocol
                    )
                    feedback += self._failure_feedback(parent_error, action.chain_str, turn)
                    messages.append({"role": "user", "content": feedback})
                    self._record_feedback(feedback, turn)
                    continue
                assert parent is not None
                self.tree.set_cursor(parent.node_id)
                errors = self._answer_errors(parent)
                if not errors:
                    if self.downstream_evaluator is not None:
                        self._validated_pipelines[parent.node_id] = self._pipeline_for_node(parent)
                        feedback = self._downstream_feedback(parent, allow_recovery=not self.state_consistency)
                        messages.append({'role': 'user', 'content': feedback})
                        self._record_feedback(feedback, turn)
                        if any(r['fitness'] is not None for r in self.candidate_scores.values()):
                            parent.is_terminal = True
                            final_pipeline = self._fallback_pipeline()
                            break
                        continue
                    parent.is_terminal = True
                    final_pipeline = self._pipeline_for_node(parent)
                    break
                self.n_errors += 1
                feedback = render_execute(
                    parent_path=canonical_path(parent.accumulated_steps),
                    executed_path="",
                    obs_text="",
                    error="Target schema or pipeline contract not satisfied: " + "; ".join(errors),
                    turn_left=turns_left,
                ) + '\n' + self._revision_hint()
                feedback += self._failure_feedback("; ".join(errors), action.chain_str, turn)
                messages.append({"role": "user", "content": feedback})
                self._record_feedback(feedback, turn)
                continue

            try:
                # The released checkpoint often finalizes by repeating its
                # native chain rather than switching to <answer>. Accept only
                # an exact materialized path already validated in this run.
                existing, _ = self._parent(action.chain_str)
                if existing is not None and existing.node_id in self._validated_pipelines:
                    if self.downstream_evaluator is not None:
                        if self.state_consistency:
                            existing = self._materialized_candidate(existing)
                            obs = self.sandbox.restore(existing.snapshot)
                            self.tree.set_cursor(existing.node_id)
                        feedback = self._downstream_feedback(existing)
                        if self.state_consistency and self.tree.cursor_id == existing.node_id:
                            feedback += (
                                "\nCurrent materialized path: " + canonical_path(existing.accumulated_steps)
                                + "\nCurrent observation:\n" + obs.text)
                        messages.append({'role': 'user', 'content': feedback})
                        self._record_feedback(feedback, turn)
                        continue
                    feedback = (
                        '<execute status="OK">Path already materialized. To finish, emit '
                        f'<answer>{canonical_path(existing.accumulated_steps)}</answer>.</execute>'
                    )
                    messages.append({"role": "user", "content": feedback})
                    self._record_feedback(feedback, turn)
                    continue
                if action.parent_chain is not None:
                    parent, parent_error = self._parent(action.parent_chain)
                    if parent_error:
                        raise ChainParseError(parent_error)
                    steps = chain_to_steps(
                        action.chain_str or "", self.ctx, self._rng,
                        strict_instances=True,
                        strict_selection=self.strict_selection,
                    )
                else:
                    parent, steps = self._resolve_expansion(action.chain_str or "")
                assert parent is not None
                if len(steps) > self.max_chain_len:
                    raise ChainParseError(
                        f"Expansion has {len(steps)} operators; limit is {self.max_chain_len}."
                    )
                if parent.depth + len(steps) > self.max_depth:
                    raise ChainParseError(f"Expansion exceeds max tree depth {self.max_depth}.")
            except ChainParseError as exc:
                self.n_errors += 1
                feedback = render_execute(
                    parent_path="unchanged",
                    executed_path="",
                    obs_text="",
                    error=f"Operator parse/validation failed: {exc}",
                    turn_left=turns_left,
                )
                feedback += "\n" + self._revision_hint()
                feedback += self._failure_feedback(str(exc), action.chain_str, turn)
                messages.append({"role": "user", "content": feedback})
                self._record_feedback(feedback, turn)
                continue

            self.tree.set_cursor(parent.node_id)
            self.sandbox.restore(parent.snapshot)  # type: ignore[arg-type]

            result = None
            failure = None
            for step in steps:
                result = self.sandbox.execute_chain([step])
                if not result.success:
                    failure = result.error or "unknown execution failure"
                    self.tree.mark_cursor_error(failure)
                    break
                self.tree.add_child([step], result.snapshot, result.obs.text)  # type: ignore[arg-type,union-attr]

            cursor = self.tree.cursor
            if not failure:
                try:
                    candidate_errors = self._answer_errors(cursor)
                    if not candidate_errors:
                        self._validated_pipelines[cursor.node_id] = self._pipeline_for_node(cursor)
                except BudgetExceededError as exc:
                    self.transcript.append({"role": "environment", "content": str(exc), "turn": turn})
                    break
            if not failure and not candidate_errors:
                cursor = self._materialized_candidate(cursor)
                self.tree.set_cursor(cursor.node_id)
                observed = self.sandbox.restore(cursor.snapshot)
            else:
                observed = result.obs if result and result.success else None
            feedback = render_execute(
                parent_path=canonical_path(parent.accumulated_steps),
                executed_path=canonical_path(cursor.accumulated_steps),
                obs_text=observed.text if observed else "",
                error=failure,
                turn_left=turns_left,
                remaining_required_ops=sorted(
                    set(mandatory_ops_for_context(self.ctx))
                    - {
                        step.op for step in cursor.accumulated_steps
                    }
                ),
            )
            if failure:
                self.n_errors += 1
            elif candidate_errors:
                if self.error_recovery:
                    self.n_errors += 1
                feedback += "\nCandidate contract errors: " + "; ".join(candidate_errors)
            else:
                if self.downstream_evaluator is not None:
                    feedback += self._downstream_feedback(cursor)
                else:
                    path = canonical_path(cursor.accumulated_steps)
                    feedback += f"\nCandidate validated. To finish, emit <answer>{path}</answer>."
            if failure or candidate_errors:
                feedback += "\n" + self._revision_hint()
                feedback += self._failure_feedback(
                    failure or "; ".join(candidate_errors), action.chain_str, turn)
            messages.append({"role": "user", "content": feedback})
            self._record_feedback(feedback, turn)
            if self.n_errors >= self.max_err_cnt:
                break

        success = final_pipeline is not None
        if final_pipeline is None:
            final_pipeline = self._fallback_pipeline()
        if self.downstream_evaluator is not None:
            success = any(r['fitness'] is not None for r in self.candidate_scores.values())
        if any(n.is_terminal for n in self.tree.nodes.values()):
            reason = 'model_answer'
        elif self.n_errors >= self.max_err_cnt:
            reason = 'error_limit'
        elif turn >= self.max_explore_turn:
            reason = 'turn_limit'
        else:
            reason = 'completed_or_budget_stop'
        return AgentRunResult(
            pipeline=final_pipeline,
            success=success,
            n_turns=turn,
            n_errors=self.n_errors,
            transcript=self.transcript,
            tree=self.tree.to_dict(),
            solution_attempts=list(self.candidate_scores.values()),
            termination_reason=reason,
            no_legal_candidate=not bool(final_pipeline.steps),
        )


__all__ = [
    "TreeAgent",
    "AgentRunResult",
    "ParsedAction",
    "parse_response",
    "chain_to_steps",
    "ChainParseError",
]
