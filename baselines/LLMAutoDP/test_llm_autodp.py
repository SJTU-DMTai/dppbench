import json
from copy import deepcopy
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from baselines.LLMAutoDP.llm_autodp import (
    LLMAutoDP, _effective_key, _parse_dag_array, _summarize_search, decode_pipeline, parse_group,
)
from baselines.DeepPrep.llm_client import LLMClient
from baselines.LLMAutoDP.dag_lines_grammar import dag_array_grammar, dag_lines_grammar
from baselines.common.budget import Budget, budget_scope
from baselines.common.data_ctx import DataContext, TableContext
from baselines.common.pipeline import Pipeline, check_pipeline, repair
from scripts.run_task_baselines import TASKS

ROOT = Path(__file__).resolve().parents[2]


def context(kind="tabular"):
    primary = "interaction" if kind == "rec" else "main"
    columns = {"id": "int64", "x": "float64", "label": "int64"}
    if kind == "rec":
        columns.update(user_id="int64", item_id="int64", timestamp="int64")
    return DataContext(kind, "fixture", primary, tables={primary: TableContext(
        primary, "primary", dtypes=columns, configured_target_col="label",
        configured_id_col="id", configured_time_col="timestamp" if kind == "rec" else None)})


def runner(tmp_path):
    return LLMAutoDP(str(ROOT / "dppbench/tasks/default_credit"), "default_credit",
                     output_dir=tmp_path, constrained_dag_array=False)


@pytest.mark.parametrize("kind", ["tabular", "rec", "graph"])
def test_anchor_roundtrip_legal(kind):
    ctx = context(kind)
    anchor = repair(Pipeline(), kind, ctx, rng=random.Random(42))
    parsed = decode_pipeline(yaml.safe_load(anchor.to_yaml()))
    report = check_pipeline(parsed, ctx)
    assert report.valid, report.errors


@pytest.mark.parametrize("text", ['{}', '[]', '{"stop":"false"}',
    '{"stop":true,"candidates":[{}]}', '{"candidates":[{}, {}, {}]}',
    '{"candidates":[{}], "fitness": 0.812}', '<think>unfinished',
    '{"stop":false,"stop":true}', '{"candidates":[{"dag":{"ops":[],"ops":[]}}]}',
    '{"candidates":[NaN]}', '{"candidates":[Infinity]}', '{"candidates":[1e999]}',
    '{"stop":true} {"stop":true}', '{"candidates":{}}',
    '<think>plan</think>{"candidates":[{"dag": {}}], "fitness": 0.812}, {"dag": {}}'])
def test_bad_protocol(text):
    with pytest.raises(ValueError):
        parse_group(text, 2)


def test_parse_group_removes_model_wrappers():
    response = '<think>plan</think>\n```json\n{"stop":true,"candidates":[]}\n```<|im_end|>'
    assert parse_group(response, 1) == (True, [])


def test_local_model_disables_thinking(tmp_path):
    assert runner(tmp_path)._make_llm().cfg.enable_thinking is False


def test_api_request_does_not_enable_provider_retries_for_autodp(tmp_path, monkeypatch):
    monkeypatch.setattr("baselines.DeepPrep.llm_client.load_openai_compatible_api_config",
                        lambda: {"api_key": "stub"})
    constructor = Mock()
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=constructor))
    obj = runner(tmp_path)
    obj.cfg["llm_backend"] = "api"
    client = obj._make_llm()
    client._ensure_api_client()
    assert constructor.call_args.kwargs["max_retries"] == 0
    assert client.cfg.enable_thinking is None
    LLMClient(backend="api")._ensure_api_client()
    assert "max_retries" not in constructor.call_args.kwargs


@pytest.mark.parametrize("capture", [False, True])
def test_local_generation_template_and_metadata(capture):
    import torch

    client = LLMClient(backend="local", model="stub", max_tokens=2,
                       enable_thinking=False if capture else None, capture_generation=capture)
    tokenizer = Mock(eos_token_id=99)
    tokenizer.apply_chat_template.return_value = "stub chat"
    tokenizer.encode.return_value = [1, 2]
    tokenizer.return_value = Mock()
    tokenizer.return_value.to.return_value = {
        "input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])
    }
    tokenizer.decode.return_value = '{"stop":true}'
    model = Mock(device="cpu")
    model.generate.return_value = torch.tensor([[1, 2, 3, 4]])
    client.attach_local_model(model, tokenizer)
    assert client.chat([{"role": "user", "content": "test"}], system="test system") == '{"stop":true}'
    template_args, template_kwargs = tokenizer.apply_chat_template.call_args
    assert template_args[0][0] == {"role": "system", "content": "test system"}
    assert template_kwargs.get("enable_thinking") is (False if capture else None)
    assert model.generate.call_args.kwargs["max_new_tokens"] == 2
    assert tokenizer.decode.call_args.kwargs == {"skip_special_tokens": False}
    assert client.generation_records == []
    if capture:
        assert client.last_generation["finish_reason"] == "max_tokens"
        assert client.last_generation["completion_tokens"] == 2
    else:
        assert client.last_generation is None


def test_local_grammar_uses_one_generate_call(monkeypatch):
    import torch

    client = LLMClient(backend="local", model="stub", capture_generation=True)
    tokenizer = Mock(eos_token_id=99)
    tokenizer.apply_chat_template.return_value = "stub chat"
    tokenizer.return_value.to.return_value = {
        "input_ids": torch.tensor([[1]]), "attention_mask": torch.tensor([[1]])
    }
    tokenizer.decode.return_value = '{"stop":true}<|im_end|>'
    model = Mock(device="cpu")
    model.generate.return_value = torch.tensor([[1, 2, 99]])
    client.attach_local_model(model, tokenizer)
    processor = object()
    build = Mock(return_value=processor)
    monkeypatch.setattr(client, "_grammar_logits_processor", build)
    grammar = dag_lines_grammar(2)
    client.chat([], response_grammar=grammar)
    build.assert_called_once_with(grammar, [99])
    assert model.generate.call_count == 1
    assert model.generate.call_args.kwargs["logits_processor"] == [processor]
    assert model.generate.call_args.kwargs["eos_token_id"] == [99]
    assert model.generate.call_args.kwargs["forced_eos_token_id"] is None
    assert client.last_generation["constrained_decoding"] is True


def test_xgrammar_requires_two_dag_lines_before_eos():
    xgrammar = pytest.importorskip("xgrammar")
    first = '{"dag":{"sources":[{"id":"s0","table":"main"}],"ops":[],"train":{"prev":["s0"]}}}'
    second = ('{"dag":{"sources":[{"id":"s0","table":"main"}],"ops":[{"id":"o1","op":"HandleMV",'
              '"prev":["s0"],"params":{"method":"median"}}],"train":{"prev":["o1"]}}}')
    vocab = ["<eos>", first, "\n", second, '{"stop":true}']
    info = xgrammar.TokenizerInfo(vocab, stop_token_ids=[0])
    compiled = xgrammar.GrammarCompiler(info).compile_grammar(dag_lines_grammar(2))
    matcher = xgrammar.GrammarMatcher(compiled)
    assert matcher.accept_token(1)
    assert not matcher.accept_token(0)
    assert matcher.accept_token(2) and matcher.accept_token(3)
    assert matcher.accept_token(0) and matcher.is_terminated()
    stop = xgrammar.GrammarMatcher(compiled)
    assert stop.accept_token(4) and stop.accept_token(0)


def test_xgrammar_requires_four_dags_before_array_closes():
    xgrammar = pytest.importorskip("xgrammar")
    dag = '{"sources":[{"id":"s0","table":"main"}],"ops":[],"train":{"prev":["s0"]}}'
    info = xgrammar.TokenizerInfo(["<eos>", "[", dag, ",", "]"], stop_token_ids=[0])
    compiled = xgrammar.GrammarCompiler(info).compile_grammar(dag_array_grammar(4))
    matcher = xgrammar.GrammarMatcher(compiled)
    assert matcher.accept_token(1) and matcher.accept_token(2)
    assert not matcher.accept_token(4) and not matcher.accept_token(0)
    for _ in range(3):
        assert matcher.accept_token(3) and matcher.accept_token(2)
    assert matcher.accept_token(4) and matcher.accept_token(0)
    stop = xgrammar.GrammarMatcher(compiled)
    assert stop.accept_token(1) and stop.accept_token(4) and stop.accept_token(0)


def test_bare_dag_array_keeps_group_feedback(tmp_path):
    obj = LLMAutoDP(str(ROOT / "dppbench/tasks/default_credit"), "default_credit",
                    output_dir=tmp_path)
    ctx = context()
    anchor, candidate = fixture_dags(ctx)
    payload = [anchor["dag"], candidate["dag"], anchor["dag"], candidate["dag"]]
    assert _parse_dag_array(json.dumps(payload), 4) == (False, [anchor, candidate, anchor, candidate])
    with pytest.raises(ValueError, match="exactly 4"):
        _parse_dag_array(json.dumps(payload[:2]), 4)
    evaluator = mock_evaluator(.7, .8)
    llm = Mock()
    llm.chat.side_effect = [json.dumps(payload), "[]"]
    best, _, _, history, audit, stop = obj._search(evaluator, llm, ctx)
    assert best is not None and stop == "llm_stop"
    assert llm.chat.call_args_list[0].kwargs["response_grammar"] == dag_array_grammar(4)
    assert evaluator.evaluate.call_count == 2
    assert [record["fitness"] for record in history[1]["group"]] == [.7, .8, .7, .8]
    feedback = json.loads(audit["calls"][1]["messages"][-1]["content"])
    assert feedback["candidate_target"] == 4
    assert feedback["group"][0]["improvement_over_group_best"] == pytest.approx(-.1)


def test_default_protocol_reports_backend_error_even_with_anchor(tmp_path):
    obj = LLMAutoDP(str(ROOT / "dppbench/tasks/default_credit"), "default_credit",
                    output_dir=tmp_path, eval_full=True)
    evaluator = mock_evaluator(.7)
    evaluator._get_data_context.return_value = context()
    llm = Mock()
    llm.chat.side_effect = RuntimeError("xgrammar import failed")
    obj._make_evaluator = lambda: evaluator
    obj._make_llm = lambda: llm
    with pytest.raises(RuntimeError, match="xgrammar import failed"):
        obj.run()
    summary = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf8"))
    assert summary["response_protocol"] == "constrained_dag_array"
    assert summary["stop_reason"] == "llm_error" and not summary["search_success"]
    assert evaluator.evaluate.call_count == 1


def fixture_dags(ctx):
    anchor = repair(Pipeline(), ctx.task_type, ctx, rng=random.Random(42))
    candidate = anchor.copy()
    candidate.steps.reverse()
    return yaml.safe_load(anchor.to_yaml()), yaml.safe_load(candidate.to_yaml())


def renamed(payload):
    result = deepcopy(payload)
    dag = result["dag"]
    names = {source["id"]: f"s{idx + 10}" for idx, source in enumerate(dag["sources"])}
    names.update({node["id"]: f"alternative_{idx}" for idx, node in enumerate(dag["ops"])})
    for node in [*dag["sources"], *dag["ops"]]:
        node["id"] = names[node["id"]]
        if "prev" in node:
            node["prev"] = [names[ref] for ref in node["prev"]]
    dag["train"]["prev"] = [names[ref] for ref in dag["train"]["prev"]]
    return result


def mock_evaluator(*scores):
    evaluator = Mock()
    evaluator.evaluate.side_effect = [
        SimpleNamespace(success=score is not None, fitness=score if score is not None else float("-inf"),
                        metrics={}, error="evaluation failed" if score is None else None)
        for score in scores
    ]
    return evaluator


@pytest.mark.parametrize("kind,update", [
    ("dag_schema", lambda dag: dag.pop("train")),
    ("dag_dependency", lambda dag: dag["ops"][0].update(prev=["later"])),
    ("dag_schema", lambda dag: dag["ops"][0].update(params=[])),
    ("dag_schema", lambda dag: dag["ops"][0].update(params={"aux_df": "$monthly_history"})),
    ("model_generated_fitness", lambda dag: dag["ops"][0].update(score=0.9)),
])
def test_decode_rejects_dag_before_common_loader(kind, update):
    payload, _ = fixture_dags(context())
    update(payload["dag"])
    with pytest.raises(ValueError) as error:
        decode_pipeline(payload)
    assert error.value.kind == kind


def test_effective_key_preserves_predecessor_and_sibling_order():
    dag = {"dag": {
        "sources": [{"id": "s0", "table": "main"}],
        "ops": [{"id": "root", "op": "HandleMV", "prev": ["s0"]},
                {"id": "a", "op": "ScaleFeature", "prev": ["root"]},
                {"id": "b", "op": "HandleOutlier", "prev": ["root"]},
                {"id": "tail", "op": "JoinTable", "prev": ["a", "b"]}],
        "train": {"prev": ["tail"]},
    }}
    assert _effective_key(dag) == _effective_key(renamed(dag))
    reversed_inputs = deepcopy(dag)
    reversed_inputs["dag"]["ops"][-1]["prev"].reverse()
    assert _effective_key(dag) != _effective_key(reversed_inputs)
    reordered = deepcopy(dag)
    reordered["dag"]["ops"][1]["id"] = "z"
    reordered["dag"]["ops"][-1]["prev"][0] = "z"
    assert _effective_key(dag) != _effective_key(reordered)


@pytest.mark.parametrize("scores,status,selected,improved", [
    ((.7, .6), "novel_without_improvement", True, False),
    ((.7, .8), "improved_anchor", False, True),
    ((None, .6), "anchor_unscored", False, None),
    ((.7, None), "scoring_failed", True, False),
])
def test_search_outcomes_and_alias_cache(tmp_path, scores, status, selected, improved):
    obj, ctx = runner(tmp_path), context()
    anchor, candidate = fixture_dags(ctx)
    evaluator = mock_evaluator(*scores)
    llm = Mock()
    llm.chat.side_effect = [
        json.dumps({"candidates": [renamed(anchor)]}),
        json.dumps({"candidates": [{}, candidate, renamed(candidate)]}),
        '{"stop":true}',
    ]
    best, fit, _, history, audit, reason = obj._search(evaluator, llm, ctx)
    result = _summarize_search(history, audit, best, fit)
    assert evaluator.evaluate.call_count == 2
    assert result["search_status"] == status
    assert result["selected_anchor"] is selected
    assert result["llm_improved_anchor"] is improved
    assert result["search_stats"]["cache_hits"] == 2
    assert result["search_stats"]["candidate_decode_failures"] == 1
    assert result["search_stats"]["new_candidate_evaluations"] == 1
    assert history[2]["group"][2]["evaluated_pipeline"] == history[2]["group"][1]["effective_pipeline"]
    assert "already scored" in audit["calls"][1]["feedback"]["group"][2]["feedback"]
    assert reason == "llm_stop"


def test_repair_collision_records_executed_pipeline(tmp_path):
    obj, ctx = runner(tmp_path), context()
    anchor, candidate = fixture_dags(ctx)
    raw = deepcopy(candidate)
    dag = raw["dag"]
    omitted = dag["ops"].pop()
    dag["train"]["prev"] = omitted["prev"]
    evaluator = mock_evaluator(.7, .8)
    llm = Mock()
    llm.chat.side_effect = [json.dumps({"candidates": [raw]}),
                            json.dumps({"candidates": [candidate]}), '{"stop":true}']
    _, _, _, history, audit, _ = obj._search(evaluator, llm, ctx)
    first = history[1]["group"][0]
    assert first["repair"]["added"]
    assert first["effective_pipeline"] != raw
    assert audit["calls"][0]["feedback"]["group"][0]["effective_pipeline"] == first["evaluated_pipeline"]
    assert history[2]["group"][0]["cache_hit"]
    assert evaluator.evaluate.call_count == 2


@pytest.mark.parametrize("only_anchor", [False, True])
def test_invalid_and_anchor_only_results_are_distinct(tmp_path, only_anchor):
    obj, ctx = runner(tmp_path), context()
    anchor, _ = fixture_dags(ctx)
    evaluator = mock_evaluator(.7)
    llm = Mock()
    llm.chat.side_effect = [
        json.dumps({"candidates": [renamed(anchor) if only_anchor else {}]}), '{"stop":true}',
    ]
    best, fit, _, history, audit, reason = obj._search(evaluator, llm, ctx)
    summary = _summarize_search(history, audit, best, fit)
    assert summary["search_status"] == (
        "all_candidates_duplicate_anchor" if only_anchor else "all_candidates_invalid")
    assert summary["llm_candidate_success"] is only_anchor
    assert summary["selected_anchor"] and not summary["search_success"]
    assert reason == "llm_stop"


def test_budget_interrupt_preserves_completed_and_unprocessed_candidates(tmp_path):
    obj, ctx = runner(tmp_path), context()
    anchor, candidate = fixture_dags(ctx)
    budget = Budget(max_evaluations=2, max_llm_calls=3)
    eval_result = mock_evaluator(.7, .8)

    def evaluate(pipeline):
        budget.consume_evaluation()
        return eval_result.evaluate(pipeline)

    alternative = deepcopy(candidate)
    third = alternative["dag"]["ops"][-1]["id"]
    alternative["dag"]["ops"].append(
        {"id": "extra", "op": "ScaleFeature", "prev": [third], "params": {"method": "standard"}})
    alternative["dag"]["train"]["prev"] = ["extra"]
    replies = iter([json.dumps({"candidates": [anchor]}),
                    json.dumps({"candidates": [candidate, alternative, anchor]})])

    def chat(*args, **kwargs):
        budget.consume_llm_call()
        return next(replies)

    with budget_scope(budget):
        best, fit, _, history, audit, reason = obj._search(
            SimpleNamespace(evaluate=evaluate), SimpleNamespace(chat=chat), ctx)
    assert fit == .8 and reason == "budget_exhausted"
    assert history[2]["group"][0]["fitness"] == .8
    assert history[2]["group"][1]["error_kind"] == "budget_exhausted"
    assert history[2]["group"][2]["processed"] is False
    assert _summarize_search(history, audit, best, fit)["search_stats"]["new_candidate_evaluations"] == 1


def test_retry_bound_and_truncation_evidence(tmp_path):
    obj, ctx = runner(tmp_path), context("rec")
    budget = Budget(max_llm_calls=2)
    evaluator = mock_evaluator(.7)
    llm = SimpleNamespace(last_generation=None)

    def chat(messages, *, system):
        budget.consume_llm_call()
        assert '"table":"interaction"' in system
        llm.last_generation = {"finish_reason": "max_tokens"} if budget.llm_calls_used == 1 else None
        return '<think>reasoning</think>{"stop":false,"candidates":['

    llm.chat = chat
    with budget_scope(budget):
        best, fit, _, history, audit, reason = obj._search(evaluator, llm, ctx)
    summary = _summarize_search(history, audit, best, fit)
    stats = summary["search_stats"]
    assert reason == "budget_exhausted"
    assert summary["search_status"] == "all_responses_unparseable"
    assert stats["llm_calls"] == 2 and stats["format_retry_calls"] == 1
    assert stats["truncated_responses"] == stats["suspected_truncated_responses"] == 1
    assert evaluator.evaluate.call_count == 1


def test_group_feedback_cache_and_regression_direction(tmp_path):
    obj, ctx = runner(tmp_path), context()
    anchor = repair(Pipeline(), "tabular", ctx, rng=random.Random(42))
    # Use legal alternative order; it is distinct without relying on optional params.
    candidate = anchor.copy()
    candidate.steps.reverse()
    payload = yaml.safe_load(candidate.to_yaml())
    evaluator = Mock()
    evaluator.evaluate.side_effect = [
        SimpleNamespace(success=True, fitness=-5., metrics={"rmse": 5.}, error=None),
        SimpleNamespace(success=True, fitness=-3., metrics={"rmse": 3.}, error=None)]
    llm = Mock()
    llm.chat.side_effect = [json.dumps({"candidates": [payload]}),
                            json.dumps({"candidates": [payload, payload]}),
                            '{"stop":true,"candidates":[]}']
    best, fit, _, history, audit, reason = obj._search(evaluator, llm, ctx)
    assert fit == -3. and best.hash() == candidate.hash()
    assert evaluator.evaluate.call_count == 2  # anchor + one unique candidate
    assert history[1]["group"][0]["relative_improvement"] == 2.
    assert all(item["cache_hit"] for item in history[2]["group"])
    assert reason == "llm_stop"
    assert "relative_improvement" in audit["calls"][1]["feedback"]["group"][0]
    assert history[2]["group"][0]["improvement_over_previous_best"] == 0


def test_dag_lines_preserves_group_comparison_and_rejects_bad_line(tmp_path):
    obj, ctx = runner(tmp_path), context()
    obj.dag_lines = True
    anchor, candidate = fixture_dags(ctx)
    evaluator = mock_evaluator(.7, .8)
    llm = Mock()
    llm.chat.side_effect = [
        json.dumps(candidate),
        "\n".join([json.dumps(anchor), '{"dag":', json.dumps(candidate)]),
        '{"stop":true}',
    ]
    best, fit, _, history, audit, reason = obj._search(evaluator, llm, ctx)
    assert fit == .8 and reason == "llm_stop"
    assert evaluator.evaluate.call_count == 2
    group = history[2]["group"]
    assert [row["fitness"] for row in group] == [.7, .8]
    feedback = audit["calls"][1]["feedback"]
    assert feedback["group_best_fitness"] == .8
    assert feedback["group"][0]["improvement_over_group_best"] == pytest.approx(-.1)
    assert feedback["group"][1]["relative_improvement"] == pytest.approx(.1)
    assert feedback["rejected_lines"][0]["line"] == 2
    assert '{"dag":\n' not in audit["calls"][2]["messages"][-2]["content"]
    first = json.loads(audit["calls"][0]["messages"][-1]["content"])
    second = json.loads(audit["calls"][1]["messages"][-1]["content"])
    assert first["candidate_target"] == 1 and second["candidate_target"] == 2
    assert len([json.loads(line) for line in second["two_line_format_example"]["lines"].splitlines()]) == 2
    stats = _summarize_search(history, audit, best, fit)["search_stats"]
    assert stats["rounds_with_multiple_scored_candidates"] == 1
    assert stats["rejected_candidate_lines"] == 1


def test_dag_lines_round_two_requests_pair_after_format_error(tmp_path):
    obj, ctx = runner(tmp_path), context()
    obj.dag_lines = True
    _, candidate = fixture_dags(ctx)
    evaluator = mock_evaluator(.7, .8)
    llm = Mock()
    llm.chat.side_effect = ['{"dag":', json.dumps(candidate), '{"stop":true}']
    best, fit, _, history, audit, _ = obj._search(evaluator, llm, ctx)
    retry = json.loads(audit["calls"][1]["messages"][-1]["content"])
    assert retry["candidate_target"] == 2
    assert history[2]["underfilled_response"] and history[2]["group"][0]["fitness"] == .8
    assert audit["calls"][1]["feedback"]["candidate_count_feedback"].startswith("Only 1 of 2")
    assert _summarize_search(history, audit, best, fit)["search_stats"]["underfilled_response_rounds"] == 2


def test_constrained_dag_lines_scores_pair_from_one_reply(tmp_path):
    obj = LLMAutoDP(str(ROOT / "dppbench/tasks/default_credit"), "default_credit",
                    output_dir=tmp_path, constrained_dag_lines=True)
    ctx = context()
    anchor, candidate = fixture_dags(ctx)
    evaluator = mock_evaluator(.7, .8)
    llm = Mock()
    llm.chat.side_effect = [
        json.dumps(anchor),
        json.dumps(candidate),
        "\n".join([json.dumps(anchor), json.dumps(candidate)]),
        '{"stop":true}',
    ]
    best, fit, _, history, audit, reason = obj._search(evaluator, llm, ctx)
    assert fit == .8 and reason == "llm_stop"
    assert [c.kwargs["response_grammar"] for c in llm.chat.call_args_list] == [
        dag_lines_grammar(1), dag_lines_grammar(2), dag_lines_grammar(2), dag_lines_grammar(2)
    ]
    assert history[2]["status"] == "parse_failed"
    assert [item["fitness"] for item in audit["calls"][2]["feedback"]["group"]] == [.7, .8]
    assert _summarize_search(history, audit, best, fit)["search_stats"]["rounds_with_multiple_scored_candidates"] == 1


def test_invalid_candidate_and_parse_retry_keep_anchor(tmp_path):
    obj, ctx = runner(tmp_path), context()
    evaluator = Mock()
    evaluator.evaluate.return_value = SimpleNamespace(success=True, fitness=.6, metrics={}, error=None)
    llm = Mock()
    malformed = '<think>plan</think>{"candidates":[{}, {}]}<|im_end|>'
    requests = []

    def chat(messages, *, system):
        requests.append(list(messages))
        return [malformed, '{"candidates":[{}]}', '{"stop":true}'][len(requests) - 1]

    llm.chat.side_effect = chat
    _, fit, _, history, agent_log, _ = obj._search(evaluator, llm, ctx)
    assert fit == .6
    assert evaluator.evaluate.call_count == 1
    assert "error" in history[1] and history[2]["group"][0]["error"]
    initial_request = json.loads(requests[0][-1]["content"])
    retry_request = json.loads(requests[1][-1]["content"])
    assert initial_request["candidate_limit"] == retry_request["retry"]["candidate_limit"] == 1
    assert {k: v for k, v in retry_request.items() if k != "retry"} == initial_request
    assert len(requests[1]) == 1
    assert json.loads(requests[2][-1]["content"])["candidate_limit"] == obj.cfg["n_candidates"]
    assert agent_log["calls"][0]["raw_output"] == malformed
    assert agent_log["calls"][1]["messages"] == requests[1]


def test_no_success_fails_explicitly(tmp_path):
    obj = runner(tmp_path)
    evaluator = Mock()
    evaluator.evaluate.return_value = SimpleNamespace(success=False, fitness=float('-inf'), metrics={}, error="training failed")
    llm = Mock()
    llm.chat.return_value = '{"stop":true}'
    evaluator._get_data_context.return_value = context()
    obj._make_evaluator = lambda: evaluator
    obj._make_llm = lambda: llm
    with pytest.raises(RuntimeError, match="no successful"):
        obj.run()
    assert json.loads((tmp_path / "run_summary.json").read_text())["stop_reason"] == "llm_stop"
    assert (tmp_path / "trajectory.json").exists()


def test_budget_stops_calls_preserves_best(tmp_path):
    obj = runner(tmp_path)
    evaluator = Mock()
    evaluator.evaluate.return_value = SimpleNamespace(success=True, fitness=.7, metrics={}, error=None)
    llm = Mock()
    budget = Budget(max_llm_calls=1)
    budget.consume_llm_call()
    llm.chat.side_effect = lambda *a, **k: budget.consume_llm_call()
    with budget_scope(budget):
        _, fit, _, _, _, reason = obj._search(evaluator, llm, context())
    assert fit == .7 and reason == "budget_exhausted"


def test_run_artifacts_and_validation_only(tmp_path):
    obj = runner(tmp_path)
    evaluator = Mock()
    evaluator._get_data_context.return_value = context()
    evaluator.evaluate.return_value = SimpleNamespace(success=True, fitness=.7, metrics={"auc": .7}, error=None)
    llm = Mock()
    llm.chat.return_value = '{"stop":true}'
    obj._make_evaluator = lambda: evaluator
    obj._make_llm = lambda: llm
    result = obj.run()
    assert result["original_paper_reproduction"] is False
    assert Path(result["best_pipeline_path"]).exists()
    assert json.loads((tmp_path / "run_summary.json").read_text())["best_fitness_in_loop"] == .7
    assert result["search_stats"]["parsed_rounds"] == 1
    assert result["search_stats"]["new_candidate_evaluations"] == 0
    assert result["anchor_success"] and result["selected_anchor"]
    assert result["llm_parse_success"] and not result["agent_success"]
    evaluator._executor.cleanup.assert_called_once()


@pytest.mark.parametrize("task,model,device", TASKS)
def test_all_fourteen_task_evaluator_contracts(task, model, device, tmp_path):
    obj = LLMAutoDP(str(ROOT / "dppbench/tasks" / task), task, model_name=model, output_dir=tmp_path)
    evaluator = obj._make_evaluator()
    try:
        cfg = yaml.safe_load((ROOT / "dppbench/tasks" / task / "model.yaml").read_text())
        assert evaluator.metric_key == cfg["train"]["metrics"][0]
        assert evaluator.small_n == 0
        assert evaluator._executor._evaluate_std_test is False
        assert evaluator.task_type in {"rec", "graph", "tabular"}
    finally:
        evaluator._executor.cleanup()
