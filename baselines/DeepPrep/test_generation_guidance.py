"""CPU protocol/profile regressions; fake generation is not GPU validation."""
import contextlib
import inspect
import json
import random
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from baselines.DeepPrep.action_protocol import ActionBoundary, complete_action
from baselines.DeepPrep.deepprep import DeepPrep
from baselines.DeepPrep.llm_client import LLMClient
from baselines.DeepPrep.operator_catalog import format_op_descriptions
from baselines.DeepPrep.sandbox import Sandbox
from baselines.DeepPrep.test_deepprep_protocol import _ctx
from baselines.DeepPrep import test_feedback_contract as feedback_tests
from baselines.DeepPrep import test_sandbox_transactions as sandbox_tests
from baselines.DeepPrep.training_profile import MAX_COLUMNS, MAX_ROWS, profile_features
from baselines.DeepPrep.tree_agent import TreeAgent, chain_to_steps, parse_response
from baselines.common.pipeline import PipelineStep


class TokenIds(np.ndarray):
    def numel(self):
        return self.size

    @property
    def device(self):
        return "cpu"


def ids(values):
    return np.asarray(values).view(TokenIds)


class CharTokenizer:
    eos_token_id = 0
    chat_template = "test-only"

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def decode(self, tokens, **kwargs):
        return "".join(chr(int(x)) for x in tokens if x)

    def apply_chat_template(self, messages, **kwargs):
        return "P"

    def __call__(self, text, **kwargs):
        class Inputs(dict):
            def to(self, device):
                return self
        return Inputs(input_ids=ids([[80]]), attention_mask=ids([[1]]))


class FakeModel:
    device = "cpu"

    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def generate(self, **kwargs):
        self.kwargs = kwargs
        sequence = [80]
        for token in CharTokenizer().encode(self.response)[:kwargs["max_new_tokens"]]:
            sequence.append(token)
            if any(bool(c(ids([sequence]), None)[0]) for c in kwargs.get("stopping_criteria", [])):
                break
        return ids([sequence])


class GenerationGuidanceTest(unittest.TestCase):
    def test_boundaries_reject_reasoning_examples_and_multiple_actions(self):
        chain = "HandleMV(cols=None) </execute>"
        for text in (
            "<think>" + chain, "<plan>" + chain + "</plan>",
            "Example:\n" + chain, "Previously scored:\n" + chain,
            "```text\n" + chain + "\n```", "```\n" + chain,
            "> " + chain, '"' + chain + '"', "`" + chain + "`",
            "<answer>root</answer>", "HandleMV() </answer>", "</expand>",
            "<expand>HandleMV()</expand>\n<answer>HandleMV()</answer>",
            chain + "\nLabelEncode() </execute>",
        ):
            with self.subTest(text=text):
                self.assertIsNone(complete_action(text))
        for text, reason in (
            (chain, "execute"), ("<think>" + chain + "</think>\n" + chain, "execute"),
            ("hidden prompt-owned thought</think>\n" + chain, "execute"),
            ("<expand>HandleMV()</expand>", "expand"),
            ("<answer>HandleMV()</answer>", "answer"),
        ):
            self.assertEqual(complete_action(text), reason)

    def test_parser_strict_surface_ignores_explicit_fenced_and_quoted_actions(self):
        for text in ("```\nHandleMV() </execute>\n```", "> <answer>HandleMV()</answer>",
                     "<think>HandleMV() </execute>", "<plan><answer>HandleMV()</answer>"):
            self.assertEqual(parse_response(text, strict_surface=True).kind, "noop")
        text = "```\nHandleMV() </execute>\n```\nLabelEncode() </execute>"
        self.assertEqual(parse_response(text, strict_surface=True).chain_str, "LabelEncode()")

    def test_multitoken_tag_stops_only_at_complete_close(self):
        tok = CharTokenizer()
        detector = ActionBoundary(tok, 1)
        chain = "HandleMV(cols=None) </execute>"
        for length in range(1, len(chain)):
            self.assertFalse(detector.check([80] + tok.encode(chain[:length])))
        self.assertTrue(detector.check([80] + tok.encode(chain)))
        self.assertEqual(detector.reason, "execute")

    def test_stopping_does_not_legalize_invalid_operators(self):
        for chain in ("Identity()", "Done()", "SelectFeature(method='model')"):
            self.assertEqual(complete_action(chain + " </execute>"), "execute")
            with self.assertRaises(Exception):
                chain_to_steps(chain, _ctx(), random.Random(1), strict_instances=True, strict_selection=True)

    def test_defaults_disable_failed_optimizations_but_keep_correctness(self):
        self.assertFalse(inspect.signature(DeepPrep).parameters["repetition_recovery"].default)
        self.assertFalse(inspect.signature(TreeAgent).parameters["repetition_recovery"].default)
        for cls in (DeepPrep, TreeAgent):
            defaults = inspect.signature(cls).parameters
            for name in ("action_protocol", "rich_guidance"):
                self.assertFalse(defaults[name].default)
            for name in ("strict_response_parse", "strict_selection", "state_consistency", "input_feedback"):
                self.assertTrue(defaults[name].default)
        self.assertFalse(inspect.signature(Sandbox).parameters["rich_profile"].default)
        self.assertFalse(LLMClient(backend="local", model="fake").cfg.action_stopping)
        agent = TreeAgent(object(), object(), _ctx(), verbose=False)
        messages = agent._initial_messages("root observation")
        self.assertNotIn("conditional_contract:", messages[1]["content"])
        self.assertNotIn("Put reasoning and any quoted/example paths", messages[0]["content"])
        self.assertIn("For a new proposal, start with one brief <plan>", messages[0]["content"])
        self.assertIn("A plan before a final answer is optional.", messages[0]["content"])
        self.assertIn("observations or errors in\n<execute>...</execute>", messages[0]["content"])
        self.assertIn("HandleMV(method='median', action='impute') --> LabelEncode(cols=None) </execute>",
                      messages[0]["content"])
        self.assertTrue(agent.strict_response_parse)

    def test_action_protocol_prompt_allows_tagged_reasoning(self):
        agent = TreeAgent(object(), object(), _ctx(), verbose=False, action_protocol=True)
        system = agent._initial_messages("root observation")[0]["content"]
        self.assertIn("<plan>...</plan>", system)
        self.assertNotIn("Do not emit <plan>", system)
        self.assertIn("</execute>", system)
        self.assertIn("<expand>HandleMV(method='median', action='impute') --> LabelEncode(cols=None)</expand>",
                      system)
        self.assertIn("End your response immediately after the action.", system)

    def test_tagged_prompt_encourages_comparison_after_first_score(self):
        agent, evaluator = feedback_tests.FeedbackContractTest().agent(
            [feedback_tests.SEQUENCE + " </execute>"], [.6])
        agent.action_protocol = True
        agent.max_explore_turn = 1
        run = agent.run()
        feedback = next(t["content"] for t in run.transcript if t["role"] == "environment")
        best = next(r["effective_path"] for r in agent.candidate_scores.values() if r["fitness"] is not None)
        self.assertIn(f"auc=0.6 (best so far): {best}", feedback)
        self.assertIn('item_df="$item_df"', best)
        self.assertIn("evaluate a distinct alternative before answering", feedback)
        self.assertNotIn("To finish, copy", feedback)
        self.assertEqual(agent.repeated_feedback_resets, 0)
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 1)

    def test_runner_default_client_does_not_enable_failed_action_bundle(self):
        settings = types.SimpleNamespace(
            llm_backend="local", llm_model="fake", api_key=None, base_url=None,
            temperature=.01, top_p=1., max_tokens=2048, timeout=600,
            torch_dtype="bfloat16", device_map="auto",
        )
        client = DeepPrep._build_llm(settings)
        self.assertFalse(client.cfg.action_stopping)
        settings.action_protocol = True
        self.assertFalse(DeepPrep._build_llm(settings).cfg.action_stopping)
        settings.action_protocol = False
        settings.action_stopping = True
        self.assertTrue(DeepPrep._build_llm(settings).cfg.action_stopping)

    def test_default_agent_keeps_quote_safety_independent_of_action_bundle(self):
        response = "```\n" + feedback_tests.SEQUENCE + " </execute>\n```"
        for strict, expected_scores in ((True, 0), (False, 1)):
            with self.subTest(strict=strict):
                agent, evaluator = feedback_tests.FeedbackContractTest().agent([response], [.6])
                agent.max_explore_turn = 1
                agent.strict_response_parse = strict
                self.assertFalse(agent.action_protocol)
                agent.run()
                self.assertEqual(evaluator.evaluate_for_agent.call_count, expected_scores)

    def test_fake_local_generation_stops_tail_and_flushes_diagnostics(self):
        torch = types.SimpleNamespace(no_grad=contextlib.nullcontext, bool=bool,
                                      tensor=lambda v, **kw: np.asarray(v))
        transformers = types.SimpleNamespace(StoppingCriteria=object, StoppingCriteriaList=list)
        with tempfile.TemporaryDirectory() as folder:
            client = LLMClient(backend="local", model="fake", action_stopping=True, diagnostics_dir=folder)
            model = FakeModel("<plan>clean</plan>\nHandleMV() </execute>\n" + "unused tail " * 20)
            client.attach_local_model(model, CharTokenizer())
            budget = Mock()
            with patch.dict("sys.modules", torch=torch, transformers=transformers), \
                 patch("baselines.DeepPrep.llm_client.get_active_budget", return_value=budget):
                response = client.chat([dict(role="user", content="test")])
            budget.consume_llm_call.assert_called_once_with()
            budget.check_resources.assert_called_once_with()
            self.assertTrue(response.endswith("</execute>"))
            self.assertNotIn("unused tail", response)
            client.record_parse_outcome(parse_response(response))
            records = [json.loads(line) for line in (Path(folder) / "llm_generations.jsonl").read_text().splitlines()]
            self.assertEqual([r["event"] for r in records],
                             ["generation_start", "model_ready", "prompt_ready", "generation_end", "parser_outcome"])
            record = records[-2]
            self.assertEqual(record["finish_reason"], "action_execute")
            self.assertEqual(record["completion_tokens"], len(response))
            self.assertFalse(record["max_token_hit"])
            self.assertEqual(records[-1]["call"], 1)
            self.assertEqual(client.total_tokens_used, len(response) + 1)
            self.assertEqual(model.kwargs["max_new_tokens"], 2048)
            self.assertEqual(model.kwargs["temperature"], .01)

    def test_default_client_does_not_enable_stopper_and_error_is_logged(self):
        torch = types.SimpleNamespace(no_grad=contextlib.nullcontext)
        client = LLMClient(backend="local", model="fake", max_tokens=10)
        model = FakeModel("abcdefghijklmnopqrstuvwxyz")
        client.attach_local_model(model, CharTokenizer())
        with patch.dict("sys.modules", torch=torch):
            self.assertEqual(client.chat([]), "abcdefghij")
        self.assertNotIn("stopping_criteria", model.kwargs)
        with tempfile.TemporaryDirectory() as folder:
            client = LLMClient(backend="local", model="fake", diagnostics_dir=folder)
            with patch.object(client, "_ensure_local_model", side_effect=RuntimeError("load failure")):
                with self.assertRaisesRegex(RuntimeError, "load failure"):
                    client.chat([])
            records = [json.loads(line) for line in (Path(folder) / "llm_generations.jsonl").read_text().splitlines()]
            self.assertEqual(records[-1]["finish_reason"], "error")
            self.assertIn("load failure", records[-1]["error"])
            self.assertGreaterEqual(records[-1]["load_seconds"], 0.)

    def test_generation_failure_keeps_prompt_and_host_timing(self):
        torch = types.SimpleNamespace(no_grad=contextlib.nullcontext)
        with tempfile.TemporaryDirectory() as folder:
            client = LLMClient(backend="local", model="fake", diagnostics_dir=folder)
            model = FakeModel("")
            client.attach_local_model(model, CharTokenizer())
            with patch.dict("sys.modules", torch=torch), \
                 patch.object(model, "generate", side_effect=RuntimeError("decode failed")):
                with self.assertRaisesRegex(RuntimeError, "decode failed"):
                    client.chat([])
            record = json.loads((Path(folder) / "llm_generations.jsonl").read_text().splitlines()[-1])
            self.assertEqual(record["prompt_tokens"], 1)
            self.assertEqual(record["finish_reason"], "error")
            self.assertGreaterEqual(record["generation_seconds"], 0.)
            self.assertIsNone(record["completion_tokens"])

    def test_conditional_contract_preserves_catalog_and_off_output(self):
        plain = format_op_descriptions("tabular")
        rich = format_op_descriptions("tabular", rich_guidance=True, target_col="cnt")
        self.assertNotIn("conditional_contract:", plain)
        self.assertIn("target_col='cnt', k=5", rich)
        self.assertIn("n_features_to_select", rich)
        self.assertIn("NOT a new input", rich)
        for line in plain.splitlines():
            if line.startswith("- **"):
                self.assertIn(line, rich)

    def test_training_profile_excludes_validation_test_and_label_values(self):
        with tempfile.TemporaryDirectory() as folder:
            sandbox = sandbox_tests.SandboxTransactionTest().sandbox(folder)
            sandbox.rich_profile = True
            sandbox.data.train_df = pd.DataFrame(dict(
                x=[1., 3., 999999., 888888.], cat=["a", "b", "VAL_SECRET", "TEST_SECRET"],
                fixed=[7, 7, 9, 9], target=["LABEL_SECRET"] * 4,
                __split__=["train", "train", "val", "std-test"],
                date=pd.to_datetime(["2020-01-01", "2020-01-02", "2099-01-01", "2099-02-01"])))
            obs = sandbox._observe()
            text = json.dumps(obs.tables, default=str) + obs.text + repr(obs.head)
            for forbidden in ("VAL_SECRET", "TEST_SECRET", "LABEL_SECRET", "999999", "2099"):
                self.assertNotIn(forbidden, text)
            profile = obs.tables["main"]["feature_profile"]
            self.assertEqual(profile["rows"], 2)
            self.assertEqual(profile["features"]["x"]["quantiles"]["p50"], 2.)
            self.assertTrue(profile["features"]["fixed"]["constant"])
            self.assertEqual(profile["features"]["cat"]["categorical_cardinality"], 2)
            self.assertEqual(profile["features"]["date"]["samples"][0], "2020-01-01 00:00:00")
            self.assertNotIn("target", profile["features"])

    def test_profile_bounds_nullable_unhashable_and_empty_inputs(self):
        frame = pd.DataFrame({f"x{i}": np.arange(MAX_ROWS + 100) for i in range(100)})
        frame["items"] = [[1, 2]] * len(frame)
        frame["nullable"] = pd.Series([pd.NA] * len(frame), dtype="Int64")
        result = profile_features(frame, key_columns=["items", "nullable"])
        self.assertEqual(result["sampled_rows"], MAX_ROWS)
        self.assertEqual(result["profiled_columns"], MAX_COLUMNS)
        self.assertTrue(result["features"]["items"]["unhashable_values"])
        self.assertEqual(result["features"]["nullable"]["quantiles"], {})
        self.assertEqual(profile_features(frame.iloc[:0])["sampled_rows"], 0)
        self.assertLess(len(json.dumps(result)), 10000)
        complex_profile = profile_features(pd.DataFrame({"z": [1 + 2j]}))
        self.assertEqual(complex_profile["features"]["z"]["quantiles"], {})

    def test_operator_delta_is_actual_training_column_change_and_default_stays_plain(self):
        with tempfile.TemporaryDirectory() as folder:
            sandbox = sandbox_tests.SandboxTransactionTest().sandbox(folder)
            self.assertNotIn("bounded_feature_profile", sandbox._observe().text)
            sandbox.rich_profile = True
            result = sandbox.execute_chain([PipelineStep("RenameColumn", params={"rename_map": {"x": "feature"}})])
            self.assertTrue(result.success, result.error)
            self.assertIn('"added_columns": ["feature"]', result.obs.text)
            self.assertIn('"dropped_columns": ["x"]', result.obs.text)
            self.assertNotIn('"target"', result.obs.text.split("Operator training delta:")[-1])


if __name__ == "__main__":
    unittest.main()
