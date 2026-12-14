"""Ported jiaqinyi feedback/novelty regressions, without GPU or model weights."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from unittest.mock import patch

import pandas as pd

from baselines.common.data_ctx import DataContext, TableContext
from baselines.common.pipeline import Pipeline, PipelineStep
from baselines.DeepPrep.sandbox import Sandbox, ObsState, ExecutionResult
from baselines.DeepPrep.tree_agent import TreeAgent
from baselines.DeepPrep.tree_node import canonical_path


SEQUENCE = 'CreateSequence(user_col="user_id", item_col="item_id", time_col="timestamp", seq_col="item_id_seq", max_len=20)'
BASE = 'JoinTable(method="rec", how="left", user_col="user_id", item_col="item_id", item_df="$item_df") --> ' + SEQUENCE


class MaterializingSandbox:
    def __init__(self):
        self.ops = ()

    def snapshot(self):
        return self.ops

    def observe(self):
        types = {'user_id': 'categorical', 'item_id': 'categorical', 'rating': 'numeric'}
        if 'JoinTable' in self.ops:
            types['brand'] = 'categorical'
        if 'CreateSequence' in self.ops:
            types['item_id_seq'] = 'categorical_list'
        if 'HashEncode' in self.ops:
            types['h_brand'] = 'categorical'
        return ObsState((3, len(types)), list(types), {c: 'int64' for c in types}, [], 0.,
                        'observed_columns=' + ','.join(types),
                        tables={'interaction': {}, 'item': {}}, col_types=types)

    def restore(self, snapshot):
        self.ops = snapshot
        return self.observe()

    def reset(self):
        self.ops = ()
        return ExecutionResult(True, self.observe(), snapshot=self.snapshot())

    def execute_chain(self, steps, pipeline=None):
        self.ops = tuple(s.op for s in steps) if pipeline is not None else self.ops + tuple(s.op for s in steps)
        return ExecutionResult(True, self.observe(), snapshot=self.snapshot())


class FeedbackContractTest(unittest.TestCase):
    def test_repeating_old_pipeline_restores_matching_state_and_keeps_best_score(self):
        changed = BASE + ' --> HashEncode(cols=["brand"])'
        agent, evaluator = self.agent(
            [SEQUENCE + " </execute>", changed + " </execute>", BASE + " </execute>"], [.6, .7])
        agent.max_explore_turn = 3
        result = agent.run()
        self.assertEqual(agent.sandbox.ops, ("JoinTable", "CreateSequence"))
        self.assertEqual(agent.tree.cursor.accumulated_steps[-1].op, "CreateSequence")
        self.assertIn("Current materialized path: " + canonical_path(agent.tree.cursor.accumulated_steps),
                      result.transcript[-1]["content"])
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 2)
        self.assertIn("HashEncode", result.pipeline.op_names())

    def test_state_toggle_retains_legacy_repeated_path_cursor(self):
        changed = BASE + ' --> HashEncode(cols=["brand"])'
        agent, evaluator = self.agent(
            [SEQUENCE + " </execute>", changed + " </execute>", BASE + " </execute>"], [.6, .7])
        agent.state_consistency = False
        agent.repetition_recovery = False
        agent.max_explore_turn = 3
        agent.run()
        self.assertEqual(agent.sandbox.ops[-1], "HashEncode")
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 2)

    def test_repeated_restore_failure_does_not_move_cursor_or_request_score(self):
        changed = BASE + ' --> HashEncode(cols=["brand"])'
        agent, evaluator = self.agent([], [.6, .7])
        responses = [SEQUENCE + " </execute>", changed + " </execute>", BASE + " </execute>"]
        previous = {}

        def chat(messages):
            turn = agent.llm.chat.call_count
            if turn == 3:
                previous.update(cursor=agent.tree.cursor_id, requests=agent.candidate_archive.requests)
                agent.sandbox.restore = Mock(side_effect=ValueError("bad snapshot"))
            return responses[turn - 1]

        agent.llm.chat.side_effect = chat
        agent.max_explore_turn = 3
        with self.assertRaisesRegex(ValueError, "bad snapshot"):
            agent.run()
        self.assertEqual(agent.tree.cursor_id, previous["cursor"])
        self.assertEqual(agent.candidate_archive.requests, previous["requests"])
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 2)

    def test_repeated_success_compacts_only_after_branch_switch_and_can_improve(self):
        changed = BASE + ' --> HashEncode(cols=["brand"])'
        responses = [SEQUENCE + " </execute>", BASE + " </execute>", BASE + " </execute>",
                     changed + " </execute>", "<plan>Finish with the materialized path.</plan>\n<answer>" + BASE + "</answer>"]
        agent, evaluator = self.agent(responses, [.6, .7])
        agent.repetition_recovery = True
        seen = []

        def chat(messages):
            seen.append(list(messages))
            return responses[len(seen) - 1]

        agent.llm.chat.side_effect = chat
        result = agent.run()
        self.assertEqual([len(messages) for messages in seen], [2, 4, 6, 3, 5])
        compact = seen[3][-1]["content"]
        self.assertIn("Current materialized path: root", compact)
        self.assertIn("<answer>EXACT SCORED PATH</answer>", compact)
        self.assertIn("Best scored path:", compact)
        self.assertEqual(agent.repeated_feedback_resets, 1)
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 2)
        self.assertIn("HashEncode", result.pipeline.op_names())
        self.assertEqual(result.termination_reason, "model_answer")

    def test_repetition_recovery_off_preserves_long_history_and_turn_limit(self):
        responses = [SEQUENCE + " </execute>"] + [BASE + " </execute>"] * 3
        agent, evaluator = self.agent(responses, [.6])
        agent.repetition_recovery = False
        agent.max_explore_turn = 4
        seen = []

        def chat(messages):
            seen.append(len(messages))
            return responses[len(seen) - 1]

        agent.llm.chat.side_effect = chat
        result = agent.run()
        self.assertEqual(seen, [2, 4, 6, 8])
        self.assertEqual(result.termination_reason, "turn_limit")
        self.assertEqual(agent.repeated_feedback_resets, 0)
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 1)

    def test_explicit_answer_does_not_switch_away_from_selected_state(self):
        agent, evaluator = self.agent([SEQUENCE + " </execute>", BASE + " </execute>",
                                       "<plan>Finish with the materialized path.</plan>\n<answer>" + BASE + "</answer>"], [.6])
        result = agent.run()
        self.assertEqual(result.termination_reason, "model_answer")
        self.assertEqual(agent.tree.cursor.accumulated_steps[-1].op, "CreateSequence")
        self.assertEqual(agent.sandbox.ops, ("JoinTable", "CreateSequence"))
        self.assertEqual(agent.candidate_archive.branch_switches, 0)
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 1)

    def test_failed_restore_does_not_change_cursor_visits_or_switch_counts(self):
        agent, evaluator = self.agent([], [])
        agent.tree.add_root((), "root")
        node = agent.tree.add_child([PipelineStep("HandleMV")], ("HandleMV",), "child")
        with patch.object(agent.sandbox, "restore", side_effect=ValueError("invalid snapshot")):
            with self.assertRaisesRegex(ValueError, "invalid snapshot"):
                agent._switch_repeated_branch(node, agent._effective_key(agent._pipeline_for_node(node)))
        self.assertEqual(agent.tree.cursor_id, node.node_id)
        self.assertEqual(agent.candidate_archive.branch_switches, 0)
        self.assertFalse(agent._branch_visits)

    def test_equivalent_input_variants_are_scored_but_switch_to_root(self):
        variants = [
            SEQUENCE + ' </execute>',
            BASE.replace('how="left"', 'how="inner"') + ' </execute>',
            BASE.replace('how="left"', 'how="outer"') + ' </execute>']
        agent, evaluator = self.agent(variants, [.6, .6, .6])
        evaluator.evaluate_for_agent.side_effect = [
            (.6, {"input_fingerprints": {"model_input": "same", "validation_predictions": "pred"}}, None)
            for _ in variants]
        agent.max_explore_turn = 3
        result = agent.run()
        self.assertTrue(result.success)
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 3)
        self.assertEqual(len(agent.candidate_archive.records), 3)
        self.assertEqual(agent.tree.cursor_id, agent.tree.root_id)
        self.assertEqual(agent.sandbox.ops, ())
        feedback = result.transcript[-1]["content"]
        self.assertIn("DATA EQUIVALENT", feedback)
        self.assertIn("repeated_model_input", feedback)
        self.assertEqual(agent.candidate_archive.summary()["distinct_model_inputs"], 1)

    def test_switch_prefers_different_input_over_higher_scored_equivalent_dag(self):
        agent, evaluator = self.agent([], [])
        root = agent.tree.add_root((), "root")
        nodes = []
        for method, identity, score in (("mean", "same", .9), ("median", "other", .7), ("mode", "same", .8)):
            agent.tree.set_cursor(root.node_id)
            node = agent.tree.add_child([PipelineStep("HandleMV", params={"method": method})],
                                        (method,), method)
            pipeline = agent._pipeline_for_node(node)
            evaluator.evaluate_for_agent.side_effect = None
            evaluator.evaluate_for_agent.return_value = (
                score, {"input_fingerprints": {"model_input": identity}}, None)
            agent.candidate_archive.evaluate(pipeline, evaluator, node.node_id)
            nodes.append(node)
        feedback = agent._switch_repeated_branch(
            nodes[-1], agent._effective_key(agent._pipeline_for_node(nodes[-1])))
        self.assertEqual(agent.tree.cursor_id, nodes[1].node_id)
        self.assertEqual(agent.sandbox.ops, ("median",))
        self.assertIn('method="median"', feedback)

    def test_equivalent_input_feedback_off_preserves_dag_branch_choices(self):
        agent, evaluator = self.agent(
            [SEQUENCE + ' </execute>',
             BASE.replace('how="left"', 'how="inner"') + ' </execute>',
             BASE.replace('how="left"', 'how="outer"') + ' </execute>'], [.6, .6, .6])
        agent.input_feedback = False
        agent.candidate_archive.input_feedback = False
        evaluator.evaluate_for_agent.side_effect = [
            (.6, {"input_fingerprints": {"model_input": "same"}}, None) for _ in range(3)]
        agent.max_explore_turn = 3
        result = agent.run()
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 3)
        self.assertEqual(agent.candidate_archive.branch_switches, 0)
        self.assertNotIn("DATA EQUIVALENT", result.transcript[-1]["content"])

    def test_unknown_fingerprints_are_not_equivalent_branch_groups(self):
        agent, evaluator = self.agent([], [])
        root = agent.tree.add_root((), "root")
        nodes = []
        for method in ("mean", "median", "mode"):
            agent.tree.set_cursor(root.node_id)
            node = agent.tree.add_child([PipelineStep("HandleMV", params={"method": method})],
                                        (method,), method)
            evaluator.evaluate_for_agent.side_effect = None
            evaluator.evaluate_for_agent.return_value = (.7, {}, None)
            agent.candidate_archive.evaluate(agent._pipeline_for_node(node), evaluator, node.node_id)
            nodes.append(node)
        current = nodes[-1]
        selected = []
        for _ in range(2):
            agent._switch_repeated_branch(current, agent._effective_key(agent._pipeline_for_node(current)))
            selected.append(agent.tree.cursor_id)
        self.assertEqual(set(selected), {nodes[0].node_id, nodes[1].node_id})

    def test_repeated_invalid_extension_recovers_and_preserves_best(self):
        invalid = BASE + ' --> SelectFeature(cols=["brand"]) </execute>'
        changed = BASE + ' --> HashEncode(cols=["brand"]) </execute>'
        agent, evaluator = self.agent(
            [SEQUENCE + ' </execute>', invalid, invalid, changed, '<plan>Finish with the materialized path.</plan>\n<answer>' + BASE + '</answer>'],
            [.6, .7])
        seen_messages = []
        responses = list(agent.llm.chat.side_effect)
        def chat(messages):
            seen_messages.append(list(messages))
            return responses[len(seen_messages)-1]
        agent.llm.chat.side_effect = chat
        result = agent.run()
        self.assertTrue(result.success)
        self.assertEqual(result.n_errors, 2)
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 2)
        self.assertEqual(agent.candidate_archive.branch_switches, 1)
        self.assertEqual(len(seen_messages[3]), 3)
        rejection = result.transcript[5]['content']
        self.assertIn("NOT scored", rejection)
        self.assertIn("repeated_error", rejection)
        self.assertIn("Current materialized path: root", rejection)
        self.assertIn('HashEncode', result.pipeline.op_names())

    def test_error_limit_still_stops_without_resetting_cumulative_errors(self):
        invalid = BASE + ' --> SelectFeature(cols=["brand"]) </execute>'
        agent, evaluator = self.agent([SEQUENCE + ' </execute>', invalid, invalid], [.6])
        agent.max_err_cnt = 2
        result = agent.run()
        self.assertEqual(result.termination_reason, 'error_limit')
        self.assertEqual(result.n_errors, 2)
        self.assertEqual(agent.llm.chat.call_count, 3)
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 1)
        self.assertEqual(agent.candidate_archive.branch_switches, 0)
        self.assertTrue(result.success)

    def test_recovery_off_preserves_failed_proposal_behavior(self):
        invalid = BASE + ' --> SelectFeature(cols=["brand"]) </execute>'
        agent, _ = self.agent([SEQUENCE + ' </execute>', invalid, invalid], [.6])
        agent.error_recovery = False
        agent.max_explore_turn = 3
        agent.run()
        self.assertEqual(agent.candidate_archive.branch_switches, 0)
        self.assertNotEqual(agent.tree.cursor_id, agent.tree.root_id)

    def test_repeated_training_failure_reuses_score_and_switches(self):
        agent, evaluator = self.agent([SEQUENCE + ' </execute>'] + [BASE + ' </execute>'] * 2, [.6])
        evaluator.evaluate_for_agent.side_effect = None
        evaluator.evaluate_for_agent.return_value = (None, {}, "fit failed")
        agent.max_explore_turn = 3
        result = agent.run()
        self.assertFalse(result.success)
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 1)
        self.assertEqual(result.n_errors, 3)
        self.assertEqual(agent.candidate_archive.branch_switches, 1)
        feedback = '\n'.join(item['content'] for item in result.transcript if item['role'] == 'environment')
        self.assertIn("NO valid validation score", feedback)

    def test_repetition_switches_to_root_with_matching_snapshot(self):
        with patch.dict("os.environ", {"DPPBENCH_SEARCH_ARCHIVE": "1"}):
            agent, evaluator = self.agent([SEQUENCE + ' </execute>'] + [BASE + ' </execute>'] * 2, [.6])
            agent.max_explore_turn = 3
            result = agent.run()
        self.assertEqual(agent.tree.cursor_id, agent.tree.root_id)
        self.assertEqual(agent.sandbox.ops, ())
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 1)
        self.assertEqual(agent.candidate_archive.branch_switches, 1)
        self.assertIn("Current materialized path: root", result.transcript[-1]["content"])
        self.assertEqual(result.pipeline.op_names(), ['JoinTable', 'CreateSequence'])

    def test_repetition_switches_to_other_scored_candidate(self):
        changed = BASE + ' --> HashEncode(cols=["brand"])'
        with patch.dict("os.environ", {"DPPBENCH_SEARCH_ARCHIVE": "1"}):
            agent, evaluator = self.agent(
                [SEQUENCE + ' </execute>', changed + ' </execute>'] + [changed + ' </execute>'] * 2,
                [.6, .7])
            agent.max_explore_turn = 4
            result = agent.run()
        self.assertEqual(agent.sandbox.ops, ('JoinTable', 'CreateSequence'))
        self.assertEqual(agent.tree.cursor.accumulated_steps[-1].op, 'CreateSequence')
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 2)
        self.assertIn('HashEncode', result.pipeline.op_names())

    def agent(self, responses, scores):
        ctx = DataContext('rec', 'unit', 'interaction', secondary_tables=['item'])
        ctx.tables['interaction'] = TableContext('interaction', 'primary',
            dtypes={'user_id': 'int64', 'item_id': 'int64', 'timestamp': 'int64', 'rating': 'int64'},
            configured_target_col='rating', configured_time_col='timestamp', configured_id_col='user_id')
        ctx.tables['item'] = TableContext('item', 'secondary', dtypes={'item_id': 'int64', 'brand': 'object'})
        llm = Mock()
        llm.chat.side_effect = responses
        evaluator = Mock(metric_key='auc')
        evaluator.evaluate_for_agent.side_effect = [(score, {'auc': score}, None) for score in scores]
        agent = TreeAgent(llm, MaterializingSandbox(), ctx, shared_repair=True, verbose=False,
                          max_explore_turn=10, downstream_evaluator=evaluator,
                          model_config={'model': 'DIN', 'feature': {'seq_cols': {'item_id_seq': 'item_id'}}})
        return agent, evaluator

    def test_effective_path_observation_and_answer_agree(self):
        agent, evaluator = self.agent([SEQUENCE + ' </execute>', '<plan>Finish with the materialized path.</plan>\n<answer>' + BASE + '</answer>'], [.6])
        result = agent.run()
        self.assertTrue(result.success)
        self.assertEqual(result.termination_reason, 'model_answer')
        first = next(e['content'] for e in result.transcript if e['role'] == 'environment')
        self.assertIn('materialized_path: JoinTable', first)
        self.assertIn('observed_columns=user_id,item_id,rating,brand,item_id_seq', first)
        self.assertIn('mandatory_ops_remaining: []', first)
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 1)
        self.assertEqual(result.n_turns, 2)
        self.assertEqual(result.pipeline.op_names(), ['JoinTable', 'CreateSequence'])
        self.assertTrue(any(n.repaired_from for n in agent.tree.nodes.values()))

    def test_repetition_is_not_new_evaluation(self):
        agent, evaluator = self.agent([SEQUENCE + ' </execute>'] + [BASE + ' </execute>'] * 9, [.6])
        result = agent.run()
        self.assertEqual(result.termination_reason, 'turn_limit')
        self.assertEqual(agent.llm.chat.call_count, 10)
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 1)
        self.assertEqual(result.pipeline.op_names(), ['JoinTable', 'CreateSequence'])

    def test_better_extension_preserves_sources_and_survives_answer(self):
        changed = BASE + ' --> HashEncode(cols=["brand"])'
        agent, evaluator = self.agent([SEQUENCE + ' </execute>', changed + ' </execute>',
                                      '<plan>Finish with the materialized path.</plan>\n<answer>' + BASE + '</answer>'], [.6, .7])
        result = agent.run()
        self.assertIn('HashEncode', result.pipeline.op_names())
        self.assertEqual(evaluator.evaluate_for_agent.call_count, 2)
        self.assertIn('item', [s['table'] for s in result.pipeline.sources])
        summaries = [json.loads(e['content'].split('Sampled downstream feedback: ')[1].splitlines()[0])
                     for e in result.transcript if 'Sampled downstream feedback: ' in e['content']]
        self.assertAlmostEqual(summaries[1]['delta_vs_previous_best'], .1)
        self.assertEqual(summaries[1]['comparison'], 'improved')

    def test_worse_extension_does_not_replace_best(self):
        changed = BASE + ' --> HashEncode(cols=["brand"])'
        agent, _ = self.agent([SEQUENCE + ' </execute>', changed + ' </execute>',
                               '<plan>Finish with the materialized path.</plan>\n<answer>' + BASE + '</answer>'], [.6, .5])
        result = agent.run()
        self.assertNotIn('HashEncode', result.pipeline.op_names())
        self.assertIn('NOT a whitelist', agent.target_schema.render())
        self.assertIn('worse than previous best', '\n'.join(e['content'] for e in result.transcript))

    def test_profiles_exclude_validation_test_and_internal_columns(self):
        sandbox = Sandbox.__new__(Sandbox)
        sandbox.data = SimpleNamespace(col_types={'seq': 'categorical_list'},
                                       model_cfg={'feature': {'target_col': 'label', 'seq_cols': {'seq': 'item'}}})
        frame = pd.DataFrame({'seq': [[], [], [1, 2], [1]*100, [1]*200],
                              'x': [1., None, 2., None, None], 'label': [1, 0, 1, 0, 0],
                              '__dppbench_clock': [1, 2, 3, 4, 5],
                              '__split__': ['train', 'train', 'train', 'val', 'std_test']})
        profile = sandbox._training_profile(sandbox._visible_frame(frame))
        self.assertEqual(profile['rows'], 3)
        self.assertAlmostEqual(profile['sequences']['seq']['nonempty_ratio'], 1/3)
        self.assertEqual(profile['sequences']['seq']['length_quantiles']['max'], 2)
        self.assertAlmostEqual(profile['feature_missing_rates']['x'], 1/3)
        self.assertNotIn('label', profile['feature_missing_rates'])

    def test_node_names_do_not_create_distinct_execution_candidates(self):
        def pipeline(op_id, source):
            return Pipeline([PipelineStep('HandleMV', params={'method': 'median'}, id=op_id, prev=[source])],
                            sources=[{'id': source, 'table': 'main'}], train_prev=[op_id])
        first, second = pipeline('o1', 's0'), pipeline('repair_op1', 's2')
        self.assertEqual(TreeAgent._effective_key(first), TreeAgent._effective_key(second))
        second.steps[0].params['method'] = 'mean'
        self.assertNotEqual(TreeAgent._effective_key(first), TreeAgent._effective_key(second))


if __name__ == '__main__':
    unittest.main()
