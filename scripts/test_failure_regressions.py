import contextlib
import io
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from dppbench.operators.integration.join_table import JoinTable
from scripts import build_std_test, evaluate_baseline


class FailureRegressionTest(unittest.TestCase):
    def test_graph_builder_uses_primary_labels_not_public_relation(self):
        frame = pd.DataFrame({'txId': range(50), 'class': [0, 1] * 20 + [-1] * 10, 'feature': range(50)})
        data = SimpleNamespace(train_df=frame, target_col='class',
                               auxiliary_dfs={'classes': frame[['txId']].copy()})
        with tempfile.TemporaryDirectory() as temp:
            meta = build_std_test.build_graph('elliptic_bitcoin', data, temp, False)
            train = pd.read_parquet(pathlib.Path(temp) / 'train_frozen.parquet')
            test = pd.read_parquet(pathlib.Path(temp) / 'std_test.parquet')
            self.assertEqual(meta['std_test_rows'], 8)
            self.assertTrue(test['class'].isin([0, 1]).all())
            self.assertEqual(int(train['class'].eq(-1).sum()), 10)
            self.assertFalse(set(train.txId) & set(test.txId))
            self.assertNotIn('class', data.auxiliary_dfs['classes'])
            pd.testing.assert_frame_equal(data.train_df, frame)

    def test_graph_builder_preserves_original_class_order(self):
        import numpy as np
        classes = pd.DataFrame({'txId': list(reversed(range(50))), 'class': ['1', '2'] * 20 + ['unknown'] * 10})
        normalized = classes.assign(**{'class': classes['class'].map({'1': 1, '2': 0, 'unknown': -1})})
        data = SimpleNamespace(train_df=normalized.sort_values('txId').reset_index(drop=True),
                               target_col='class', _class_labels=classes,
                               auxiliary_dfs={'classes': classes[['txId']]})
        labeled = classes[classes['class'].isin(['1', '2'])]
        expected = set(labeled.iloc[np.random.default_rng(42).permutation(len(labeled))[:8]].txId)
        with tempfile.TemporaryDirectory() as temp:
            build_std_test.build_graph('elliptic_bitcoin', data, temp, False)
            test = pd.read_parquet(pathlib.Path(temp) / 'std_test.parquet')
            self.assertEqual(set(test.txId), expected)
            self.assertTrue(test['class'].isin([0, 1]).all())
        data._class_labels = classes.iloc[1:]
        with self.assertRaisesRegex(ValueError, 'do not match'):
            build_std_test.build_graph('elliptic_bitcoin', data, '', True)

    def test_yelp_prepared_snapshot_isolated_and_invalidated(self):
        self.check_yelp_snapshot(False)

    def test_real_policy_isolation_preserves_small_n_and_avoids_double_load(self):
        self.check_yelp_snapshot(True)

    def check_yelp_snapshot(self, isolated):
        import numpy as np
        from dppbench.dataset import RecData
        from baselines.common.executor import TrainingExecutor
        from baselines.common.search_evaluator import SearchPipelineEvaluator
        with tempfile.TemporaryDirectory() as temp:
            directory = pathlib.Path(temp)
            (directory / 'data').mkdir()
            (directory / 'std_test').mkdir()
            frame = pd.DataFrame({'user_id': [1, 2] * 10, 'item_id': [1, 2] * 10,
                                  'timestamp': range(20), 'rating': [0, 1] * 10})
            frozen = directory / 'std_test/interaction_frozen.parquet'
            frame.to_parquet(frozen, index=False)
            frame.iloc[:2].assign(timestamp=[100, 101]).to_parquet(directory / 'std_test/std_test.parquet', index=False)
            loads = []

            def make_data():
                data = RecData('unit')
                data.data_dir = str(directory / 'data')
                data.model_cfg = {'feature': {'target_col': 'rating', 'time_col': 'timestamp'},
                                  'train': {'val_ratio': 0.25, 'seed': 42}}
                data._rec_training_only = True
                data._search_include_std_test = False

                def load():
                    loads.append(1)
                    data.interaction_df = pd.read_parquet(frozen)
                    data._rec_frozen_train_only = True
                    data._validation_prepared = False
                    data.user_df = pd.DataFrame({'user_id': [1, 2], 'values': [[1], [2]]})
                    data.item_df = pd.DataFrame({'item_id': [1, 2]})
                data.load_data = load
                return data

            evaluator = SearchPipelineEvaluator.__new__(SearchPipelineEvaluator)
            evaluator.data_name, evaluator.small_n, evaluator.seed = 'yelp', 6, 42
            evaluator._search_snapshot = evaluator._search_snapshot_key = None
            evaluator._orig_make_data_instance = make_data
            evaluator._executor = TrainingExecutor.__new__(TrainingExecutor)
            evaluator._executor._task_type = 'rec'
            evaluator._executor.clear_data_cache = lambda: None
            if isolated:
                from baselines.common.training_utils import isolate_training_data
                isolate_training_data(evaluator)
            first = evaluator._patched_make_data_instance()
            first.load_data()
            self.addCleanup(evaluator._discard_search_snapshot)
            snapshot_file = evaluator._search_snapshot
            self.assertFalse(isinstance(snapshot_file, bytes))
            self.assertGreater(evaluator.search_snapshot_bytes, 0)
            self.assertTrue(first._validation_prepared)
            self.assertLessEqual(len(first.interaction_df), 6)
            self.assertGreater(len(first._rec_history_reference), len(first.interaction_df))
            expected = first.interaction_df.copy()
            history = first._rec_history_reference.copy()
            membership = first._rec_partition_state['membership'].copy()
            first.interaction_df.iloc[0, 0] = 99
            first.user_df.iloc[0]['values'].append(99)
            first._rec_history_reference.iloc[0, 0] = 99
            second = evaluator._patched_make_data_instance()
            second.load_data()
            self.assertEqual(len(loads), 1)
            pd.testing.assert_frame_equal(second.interaction_df, expected)
            pd.testing.assert_frame_equal(second._rec_history_reference, history)
            np.testing.assert_array_equal(second._rec_partition_state['membership'], membership)
            self.assertEqual(second.user_df.iloc[0]['values'], [1])
            evaluator._executor._restrict_rec_training(second)
            second.interaction_df.loc[0, '__split__'] = 'std_test'
            with self.assertRaisesRegex(ValueError, 'only fixed train/val'):
                evaluator._executor._restrict_rec_training(second)
            frame.assign(timestamp=frame.timestamp + 20).to_parquet(frozen, index=False)
            third = evaluator._patched_make_data_instance()
            third.load_data()
            self.assertTrue(snapshot_file.closed)
            self.assertEqual(len(loads), 2)
            self.assertGreaterEqual(third.interaction_df.timestamp.min(), 20)
            evaluator.small_n = 4
            fourth = evaluator._patched_make_data_instance()
            fourth.load_data()
            self.assertEqual(len(loads), 3)
            self.assertLessEqual(len(fourth.interaction_df), 4)
            uncached = make_data()
            uncached._search_small_n = 4
            uncached._search_seed = 42
            uncached.load_data()
            evaluator._executor._restrict_rec_training(uncached)
            pd.testing.assert_frame_equal(fourth.interaction_df, uncached.interaction_df)
            pd.testing.assert_frame_equal(fourth._rec_history_reference, uncached._rec_history_reference)
            np.testing.assert_array_equal(fourth._rec_partition_state['membership'],
                                          uncached._rec_partition_state['membership'])
            snapshot_file = evaluator._search_snapshot
            evaluator._discard_search_snapshot()
            self.assertTrue(snapshot_file.closed)
            self.assertEqual(evaluator.search_snapshot_bytes, 0)
            failed_file = tempfile.TemporaryFile()
            with patch('baselines.common.search_evaluator.tempfile.TemporaryFile', return_value=failed_file), \
                    patch('baselines.common.search_evaluator.pickle.dump', side_effect=OSError('disk full')):
                fifth = evaluator._patched_make_data_instance()
                with self.assertRaisesRegex(OSError, 'disk full'):
                    fifth.load_data()
            self.assertTrue(failed_file.closed)
            self.assertIsNone(evaluator._search_snapshot_key)

    def test_prepared_full_pool_still_selects_search_queries(self):
        from dppbench.dataset import RecData
        from baselines.common.executor import TrainingExecutor
        with tempfile.TemporaryDirectory() as temp:
            directory = pathlib.Path(temp)
            (directory/'data').mkdir()
            (directory/'std_test').mkdir()
            frame = pd.DataFrame({'user_id': [1, 2]*10, 'item_id': [1, 2]*10,
                                  'timestamp': range(20), 'rating': [0, 1]*10})
            frame.to_parquet(directory/'std_test/interaction_frozen.parquet', index=False)
            frame.iloc[:2].assign(timestamp=[100, 101]).to_parquet(
                directory/'std_test/std_test.parquet', index=False)
            data = RecData('unit')
            data.data_dir = str(directory/'data')
            data.model_cfg = {'feature': {'target_col': 'rating', 'time_col': 'timestamp'},
                              'train': {'val_ratio': .25, 'seed': 42}}
            data.interaction_df = frame
            data._prepare_validation()
            history = data._rec_history_reference.copy()
            data._rec_training_only = True
            data._search_small_n = 6
            executor = TrainingExecutor.__new__(TrainingExecutor)
            executor._restrict_rec_training(data)
            self.assertEqual(len(data.interaction_df), 6)
            pd.testing.assert_frame_equal(data._rec_history_reference, history)
            expected = data.interaction_df.copy()
            executor._restrict_rec_training(data)
            pd.testing.assert_frame_equal(data.interaction_df, expected)

    def test_non_yelp_policy_loader_selects_queries_after_isolation(self):
        from dppbench.dataset import RecData
        from baselines.common.executor import TrainingExecutor
        from baselines.common.search_evaluator import SearchPipelineEvaluator
        from baselines.common.training_utils import isolate_training_data
        with tempfile.TemporaryDirectory() as temp:
            directory = pathlib.Path(temp)
            (directory/'data').mkdir()
            (directory/'std_test').mkdir()
            frame = pd.DataFrame({'user_id': [1, 2]*10, 'item_id': [1, 2]*10,
                                  'timestamp': range(20), 'rating': [0, 1]*10})
            frame.to_parquet(directory/'std_test/interaction_frozen.parquet', index=False)
            frame.iloc[:2].assign(timestamp=[100, 101]).to_parquet(
                directory/'std_test/std_test.parquet', index=False)

            def make_data():
                data = RecData('unit')
                data.data_dir = str(directory/'data')
                data.model_cfg = {'feature': {'target_col': 'rating', 'time_col': 'timestamp'},
                                  'train': {'val_ratio': .25, 'seed': 42}}
                data._rec_training_only = True
                def load():
                    data.interaction_df = frame.copy()
                    return data.interaction_df, None
                data.load_data = load
                return data

            evaluator = SearchPipelineEvaluator.__new__(SearchPipelineEvaluator)
            evaluator.data_name, evaluator.small_n, evaluator.seed = 'movielens', 6, 42
            evaluator._orig_make_data_instance = make_data
            evaluator._executor = TrainingExecutor.__new__(TrainingExecutor)
            evaluator._executor._task_type = 'rec'
            evaluator._executor.clear_data_cache = lambda: None
            isolate_training_data(evaluator)
            data = evaluator._executor._make_data_instance()
            data.load_data()
            self.assertFalse(data._validation_prepared)
            self.assertEqual(len(data.interaction_df), 20)
            evaluator._executor._restrict_rec_training(data)
            self.assertEqual(len(data.interaction_df), 6)
            self.assertEqual(len(data._rec_history_reference), 15)
            self.assertEqual(data.partition_audit_['train_query_limit'], 4)
            self.assertEqual(data.partition_audit_['val_query_limit'], 2)

    def test_sequence_matches_original_for_ties_missing_times_and_query_order(self):
        import bisect
        import numpy as np
        from dppbench.operators.feature_engineering.create_sequence import CreateSequence
        rng = np.random.default_rng(42)
        for datetime_times in (False, True):
            history = pd.DataFrame({'user_id': rng.integers(0, 20, 300),
                                    'item_id': rng.integers(0, 15, 300),
                                    'timestamp': rng.integers(0, 30, 300),
                                    'unused': ['large payload'] * 300, '__split__': 'train'})
            query = pd.DataFrame({'user_id': [2, 1, 2, 99, 1], 'item_id': range(5),
                                  'timestamp': [15., 7., 15., 29., float('nan')]}, index=[9, 7, 5, 3, 1])
            if datetime_times:
                history.timestamp = pd.to_datetime(history.timestamp, unit='s', utc=True)
                query.timestamp = pd.to_datetime(query.timestamp, unit='s', utc=True)
            expected = []
            for row in query.itertuples():
                group = history.loc[history.user_id == row.user_id].sort_values('timestamp', kind='stable')
                stop = 0 if pd.isna(row.timestamp) else bisect.bisect_left(group.timestamp.tolist(), row.timestamp)
                expected.append(group.item_id.tolist()[max(0, stop - 4):stop])
            original_history, original_query = history.copy(), query.copy()
            result = CreateSequence(max_len=4).transform_with_history(query, history)
            self.assertEqual(result.item_id_seq.tolist(), expected)
            pd.testing.assert_frame_equal(result.drop(columns='item_id_seq'), query.reset_index(drop=True))
            pd.testing.assert_frame_equal(history, original_history)
            pd.testing.assert_frame_equal(query, original_query)
            self.assertIsNot(result.item_id_seq.iloc[0], result.item_id_seq.iloc[2])
            from dppbench.rec_time_context import preserve_event_context
            context_query = preserve_event_context(query, 'user_id', 'timestamp')
            context_history = preserve_event_context(history, 'user_id', 'timestamp')
            context_query['user_id'], context_history['user_id'] = 100, 200
            context_query['timestamp'], context_history['timestamp'] = 0, 0
            context_result = CreateSequence(max_len=4).transform_with_history(context_query, context_history)
            self.assertEqual(context_result.item_id_seq.tolist(), expected)
            history.loc[history.user_id == 19, 'timestamp'] = pd.NaT if datetime_times else float('nan')
            with self.assertRaisesRegex(ValueError, 'non-null training timestamps'):
                CreateSequence().transform_with_history(query, history)

    def test_restrict_prepared_rec_search_keeps_partition_and_history(self):
        import numpy as np
        from dppbench.dataset import RecData
        from baselines.common.executor import TrainingExecutor
        with tempfile.TemporaryDirectory() as temp:
            directory = pathlib.Path(temp)
            (directory / 'data').mkdir()
            (directory / 'std_test').mkdir()
            data = RecData('unit')
            data.data_dir = str(directory / 'data')
            data.model_cfg = {'feature': {'target_col': 'rating', 'time_col': 'timestamp'},
                              'train': {'val_ratio': 0.25, 'seed': 42}}
            frame = pd.DataFrame({'user_id': [1, 2] * 10, 'item_id': [1, 2] * 10,
                                  'timestamp': range(20), 'rating': [0, 1] * 10})
            frame.to_parquet(directory / 'std_test/interaction_frozen.parquet', index=False)
            frame.iloc[:2].assign(timestamp=[100, 101]).to_parquet(directory / 'std_test/std_test.parquet', index=False)
            data.interaction_df = frame.copy()
            data._rec_training_only = True
            data._rec_frozen_train_only = True
            executor = TrainingExecutor.__new__(TrainingExecutor)
            executor._restrict_rec_training(data)
            original = data.interaction_df.copy(deep=True)
            reference = data._rec_history_reference
            membership = data._rec_partition_state['membership'].copy()
            executor._restrict_rec_training(data)
            pd.testing.assert_frame_equal(original, data.interaction_df)
            np.testing.assert_array_equal(membership, data._rec_partition_state['membership'])
            self.assertIs(reference, data._rec_history_reference)
            data.interaction_df.loc[0, '__split__'] = 'std_test'
            with self.assertRaisesRegex(ValueError, 'only fixed train/val'):
                executor._restrict_rec_training(data)

    def test_repeated_aggregate_joins_keep_unique_columns_and_rows(self):
        main = pd.DataFrame({'SK_ID_CURR': [1, 2], 'SK_ID_PREV_mean_x': [10, 20],
                             'SK_ID_PREV_mean_y': [30, 40]})
        auxiliary = pd.DataFrame({'SK_ID_CURR': [1, 1, 2], 'SK_ID_PREV': [5, 7, 9]})
        op = JoinTable(method='agg', aux_df=auxiliary, key_col='SK_ID_CURR')
        result = main
        for _ in range(5):
            result = op.transform(result)
        self.assertEqual(len(result), len(main))
        self.assertTrue(result.columns.is_unique)
        self.assertEqual(result['SK_ID_PREV_mean_x'].tolist(), [10, 20])
        self.assertEqual(result['SK_ID_PREV_mean'].tolist(), [6, 9])
        self.assertEqual(result['SK_ID_PREV_mean__join5'].tolist(), [6, 9])
        replay = main
        for _ in range(5):
            replay = JoinTable(method='agg', aux_df=auxiliary.copy(), key_col='SK_ID_CURR').transform(replay)
        pd.testing.assert_frame_equal(result, replay)

    def test_brand_sequence_uses_full_training_history_and_fitted_imputation(self):
        from dppbench.dataset import RecData
        from dppbench.operators.feature_engineering.create_sequence import CreateSequence
        data = RecData('unit')
        data.model_cfg = {'feature': {'time_col': 'timestamp', 'target_col': 'rating'}}
        data.col_types = {'user_id': 'categorical', 'item_id': 'categorical', 'item_brand': 'categorical'}
        reference = pd.DataFrame({'user_id': [1, 1, 1], 'item_id': [1, 2, 2],
                                  'timestamp': [1, 2, 2], '__split__': ['train'] * 3})
        data._rec_history_reference = reference.copy()
        data.item_df = pd.DataFrame({'item_id': [1, 2, 3], 'item_brand': ['A', None, 'C']})
        query = pd.DataFrame({'user_id': [1, 1], 'item_id': [2, 3], 'item_brand': [None, 'C'],
                              'timestamp': [2, 3], 'rating': [1, 0], '__split__': ['train', 'val']})
        fill = data._load_op('HandleMV')(cols=['item_brand'], method='constant', fill_value=0)
        processed = data._transform_rec_dag_df(query, fill, 'HandleMV')
        # An intermediate operator must not lose the fitted history transformation.
        processed = data._transform_rec_dag_df(processed, data._load_op('FilterSample')(subset=['rating']), 'FilterSample')
        sequence = CreateSequence(seq_col='cate_id_seq', item_col='item_brand', max_len=20)
        result = data._transform_rec_dag_df(processed, sequence, 'CreateSequence')
        self.assertEqual(result['cate_id_seq'].tolist(), [['A'], ['A', 0, 0]])
        pd.testing.assert_frame_equal(data._rec_history_reference, reference)
        self.assertEqual(data.col_types['cate_id_seq'], 'categorical_list')
        data.item_df = pd.concat([data.item_df, data.item_df.iloc[:1]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, 'unique nonmissing'):
            data._transform_rec_dag_df(processed, sequence, 'CreateSequence')
        data._rec_history_reference.loc[0, '__split__'] = 'val'
        data.item_df = data.item_df.drop_duplicates('item_id')
        with self.assertRaisesRegex(ValueError, 'training events only'):
            data._transform_rec_dag_df(processed, sequence, 'CreateSequence')

    def test_key_join_still_rejects_nonunique_keys(self):
        op = JoinTable(method='key', aux_df=pd.DataFrame({'id': [1, 1], 'x': [2, 3]}), key_col='id')
        with self.assertRaises(pd.errors.MergeError):
            op.transform(pd.DataFrame({'id': [1]}))

    def test_builder_returns_failure_status(self):
        args = SimpleNamespace(gpu_id=-1, data_names='unit', dry_run=False, data_dir=None)
        with patch.object(build_std_test, 'parse_args', return_value=args), \
             patch.object(build_std_test, 'run_for_task', side_effect=ValueError('bad input')), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(build_std_test.main(), 1)
        with patch.object(build_std_test, 'parse_args', return_value=args), \
             patch.object(build_std_test, 'run_for_task', return_value={'std_test_rows': 10}), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(build_std_test.main(), 0)

    def test_readonly_preflight_collects_all_errors(self):
        args = SimpleNamespace(baseline='BAT', gpu_id=-1, data_names='amazon_beauty,kuairec',
                               preflight_only=True, data_dir=None, skip_build=True, quiet=True)
        with patch.object(evaluate_baseline, 'parse_args', return_value=args), \
             patch.object(evaluate_baseline, '_ensure_std_test', side_effect=FileNotFoundError('missing')) as ensure, \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                evaluate_baseline.main()
            self.assertEqual(ensure.call_count, 2)


if __name__ == '__main__':
    unittest.main()
