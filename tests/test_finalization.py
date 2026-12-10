"""Checks for final-evaluation sequencing, identity alignment, and analysis bins."""
from contextlib import contextmanager, redirect_stdout
import json
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import finalize
from classical import aligned_probabilities


@contextmanager
def working_directory(path):
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class FinalEvaluationTests(unittest.TestCase):
    def test_incomplete_experiments_cannot_freeze(self):
        with TemporaryDirectory() as td, working_directory(td):
            with patch.object(finalize, 'get_records', return_value=[{'name':'gru_h32','val_log_loss':1.0}]):
                with self.assertRaisesRegex(RuntimeError, 'Missing completed experiments'):
                    finalize.freeze()
            self.assertFalse(Path('results/final/selection_lock.json').exists())

    def test_existing_test_result_stops_before_any_new_reads_or_selection(self):
        with TemporaryDirectory() as td, working_directory(td):
            Path('results/final').mkdir(parents=True)
            Path('results/final/test_metrics.json').write_text('{}')
            with patch.object(finalize, 'freeze') as freeze, patch.object(finalize.pd, 'read_csv') as read:
                with self.assertRaisesRegex(RuntimeError, 'already exists'):
                    finalize.run()
                freeze.assert_not_called()
                read.assert_not_called()

    def test_label_read_marker_stops_retry_before_refit(self):
        with TemporaryDirectory() as td, working_directory(td):
            Path('results/final').mkdir(parents=True)
            Path('results/final/test_evaluation_started.json').write_text('{}')
            with patch.object(finalize, 'freeze') as freeze, patch.object(finalize.pd, 'read_csv') as read:
                with self.assertRaisesRegex(RuntimeError, 'already began'):
                    finalize.run()
                freeze.assert_not_called()
                read.assert_not_called()

    def test_selection_lock_is_immutable_and_excludes_unsupported_baseline_refits(self):
        names = ['gru_h32','gru_h64','tcn_h32','tcn_h64','gru_event_only',
                 'hgb_no_history','hgb_no_sensor','hgb_no_time','logistic_c0p1','logistic_c1p0']
        records = [{'name':name, 'family':name.split('_')[0], 'val_log_loss':1.,
                    'kind':'classical' if name.startswith(('hgb','logistic')) else 'deep'} for name in names]
        records.append({'name':'uniform','family':'uniform','val_log_loss':0.,'kind':'classical'})
        records[6]['val_log_loss'] = .5
        with TemporaryDirectory() as td, working_directory(td):
            with patch.object(finalize, 'get_records', return_value=records), redirect_stdout(io.StringIO()):
                first = finalize.freeze()
                self.assertEqual(first['selected']['name'], 'hgb_no_sensor')
                lock_path = Path('results/final/selection_lock.json')
                content = lock_path.read_bytes()
                second = finalize.freeze()
                self.assertEqual(first, second)
                self.assertEqual(content, lock_path.read_bytes())
                records[6]['val_log_loss'] = .4
                with self.assertRaisesRegex(RuntimeError, 'changed after selection'):
                    finalize.freeze()
                self.assertEqual(content, lock_path.read_bytes())

    def test_classical_probability_columns_follow_canonical_class_order(self):
        class DummyModel:
            classes_ = np.array([2, 0])
            def predict_proba(self, x):
                return np.array([[.7, .3], [.2, .8]])
        p = aligned_probabilities(DummyModel(), np.zeros((2, 1)), n_classes=3)
        np.testing.assert_allclose(p, [[.3, 0, .7], [.8, 0, .2]])

    def test_predictions_are_written_before_labels_and_labels_align_by_id(self):
        import deep
        record = {'name':'gru_h32', 'kind':'deep', 'config':{}, 'best_epoch':1}
        x = [np.zeros((3,2), dtype=np.float32), np.ones((4,2), dtype=np.float32)]
        bundle = {'schema':{}, 'scaler':{}, 'feature_names':['f0','f1'], 'groups':{},
                  'classes':['A','B'], 'X':x, 'events':[np.array([0,1,0]),np.array([1,0,1,0])],
                  'ids':['TR-A','TR-B']}
        probability = np.array([[.9,.1],[.2,.8]])
        actual_read_csv = pd.read_csv
        order = []
        def read_csv(path):
            if Path(path).name == 'eventflow_test.csv':
                order.append('test_prefix')
                return pd.DataFrame({'unused':[1]})
            if Path(path).name == 'eventflow_test_labels.csv':
                pred_path = Path('results/final/test_predictions.csv')
                self.assertTrue(pred_path.exists(), 'Labels opened before saved predictions')
                self.assertTrue(Path('results/final/test_evaluation_started.json').exists())
                saved = actual_read_csv(pred_path)
                self.assertEqual(saved.columns.tolist(), ['sequence_id','A','B'])
                self.assertEqual(saved.sequence_id.tolist(), ['TE-A','TE-B'])
                np.testing.assert_allclose(saved[['A','B']].values, probability)
                order.append('labels')
                return pd.DataFrame({'sequence_id':['TE-B','TE-A'], 'next_event':['B','A']})
            raise AssertionError(f'Unexpected input read: {path}')
        with TemporaryDirectory() as td, working_directory(td):
            with patch.object(finalize, 'freeze', return_value={'selected':record}), \
                 patch.object(finalize.joblib, 'load', return_value=bundle), \
                 patch.object(finalize.joblib, 'dump'), \
                 patch.object(finalize, 'raw_features', return_value=(x, bundle['events'], ['TE-A','TE-B'], ['f0','f1'],{})), \
                 patch.object(finalize, 'apply_scaler', side_effect=lambda values, _: values), \
                 patch.object(finalize.pd, 'read_csv', side_effect=read_csv), \
                 patch.object(finalize, 'sha256', side_effect=lambda p: 'sha-'+Path(p).name), \
                 patch.object(deep, 'refit', return_value=object()), \
                 patch.object(deep, 'predict_prob', return_value=probability):
                with redirect_stdout(io.StringIO()):
                    finalize.run()
            self.assertEqual(order, ['test_prefix','labels'])
            metrics = json.loads(Path('results/final/test_metrics.json').read_text())
            self.assertAlmostEqual(metrics['log_loss'], float(-np.log([.9,.8]).mean()))
            self.assertEqual(metrics['accuracy'], 1.)
            self.assertEqual(metrics['test_count'], 2)
            self.assertEqual(metrics['prediction_sha256_before_labels'], 'sha-test_predictions.csv')
            saved = np.load('results/final/test_evaluation.npz')
            np.testing.assert_array_equal(saved['targets'], [0,1])


class AnalysisTests(unittest.TestCase):
    def test_boundary_confidences_belong_to_exactly_one_calibration_bin(self):
        import analyze
        y = np.array([0,0,1,1])
        p = np.array([[.5,.5],[.8,.2],[.2,.8],[.1,.9]])
        with TemporaryDirectory() as td:
            out = Path(td)/'analysis'; out.mkdir()
            figs = Path(td)/'figures'; figs.mkdir()
            with patch.object(analyze,'OUT',out), patch.object(analyze,'FIG',figs):
                summary = analyze.error_tables(y,p,['a','b','c','d'],['A','B'],'check')
            bins = pd.read_csv(out/'check_calibration.csv')
            self.assertEqual(int(bins.n.sum()), len(y))
            # All predictions are correct, so ECE is the mean confidence gap.
            self.assertAlmostEqual(summary['ece10'], float(np.mean(1-p.max(axis=1))))


if __name__ == '__main__':
    unittest.main()
