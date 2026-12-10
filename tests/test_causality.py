"""Protect the causal boundary and split isolation, using only unittest.

Run from the repository root:
    python -m unittest discover -s tests -v
"""
import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from prepare import raw_features, schema_from_train, rolling_mean, fit_scaler, apply_scaler


def history(sid='A'):
    return pd.DataFrame({
        'sequence_id': [sid] * 5,
        'event_index': [0, 1, 2, 3, 4],
        'timestamp': [1., 2., 4., 8., 12.],
        'event_type': ['E0', 'E1', 'E0', 'E1', 'E0'],
        'subsystem': ['Power', 'Cooling', 'Power', 'Cooling', 'Power'],
        'shift_code': [0, 1, 0, 1, 0],
        'operator_group': ['G1'] * 5,
        'device_family': ['F1'] * 5,
        'firmware_channel': ['FW1'] * 5,
        'severity': [0, 1, 2, 1, 0],
        'sensor': [2., np.nan, 6., 10., 14.],
    })


class FeatureCausalityTests(unittest.TestCase):
    def setUp(self):
        self.frame = history()
        self.schema = schema_from_train(self.frame)

    def test_future_perturbation_leaves_prior_features_unchanged(self):
        original = raw_features(self.frame, self.schema)[0][0]
        changed = self.frame.copy()
        changed.loc[3:, 'sensor'] = [-1e6, 1e6]
        changed.loc[3:, 'severity'] = [20, 30]
        changed.loc[3:, 'event_type'] = ['E0', 'E1']
        changed.loc[3:, 'subsystem'] = ['Power', 'Power']
        changed.loc[3:, 'timestamp'] = [200., 900.]
        perturbed = raw_features(changed, self.schema)[0][0]
        np.testing.assert_allclose(original[:3], perturbed[:3], rtol=0, atol=0, equal_nan=True)
        self.assertFalse(np.allclose(original[3:], perturbed[3:], equal_nan=True))

    def test_appending_future_rows_preserves_prefix_features(self):
        prefix = raw_features(self.frame.iloc[:3].copy(), self.schema)[0][0]
        full = raw_features(self.frame, self.schema)[0][0]
        np.testing.assert_allclose(prefix, full[:3], rtol=0, atol=0, equal_nan=True)

    def test_other_system_never_enters_history_features(self):
        alone = raw_features(self.frame, self.schema)
        other = history('B')
        other['sensor'] = 1e9
        other['timestamp'] = [30., 40., 50., 60., 70.]
        # Interleave and shuffle physical rows to exercise grouping and sorting.
        combined = pd.concat([other, self.frame], ignore_index=True).sample(frac=1, random_state=7)
        arrays, events, ids, names, groups = raw_features(combined, self.schema)
        np.testing.assert_allclose(alone[0][0], arrays[ids.index('A')], rtol=0, atol=0, equal_nan=True)
        np.testing.assert_array_equal(alone[1][0], events[ids.index('A')])
        self.assertEqual(alone[3], names)
        self.assertEqual(alone[4], groups)
        sensor_mean = names.index('mean8_sensor')
        self.assertEqual(arrays[ids.index('B')][0, sensor_mean], 1e9)

    def test_known_trailing_nan_aware_mean(self):
        got = rolling_mean(np.array([2., np.nan, 6., 10., 14.]), 3)[:, 0]
        np.testing.assert_allclose(got, [2., 2., 4., 8., 10.], rtol=0, atol=0)
        all_missing = rolling_mean(np.array([np.nan, np.nan, 4.]), 2)[:, 0]
        self.assertTrue(np.isnan(all_missing[:2]).all())
        self.assertEqual(all_missing[2], 4.)

    def test_record_features_use_only_observed_current_and_past_values(self):
        arrays, _, _, names, _ = raw_features(self.frame, self.schema)
        x = arrays[0]
        np.testing.assert_allclose(x[:, names.index('mean8_sensor')], [2., 2., 4., 6., 8.])
        np.testing.assert_allclose(x[:, names.index('log_gap')], np.log1p([1., 1., 2., 4., 4.]))
        np.testing.assert_allclose(x[:, names.index('freq8_E0')], [1., .5, 2/3, .5, .6], rtol=1e-6)

    def test_duplicate_index_and_backward_time_are_rejected(self):
        duplicate = self.frame.copy()
        duplicate.loc[2, 'event_index'] = 1
        with self.assertRaisesRegex(ValueError, 'Duplicate event index'):
            raw_features(duplicate, self.schema)
        backward = self.frame.copy()
        backward.loc[2, 'timestamp'] = 0
        with self.assertRaisesRegex(ValueError, 'Time goes backwards'):
            raw_features(backward, self.schema)


class ScalerIsolationTests(unittest.TestCase):
    def test_fit_uses_only_supplied_training_systems(self):
        train = np.array([[1., 1.], [0., np.nan], [1., 3.], [0., 999.]], dtype=np.float32)
        validation = np.array([[1., 100.], [0., 200.], [1., 300.]], dtype=np.float32)
        groups = {'event': [0], 'context': [], 'sensor': [1]}
        got = fit_scaler([train, validation], [0], groups)
        changed_validation = validation.copy()
        changed_validation[:, 1] = -1e7
        again = fit_scaler([train, changed_validation], [0], groups)
        for key in got:
            np.testing.assert_array_equal(got[key], again[key])
        # Only [1, NaN, 3] are training predictors. The unlabeled last row is excluded.
        self.assertAlmostEqual(float(got['median'][1]), 2.)
        self.assertAlmostEqual(float(got['mean'][1]), 2.)
        self.assertAlmostEqual(float(got['std'][1]), np.sqrt(2/3), places=6)
        self.assertEqual(got['mean'][0], 0.)
        self.assertEqual(got['std'][0], 1.)

    def test_transform_reuses_training_statistics_and_handles_missing_values(self):
        train = np.array([[1., 1.], [0., 3.], [1., 1000.]], dtype=np.float32)
        groups = {'event': [0], 'context': [], 'sensor': [1]}
        scaler = fit_scaler([train], [0], groups)
        query = np.array([[0., np.nan], [1., 5.]], dtype=np.float32)
        got = apply_scaler([query], scaler)[0]
        np.testing.assert_allclose(got, [[0., 0.], [1., 3.]], rtol=0, atol=0)
        self.assertTrue(np.isfinite(got).all())


class DeepModelCausalityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from deep import seed_everything
        cls.torch = torch
        seed_everything(2210, threads=1)

    def test_future_inputs_cannot_change_past_logits(self):
        from deep import SequenceModel
        torch = self.torch
        for architecture in ('gru', 'tcn'):
            with self.subTest(architecture=architecture):
                model = SequenceModel(6, 4, architecture=architecture, hidden=8).eval()
                observed = torch.randn(2, 30, 6)
                changed = observed.clone()
                changed[:, 13:] = 30 * torch.randn_like(changed[:, 13:])
                with torch.inference_mode():
                    before = model(observed)
                    after = model(changed)
                torch.testing.assert_close(before[:, :13], after[:, :13], rtol=1e-6, atol=1e-6)
                self.assertFalse(torch.allclose(before[:, 13:], after[:, 13:]))

    def test_batch_padding_and_hidden_future_do_not_change_prefix_prediction(self):
        from deep import SequenceModel, predict_prob
        rng = np.random.default_rng(42)
        sequences = [rng.normal(size=(8, 6)).astype(np.float32),
                     rng.normal(size=(21, 6)).astype(np.float32)]
        for architecture in ('gru', 'tcn'):
            with self.subTest(architecture=architecture):
                model = SequenceModel(6, 4, architecture=architecture, hidden=8).eval()
                batched = predict_prob(model, sequences, prefix_lengths=[5, 17], batch_size=2)
                separate = np.concatenate([predict_prob(model, [sequences[0][:5]]),
                                           predict_prob(model, [sequences[1][:17]])])
                np.testing.assert_allclose(batched, separate, rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(batched.sum(axis=1), 1., rtol=1e-6, atol=1e-6)
                self.assertTrue((batched >= 0).all())

    def test_next_event_batch_has_local_shift_and_ignored_padding(self):
        from deep import _batch
        xs = [np.array([[10., 1.], [20., 2.], [999., 99.]], dtype=np.float32),
              np.array([[30., 3.], [40., 4.], [50., 5.], [888., 88.]], dtype=np.float32)]
        events = [np.array([0, 1, 2]), np.array([3, 2, 1, 0])]
        x, y = _batch(xs, events, [0, 1])
        np.testing.assert_array_equal(y.numpy(), [[1, 2, -100], [2, 1, 0]])
        np.testing.assert_array_equal(x.numpy()[0], [[10., 1.], [20., 2.], [0., 0.]])
        np.testing.assert_array_equal(x.numpy()[1], [[30., 3.], [40., 4.], [50., 5.]])


if __name__ == '__main__':
    unittest.main()
