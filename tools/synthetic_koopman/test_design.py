"""Small checks for the design and evaluation, run with unittest from this folder."""
import unittest
from contextlib import redirect_stderr
from io import StringIO

import run
import run_windows as moving
import numpy as np
from probes import measurements
from score import aligned_mse, brief_score, gate_score, segmentation


class DesignTests(unittest.TestCase):
    def test_matched_gate_and_sensors(self):
        base = run.recording('linear', 20, 600)
        for name in ('yoked', 'twist', 'yoked_twist', 'cubic', 'log', 'noisy', 'yoked_noisy'):
            other = run.recording(name, 20, 600)
            np.testing.assert_array_equal(base['z'], other['z'])
            np.testing.assert_array_equal(base['x'][:, :2], other['x'][:, :2])
            np.testing.assert_allclose(base['y']-base['clean'], other['y']-other['clean'], atol=1e-12)

    def test_schedules(self):
        for left, right in [('constant', 'restart'), ('constant', 'resume'),
                            ('constant3', 'destination'), ('gradual0', 'gradual20'),
                            ('brief3', 'brief3_twist')]:
            a, b = [run.recording(name, 22, 600) for name in (left, right)]
            np.testing.assert_array_equal(a['switch'], b['switch'])

    def test_curvature_control(self):
        for name in ('linear', 'cubic', 'log', 'twist'):
            d = run.recording(name, 22, 600)
            y, clean = measurements(d, d['basis'], False)
            np.testing.assert_allclose(y, d['y'], atol=1e-12)
            self.assertEqual(np.linalg.matrix_rank(clean), 3)
        d = run.recording('linear', 22, 600)
        y, clean = measurements(d, d['basis'], True)
        np.testing.assert_allclose(y-clean, d['y']-d['clean'], atol=1e-12)
        self.assertEqual(np.linalg.matrix_rank(clean), 5)

    def test_one_to_one_and_rare_bouts(self):
        truth = np.repeat([0, 1, 0], [30, 5, 25])
        single = np.repeat([1, 0], [32, 28])
        self.assertAlmostEqual(segmentation(truth, single)['f1_3'], 2/3)
        self.assertEqual(brief_score(truth, single)['brief_hits'], 0)
        self.assertEqual(brief_score(truth, 1-truth)['brief_hits'], 1)
        self.assertTrue(np.isnan(segmentation(truth*0, truth*0)['f1_3']))

    def test_exit_score_uses_source_frame_and_row(self):
        z = np.array([0, 0, 1, 1])
        arrays = dict(labels=z, redraw=np.array([[.2, 1.], [1., 0.], [0., .4]]),
                      theta=np.array([[1., 1., .1], [1., 3., .1], [1., 1., .1]]))
        score = gate_score(arrays, {'case': 'constant'}, z)
        self.assertAlmostEqual(score['exit_brier'], (.1**2+.5**2+.1**2)/3)
        self.assertEqual(score['exit_ap'], 1.)

    def test_alignment_is_fit_on_first_half(self):
        x = np.random.default_rng(42).normal(size=(80, 3))
        y = 2*x + 7
        y[40:, 2] += 3
        score = aligned_mse(x, y, np.array([5, 50]))
        self.assertAlmostEqual(score['driver_mse'], 9.)
        self.assertAlmostEqual(score['exit_mse'], 9.)


class MovingWindowTests(unittest.TestCase):
    def test_chronological_order_and_matched_frames(self):
        y = np.arange(60).reshape(20, 3)
        for alignment, first in [('trailing', 4), ('centered', 2)]:
            anchors = moving.anchor_frames(len(y), 5, alignment, 2)
            np.testing.assert_array_equal(anchors, np.arange(first, first+16, 2))
            np.testing.assert_array_equal(moving.windows(y, anchors, 1, alignment), y[anchors])
            for width in (3, 5):
                samples = moving.windows(y, anchors, width, alignment)
                self.assertEqual(samples.shape, (8, width*3))
                for i, t in enumerate(anchors):
                    start = t-width+1 if alignment == 'trailing' else t-width//2
                    np.testing.assert_array_equal(samples[i], y[start:start+width].ravel())

    def test_trailing_has_no_future_values(self):
        y = np.arange(36).reshape(12, 3)
        baseline = moving.windows(y, np.array([4]), 5, 'trailing')
        y[5:] = -1
        np.testing.assert_array_equal(moving.windows(y, np.array([4]), 5, 'trailing'), baseline)

    def test_stride_counts_unsampled_bouts_and_uses_frame_tolerance(self):
        args = moving.parse(['--windows', '1', '5', '--stride', '5', '--frames', '104'])
        anchors = moving.anchor_frames(104, 5, 'trailing', 5)
        data = run.recording('linear', 20, 104)
        data['z'][:] = 0
        data['z'][15:17] = 1  # Two switches entirely between two observations.
        data['z'][30:] = 1    # First seen at frame 34, outside the three-frame tolerance.
        data['z'][54:] = 0
        y = moving.windows(data['y'], anchors, 5, 'trailing')
        x = data['x'][anchors]
        arrays = dict(labels=data['z'][anchors], anchors=anchors, latent=x, codes=x, recon=y)
        row = moving.evaluate(data, arrays, 5, args, 'linear')
        self.assertEqual(row['ari'], 1.)
        self.assertEqual((row['true_switches'], row['switches']), (4, 2))
        self.assertAlmostEqual(row['f1_3'], 2/6)
        self.assertEqual(row['anchor_r2'], 1.)
        self.assertGreater(row['mixed_fraction'], 0)
        self.assertNotIn('exit_ap', row)

    def test_centered_reconstruction_and_exit_alignment(self):
        args = moving.parse(['--windows', '1', '5', '--alignment', 'centered', '--frames', '600'])
        data = run.recording('linear', 20, 600)
        anchors = moving.anchor_frames(600, 5, 'centered', 1)
        x = data['x'][anchors]
        labels = data['z'][anchors]
        redraw = np.repeat((np.diff(labels) != 0)[:, None], 2, axis=1)
        arrays = dict(labels=labels, anchors=anchors, latent=x, codes=x,
                      recon=moving.windows(data['y'], anchors, 5, 'centered'),
                      redraw=redraw, theta=np.ones((2, 2)))
        row = moving.evaluate(data, arrays, 5, args, 'linear')
        for key in ('anchor_r2', 'ari', 'exit_ap', 'f1_0'):
            self.assertAlmostEqual(row[key], 1.)

    def test_window_validation_and_groups(self):
        with redirect_stderr(StringIO()):
            for bad in (['--windows', '4', '--alignment', 'centered'], ['--stride', '0'],
                        ['--windows', '0'], ['--windows', '600'], ['--hard', '--arms', 'adaptive-tempered']):
                with self.assertRaises(SystemExit):
                    moving.parse(bad)
        self.assertEqual(set(moving.jobs(moving.parse(['--groups', 'core']))), set(run.design('core')))
        self.assertFalse(any(j.arm in run.SEARCH for j in moving.jobs(
            moving.parse(['--groups', 'core', '--hard']))))


if __name__ == '__main__':
    unittest.main()
