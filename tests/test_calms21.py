import unittest

import numpy as np

from hdpgpc.datasets.calms21 import CalMS21Frames
from hdpgpc.experiments.calms21 import _partition_metrics


class CalMS21MetricsTests(unittest.TestCase):
    def test_boundary_scores_keep_bouts_between_sampled_frames(self):
        annotations = np.full(19, 'other', dtype='U13')
        annotations[2:4] = 'attack'
        annotations[12:] = 'mount'
        frames = CalMS21Frames(np.zeros((4, 2, 2)), np.arange(0, 19, 6), annotations, 30., 'test')
        np.testing.assert_array_equal(frames.annotations, ['other', 'other', 'mount', 'mount'])
        metrics = _partition_metrics(frames, [0, 0, 1, 1])
        self.assertEqual(metrics['reference_boundaries'], 3)
        self.assertEqual(metrics['inferred_segments'], 2)
        self.assertEqual(metrics['boundary_f1_at_0.25s'], .5)

    def test_boundary_matches_are_one_to_one(self):
        annotations = np.array(['other'] * 5 + ['attack'] * 2 + ['other'] * 6)
        frames = CalMS21Frames(np.zeros((3, 2, 2)), np.arange(0, 13, 6), annotations, 30., 'test')
        metrics = _partition_metrics(frames, [0, 1, 1])
        self.assertEqual(metrics['boundary_matches_at_0.25s'], 1)
        self.assertAlmostEqual(metrics['boundary_f1_at_0.25s'], 2 / 3)
