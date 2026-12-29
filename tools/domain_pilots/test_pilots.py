"""Lightweight checks for time alignment, pairing and score definitions."""
import unittest
import pilot
import evaluate
import numpy as np
from records import camera, flow


class PilotTests(unittest.TestCase):
    def test_onset_indexing_and_misses(self):
        z = np.r_[np.zeros(9, int), 1, 1, 0, 2, 2, 2]
        self.assertEqual(evaluate.first_exit(z), 12)
        self.assertIsNone(evaluate.first_exit(z[:-1]))
        data = dict(hs=np.r_[np.ones(12), np.zeros(3)], cycle=np.arange(1,16), unit=1,
                    split='test', wear=np.linspace(0, 1, 15))
        row = evaluate.onset(data, 12)
        self.assertEqual((row['truth'], row['estimate'], row['delay']), (13,13,0))
        miss = evaluate.onset(data, None)
        self.assertEqual((miss['coverage'], miss['within5']), (0,0))
        self.assertTrue(np.isnan(miss['mae']))

    def test_known_breaks(self):
        t = np.arange(60)
        self.assertEqual(evaluate.one_break(np.c_[t>=24, t>=24], 'step'), 24)
        self.assertEqual(evaluate.one_break(np.c_[t, np.maximum(0,t-24)], 'hinge'), 24)
        self.assertEqual(evaluate.cusum(np.c_[t>=24, t>=24]), 24)
        self.assertIsNone(evaluate.cusum(np.zeros((60, 2))))

    def test_pairing(self):
        a, b = camera(44,0), camera(44,1.2)
        np.testing.assert_array_equal(a['z'], b['z'])
        np.testing.assert_allclose(a['y']-a['clean'], b['y']-b['clean'], atol=1e-14)
        self.assertEqual(np.linalg.matrix_rank(a['clean']), 3)
        self.assertEqual(np.linalg.matrix_rank(b['clean']), 7)

    def test_field_alignment(self):
        data = flow(41, True)
        z = np.zeros(len(data['y']), int)
        stats = evaluate.field_error(data['train'], data['test'], z)
        self.assertAlmostEqual(stats['gain_pct'], 0.)
        x = data['train'][:-2]
        # An incoming transition is indexed at its destination.
        z[1:] = x[:,0] > 0
        self.assertGreater(evaluate.field_error(data['train'], data['test'], z)['gain_pct'], 0.)

    def test_calendar_transfer_does_not_consult_targets(self):
        x = np.r_[np.zeros((12,24)), np.ones((12,24))]
        z = np.repeat([1,0],12)
        np.testing.assert_array_equal(evaluate.transfer(x,z,x[::-1]), z[::-1])
        self.assertEqual(len(set(pilot.variants('bike'))), 23)


if __name__ == '__main__':
    unittest.main()
