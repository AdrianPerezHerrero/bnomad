import unittest
from dataclasses import replace

import numpy as np
import torch

from hdpgpc.emissions import AffineGaussianObservation
from hdpgpc.experiments.calms21 import build_parser
from hdpgpc.experiments._image_sequences import make_config


class ClusterClockJumpTests(unittest.TestCase):
    def fit_bouts(self, clock, late, *, constant_input=False, lds_update=None):
        args = build_parser().parse_args(['--dynamics-clock', clock])
        args.constant_input = constant_input
        grid = np.arange(2., dtype=float)[:, None]
        decoder = AffineGaussianObservation(np.ones((2, 1)), .05*np.eye(2), grid, np.zeros(2), np.eye(1))
        config = make_config(grid, args, decoder)
        if lds_update is not None:
            config = replace(config, dynamics=replace(config.dynamics, lds_update=lds_update),
                             inference=replace(config.inference, offline_strategy='legacy'))
        emission = config.build_model().gpmodels[0][0]
        prior_degrees = emission.internal_params.n0
        values = torch.tensor([.2, .25, 0., 0., late, late+.2], dtype=torch.float64)
        values = values[:, None, None].expand(-1, 2, 1).contiguous()
        grids = torch.as_tensor(grid).expand(6, -1, -1)
        weights = values.new_tensor([1, 1, 0, 0, 1, 1])
        scores = emission.full_pass_weighted(grids, values, weights)
        self.assertTrue(all(torch.isfinite(score).all() for score in scores))
        return emission, emission.internal_params.n0 - prior_degrees

    def test_only_adjacent_pairs_inform_transition_posterior(self):
        # Batch and sequential updates agree: a bout start has no A/Gamma transition.
        for lds_update in (None, 'conjugate_sequential'):
            for constant_input in (False, True):
                with self.subTest(lds_update=lds_update, constant_input=constant_input):
                    options = dict(constant_input=constant_input, lds_update=lds_update)
                    first, mass = self.fit_bouts('cluster-clock-jump', 2., **options)
                    second, _ = self.fit_bouts('cluster-clock-jump', -2., **options)
                    legacy, legacy_mass = self.fit_bouts('cluster-clock', 2., **options)
                    self.check_bouts(first, second, legacy, mass, legacy_mass)

    def check_bouts(self, first, second, legacy, mass, legacy_mass):
        self.assertEqual(first.indexes, [0, 1, 4, 5])
        self.assertEqual(legacy.indexes, first.indexes)
        self.assertEqual(mass, 2.)
        self.assertEqual(legacy_mass, 3.)
        torch.testing.assert_close(torch.stack(first.f_star_sm[1:3]), torch.stack(second.f_star_sm[1:3]))
        torch.testing.assert_close(torch.stack(first.cov_f_sm[1:3]), torch.stack(second.cov_f_sm[1:3]))
