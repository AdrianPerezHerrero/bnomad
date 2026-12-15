"""The LDS KL exponent used by structure scores: configuration and arithmetic."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from hdpgpc.config import HDPGPCConfig, InferenceConfig
from hdpgpc.experiments import records
from hdpgpc.inference._scoring import compute_q_elbo


def owner(exponent=1.0, per_dimension=True, terms=(-100.0,)):
    """Minimal scoring state whose outputs contribute the given raw LDS terms."""
    values = iter(terms * 4)
    return SimpleNamespace(
        verbose=False, hard_assignments=True, static_factor=1, dynamic_factor=1,
        hmm_switch=False, n_outputs=len(terms), birth_lds_kl_per_dimension=per_dimension,
        birth_lds_kl_exponent=exponent, hdp=SimpleNamespace(iid_linear_elbo=lambda resp: 0.0),
        full_LDS_elbo=lambda models, counts, one_sample=False: torch.tensor(next(values)),
        x_basis_ini=torch.arange(90))


def score(state, models, birth_score=True):
    resp, pair, zeros = torch.ones(2, 1), torch.ones(2, 1, 1), torch.zeros(2, 1)
    _, total, parts = compute_q_elbo(state, resp, pair, zeros, zeros, models, 1,
                                     return_components=True, birth_score=birth_score)
    return float(total), float(parts['lds_raw'])


class ExponentConfiguration(unittest.TestCase):
    def test_default_is_the_per_dimension_score_and_is_not_serialized(self):
        self.assertEqual(InferenceConfig().birth_lds_kl_exponent, 1.0)
        self.assertNotIn('birth_lds_kl_exponent', HDPGPCConfig().to_dict()['inference'])

    def test_other_exponents_round_trip(self):
        config = replace(HDPGPCConfig(), inference=InferenceConfig(birth_lds_kl_exponent=0.5))
        restored = HDPGPCConfig.from_yaml(config.to_yaml())
        self.assertEqual(restored.inference.birth_lds_kl_exponent, 0.5)
        self.assertEqual(restored, config)

    def test_invalid_exponents_are_rejected(self):
        for value in (-0.5, float('nan'), float('inf'), True, '0.5'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'finite number'):
                replace(HDPGPCConfig(), inference=InferenceConfig(birth_lds_kl_exponent=value)).validate()

    def test_an_exponent_requires_the_tempered_score(self):
        inference = InferenceConfig(birth_lds_kl_per_dimension=False, birth_lds_kl_exponent=0.5)
        with self.assertRaisesRegex(ValueError, 'requires birth_lds_kl_per_dimension'):
            replace(HDPGPCConfig(), inference=inference).validate()
        replace(HDPGPCConfig(), inference=InferenceConfig(birth_lds_kl_per_dimension=False)).validate()

    def test_experiment_cli_passes_the_exponent(self):
        grid = np.arange(5.0)[:, None]
        args = records.build_parser().parse_args(['--birth-lds-kl-exponent', '0.5'])
        self.assertEqual(records.make_config(grid, args).inference.birth_lds_kl_exponent, 0.5)
        default = records.make_config(grid, records.build_parser().parse_args([]))
        self.assertEqual(default.inference.birth_lds_kl_exponent, 1.0)


class ExponentArithmetic(unittest.TestCase):
    models = [[SimpleNamespace(A=[torch.eye(4)])]]

    def test_divisor_is_state_dimension_to_the_exponent(self):
        for exponent, expected in ((1.0, -25.0), (0.5, -50.0), (0.0, -100.0)):
            with self.subTest(exponent=exponent):
                self.assertEqual(score(owner(exponent), self.models), (expected, -100.0))

    def test_reported_elbo_and_disabled_score_stay_raw(self):
        self.assertEqual(score(owner(0.5), self.models, birth_score=False), (-100.0, -100.0))
        self.assertEqual(score(owner(per_dimension=False), self.models), (-100.0, -100.0))

    def test_outputs_with_different_dimensions_use_their_own_divisor(self):
        models = [[SimpleNamespace(A=[torch.eye(4)])], [SimpleNamespace(A=[torch.eye(16)])]]
        total, raw = score(owner(0.5, terms=(-100.0, -40.0)), models)
        self.assertEqual((total, raw), (-100.0 / 2 - 40.0 / 4, -140.0))

    def test_outputs_sharing_a_dimension_divide_their_sum_once(self):
        models = [[SimpleNamespace(A=[torch.eye(4)])], [SimpleNamespace(A=[torch.eye(4)])], []]
        self.assertEqual(score(owner(1.0, terms=(-100.0, -40.0, 0.0)), models), (-35.0, -140.0))

    def test_old_state_without_the_attribute_keeps_the_per_dimension_score(self):
        state = owner()
        del state.birth_lds_kl_exponent
        self.assertEqual(score(state, self.models), (-25.0, -100.0))


if __name__ == '__main__':
    unittest.main()
