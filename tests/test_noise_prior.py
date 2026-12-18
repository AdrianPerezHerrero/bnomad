"""The 'd0' noise prior base: configuration, the increment estimator, and its use by HDPGPC.fit."""
from dataclasses import replace
import unittest

import numpy as np
from sklearn.gaussian_process.kernels import RBF

from hdpgpc import HDPGPC
from hdpgpc.config import (AlignmentConfig, DynamicsConfig, GPEmissionConfig, HDPConfig, HDPGPCConfig,
                           InferenceConfig, MatrixPolicyConfig, NoisePolicyConfig, NoisePriorConfig,
                           NumericalConfig, with_fixed_observation_model)
from hdpgpc.emissions._fixed_observation import AffineGaussianObservation
from hdpgpc.model_selection._noise_base import increment_moments, noise_bases, psd_floor

RNG_C = np.random.default_rng(3).normal(size=(5, 2))


def switching_walk(n=400, seed=0, gamma=(0.04, 0.01), r=0.002):
    """Two regimes far apart; inside each, a random walk with process covariance diag(gamma)."""
    rng = np.random.default_rng(seed)
    labels = (np.arange(n) // 50) % 2
    x, rows = np.zeros(2), []
    for t, k in enumerate(labels):
        if t and k != labels[t - 1]:
            x = np.array([8.0, -8.0]) * (1 if k else 0)
        x = x + rng.normal(0, np.sqrt(gamma))
        rows.append(x.copy())
    codes = np.asarray(rows) + rng.normal(0, np.sqrt(r), (n, 2))
    return codes @ RNG_C.T + rng.normal(0, 0.01, (n, 5)), labels


def recipe(base='given', sigma=1.0, gamma=1.0, schedule='offline'):
    decoder = AffineGaussianObservation(RNG_C, np.eye(5) * 0.05, np.arange(5.)[:, None], np.zeros(5), np.eye(2))
    config = HDPGPCConfig(
        x_basis=np.array([[0.]]), verbose=False,
        emission=GPEmissionConfig(kernels=[RBF()], fit_gp=False, ini_sigma=0.05),
        dynamics=DynamicsConfig(ini_gamma=0.1, annealing=False, bayesian_params=True, lds_update='conjugate_batch'),
        hdp=HDPConfig(max_models=4), alignment=AlignmentConfig(policy='none'),
        inference=InferenceConfig(schedule=schedule, it_limit=2 if schedule == 'offline' else None,
                                  n_explore_steps=1),
        numerics=NumericalConfig(seed=7, num_threads=1, dtype='float64'))
    config = with_fixed_observation_model(config, decoder, sigma_policy=NoisePolicyConfig(mode='cluster'))
    return replace(config, noise_prior=NoisePriorConfig(base=base, sigma=sigma, gamma=gamma))


class Configuration(unittest.TestCase):
    def test_default_is_given_and_is_not_serialized(self):
        self.assertEqual(HDPGPCConfig().noise_prior, NoisePriorConfig())
        self.assertNotIn('noise_prior', HDPGPCConfig().to_dict())
        self.assertNotIn('noise_prior', recipe().to_dict())

    def test_d0_round_trips_and_old_recipes_read_as_given(self):
        config = recipe('d0', 0.1, 10.0)
        restored = HDPGPCConfig.from_yaml(config.to_yaml())
        self.assertEqual(restored.noise_prior, NoisePriorConfig(base='d0', sigma=0.1, gamma=10.0))
        raw = config.to_dict()
        raw.pop('noise_prior')
        self.assertEqual(HDPGPCConfig.from_dict(raw).noise_prior.base, 'given')

    def test_invalid_settings_are_rejected(self):
        for prior in (NoisePriorConfig(base='identity'), NoisePriorConfig(sigma=0.0),
                      NoisePriorConfig(gamma=float('nan')), NoisePriorConfig(trim=1.0),
                      NoisePriorConfig(floor=1.0), NoisePriorConfig(max_components=0),
                      NoisePriorConfig(sigma=True)):
            with self.subTest(prior=prior), self.assertRaises(ValueError):
                replace(recipe(), noise_prior=prior)

    def test_d0_needs_a_dynamic_lds_with_explicit_policies(self):
        static_A = replace(recipe().dynamics, A_policy=MatrixPolicyConfig(mode='fixed', value=np.zeros((2, 2))))
        with self.assertRaisesRegex(ValueError, 'dynamic LDS'):
            replace(recipe(), dynamics=static_A, noise_prior=NoisePriorConfig(base='d0'))
        with self.assertRaisesRegex(ValueError, 'explicit observation policies'):
            replace(HDPGPCConfig(), noise_prior=NoisePriorConfig(base='d0'))


class Estimator(unittest.TestCase):
    def test_random_walk_gives_its_process_covariance(self):
        rng = np.random.default_rng(1)
        gamma, r = np.diag([0.04, 0.01]), 0.002
        x = np.cumsum(rng.multivariate_normal(np.zeros(2), gamma, 20000), axis=0)
        codes = x + rng.normal(0, np.sqrt(r), x.shape)
        D0, D1, kept = increment_moments(codes, np.zeros(len(codes), int), trim=16.0)
        np.testing.assert_allclose(D0 + 2 * D1, gamma, atol=0.004)
        np.testing.assert_allclose(-D1, r * np.eye(2), atol=0.002)
        self.assertGreater(kept, 19000)

    def test_trimming_drops_regime_jumps(self):
        codes = np.concatenate([np.zeros((50, 1)), np.full((50, 1), 100.0)]) + np.arange(100)[:, None] * 0.01
        D0, _, kept = increment_moments(codes, np.zeros(100, int), trim=16.0)
        self.assertEqual(kept, 98)
        np.testing.assert_allclose(D0, [[1e-4]])

    def test_floor_raises_only_small_eigenvalues(self):
        floored, raised = psd_floor(np.diag([1.0, -0.5]), 0.1)
        np.testing.assert_allclose(floored, np.diag([1.0, 0.1]))
        self.assertEqual(raised, 1)

    def test_bases_from_switching_data(self):
        values, _ = switching_walk()
        bases, info = noise_bases(recipe('d0'), values[:, :, None])
        self.assertGreaterEqual(info['regimes'], 2)  # BIC may split a drifting walk further; that is harmless
        # Gamma_hat approximates the process covariance of the walk (in the C^+ coordinates).
        np.testing.assert_allclose(np.diag(bases['Gamma']), [0.04, 0.01], rtol=0.35)
        S = bases['Sigma']
        self.assertEqual(S.shape, (5, 5))
        self.assertGreater(np.linalg.eigvalsh(S).min(), 0)
        self.assertGreater(info['out_of_span_variance'], 0)


class FitIntegration(unittest.TestCase):
    def test_fit_installs_the_scaled_bases(self):
        values, _ = switching_walk(n=200)
        model = HDPGPC(recipe('d0', sigma=0.1, gamma=10.0)).fit(values[:, :, None])
        prior = model.noise_prior_
        bases, _ = noise_bases(recipe('d0'), values[:, :, None])
        np.testing.assert_allclose(prior['Sigma'], 0.1 * bases['Sigma'])
        np.testing.assert_allclose(prior['Gamma'], 10.0 * bases['Gamma'])
        self.assertEqual((prior['sigma'], prior['gamma']), (0.1, 10.0))
        # The recipe itself is unchanged: a refit on other data re-estimates.
        self.assertEqual(model.config.noise_prior.base, 'd0')
        np.testing.assert_allclose(model.config.observation.Sigma_policy.value, np.eye(5) * 0.05)

    def test_given_base_reports_none(self):
        values, _ = switching_walk(n=120)
        self.assertIsNone(HDPGPC(recipe()).fit(values[:, :, None]).noise_prior_)

    def test_online_update_needs_a_fit_batch(self):
        values, _ = switching_walk(n=10)
        with self.assertRaisesRegex(ValueError, 'fit batch'):
            HDPGPC(recipe('d0', schedule='online')).update(values[0][:, None])


class RunnerFlag(unittest.TestCase):
    decoder = AffineGaussianObservation(np.ones((4, 1)), np.eye(4) * .2, np.arange(4.)[:, None], np.zeros(4),
                                        np.array([[2.]]))

    def test_default_keeps_the_given_prior(self):
        from hdpgpc.experiments._expression import make_config
        from hdpgpc.experiments.zebrafish import build_parser
        args = build_parser(representation='pca').parse_args([])
        self.assertEqual(args.noise_base, 'given')
        self.assertEqual(make_config(args, self.decoder, dynamic=True).noise_prior.base, 'given')

    def test_d0_reaches_dynamic_arms_and_static_arms_keep_their_prior(self):
        from hdpgpc.experiments._expression import make_config
        from hdpgpc.experiments.zebrafish import build_parser
        for representation in ('pca', 'autoencoder', 'mfa'):
            with self.subTest(representation=representation):
                args = build_parser(representation=representation).parse_args(
                    ['--noise-base', 'd0', '--sigma-prior', '0.01', '--gamma-prior', '10'])
                dynamic = make_config(args, self.decoder, dynamic=True)
                dynamic.validate(for_build=True)
                self.assertEqual(dynamic.noise_prior, NoisePriorConfig(base='d0', sigma=0.01, gamma=10.0))
                self.assertEqual(make_config(args, self.decoder, dynamic=False).noise_prior.base, 'given')

    def test_record_runner_passes_the_flag(self):
        from hdpgpc.experiments import records
        args = records.build_parser().parse_args(['--noise-base', 'd0', '--sigma-prior', '2', '--gamma-prior', '0.5'])
        config = records.make_config(np.arange(5.0)[:, None], args)
        self.assertEqual(config.noise_prior, NoisePriorConfig(base='d0', sigma=2.0, gamma=0.5))


if __name__ == '__main__':
    unittest.main()
