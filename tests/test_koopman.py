"""Numerical and inference contracts for the shared Koopman M-step."""
from copy import deepcopy
from dataclasses import replace
import pickle
import unittest
from unittest.mock import patch

import numpy as np
import torch

from hdpgpc import HDPGPC, HDPGPCConfig
from hdpgpc.config import with_koopman_emission
from hdpgpc.emissions import estimate_koopman_observation
from hdpgpc.emissions._koopman import KoopmanPolicy
from hdpgpc.inference._scoring import full_LDS_elbo
from test_shared_mfa import fixture
from test_schedule_compatibility import recipe, switching, section


def initialized(schedule='split_merge', hard=True):
    data = switching()
    initial = estimate_koopman_observation(data, np.arange(6), components=2)
    return with_koopman_emission(recipe(schedule, data, hard), initial, steps=3), data


class KoopmanTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_profiled_gain_matches_expected_likelihood_minus_shared_kl(self):
        _, gps, weights, Y, _ = fixture()
        basis = np.array([[1., -.2], [.3, .9]])
        policy = KoopmanPolicy(basis[:, :1], np.diag([.4, .7]), 4., 2., 3.,
                               basis=basis, steps=8)

        def evaluate(owner):
            # Score the SAME E-step before and after the constrained rotation.
            models = deepcopy(gps)
            for gp in models:
                owner.attach(gp)
                gp.return_LDS_param_likelihood = lambda: weights.new_zeros(())
            with patch('hdpgpc.dynamics._trajectory.refresh_affine_trajectory'):
                owner.update(models, weights)
            likelihood = sum(weights[t, k] * gp.fixed_observation_model.expected_log_likelihood(
                Y[t], gp.f_star_sm[t+1], gp.cov_f_sm[t+1])
                for k, gp in enumerate(models) for t in range(len(Y)))
            kl_term = full_LDS_elbo(None, models, weights.sum(0))
            torch.testing.assert_close(kl_term, -owner.kl())
            return float(likelihood + kl_term)

        frozen = deepcopy(policy)
        frozen.steps = 0
        baseline = evaluate(frozen)
        result = evaluate(policy)
        self.assertGreater(result, baseline + 1e-5)
        self.assertAlmostEqual(result - baseline, policy.last_gain, places=10)
        self.assertEqual(policy.intercepts, 1)
        self.assertEqual(policy.posterior.n0, 8.)
        self.assertEqual(policy.updates, 1)
        evaluate(policy)
        self.assertEqual(policy.posterior.n0, 8.)  # Offline, no repeated mass.

    def test_native_updates_clocks_snapshots_and_isolation(self):
        for strategy, clock in [('legacy', 'cluster-clock'),
                                ('split_merge', 'cluster-clock-jump'),
                                ('split_merge', 'physical-clock')]:
            with self.subTest(strategy=strategy, clock=clock):
                cfg, data = initialized(strategy)
                cfg = section(cfg, alignment=dict(policy='none'),
                              dynamics=dict(clock=clock, constant_input=True),
                              inference=dict(it_limit=2, split_merge_refine_steps=1))
                model = HDPGPC(HDPGPCConfig.from_yaml(cfg.to_yaml())).fit(data)
                params = model.observation_parameters_
                owner = model._backend.observation_policies[0]
                self.assertEqual(params['family'], 'koopman')
                self.assertGreater(params['updates'], 0)
                self.assertGreater(np.linalg.norm(params['C'] - cfg.observation.C_policy.value), 1e-7)
                self.assertAlmostEqual(owner.posterior.n0 - owner.prior.n0, len(data))
                q = params['rotation']
                np.testing.assert_allclose(q.T @ q, np.eye(2), atol=1e-12)
                np.testing.assert_allclose(params['encoder'].T @ params['C'], np.eye(2), atol=1e-12)
                codes = (data[..., 0] - params['offset']) @ params['encoder']
                np.testing.assert_allclose(np.cov(codes.T), np.eye(2), atol=1e-12)
                for gp in model._backend.gpmodels[0]:
                    self.assertIs(gp.observation_policy, owner)
                    self.assertIs(gp.fixed_observation_model, gp.gp.fixed_observation_model)
                    np.testing.assert_array_equal(gp.fixed_observation_model.offset, params['offset'])
                    np.testing.assert_array_equal(gp.fixed_observation_model.C, params['C'])
                    self.assertEqual(len(gp.f_star_sm), len(gp.indexes) + 1)
                    if clock == 'physical-clock' and gp.indexes:
                        self.assertEqual(len(gp._sampling_trajectory.means), len(data))
                    if gp.indexes:
                        # First filtering update under the published decoder.
                        mean, cov = gp.fixed_observation_model.condition(
                            gp.f_star[0], gp.cov_f[0], gp.y_train[0])
                        if clock != 'physical-clock' or gp.indexes[0] == 0:
                            torch.testing.assert_close(gp.f_star[1], mean)
                            torch.testing.assert_close(gp.cov_f[1], cov)
                trial = deepcopy(owner)
                trial.rotation.zero_()
                np.testing.assert_array_equal(owner.rotation, q)
                self.assertFalse(owner.rotation.requires_grad)
                restored = pickle.loads(pickle.dumps(model))
                restored._backend.full_model_to_numpy()
                restored._backend.full_model_to_torch()
                np.testing.assert_array_equal(restored.observation_parameters_['C'], params['C'])

    def test_ordered_soft_and_single_cluster_updates(self):
        config, data = initialized(hard=False)
        config = section(config, hdp=dict(transition_topology='left_to_right', max_models=1),
                         inference=dict(it_limit=2, split_merge_refine_steps=1))
        # Split/merge retains the highest scoring branch. A later update may
        # be attempted and discarded even with a strictly positive local gain.
        with patch.object(KoopmanPolicy, 'update', autospec=True,
                          side_effect=KoopmanPolicy.update) as steps:
            model = HDPGPC(config).fit(data)
        self.assertEqual(model.n_clusters_, 1)
        self.assertGreater(steps.call_count, 1)
        self.assertGreaterEqual(model.observation_parameters_['updates'], 1)

    def test_online_continuation_after_pickle(self):
        for schedule in ('online', 'online_fast'):
            config, data = initialized(schedule)
            model = HDPGPC(config).fit(data[:12])
            restored = pickle.loads(pickle.dumps(model))
            for current in (model, restored):
                for value in data[12:]:
                    current.update(value)
                policy = current._backend.observation_policies[0]
                self.assertEqual(policy.updates, len(data))
                self.assertEqual(policy.posterior.n0 - policy.prior.n0, len(data))
            np.testing.assert_array_equal(model.observation_parameters_['C'],
                                          restored.observation_parameters_['C'])

    def test_temporal_order_changes_decoder_given_identical_calibration(self):
        config, data = initialized()
        config = section(config, hdp=dict(max_models=1), inference=dict(n_explore_steps=0))
        shuffled = data[np.random.default_rng(42).permutation(len(data))]
        first, second = [HDPGPC(config).fit(rows).observation_parameters_['C']
                         for rows in (data, shuffled)]
        self.assertGreater(np.linalg.norm(first - second), 1e-6)

    def test_freeze_rotation_retains_initial_loadings_through_shared_updates(self):
        data = switching()
        initial = estimate_koopman_observation(data, np.arange(6), components=2)
        cfg = with_koopman_emission(recipe('split_merge', data, True), initial, freeze_rotation=True)
        cfg = HDPGPCConfig.from_yaml(cfg.to_yaml())
        self.assertTrue(cfg.observation.koopman_freeze_rotation)
        params = HDPGPC(cfg).fit(data).observation_parameters_
        self.assertGreater(params['updates'], 0)
        self.assertEqual(params['last_gain'], 0.)
        self.assertEqual(params['last_iterations'], 0)
        np.testing.assert_array_equal(params['C'], initial.C)
        np.testing.assert_array_equal(params['rotation'], np.eye(len(params['rotation']), 2))
        self.assertFalse(np.allclose(params['Sigma'], initial.Sigma))
        with self.assertRaisesRegex(ValueError, 'koopman_freeze_rotation'):
            section(cfg, observation=dict(koopman_freeze_rotation=1))
        with self.assertRaisesRegex(ValueError, 'Koopman settings'):
            section(HDPGPCConfig(), observation=dict(koopman_freeze_rotation=True))

    def test_image_recipes_use_shared_update_and_scale_noise_once(self):
        from hdpgpc.experiments import _image_sequences, calms21, cas_colon
        from hdpgpc.experiments import synthetic_image_clustering as synthetic
        data = switching()
        grid = np.arange(data.shape[1])[:, None]
        initial = estimate_koopman_observation(data, grid, components=2)
        flags = ['--components', '2', '--koopman-steps', '2', '--sigma-prior', '0.25',
                 '--gamma-prior', '0.15', '--candidate-search', 'dynamics']
        configs = []
        for module in (calms21, cas_colon):
            args = module.build_parser(representation='koopman').parse_args(flags)
            _image_sequences._validate(args)
            configs.append(_image_sequences.make_config(grid, args, initial))
        args = synthetic.build_parser().parse_args(['--representation', 'koopman', *flags])
        synthetic._validate(args)
        configs.append(synthetic.make_config(args, replace(initial, Sigma=.25*initial.Sigma), .15))
        for config in configs:
            self.assertEqual(config.observation.family, 'koopman')
            self.assertEqual(config.observation.koopman_steps, 2)
            self.assertEqual(config.inference.offline_candidate_search, 'dynamics')
            self.assertEqual(config.dynamics.ini_gamma, .15)
            np.testing.assert_allclose(config.observation.Sigma_policy.value, .25*initial.Sigma)

    def test_invalid_rank_and_recipes(self):
        cfg, data = initialized()
        with self.assertRaisesRegex(ValueError, 'rank'):
            estimate_koopman_observation(np.ones_like(data), np.arange(6), components=2)
        with self.assertRaisesRegex(ValueError, 'koopman_steps'):
            section(cfg, observation=dict(koopman_steps=0))
        with self.assertRaisesRegex(ValueError, 'full-column-rank'):
            section(cfg, observation=dict(koopman_basis=np.zeros((6, 3))))
        with self.assertRaisesRegex(ValueError, 'shared_diagonal'):
            section(cfg, observation=dict(Sigma_policy=replace(cfg.observation.Sigma_policy, mode='fixed')))


if __name__ == '__main__':
    unittest.main()
