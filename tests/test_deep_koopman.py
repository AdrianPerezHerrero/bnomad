"""Tests for jointly fitted probabilistic codes and native offline inference."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from hdpgpc import HDPGPC, HDPGPCConfig
from hdpgpc.config import with_deep_koopman_emission
from hdpgpc.emissions import deep_koopman_observation
from hdpgpc.experiments import _koopman
from test_schedule_compatibility import recipe, section, switching


def configured(*, hard=True, clock='cluster-clock', steps=3, rounds=2):
    x = switching()
    init = deep_koopman_observation(np.arange(6), components=2, epochs=20,
                                    steps=steps, rounds=rounds, random_state=7)
    base = recipe('split_merge', x, hard)
    config = with_deep_koopman_emission(base, init)
    return section(config, alignment=dict(policy='none'), dynamics=dict(clock=clock, constant_input=True),
                   inference=dict(it_limit=2, split_merge_refine_steps=1)), x


class DeepKoopmanTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_code_posterior_variance_enters_sigma_and_every_score_once(self):
        cfg, data = configured(steps=0)
        cfg = section(cfg, hdp=dict(max_models=1))
        backend = HDPGPC(cfg).fit(data)._backend
        owner = backend.observation_policies[0]
        codes = backend.deep_koopman
        gp = backend.gpmodels[0][0]
        self.assertAlmostEqual(owner.posterior.n0, owner.prior.n0 + len(data))
        # Capture the fixed state statistics of the next pooled update.
        means = torch.stack(gp.f_star_sm[1:]).reshape(len(data), -1)
        variances = torch.stack(gp.cov_f_sm[1:]).diagonal(dim1=-2, dim2=-1)
        expected = owner.prior.n0 * owner.prior.scale.diag()
        expected += ((codes.mean - means).square() + variances + codes.variance).sum(0)
        tau = torch.tensor(gp.fixed_observation_model.expected_precision)
        point_scores = gp.compute_sq_err_all(backend.x_train, codes.mean[..., None])
        torch.testing.assert_close(backend.q_last[:, 0, 0], point_scores - .5 * (codes.variance @ tau))
        owner.update([gp], backend.resp_last)
        torch.testing.assert_close(owner.Sigma.diag(), expected / owner.posterior.n0)

    def test_replay_clocks_configs_and_predictions(self):
        for clock in ('cluster-clock', 'cluster-clock-jump', 'physical-clock'):
            with self.subTest(clock=clock):
                cfg, data = configured(clock=clock)
                restored = HDPGPCConfig.from_yaml(cfg.to_yaml())
                model = HDPGPC(restored).fit(data)
                result = model.observation_parameters_
                state = model._backend
                self.assertEqual(result['family'], 'deep_koopman')
                np.testing.assert_array_equal(result['C'], np.eye(2))
                self.assertTrue(np.all(result['code_variance'] > 0))
                self.assertTrue(any(row['accepted'] for row in result['history']))
                self.assertLessEqual(len(result['history']), 2)
                self.assertAlmostEqual(state._split_merge_parts['reconstruction_entropy'],
                                       result['reconstruction_entropy'])
                np.testing.assert_allclose(state._split_merge_y[:, :, 0], result['codes'])
                for gp in state.gpmodels[0]:
                    self.assertIs(gp.observation_policy, state.observation_policies[0])
                    for j, t in enumerate(gp.indexes):
                        np.testing.assert_allclose(gp.y_train[j].reshape(-1), result['codes'][t])
                prediction = model.predictive(model.cluster_ids_[0])
                self.assertEqual(prediction.mean.shape, (6, 1))
                self.assertGreater(np.linalg.eigvalsh(prediction.covariance).min(), 0)
                self.assertAlmostEqual(state.observation_policies[0].posterior.n0 -
                                       state.observation_policies[0].prior.n0, len(data))

    def test_ordered_soft_freeze_and_deterministic_repeat(self):
        cfg, data = configured(hard=False, steps=0)
        cfg = section(cfg, hdp=dict(transition_topology='left_to_right'))
        first, second = [HDPGPC(cfg).fit(data) for _ in range(2)]
        self.assertEqual(first.observation_parameters_['history'], [])
        np.testing.assert_array_equal(first.labels_, second.labels_)
        self.assertTrue(np.all(np.diff(first.labels_) >= 0))
        np.testing.assert_array_equal(first.observation_parameters_['codes'],
                                      second.observation_parameters_['codes'])

    def test_network_snapshot_and_feedback(self):
        cfg, data = configured()
        fit = HDPGPC(cfg).fit(data)
        frozen = HDPGPC(configured(steps=0)[0]).fit(data)
        params = fit.observation_parameters_
        self.assertFalse(np.array_equal(params['codes'], frozen.observation_parameters_['codes']))
        from hdpgpc.emissions._deep_koopman import CodeNetwork
        with TemporaryDirectory() as output:
            _koopman.save_fit(fit, data, Path(output), {})
            with np.load(Path(output) / 'koopman.npz', allow_pickle=False) as archive:
                net = CodeNetwork(6, 2)
                net.load_state_dict({k[8:]: torch.tensor(archive[k])
                                     for k in archive.files if k.startswith('network_')})
                means, var = net.encode(torch.tensor(data[..., 0]))
                np.testing.assert_allclose(means.detach(), archive['codes'])
                np.testing.assert_allclose(var.detach(), archive['code_variance'])
                np.testing.assert_allclose(net.reconstruct(means), archive['reconstruction'])

    def test_neural_objective_uses_smoothed_trajectories(self):
        # Same network, observations and MC draws. Only the smoothed states vary.
        cfg, data = configured(steps=0)
        state = HDPGPC(cfg).fit(data)._backend
        deep = state.deep_koopman
        deep.options = dict(deep.options, steps=3)
        initial = deep.mean.clone()
        trial = deep.advance(state)
        repeated = deep.advance(state)
        self.assertEqual(trial.history, repeated.history)
        torch.testing.assert_close(trial.mean, repeated.mean, atol=0, rtol=0)
        for gp in state.gpmodels[0]:
            gp.f_star_sm[1:] = [-m for m in gp.f_star_sm[1:]]
        changed = deep.advance(state)
        self.assertNotAlmostEqual(trial.history[0]['neural_gain'], changed.history[0]['neural_gain'])
        torch.testing.assert_close(deep.mean, initial, atol=0, rtol=0)
        self.assertEqual(deep.history, [])

    def test_image_recipes_and_invalid_options(self):
        from hdpgpc.experiments import _image_sequences, calms21, cas_colon
        grid = np.arange(6)[:, None]
        for module in (calms21, cas_colon):
            args = module.build_parser(representation='koopman').parse_args(
                ['--components', '2', '--koopman-deep', '--deep-epochs', '12',
                 '--deep-steps', '0', '--sigma-prior', '0.25'])
            _image_sequences._validate(args)
            init = _koopman.initialize(switching(), grid, args, 2)
            config = _image_sequences.make_config(grid, args, init)
            config.validate(for_build=True)
            self.assertEqual(config.observation.deep_koopman['epochs'], 12)
            np.testing.assert_allclose(config.observation.Sigma_policy.value, .25 * np.eye(2))
        with self.assertRaises(ValueError):
            configured(steps=-1)
        config, data = configured()
        with self.assertRaisesRegex(ValueError, 'offline split_merge'):
            HDPGPC(section(config, inference=dict(offline_strategy='legacy')))
        with self.assertRaisesRegex(ValueError, 'raw observation grid'):
            HDPGPC(config).fit(data, grid=grid + 1)
        with self.assertRaisesRegex(ValueError, 'identity C'):
            HDPGPC(section(config, observation=dict(C_policy=replace(
                config.observation.C_policy, value=2 * np.eye(2)))))
