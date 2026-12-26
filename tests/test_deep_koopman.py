"""Tests for jointly fitted probabilistic codes and native offline inference."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest import mock

import numpy as np
import torch

from hdpgpc import HDPGPC, HDPGPCConfig
from hdpgpc.config import with_deep_koopman_emission
from hdpgpc.emissions import deep_koopman_observation
from hdpgpc.experiments import _koopman
from test_schedule_compatibility import recipe, section, switching


def configured(*, hard=True, clock='cluster-clock', steps=3, rounds=2, initialization='random', learning_rate=.001):
    # An undertrained random network leaves room for accepted updates on this tiny series.
    x = switching()
    init = deep_koopman_observation(np.arange(6), components=2, epochs=20,
                                    steps=steps, rounds=rounds, random_state=7,
                                    initialization=initialization, learning_rate=learning_rate)
    base = recipe('split_merge', x, hard)
    config = with_deep_koopman_emission(base, init)
    return section(config, alignment=dict(policy='none'), dynamics=dict(clock=clock, constant_input=True),
                   inference=dict(it_limit=2, split_merge_refine_steps=1)), x


class DeepKoopmanTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_pca_start_reconstructs_projection_before_training(self):
        from hdpgpc.emissions._deep_koopman import CodeNetwork
        x = torch.randn((30, 13), generator=torch.Generator().manual_seed(7), dtype=torch.float64)
        x = (x - x.mean(0)) / x.std(0, unbiased=False)
        for dim in (1, 5, 11):
            net = CodeNetwork(13, dim, initialization='pca')
            net._initialize_pca(x)
            mean, variance = net.encode(x)
            axes = torch.linalg.svd(x, full_matrices=False).Vh[:dim]
            torch.testing.assert_close(net.decode(mean), x @ axes.T @ axes)
            torch.testing.assert_close(variance.log(), torch.full_like(mean, -4.))
            self.assertTrue(all(p.requires_grad for p in net.parameters()))
            # Identical units receive identical gradients and never separate.
            for layer in (net.encoder[0], net.encoder[2], net.decoder[0], net.decoder[2]):
                self.assertEqual(len(torch.unique(layer.weight.detach().round(decimals=10), dim=0)),
                                 layer.out_features)

    def test_pca_start_rejects_unsupported_components(self):
        from hdpgpc.emissions._deep_koopman import DeepKoopman
        rng = np.random.default_rng(3)
        flat = np.full((40, 6), .1)
        flat[:, :2] = rng.normal(size=(40, 2))
        full = rng.normal(size=(40, 6))
        def fit(values, components, **kwargs):
            init = deep_koopman_observation(np.arange(6), components=components, epochs=1, **kwargs)
            return DeepKoopman(values[..., None], components, init.options)
        fit(flat, 2)
        fit(full, 6)
        # Constant channels and centred rows both leave fewer directions than columns.
        for values, components, options in ((flat, 3, {}), (full, 4, dict(max_samples=4))):
            with self.assertRaisesRegex(ValueError, f'support {components - 1} PCA components'):
                fit(values, components, **options)
            fit(values, components, initialization='random', **options)

    def test_pca_is_the_default_and_saved_recipes_keep_their_start(self):
        from hdpgpc.emissions._deep_koopman import DeepKoopman
        def options(**kwargs):
            return deep_koopman_observation(np.arange(6), components=2, epochs=3, **kwargs).options
        default = options()
        self.assertEqual(default['initialization'], 'pca')
        # Recipes written before the default changed carry no start.
        saved = {key: value for key, value in default.items() if key != 'initialization'}
        self.assertEqual(set(saved), set(options(initialization='random')))
        means = [DeepKoopman(switching(), 2, recipe).mean
                 for recipe in (saved, options(initialization='random'), default)]
        self.assertTrue(torch.equal(means[0], means[1]))
        self.assertFalse(torch.equal(means[0], means[2]))
        with self.assertRaisesRegex(ValueError, "initialization='random'"):
            options(init_seed=3)

    def test_weight_seed_is_independent(self):
        from hdpgpc.emissions._deep_koopman import DeepKoopman
        data = switching()
        def options(**kwargs):
            return deep_koopman_observation(np.arange(6), components=2, epochs=3,
                                            **{'initialization': 'random', **kwargs}).options
        original = options(random_state=7)
        self.assertNotIn('initialization', original)
        self.assertNotIn('init_seed', original)
        before = torch.random.get_rng_state()
        initial = DeepKoopman(data, 2, original)
        explicit = DeepKoopman(data, 2, options(random_state=7, init_seed=7))
        changed = DeepKoopman(data, 2, options(random_state=7, init_seed=3))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        torch.testing.assert_close(initial.mean, explicit.mean, atol=0, rtol=0)
        self.assertFalse(torch.equal(initial.mean, changed.mean))
        np.testing.assert_array_equal(initial.indices, changed.indices)
        with self.assertRaises(ValueError):
            options(init_seed=-1)
        with self.assertRaises(ValueError):
            options(initialization='pca', init_seed=3)
        with self.assertRaises(ValueError):
            options(initialization='other')

    def test_pca_initialization_replay_and_config(self):
        config, data = configured(clock='shared-clock', initialization='pca', learning_rate=1e-4)
        restored = HDPGPCConfig.from_yaml(config.to_yaml())
        self.assertEqual(restored.observation.deep_koopman['initialization'], 'pca')
        first, second = [HDPGPC(c).fit(data) for c in (config, restored)]
        np.testing.assert_array_equal(first.labels_, second.labels_)
        np.testing.assert_array_equal(first.observation_parameters_['codes'],
                                      second.observation_parameters_['codes'])
        history = first.observation_parameters_['history']
        self.assertEqual(len(history), 2)
        self.assertTrue(any(row['accepted'] for row in history))

    def test_pretraining_seed_controls_calibration_but_leaves_em_draws_independent(self):
        from hdpgpc.emissions._deep_koopman import DeepKoopman
        data = switching()
        for start in ('random', 'pca'):
            def fit(seed):
                init = deep_koopman_observation(np.arange(6), components=2, epochs=3,
                    initialization=start, max_samples=10, random_state=seed, pretrain_seed=17)
                return DeepKoopman(data, 2, init.options)
            a, b = fit(4), fit(7)
            np.testing.assert_array_equal(a.indices, b.indices)
            torch.testing.assert_close(a.mean, b.mean, atol=0, rtol=0)
            self.assertNotEqual(a.local_score, b.local_score)
        with self.assertRaisesRegex(ValueError, 'pretrain_seed'):
            deep_koopman_observation(np.arange(6), components=2, pretrain_seed=2**32)
        with self.assertRaisesRegex(ValueError, 'PCA initialization'):
            deep_koopman_observation(np.arange(2), components=3, initialization='pca')

    def test_numerical_failure_in_neural_update_keeps_the_retained_fit(self):
        from hdpgpc.emissions._deep_koopman import DeepKoopman
        from hdpgpc.inference import _split_merge
        stage, evaluate, update = _split_merge._stage, DeepKoopman._refresh, _split_merge._refresh_codes

        def raising(error):
            def fault(*args, **kwargs):
                raise error('injected')
            return fault

        def nonfinite_refit(*args, **kwargs):
            state = stage(*args, **kwargs)
            state.elbo_last = state.elbo_last * float('nan')
            return state

        def nonfinite_codes(network):
            evaluate(network)
            network.mean = network.mean * float('nan')

        faults = [(_split_merge, '_stage', raising(torch.linalg.LinAlgError)),
                  (_split_merge, '_stage', raising(FloatingPointError)),
                  (_split_merge, '_stage', nonfinite_refit),
                  (DeepKoopman, '_refresh', raising(FloatingPointError)),
                  (DeepKoopman, '_refresh', nonfinite_codes)]
        for clock in ('cluster-clock', 'shared-clock'):
            frozen = HDPGPC(configured(clock=clock, steps=0)[0]).fit(switching())
            config, data = configured(clock=clock)
            for owner, name, fault in faults:
                # Only the neural update fails. Proposals and their refits stay intact.
                def failing(*args):
                    with mock.patch.object(owner, name, fault):
                        return update(*args)
                with self.subTest(clock=clock, fault=f'{name} {fault.__qualname__}'):
                    with mock.patch.object(_split_merge, '_refresh_codes', failing):
                        model = HDPGPC(config).fit(data)
                    result, expected = model.observation_parameters_, frozen.observation_parameters_
                    np.testing.assert_array_equal(model.labels_, frozen.labels_)
                    for key in ('codes', 'code_variance', 'Sigma'):
                        np.testing.assert_array_equal(result[key], expected[key])
                    self.assertEqual(float(model._backend.elbo_last), float(frozen._backend.elbo_last))
                    # A failed attempt still spends its round, and the record can be saved.
                    self.assertEqual(len(result['history']), 2)
                    self.assertTrue(all(row['error'] and not row['accepted'] for row in result['history']))
                    json.dumps(result['history'], allow_nan=False)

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
            metadata = {}
            _koopman.save_fit(fit, data, Path(output), metadata)
            self.assertEqual(metadata['deep_initialization'], 'random')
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

    def test_shared_path_with_persistence_and_deep_codes(self):
        from hdpgpc.dynamics import _shared_state
        from hdpgpc.emissions._deep_koopman import code_targets
        for gate, hard in [('none', True), ('constant', False),
                           ('recurrent', True), ('recurrent', False)]:
            with self.subTest(gate=gate, hard=hard):
                config, data = configured(clock='shared-clock', hard=hard)
                config = section(config, hdp=dict(M=2, hdp_hyp='max', kappa=0.,
                                                  persistence_gate=gate, gate_weight_scale=0.8),
                                 inference=dict(n_explore_steps=0))
                model = HDPGPC(HDPGPCConfig.from_yaml(config.to_yaml())).fit(data)
                state, path = model._backend, model.shared_path_
                codes = state.deep_koopman
                self.assertEqual(state.M, 2)
                self.assertTrue(any(step['accepted'] for step in codes.history))
                target, mass = code_targets(state)
                np.testing.assert_allclose(target, path['mean'], atol=1e-10)
                np.testing.assert_allclose(mass, 1., atol=1e-10)
                owner = state.observation_policies[0]
                self.assertAlmostEqual(owner.posterior.n0 - owner.prior.n0, len(data))
                torch.testing.assert_close(owner.code_variance, codes.variance)
                potential = None
                if gate != 'none':
                    self.assertIn('gate', state._split_merge_parts)
                    self.assertEqual(model.persistence_gates_['kind'], gate)
                if gate == 'recurrent':
                    gates, pair = state._gates, state.respPair_last
                    potential = gates.path_potential(pair, gates.redraws(pair, state.trans_A))
                again = _shared_state.smooth(state.gpmodels[0], codes.mean, state.resp_last,
                                             gate_potential=potential)
                np.testing.assert_allclose(again.means, path['mean'], atol=1e-6)
                for k, gp in enumerate(state.gpmodels[0]):
                    # The gate's final smoothing pass replaces the point scores.
                    # The variational code correction must survive exactly once.
                    point = _shared_state.observation_scores(gp, codes.mean)
                    tau = torch.tensor(gp.fixed_observation_model.expected_precision)
                    torch.testing.assert_close(state.q_last[:, k, 0],
                                               point - .5 * (codes.variance @ tau))
                    torch.testing.assert_close(state.q_lat_last[:, k, 0], _shared_state.latent_scores(gp))
                self.assertEqual(model.predictive(0).mean.shape, (6, 1))

    def test_recurrent_deep_cluster_clocks_and_invalid_combinations(self):
        for clock in ('cluster-clock', 'cluster-clock-jump', 'physical-clock'):
            cfg, data = configured(clock=clock, rounds=1)
            gate = dict(persistence_gate='recurrent', kappa=0., hdp_hyp='max')
            if clock == 'physical-clock':
                with self.assertRaisesRegex(ValueError, 'physical-clock'):
                    section(cfg, hdp=gate)
                continue
            model = HDPGPC(section(cfg, hdp=gate)).fit(data)
            self.assertIsNone(model.shared_path_)
            self.assertEqual(model.persistence_gates_['weights'].shape[1], 2)
            self.assertEqual(len(model.observation_parameters_['history']), 1)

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
            self.assertEqual(config.observation.deep_koopman['initialization'], 'pca')
            def parse(*flags):
                args = module.build_parser(representation='koopman').parse_args(
                    ['--components', '2', '--koopman-deep', *flags])
                _image_sequences._validate(args)
                return _koopman.initialize(switching(), grid, args, 2).options
            self.assertEqual(parse('--deep-pretrain-seed', '4')['pretrain_seed'], 4)
            weights = parse('--deep-initialization', 'random', '--deep-init-seed', '3')
            self.assertEqual(weights['init_seed'], 3)
            self.assertNotIn('initialization', weights)
            with self.assertRaisesRegex(ValueError, '--deep-initialization random'):
                parse('--deep-init-seed', '3')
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
