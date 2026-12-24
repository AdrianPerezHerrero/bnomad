"""Contracts of the invertible quadratic map in front of the Koopman emission."""
from copy import deepcopy
from dataclasses import replace
from itertools import product
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from hdpgpc import HDPGPC, HDPGPCConfig
from hdpgpc.config import with_koopman_emission
from hdpgpc.emissions import estimate_koopman_observation
from hdpgpc.emissions._coupling import QuadraticCoupling, calibrate_coupling
from hdpgpc.emissions._factor_analysis import FactorAnalysisEmission
from hdpgpc.inference._scoring import full_LDS_elbo
from test_schedule_compatibility import recipe, section, switching


def curved(seed=0, samples=300, noise=.05, regime=None):
    """Two latent coordinates seen through a quadratic surface in six channels.

    They follow one AR(1) process, or rotate in a direction that flips every
    regime samples.
    """
    rng = np.random.default_rng(seed)
    z = np.zeros((samples, 2))
    for t in range(1, samples):
        if regime is None:
            z[t] = [.9, .8] * z[t - 1] + rng.normal(size=2) * [.44, .6]
        else:
            angle = .8 * (-1)**(t // regime)
            turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            z[t] = .97 * turn @ z[t - 1] + rng.normal(size=2) * .25
    linear = rng.normal(size=(2, 6))
    bend = np.zeros((3, 6))
    bend[:, 3:] = rng.normal(size=(3, 3)) * .6
    products = np.column_stack((z[:, 0]**2, z[:, 0] * z[:, 1], z[:, 1]**2))
    return (z @ linear + products @ bend + noise * rng.normal(size=(samples, 6)))[..., None]


def initialized(data, nonlinear=True, components=2, **sections):
    initial = estimate_koopman_observation(data, np.arange(data.shape[1]), components=components, nonlinear=nonlinear)
    config = with_koopman_emission(recipe('split_merge', data, True), initial)
    return section(config, **sections) if sections else config


def learned(seed=0, channels=5, components=2):
    """A calibrated coupling with arbitrary allowed weights."""
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(60, channels)) @ rng.normal(size=(channels, channels))
    coupling = calibrate_coupling(values - values.mean(0), values.mean(0), components)
    weights = rng.normal(size=coupling.weights.shape) * (coupling.variance.numpy() > 0)[:, None]
    return replace(coupling, weights=weights), values


class CouplingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_map_is_invertible_and_volume_preserving(self):
        for channels, components in ((2, 1), (5, 2), (8, 5)):
            with self.subTest(channels=channels):
                coupling, values = learned(3, channels, components)
                mapped = coupling.forward(values)
                self.assertGreater(np.abs(mapped - values).max(), .1)
                np.testing.assert_allclose(coupling.inverse(mapped), values, atol=1e-10)
                jacobian = torch.func.jacrev(coupling.forward)(torch.as_tensor(values[0]))
                self.assertAlmostEqual(float(torch.linalg.det(jacobian)), 1., places=10)
                identity = replace(coupling, weights=0 * coupling.weights)
                np.testing.assert_array_equal(identity.forward(values), values)

    def test_features_carry_no_linear_part_and_do_not_depend_on_channel_order(self):
        coupling, values = learned(1, 6, 3)
        centered = values - values.mean(0)
        features = coupling.features(torch.as_tensor(centered)).numpy()
        design = np.column_stack((np.ones(len(values)), centered @ coupling.directions.numpy()))
        np.testing.assert_allclose(design.T @ features, 0, atol=1e-9)
        np.testing.assert_allclose(features.std(0), 1)
        order = np.random.default_rng(0).permutation(6)
        moved = calibrate_coupling(centered[:, order], values.mean(0)[order], 3)
        np.testing.assert_allclose(moved.variance, coupling.variance[order])

    def test_calibration_reads_the_channels_that_are_not_curved(self):
        # At full rank an affine emission leaves no residual to compare.
        for seed, components in product(range(3), (2, 6)):
            data = curved(seed)[..., 0]
            coupling = calibrate_coupling(data - data.mean(0), data.mean(0), components)
            self.assertEqual(torch.where(coupling.directions.any(1))[0].tolist(), [0, 1, 2])

    def test_inverse_moments_match_exact_quadrature(self):
        coupling, _ = learned(4, 4, 2)
        rng = np.random.default_rng(5)
        root = rng.normal(size=(4, 4))
        mean, covariance = torch.as_tensor(rng.normal(size=4)), torch.as_tensor(root @ root.T)
        # Second moments of a quadratic map are quartic: four nodes are exact.
        nodes, mass = np.polynomial.hermite_e.hermegauss(4)
        points = np.array(list(product(nodes, repeat=4))) @ np.linalg.cholesky(covariance).T + mean.numpy()
        mass = np.prod(np.array(list(product(mass / mass.sum(), repeat=4))), axis=1)
        mapped = coupling.inverse(points)
        expected = mass @ mapped
        actual, spread = coupling.inverse_moments(mean, covariance)
        np.testing.assert_allclose(actual[:, 0], expected, rtol=1e-9)
        np.testing.assert_allclose(spread, (mapped - expected).T * mass @ (mapped - expected), rtol=1e-8, atol=1e-8)

    def test_fitted_weights_are_the_stationary_point_and_report_their_gain(self):
        coupling, values = learned(6, 5, 2)
        rng = np.random.default_rng(7)
        features = coupling.features(torch.as_tensor(values) - coupling.center).T
        error, precision = torch.as_tensor(rng.normal(size=(5, 60))), torch.as_tensor(rng.uniform(.5, 3, 5))

        def loss(weights):
            free = coupling.variance > 0
            return .5 * (precision @ (error + weights @ features).square().sum(1)
                         + (weights[free].square().sum(1) / coupling.variance[free]).sum())

        fitted, gain = coupling.fitted(error, features, precision)
        gradient = torch.func.grad(loss)(fitted.weights)
        np.testing.assert_allclose(gradient[coupling.variance > 0], 0, atol=1e-9)
        self.assertEqual(float(fitted.weights[coupling.variance == 0].abs().sum()), 0.)
        self.assertAlmostEqual(gain, float(loss(coupling.weights) - loss(fitted.weights)), places=8)
        self.assertGreater(gain, 0)

    def test_rejects_maps_that_are_not_invertible(self):
        coupling, _ = learned()
        state = coupling.state_dict()
        with self.assertRaisesRegex(ValueError, 'zero on the channels'):
            QuadraticCoupling(**{**state, 'variance': np.ones(5)})
        with self.assertRaisesRegex(ValueError, 'malformed'):
            QuadraticCoupling.from_state_dict({'weights': state['weights']})
        with self.assertRaisesRegex(ValueError, 'two channels'):
            calibrate_coupling(np.arange(4.)[:, None], np.zeros(1), 1)


class NonlinearKoopmanTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_fixed_map_is_equivalent_to_an_affine_fit_on_mapped_data(self):
        # Every consumer of raw observations must go through the map: noise
        # base, proposals, filtering, M-step, scoring. |det| = 1 keeps the bound.
        from hdpgpc.inference._proposal_search import score_guided_features
        from hdpgpc.inference._split_merge import _proposal_features
        data = curved(3, 160, regime=40)
        config = section(initialized(data), observation=dict(koopman_freeze_rotation=True),
                         noise_prior=dict(base='d0', sigma=.1, gamma=1.),
                         alignment=dict(policy='none'), dynamics=dict(clock='cluster-clock-jump'),
                         hdp=dict(max_models=4), inference=dict(n_explore_steps=3, split_merge_refine_steps=1))
        for search in ('combined', 'score_guided', 'dynamics'):
            with self.subTest(search=search):
                nonlinear = section(config, inference=dict(offline_candidate_search=search))
                affine = section(nonlinear, observation=dict(koopman_coupling=None))
                model = HDPGPC(nonlinear).fit(data)
                coupling = model.observation_parameters_['coupling']
                self.assertGreater(float(coupling.weights.abs().max()), .01)
                np.testing.assert_array_equal(coupling.weights, config.observation.koopman_coupling['weights'])
                mapped = coupling.forward(data[..., 0])[..., None]
                expected = HDPGPC(affine).fit(mapped)
                torch.testing.assert_close(_proposal_features(model._backend), _proposal_features(expected._backend))
                torch.testing.assert_close(score_guided_features(model._backend, torch.as_tensor(data)),
                                           score_guided_features(expected._backend, torch.as_tensor(mapped)))
                np.testing.assert_array_equal(model.labels_, expected.labels_)
                np.testing.assert_allclose(model.noise_prior_['Sigma'], expected.noise_prior_['Sigma'], rtol=1e-8)
                for name in ('C', 'Sigma', 'offset'):
                    np.testing.assert_allclose(model.observation_parameters_[name],
                                               expected.observation_parameters_[name], rtol=1e-7, atol=1e-10)
                scores = [float(fit._backend._split_merge_score) for fit in (model, expected)]
                # The two bounds differ only by the log prior of the weights.
                self.assertFalse(nonlinear.inference.birth_lds_kl_per_dimension)
                self.assertAlmostEqual(scores[1] - scores[0], float(coupling.penalty), delta=1e-7 * abs(scores[1]))
                self.assertGreater(model.n_clusters_, 1)

    def test_map_without_weights_reproduces_the_affine_fit(self):
        data = switching()
        affine = initialized(data, False)
        self.assertNotIn('koopman_coupling', affine.to_dict()['observation'])
        state = initialized(data).observation.koopman_coupling
        pinned = section(affine, observation=dict(koopman_coupling={
            **state, 'variance': 0 * state['variance'], 'weights': 0 * state['weights']}))
        first, second = HDPGPC(affine).fit(data), HDPGPC(pinned).fit(data)
        np.testing.assert_array_equal(first.labels_, second.labels_)
        expected, actual = first.observation_parameters_, second.observation_parameters_
        self.assertIsNone(expected['coupling'])
        for name in ('C', 'Sigma', 'offset'):
            np.testing.assert_allclose(actual[name], expected[name], rtol=1e-9, atol=1e-12)
        a, b = first.predictive(first.cluster_ids_[0]), second.predictive(second.cluster_ids_[0])
        np.testing.assert_allclose(b.covariance, a.covariance, rtol=1e-8, atol=1e-10)

    def test_update_raises_the_expected_bound_at_fixed_states(self):
        data = curved()
        config = initialized(data, hdp=dict(max_models=1), inference=dict(n_explore_steps=0))
        backend = HDPGPC(config).fit(data)._backend
        models, policy = backend.gpmodels[0], deepcopy(backend.observation_policies[0])
        policy.coupling = replace(policy.coupling, weights=0 * policy.coupling.weights)
        weights = backend.resp_last

        def bound(owner):
            total = 0.
            for k, gp in enumerate(models):
                gp = deepcopy(gp)
                owner.attach(gp)
                gp.return_LDS_param_likelihood = lambda: weights.new_zeros(())
                total = total + sum(weights[t, k] * gp.fixed_observation_model.expected_log_likelihood(
                    gp.y_train[p], gp.f_star_sm[p + 1], gp.cov_f_sm[p + 1]) for p, t in enumerate(gp.indexes))
            return float(total) - float(owner.kl())

        before = bound(policy)
        with patch('hdpgpc.dynamics._trajectory.refresh_affine_trajectory'):
            only_coupling = deepcopy(policy)
            with patch.object(type(only_coupling), '_fit_mean', side_effect=StopIteration):
                with self.assertRaises(StopIteration):
                    only_coupling.update(deepcopy(models), weights)
            policy.update(deepcopy(models), weights)
        middle, after = bound(only_coupling), bound(policy)
        self.assertGreater(only_coupling.coupling_gain, 1.)
        self.assertAlmostEqual(middle - before, only_coupling.coupling_gain, places=6)
        self.assertGreaterEqual(after, middle - 1e-8)
        self.assertGreaterEqual(policy.last_gain, policy.coupling_gain)

    def test_learns_a_curved_observation_surface(self):
        data = curved()
        sections = dict(hdp=dict(max_models=1), inference=dict(n_explore_steps=0, split_merge_refine_steps=8))
        errors = {}
        for nonlinear in (False, True):
            model = HDPGPC(initialized(data, nonlinear, **sections)).fit(data)
            params = model.observation_parameters_
            decoder = model._backend.gpmodels[0][0].fixed_observation_model
            codes = (decoder.to_affine(data[..., 0]) - params['offset']) @ params['encoder']
            reconstruction = decoder.from_affine(codes @ params['C'].T + params['offset'])
            errors[nonlinear] = np.mean((reconstruction - data[..., 0])**2)
        self.assertLess(errors[True], .1 * errors[False])

    def test_native_lifecycle_clocks_and_snapshots(self):
        data = switching()
        for strategy, clock in [('legacy', 'cluster-clock'), ('split_merge', 'cluster-clock-jump'),
                                ('split_merge', 'physical-clock')]:
            with self.subTest(strategy=strategy, clock=clock):
                config = with_koopman_emission(recipe(strategy, data, True), estimate_koopman_observation(
                    data, np.arange(6), components=2, nonlinear=True))
                config = section(config, alignment=dict(policy='none'), dynamics=dict(clock=clock, constant_input=True),
                                 inference=dict(it_limit=2, split_merge_refine_steps=1))
                model = HDPGPC(HDPGPCConfig.from_yaml(config.to_yaml())).fit(data)
                params, owner = model.observation_parameters_, model._backend.observation_policies[0]
                self.assertGreater(float(params['coupling'].weights.abs().max()), 0)
                np.testing.assert_allclose(params['encoder'].T @ params['C'], np.eye(2), atol=1e-12)
                for gp in model._backend.gpmodels[0]:
                    snapshot = gp.fixed_observation_model
                    self.assertIs(snapshot.coupling, owner.coupling)
                    if gp.indexes and (clock != 'physical-clock' or gp.indexes[0] == 0):
                        mean, cov = snapshot.condition(gp.f_star[0], gp.cov_f[0], gp.y_train[0])
                        torch.testing.assert_close(gp.f_star[1], mean)
                        torch.testing.assert_close(gp.cov_f[1], cov)
                    restored = FactorAnalysisEmission.from_state_dict(snapshot.state_dict())
                    state, spread = gp.f_star_sm[-1], gp.cov_f_sm[-1]
                    self.assertEqual(float(restored.expected_log_likelihood(data[0], state, spread)),
                                     float(snapshot.expected_log_likelihood(data[0], state, spread)))
                for cluster in model.cluster_ids_:
                    prediction = model.predictive(int(cluster))
                    self.assertTrue(np.isfinite(prediction.mean).all())
                    self.assertGreater(np.linalg.eigvalsh(prediction.covariance[0]).min(), 0)
                restored = pickle.loads(pickle.dumps(model))
                restored._backend.full_model_to_numpy()
                restored._backend.full_model_to_torch()
                np.testing.assert_array_equal(restored.observation_parameters_['coupling'].weights,
                                              params['coupling'].weights)

    def test_validation_score_is_the_density_of_the_observations(self):
        from hdpgpc.model_selection._predictive import validate_predictive
        data = switching()
        model = HDPGPC(initialized(data, inference=dict(it_limit=1))).fit(data[:-4])
        grid = np.arange(6.)[:, None]
        result = validate_predictive(model, data[-4:], grid)
        self.assertTrue(np.isfinite(result['losses']).all())

        # The affine code path on f(y), with the coupling removed, scores the same.
        coupling, flat = model.observation_parameters_['coupling'], deepcopy(model)
        for gp in flat._backend.gpmodels[0]:
            gp.fixed_observation_model = gp.gp.fixed_observation_model = replace(
                gp.fixed_observation_model, coupling=None)
        expected = validate_predictive(flat, coupling.forward(data[-4:, :, 0])[..., None], grid)
        np.testing.assert_allclose(result['losses'], expected['losses'], rtol=1e-9)

    def test_unsupported_recipes_are_rejected(self):
        data = switching()
        config = initialized(data)
        with self.assertRaisesRegex(ValueError, 'offline'):
            HDPGPC(section(config, inference=dict(schedule='online', offline_strategy='legacy'))).fit(data)
        with self.assertRaisesRegex(ValueError, 'Koopman settings'):
            section(HDPGPCConfig(), observation=dict(koopman_coupling=config.observation.koopman_coupling))
        with self.assertRaisesRegex(ValueError, 'centred'):
            section(config, observation=dict(koopman_coupling={
                **config.observation.koopman_coupling, 'center': np.ones(6)}))
        with self.assertRaisesRegex(ValueError, 'boolean'):
            estimate_koopman_observation(data, np.arange(6), components=2, nonlinear=1)

    def test_runner_flag_fits_and_saves_the_coupling(self):
        from pathlib import Path
        from hdpgpc.experiments import synthetic_image_clustering as synthetic
        with tempfile.TemporaryDirectory() as folder:
            args = synthetic.build_parser().parse_args([
                '--representation', 'koopman', '--koopman-nonlinear', '--image-size', '8', '8', '--components', '3',
                '--segment-length', '8', '--iterations', '1', '--max-clusters', '2', '--exploration-steps', '1',
                '--split-merge-refine-steps', '1', '--output-dir', folder, '--no-plots', '--verbose', 'silent'])
            synthetic.run_synthetic_clustering(args)
            saved, = Path(folder).rglob('koopman.npz')
            with np.load(saved) as arrays:
                names = set(arrays.files)
                self.assertTrue({'coupling_weights', 'coupling_directions', 'codes', 'reconstruction'} <= names)
                self.assertEqual(arrays['coupling_weights'].shape, (64, 6))
        args.schedule = 'online'
        with self.assertRaisesRegex(ValueError, 'koopman-nonlinear|sequential|offline'):
            synthetic._validate(args)


if __name__ == '__main__':
    unittest.main()
