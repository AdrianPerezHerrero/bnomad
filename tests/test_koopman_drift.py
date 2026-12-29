"""Two-subspace affine Koopman and the inference-preserving orientation."""
from dataclasses import replace
import unittest

import numpy as np
from scipy.linalg import block_diag
from scipy.stats import multivariate_normal
import torch

from hdpgpc import HDPGPC, HDPGPCConfig
from hdpgpc.config import with_koopman_emission
from hdpgpc.emissions import estimate_koopman_observation
from hdpgpc.emissions._koopman_drift import smooth
from test_shared_clock import koopman


def fixture():
    config, y = koopman(gate='recurrent', it_limit=2)
    init = estimate_koopman_observation(y, np.arange(y.shape[1]), components=2, separate_drift=True)
    return with_koopman_emission(config, init), y


class DriftTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_smoother_agrees_with_dense_conditioning(self):
        y = np.random.default_rng(42).normal(size=(13,3))
        v, rho = np.array([0., .3, .92]), .97
        mean, var, loglik = smooth(y, rho, v)
        lag = np.abs(np.subtract.outer(np.arange(len(y)), np.arange(len(y))))
        expected = 0.
        for j, weight in enumerate(v):
            prior = weight * rho**lag
            marginal = prior + (1-weight)*np.eye(len(y))
            expected += multivariate_normal.logpdf(y[:,j], cov=marginal)
            gain = prior @ np.linalg.inv(marginal)
            np.testing.assert_allclose(mean[:,j], gain@y[:,j], atol=1e-10)
            np.testing.assert_allclose(var[:,j], np.diag(prior-gain@prior), atol=1e-10)
        self.assertAlmostEqual(loglik,expected,places=9)

    def test_complement_does_not_change_switches_or_gate_at_fixed_calibration(self):
        config, y = fixture()
        config = HDPGPCConfig.from_dict(config.to_dict())
        drift = config.observation.koopman_drift
        perturb = np.sin(np.arange(len(y))*.2)[:,None] * drift['decoder'][:,2] * 4
        base = HDPGPC(config).fit(y)
        other = HDPGPC(config).fit(y+perturb[..., None])
        np.testing.assert_array_equal(base.labels_, other.labels_)
        np.testing.assert_allclose(base.shared_path_['mean'], other.shared_path_['mean'], atol=1e-7)
        np.testing.assert_allclose(base.persistence_gates_['mean'], other.persistence_gates_['mean'], atol=1e-7)
        self.assertNotAlmostEqual(base.drift_path_['log_likelihood'], other.drift_path_['log_likelihood'])
        self.assertEqual(base.persistence_gates_['weights'].shape[1],2)
        obs = base.observation_parameters_
        np.testing.assert_allclose(obs['encoder'].T @ obs['drift_decoder'],0,atol=1e-10)
        np.testing.assert_allclose(obs['encoder'].T @ obs['C'],np.eye(2),atol=1e-10)
        # Exact equivalence to the signal-only fit, including the split/merge objective.
        inner = replace(config, observation=replace(config.observation, koopman_drift=None))
        control = HDPGPC(inner).fit(base.drift_path_['signal_codes'])
        np.testing.assert_array_equal(control.labels_, base.labels_)
        self.assertAlmostEqual(float(control._backend._split_merge_score),
                               float(base._backend._split_merge_score),places=7)

    def test_predictive_uses_the_same_retained_frame_in_both_paths(self):
        config, y = fixture()
        model = HDPGPC(config).fit(y)
        p, drift = model.observation_parameters_, model.drift_path_
        for k in model.cluster_ids_:
            pred = model.predictive(k)
            t = model.posterior(k)[0].observation_index
            expect = p['offset'] + p['C'] @ model.shared_path_['mean'][t] + drift['contribution'][t]
            np.testing.assert_allclose(pred.mean[:,0], expect, atol=1e-8)
            self.assertTrue(np.all(np.linalg.eigvalsh(pred.covariance[0])>0))
        with self.assertRaises(ValueError):
            model.predictive(model.cluster_ids_[0],grid=np.arange(2))
        drift['mean'][:] = 99
        self.assertFalse(np.all(model.drift_path_['mean']==99))

    def test_oriented_reconstruction_gate_and_transitions(self):
        for config,y in (fixture(), koopman(gate='recurrent',it_limit=2)):
            model = HDPGPC(config).fit(y)
            axes = model.koopman_axes_
            r, path = axes['rotation'], model.shared_path_
            np.testing.assert_allclose(r.T@r,np.eye(2),atol=1e-10)
            self.assertTrue(np.all(np.diff(axes['lag'])<=0))
            np.testing.assert_allclose(axes['shared_path']['mean'] @ axes['C'].T,
                                       path['mean'] @ model.observation_parameters_['C'].T, atol=1e-9)
            np.testing.assert_allclose((y[...,0]-axes['offset'])@axes['encoder'],axes['codes'],atol=1e-8)
            original = model.persistence_gates_
            np.testing.assert_allclose(axes['shared_path']['mean']@axes['gates']['weights'].T,
                                       path['mean']@original['weights'].T, atol=1e-10)
            rr = block_diag(1.,r)
            np.testing.assert_allclose(axes['gates']['covariance'],rr.T@original['covariance']@rr)
            for k, op in axes['dynamics'].items():
                gp = model._backend.gpmodels[0][k]
                expected = path['mean']@gp.A[-1].numpy().T + gp.b[-1].numpy().reshape(-1)
                np.testing.assert_allclose(axes['shared_path']['mean']@op['A'].T+op['b'],expected@r,atol=1e-8)

    def test_validation_and_unchanged_default(self):
        config, y = koopman()
        self.assertNotIn('koopman_drift',config.to_dict()['observation'])
        self.assertIsNone(HDPGPC(config).fit(y).drift_path_)
        for kw in [dict(whitening_components=2),dict(drift_timescale=0),dict(drift_timescale=np.inf)]:
            with self.assertRaises(ValueError):
                estimate_koopman_observation(y,np.arange(6),components=2,separate_drift=True,**kw)
        config, y = fixture()
        invalid = dict(config.observation.koopman_drift, persistence=1.)
        with self.assertRaises(ValueError):
            HDPGPC(replace(config,observation=replace(config.observation,koopman_drift=invalid)))

    def test_prefix_and_original_grid(self):
        config, y = koopman(hard=False, it_limit=2)
        grid = np.linspace(-2., 2., y.shape[1])
        options = dict(components=2, sampling='prefix', max_samples=10, separate_drift=True)
        init = estimate_koopman_observation(y, grid, **options)
        changed = y.copy()
        changed[10:] += 100
        other = estimate_koopman_observation(changed, grid, **options)
        self.assertEqual(init.indices, tuple(range(10)))
        for key in init.drift:
            np.testing.assert_array_equal(init.drift[key], other.drift[key])
        cfg = with_koopman_emission(config, init)
        init.drift['decoder'][:] = 0.
        model = HDPGPC(cfg)
        with self.assertRaisesRegex(ValueError, 'grid'):
            model.fit(y, grid=grid[::-1])
        model.fit(y, grid=grid)
        pred = model.predictive(model.cluster_ids_[0], grid=grid)
        np.testing.assert_array_equal(pred.grid[:, 0], grid)

    def test_long_lag_keeps_slow_switching_levels_in_the_signal(self):
        # Two persistent switching levels, a nearly constant drift and a loud white channel.
        rng = np.random.default_rng(7)
        n = 1500
        level = np.repeat(rng.normal(size=(n//25+1, 2)), 25, axis=0)[:n]
        noise = rng.normal(size=(n, 2))
        for t in range(1, n):
            level[t] = .6*level[t-1] + .4*level[t]
        noise[:, 0] = np.cos(np.pi*np.arange(n)/n)  # Persists by construction.
        state = np.c_[level, noise * [1.5, 3.]]
        state = (state-state.mean(0)) / state.std(0) * [1., 1., 1.5, 3.]
        sensors = np.linalg.qr(rng.normal(size=(8, 4)))[0]
        y = state @ sensors.T + .05*rng.normal(size=(n, 8))
        options = dict(components=2, separate_drift=True, max_samples=n)

        def explained(init, columns, truth):
            codes = (y-init.drift['center']) @ np.linalg.pinv(init.drift['decoder']).T[:, columns]
            residual = truth - codes @ np.linalg.lstsq(codes, truth, rcond=None)[0]
            return 1 - (residual**2).sum() / (truth**2).sum()

        init = estimate_koopman_observation(y, np.arange(8), drift_lag=200, **options)
        drift = init.drift
        self.assertEqual(np.count_nonzero(drift['variance']), 1)
        self.assertGreater(explained(init, slice(0, 2), state[:, :2]), .9)
        self.assertGreater(explained(init, slice(2, 3), state[:, 2:3]), .9)
        self.assertGreater(drift['long_lag'][2], .5)
        self.assertTrue(np.all(drift['long_lag'][:2] < .5))
        # An impossible threshold leaves no background, only the predictable subspace.
        none = estimate_koopman_observation(y, np.arange(8), drift_lag=200, drift_threshold=1., **options)
        self.assertFalse(np.any(none.drift['variance']))
        cfg = with_koopman_emission(koopman(gate='recurrent', it_limit=1)[0], init)
        restored = HDPGPCConfig.from_dict(cfg.to_dict()).observation.koopman_drift
        for key, value in drift.items():
            np.testing.assert_array_equal(restored[key], value)

    def test_long_lag_respects_the_prefix_and_validates(self):
        _, y = koopman()
        n = len(y)
        options = dict(components=2, separate_drift=True, sampling='prefix', max_samples=n-5)
        changed = y.copy()
        changed[n-5:] += 100
        first, other = (estimate_koopman_observation(v, np.arange(6), drift_lag=3, **options) for v in (y, changed))
        for key in first.drift:
            np.testing.assert_array_equal(first.drift[key], other.drift[key])
        for kw in (dict(drift_lag=1), dict(drift_lag=3.), dict(drift_lag=n), dict(drift_lag=3, drift_threshold=0.),
                   dict(drift_lag=3, drift_threshold=1.1)):
            with self.assertRaises(ValueError):
                estimate_koopman_observation(y, np.arange(6), **{**options, **kw})
        with self.assertRaisesRegex(ValueError, 'separate_drift'):
            estimate_koopman_observation(y, np.arange(6), components=2, drift_lag=3)

    def test_long_lag_runner_options(self):
        from hdpgpc.experiments import adaptive_koopman as experiment
        _, y = koopman()
        args = experiment.build_parser().parse_args([
            '--arms', 'affine', 'drift', '--components', '2', '--drift-lag', '3',
            '--dynamics-clock', 'shared-clock'])
        args.seed = 0
        paths = {}
        for arm in args.arms:
            opts = experiment.record_arguments(args, 'worm1', arm, len(y))
            drift = experiment.configuration(y[..., 0], opts).observation.koopman_drift
            paths[arm] = experiment.fit_directory(opts, 'worm1', arm).name
            self.assertEqual(None if drift is None else drift['drift_lag'], 3 if arm == 'drift' else None)
        self.assertEqual(paths, {'affine': 'worm1-affine-s0-shared-clock-none',
                                 'drift': 'worm1-drift-s0-shared-clock-none-l3-t0.5'})
        with self.assertRaises(SystemExit):
            experiment.main(['--arms', 'affine', '--drift-lag', '3'])

    def test_experiment_arm_is_opt_in(self):
        from hdpgpc.experiments import adaptive_koopman as experiment
        _, y = koopman()
        parser = experiment.build_parser()
        self.assertNotIn('drift', parser.parse_args([]).arms)
        args = parser.parse_args(['--arms', 'affine', 'drift', '--components', '2',
                                  '--drift-timescale', '11'])
        args.seed = 0
        for arm in args.arms:
            opts = experiment.record_arguments(args, '13_30', arm, len(y))
            cfg = experiment.configuration(y[..., 0], opts)
            drift = cfg.observation.koopman_drift
            if arm == 'drift':
                self.assertAlmostEqual(drift['persistence'], np.exp(-1/11))
            else:
                self.assertIsNone(drift)


if __name__ == '__main__':
    unittest.main()
