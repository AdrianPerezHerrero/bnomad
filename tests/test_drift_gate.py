"""Joint switching signal and background smoother, gate and held-out selection."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.linalg import block_diag
from scipy.special import expit
import torch

from hdpgpc import HDPGPC, HDPGPCConfig
from hdpgpc.config import with_koopman_emission
from hdpgpc.dynamics import _shared_state
from hdpgpc.emissions import estimate_koopman_observation
from hdpgpc.emissions._koopman_drift import DriftGate
from hdpgpc.experiments import adaptive_koopman
from hdpgpc.hdp._recurrence import PersistenceGates, path_moments
from hdpgpc.inference._assignments import from_labels
from test_shared_clock import bound, dense, koopman, one_hot, system


class DriftGateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_only_the_slow_coordinate_predicts_the_outgoing_edge(self):
        # Isolate q(gate) with known states, an unrelated signal, one true
        # trigger, and one independent slow distractor. A redraw always flips.
        rng = np.random.default_rng(815)

        def sample(n):
            x = rng.normal(size=(n, 3))
            for t in range(1, n):
                x[t, 1:] = .9*x[t-1, 1:] + np.sqrt(.19)*x[t, 1:]
            events = rng.random(n-1) < expit(-1.5 + 2*x[:-1, 1])
            return x, np.r_[0, np.cumsum(events) % 2]

        x, labels = sample(2000)
        test, held = sample(1200)
        _, pair = from_labels(labels, 2, torch.zeros(1, dtype=torch.float64))
        transitions = pair.new_tensor([[-100., 0.], [0., -100.]])
        losses, norms = [], []
        for scale in [0., .05, .5]:
            bg = SimpleNamespace(scale=scale, indices=[0, 1]) if scale else None
            gates = PersistenceGates.prior(2, pair.new_ones(1), 1., True, bg)
            d = gates.mean.shape[1]-1
            mean = pair.new_tensor(np.c_[np.ones(len(x)), x[:, :d]])
            moments = [(mean, mean[:, :, None]*mean[:, None, :])] * 2
            for _ in range(10):
                if gates.fit(moments, pair, transitions):
                    break
            beta = gates.mean.numpy()
            score = (np.c_[np.ones(len(test)-1), test[:-1, :d]] * beta[held[:-1]]).sum(1)
            losses.append(np.mean(np.logaddexp(0., score) - score*(np.diff(held) != 0)))
            norms.append(np.linalg.norm(beta[:, 2:]))
        self.assertLess(losses[-1], losses[0] - .1)
        self.assertLess(norms[1], norms[2])
        self.assertTrue((beta[:, 2] > 1.).all())
        self.assertTrue((np.abs(beta[:, 3]) < .3).all())

    def test_joint_conditioning_and_normalized_bound(self):
        # Independent dense reference q0(x) p(r|b), updated with a coupled
        # quadratic potential at the source time of each outgoing edge.
        rng = np.random.default_rng(216)
        prior, model, emissions = system(clusters=2)
        labels = [0, 0, 1, 0, 1, 1, 0]
        n = len(labels)
        y = rng.normal(size=(n, 3))
        b = rng.normal(size=(n, 3))
        rho, v = .86, np.array([.79, .37, 0.])
        gate = DriftGate(b, dict(persistence=rho, variance=v, gate_scale=.4, gate_components=3))
        np.testing.assert_array_equal(gate.indices, [0, 1])
        (mx, Vx), evidence = dense(prior, model, emissions, y, labels)
        diffs = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        prior_b = np.kron(rho**diffs, np.diag(v[:2]))
        noise_b = np.kron(np.eye(n), np.diag(1 - v[:2]))
        Vb = np.linalg.inv(np.linalg.inv(prior_b) + np.linalg.inv(noise_b))
        mb = Vb @ np.linalg.solve(noise_b, b[:, :2].ravel())
        order = np.c_[np.arange(2*n).reshape(n, 2), 2*n + np.arange(2*n).reshape(n, 2)].ravel()
        reference = block_diag(Vx, Vb)[np.ix_(order, order)]
        base_mean = np.r_[mx, mb][order]
        weights = one_hot(labels, 2)
        base = _shared_state.smooth(emissions, torch.as_tensor(y), weights)
        for strength in [0., 1.]:
            a = rng.normal(size=(n-1, 4))
            J = strength * a[:, :, None] * a[:, None, :]
            h = strength * rng.normal(size=a.shape)
            path = _shared_state.smooth(emissions, torch.as_tensor(y), weights,
                                        drift_gate=gate, gate_potential=(J, h))
            inv = np.linalg.inv(reference)
            V = np.linalg.inv(inv + block_diag(*J, np.zeros((4, 4))))
            m = V @ (inv @ base_mean + np.r_[h.ravel(), np.zeros(4)])
            means, second = path_moments(path)
            np.testing.assert_allclose(means[:, 1:].numpy().ravel(), m, atol=1e-10)
            for t in range(n):
                s = slice(4*t, 4*t+4)
                np.testing.assert_allclose(path.joint_covariances[t], V[s, s], atol=1e-10)
                np.testing.assert_allclose(second[t, 1:, 1:], V[s, s]+np.outer(m[s], m[s]), atol=1e-10)
                if t:
                    np.testing.assert_allclose(path.lag[t], V[4*t:4*t+2, 4*t-4:4*t-2], atol=1e-10)
            # Original likelihood minus the KL of the full joint trajectory.
            diff = m-base_mean
            kl = .5 * (np.trace(inv @ V) + diff @ inv @ diff - len(m)
                       + np.linalg.slogdet(reference)[1] - np.linalg.slogdet(V)[1])
            _, score = bound(emissions, y, path, weights)
            self.assertAlmostEqual(score + path.drift_log_density, evidence-kl, places=8)
            if not strength:
                np.testing.assert_allclose(path.entropy, base.entropy, atol=1e-10)
                self.assertAlmostEqual(path.drift_log_density, 0., places=9)
            # Even a strong outgoing potential is excluded at the first filtered tick.
            np.testing.assert_allclose(path.filtered_means[0], base.filtered_means[0], atol=1e-10)

    def test_gate_posterior_signal_rotation_and_predictions(self):
        config, y = koopman(hard=False, gate='recurrent', it_limit=2)
        init = estimate_koopman_observation(y, np.arange(6), components=2, separate_drift=True)
        config = with_koopman_emission(config, init, drift_gate_scale=.3, drift_gate_components=2)
        fitted = HDPGPC(HDPGPCConfig.from_yaml(config.to_yaml())).fit(y)
        state, gate = fitted._backend, fitted.persistence_gates_
        drift, path = fitted.drift_path_, fitted.shared_path_
        obs = fitted.observation_parameters_
        indices = gate['drift_indices']
        self.assertEqual(len(indices), 2)
        np.testing.assert_allclose(state._gates.precision[-2:], 1 / .3**2)
        self.assertEqual(gate['weights'].shape[1], 2)
        self.assertEqual(gate['drift_weights'].shape[1], 2)
        self.assertEqual(path['mean'].shape[1], 2)
        self.assertEqual(drift['joint_covariance'].shape, (len(y), 4, 4))
        for g, p in ((gate, path), (fitted.koopman_axes_['gates'], fitted.koopman_axes_['shared_path'])):
            joint = np.c_[np.ones(len(y)), p['mean'], drift['mean'][:, indices]]
            np.testing.assert_allclose(expit(joint[:-1] @ g['mean'].T), gate['redraw_probability'], atol=1e-10)
        other = np.delete(np.arange(drift['mean'].shape[1]), indices)
        C = np.c_[obs['C'], obs['drift_decoder'][:, indices]]
        D = obs['drift_decoder'][:, other]
        for k in fitted.cluster_ids_:
            t = fitted.posterior(k)[0].observation_index
            # The variational decoder adds loading and intercept uncertainty
            # on top of the observation noise and state covariance.
            inner = obs['signal_parameters']
            V = inner['posterior']['column_covariance']
            u = np.r_[1., path['mean'][t]]
            uncertainty = u @ V @ u + np.trace(V[1:, 1:] @ path['covariance'][t])
            cov = (obs['Sigma'] + C @ drift['joint_covariance'][t] @ C.T
                   + (D * drift['variance'][t, other]) @ D.T
                   + uncertainty * obs['C'] @ inner['Sigma'] @ obs['C'].T)
            np.testing.assert_allclose(fitted.predictive(k).covariance[0], cov, atol=1e-8)
        parts = state._split_merge_parts
        self.assertIn('drift_conditional', parts)
        self.assertAlmostEqual(sum(v for k, v in parts.items() if k != 'lds_raw'),
                               float(state._split_merge_score), places=8)

    def test_opt_in_and_restrictions(self):
        config, y = koopman(gate='recurrent', it_limit=1)
        init = estimate_koopman_observation(y, np.arange(6), components=2, separate_drift=True)
        for scale in [-1, np.inf, np.nan, True]:
            with self.assertRaises(ValueError):
                with_koopman_emission(config, init, drift_gate_scale=scale)
        for fields in [dict(hdp=replace(config.hdp, persistence_gate='none')),
                       dict(dynamics=replace(config.dynamics, clock='cluster-clock'))]:
            with self.assertRaisesRegex(ValueError, 'drift gate'):
                HDPGPC(with_koopman_emission(replace(config, **fields), init, drift_gate_scale=.3))
        plain = estimate_koopman_observation(y, np.arange(6), components=2)
        with self.assertRaisesRegex(ValueError, 'separate_drift'):
            with_koopman_emission(config, plain, drift_gate_scale=.3)
        off = with_koopman_emission(config, init, drift_gate_scale=0.)
        self.assertNotIn('gate_scale', off.observation.koopman_drift)
        self.assertNotIn('gate_scale', init.drift)

    def test_arm_settings_are_independent(self):
        parser = adaptive_koopman.build_parser()
        self.assertNotIn('drift-gate', parser.parse_args([]).arms)
        args = parser.parse_args(['--arms', 'drift-gate', 'affine', 'drift', '--components', '2',
                                  '--records', 'worm5', '--persistence-gate', 'recurrent',
                                  '--dynamics-clock', 'shared-clock', '--drift-gate-scale', '.25',
                                  '--drift-gate-components', '1'])
        args.seed = 0
        _, y = koopman()
        for arm in args.arms:
            opts = adaptive_koopman.record_arguments(args, 'worm5', arm, len(y))
            obs = adaptive_koopman.configuration(y[..., 0], opts).observation
            if arm == 'drift-gate':
                self.assertEqual(obs.koopman_drift['gate_scale'], .25)
                self.assertEqual(obs.koopman_drift['gate_components'], 1)
            else:
                self.assertNotIn('gate_scale', obs.koopman_drift or {})


if __name__ == '__main__':
    unittest.main()
