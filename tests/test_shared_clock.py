"""One latent path shared by all clusters (docs/shared_clock.md), checked against dense Gaussian calculations."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.linalg import block_diag
from scipy.special import expit, logsumexp
from scipy.stats import multivariate_normal
import torch

from hdpgpc import HDPGPC, HDPGPCConfig
from hdpgpc.config import MatrixPolicyConfig, NoisePolicyConfig, with_fixed_observation_model, with_mfa_emission
from hdpgpc.diagnostics import model_latent_trajectories
from hdpgpc.diagnostics._affine_dynamics import affine_dynamics_diagnostics
from hdpgpc.dynamics import _shared_state, _trajectory
from hdpgpc.emissions._fixed_observation import AffineGaussianObservation
from hdpgpc.experiments import records
from hdpgpc.hdp._recurrence import PersistenceGates, path_moments
from hdpgpc.inference._assignments import from_labels
from test_koopman import initialized
from test_schedule_compatibility import decoder, recipe, section, switching


def system(clusters=3, size=2, features=3, seed=0):
    """Cluster dynamics and one emission, attached to objects with the fields the smoother reads."""
    rng = np.random.default_rng(seed)
    spd = lambda n, scale: scale * (np.eye(n) + .2 * (lambda r: r @ r.T)(rng.normal(size=(n, n))))
    prior = rng.normal(size=size), spd(size, 1.)
    # Diagonal noise: the library adds a small jitter before factorizing a full one.
    model = AffineGaussianObservation(rng.normal(size=(features, size)), np.diag(rng.uniform(.2, .6, features)),
                                      np.arange(features)[:, None], rng.normal(size=features), np.eye(size))
    tensor = lambda v: torch.as_tensor(np.array(v))
    return prior, model, [SimpleNamespace(
        dynamics_clock='shared-clock', constant_input=True, A=[tensor(.8 * np.eye(size) + .2 * rng.normal(size=(size, size)))],
        b=[tensor(rng.normal(size=(size, 1)))], Gamma=[tensor(spd(size, .2))], Sigma=[tensor(model.Sigma)],
        f_star_sm=[tensor(prior[0]).reshape(-1, 1)], cov_f_sm=[tensor(prior[1])],
        fixed_observation_model=model) for _ in range(clusters)]


def dense(prior, model, emissions, y, labels):
    """Joint mean and covariance of (x_1..x_T, y_1..y_T) for one label path, by propagation."""
    frames, size = len(labels), len(prior[0])
    mean, noise = np.zeros(frames * size), np.zeros((frames * size,) * 2)
    lower = np.eye(frames * size)               # x = lower @ innovations
    block = lambda t: slice(t * size, (t + 1) * size)
    mean[block(0)], noise[block(0), block(0)] = prior
    for t in range(1, frames):
        e = emissions[labels[t]]
        A = e.A[0].numpy()
        mean[block(t)] = A @ mean[block(t - 1)] + e.b[0].numpy()[:, 0]
        lower[block(t)] += A @ lower[block(t - 1)]
        noise[block(t), block(t)] = e.Gamma[0].numpy()
    covariance = lower @ noise @ lower.T
    C = block_diag(*[model.C] * frames)
    y_mean = C @ mean + np.tile(model.offset, frames)
    y_covariance = C @ covariance @ C.T + block_diag(*[model.Sigma] * frames)
    gain = np.linalg.solve(y_covariance, C @ covariance).T
    posterior = mean + gain @ (y.reshape(-1) - y_mean), covariance - gain @ C @ covariance
    return posterior, multivariate_normal(y_mean, y_covariance).logpdf(y.reshape(-1))


def one_hot(labels, clusters):
    return torch.nn.functional.one_hot(torch.as_tensor(labels), clusters).double()


def bound(emissions, y, path, weights):
    """E log p(y, x | labels) + H[q(x)] through the scores the search uses."""
    for e in emissions:
        e._shared_path = path
    scores = torch.stack([_shared_state.latent_scores(e) + _shared_state.observation_scores(e, torch.as_tensor(y))
                          for e in emissions], 1)
    return scores, float((scores * weights).sum())


class SmootherTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.prior, self.model, self.emissions = system()
        self.y, self.labels = rng.normal(size=(9, 3)), np.array([0, 0, 1, 2, 2, 0, 1, 1, 2])
        self.weights = one_hot(self.labels, 3)
        self.path = _shared_state.smooth(self.emissions, torch.as_tensor(self.y), self.weights)

    def test_moments_match_the_joint_gaussian_across_switches(self):
        (mean, covariance), _ = dense(self.prior, self.model, self.emissions, self.y, self.labels)
        blocks = covariance.reshape(9, 2, 9, 2).transpose(0, 2, 1, 3)
        np.testing.assert_allclose(self.path.means.reshape(-1), mean, atol=1e-10)
        for t in range(9):
            np.testing.assert_allclose(self.path.covariances[t], blocks[t, t], atol=1e-10)
            if t:
                np.testing.assert_allclose(self.path.lag[t], blocks[t, t - 1], atol=1e-10)
            (mean_t, covariance_t), _ = dense(self.prior, self.model, self.emissions, self.y[:t+1], self.labels[:t+1])
            np.testing.assert_allclose(self.path.filtered_means[t], mean_t[-2:], atol=1e-10)
            np.testing.assert_allclose(self.path.filtered_covariances[t], covariance_t[-2:, -2:], atol=1e-10)
        entropy = .5 * (len(mean) * (1 + np.log(2 * np.pi)) + np.linalg.slogdet(covariance)[1])
        self.assertAlmostEqual(self.path.entropy.sum(), entropy, places=9)

    def test_gate_feedback_matches_a_dense_gaussian_for_soft_paths(self):
        # Mix two paths in expected log density. Neither the dynamics nor the
        # gate precision is hard-assigned, and self-edges can be redraws.
        labels = [self.labels, (self.labels + 1) % 3]
        weights = torch.zeros_like(self.weights)
        pair = torch.zeros((9, 3, 3), dtype=torch.float64)
        J, h = np.zeros((18, 18)), np.zeros(18)
        for z, p in zip(labels, (.35, .65)):
            r, edges = from_labels(z, 3, weights)
            weights += p * r
            pair += p * edges
            (m, V), _ = dense(self.prior, self.model, self.emissions, self.y, z)
            J += p * np.linalg.inv(V)
            h += p * np.linalg.solve(V, m)

        log_pi = np.log([[.6, .3, .1], [.2, .5, .3], [.2, .1, .7]])
        gates = PersistenceGates.prior(3, weights.new_ones(2), 1., True)
        gates.fit([path_moments(self.path)] * 3, pair, torch.as_tensor(log_pi))
        redraws = gates.redraws(pair, torch.as_tensor(log_pi))
        potential = gates.path_potential(pair, redraws)
        actual = _shared_state.smooth(self.emissions, torch.as_tensor(self.y), weights,
                                      gate_potential=potential)

        # Independent dense normal equations, one outgoing edge at a time.
        for t, i, j in product(range(8), range(3), range(3)):
            mass = float(pair[t + 1, i, j])
            if not mass:
                continue
            a = np.r_[1., self.path.means[t]]
            X = np.outer(a, a)
            X[1:, 1:] += self.path.covariances[t]
            theta = gates.mean[i].numpy()
            B = np.outer(theta, theta) + gates.covariance[i].numpy()
            xi = np.sqrt(np.trace(X @ B))
            omega = np.tanh(xi / 2) / (2 * xi)
            u = 1. if i != j else expit(a @ theta + log_pi[i, i])
            block = slice(2 * t, 2 * t + 2)
            J[block, block] += mass * omega * B[1:, 1:]
            h[block] += mass * ((u - .5) * theta[1:] - omega * B[1:, 0])
        covariance = np.linalg.inv(J)
        np.testing.assert_allclose(actual.means.ravel(), np.linalg.solve(J, h), atol=1e-10)
        for t in range(9):
            block = slice(2 * t, 2 * t + 2)
            np.testing.assert_allclose(actual.covariances[t], covariance[block, block], atol=1e-10)
            if t:
                np.testing.assert_allclose(actual.lag[t], covariance[block, 2*t-2:2*t], atol=1e-10)
        # No information about the next switch may enter the first filtered state.
        np.testing.assert_allclose(actual.filtered_means[0], self.path.filtered_means[0], atol=1e-10)
        np.testing.assert_allclose(actual.filtered_means[-1], actual.means[-1], atol=1e-10)

    def test_scores_give_the_exact_evidence_of_the_labels_and_a_bound_for_others(self):
        scores, value = bound(self.emissions, self.y, self.path, self.weights)
        _, evidence = dense(self.prior, self.model, self.emissions, self.y, self.labels)
        self.assertAlmostEqual(value, evidence, places=9)
        for t, k in product(range(1, 9), range(3)):
            labels = self.labels.copy()
            labels[t] = k
            changed = value + float(scores[t, k] - scores[t, self.labels[t]])
            self.assertLessEqual(changed, dense(self.prior, self.model, self.emissions, self.y, labels)[1] + 1e-9)
        # The first frame has no transition, so its label is left to the HDP.
        self.assertAlmostEqual(float(scores[0].max() - scores[0].min()), 0., places=10)

    def test_path_is_optimal_for_soft_labels(self):
        weights = torch.as_tensor(np.random.default_rng(2).dirichlet(np.ones(3), size=9))
        path = _shared_state.smooth(self.emissions, torch.as_tensor(self.y), weights)
        best = bound(self.emissions, self.y, path, weights)[1]
        for step in np.random.default_rng(3).normal(scale=.1, size=(10, 9, 2)):
            other = SimpleNamespace(**{**vars(path), 'means': path.means + step})
            self.assertLess(bound(self.emissions, self.y, other, weights)[1], best)
        for sign in (-1, 1):  # scaling the joint covariance by s moves the entropy by dT/2 log s
            s = 1 + sign * .05
            other = SimpleNamespace(**{**vars(path), 'covariances': s * path.covariances, 'lag': s * path.lag,
                                       'entropy': path.entropy + np.log(s)})
            self.assertLess(bound(self.emissions, self.y, other, weights)[1], best)

    def test_a_single_cluster_is_an_ordinary_smoother(self):
        labels = np.zeros(9, dtype=int)
        path = _shared_state.smooth(self.emissions[:1], torch.as_tensor(self.y), one_hot(labels, 1))
        (mean, _), evidence = dense(self.prior, self.model, self.emissions, self.y, labels)
        np.testing.assert_allclose(path.means.reshape(-1), mean, atol=1e-10)
        self.assertAlmostEqual(bound(self.emissions[:1], self.y, path, one_hot(labels, 1))[1], evidence, places=9)


def shared(config, hard=True, **sections):
    inference = dict(hard_assignments=hard, it_limit=sections.pop('it_limit', 3))
    return section(config, dynamics=dict(clock='shared-clock', constant_input=True, lds_update='conjugate_batch'),
                   alignment=dict(policy='none'), inference=inference, **sections)


def koopman(hard=True, gate='none', **sections):
    config, data = initialized('split_merge', hard)
    return shared(config, hard, hdp=dict(gamma=None, trans_alpha=None, start_alpha=None, kappa=None, hdp_hyp='max',
                                         persistence_gate=gate), **sections), data


def fixed_decoder(sigma='cluster', **sections):
    data = switching()
    config = with_fixed_observation_model(recipe('split_merge', data), decoder(data),
                                          sigma_policy=NoisePolicyConfig(mode=sigma))
    return shared(config, **sections), data


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_dynamics_learn_from_every_frame_they_enter(self):
        config, data = koopman()
        model = HDPGPC(config).fit(data)
        state, path = model._backend, model.shared_path_
        self.assertGreater(state.M, 1)
        labels = model.labels_
        for k, gp in enumerate(state.gpmodels[0]):
            np.testing.assert_array_equal(gp.indexes, np.flatnonzero(labels == k))
            np.testing.assert_array_equal(torch.stack(gp.f_star_sm[1:])[..., 0].numpy(), path['mean'][labels == k])
            gp = deepcopy(gp)
            gp.reinit_LDS(save_last=False)
            prior = gp.internal_params
            _trajectory.bayesian_batch_params(gp, state.resp_last[:, k])
            # Conjugate regression of x_t on (x_{t-1}, 1), including frames that follow another cluster.
            rows = np.flatnonzero(labels == k)
            rows = rows[rows > 0]
            second = lambda s, t, c: np.einsum('ti,tj->ij', path['mean'][s], path['mean'][t]) + c.sum(0)
            X = np.zeros((3, 3))
            X[:2, :2] = second(rows - 1, rows - 1, path['covariance'][rows - 1])
            X[:2, 2] = X[2, :2] = path['mean'][rows - 1].sum(0)
            X[2, 2] = len(rows)
            Y = np.c_[second(rows, rows - 1, path['lag_covariance'][rows]), path['mean'][rows].sum(0)]
            K0 = np.diag([1., 1., config.dynamics.constant_input_strength])
            M0 = np.c_[prior.get_mean().numpy(), np.zeros(2)]
            expected = np.linalg.solve(X + K0, (Y + M0 @ K0).T).T
            np.testing.assert_allclose(gp.A[-1].numpy(), expected[:, :2], atol=1e-8)
            np.testing.assert_allclose(gp.b[-1].numpy()[:, 0], expected[:, 2], atol=1e-8)

    def test_retained_path_and_scores_belong_to_the_final_parameters(self):
        for hard, gate in ((True, 'none'), (False, 'none'), (True, 'constant'), (True, 'recurrent')):
            with self.subTest(hard=hard, gate=gate):
                config, data = koopman(hard, gate)
                model = HDPGPC(config).fit(data)
                state = model._backend
                observations = torch.as_tensor(data[..., 0])
                again = _shared_state.smooth(state.gpmodels[0], observations, state.resp_last)
                if gate == 'recurrent':
                    self.assertTrue(model.split_merge_convergence_['gate']['coupled_converged'])
                    self.assertGreater(np.abs(model.shared_path_['mean'] - again.means).max(), 1e-6)
                    gates, pair = state._gates, state.respPair_last
                    potential = gates.path_potential(pair, gates.redraws(pair, state.trans_A))
                    again = _shared_state.smooth(state.gpmodels[0], observations, state.resp_last,
                                                 gate_potential=potential)
                np.testing.assert_allclose(model.shared_path_['mean'], again.means, atol=1e-9)
                np.testing.assert_allclose(model.shared_path_['covariance'], again.covariances, atol=1e-9)
                for k, gp in enumerate(state.gpmodels[0]):
                    torch.testing.assert_close(state.q_lat_last[:, k, 0], _shared_state.latent_scores(gp))
                    torch.testing.assert_close(state.q_last[:, k, 0], state.q_last[:, 0, 0])  # one emission
                self.assertEqual(len(model.labels_), len(data))
                restored = pickle.loads(pickle.dumps(model))
                np.testing.assert_array_equal(restored.shared_path_['mean'], model.shared_path_['mean'])
                last = state.gpmodels[0][0].indexes[-1]
                self.assertEqual(model.posterior(0)[0].observation_index, last)
                np.testing.assert_allclose(model.posterior(0)[0].smoothed_mean, model.shared_path_['mean'][last])

    def test_coupled_soft_assignments_match_all_1024_label_paths(self):
        config, data = koopman(False, 'recurrent')
        config = section(config, hdp=dict(max_models=2), inference=dict(split_merge_refine_steps=1))
        model = HDPGPC(config).fit(data[:10])
        state, path = model._backend, model.shared_path_
        self.assertEqual(state.M, 2)
        self.assertTrue(model.split_merge_convergence_['gate']['coupled_converged'])
        paths = np.array(list(product(range(2), repeat=10)))
        start = state.hdp.expected_log_start(2, state.startTheta).numpy()
        evidence = (state.q_last + state.q_lat_last)[:, :, 0].numpy()
        scores = start[paths[:, 0]] + evidence[np.arange(10), paths].sum(1)
        log_pi = state.trans_A.numpy()
        precision = np.stack([np.diag(state._gates.precision.numpy())] * 2)
        linear = np.zeros((2, 3))
        for t, i in product(range(9), range(2)):
            a = np.r_[1., path['mean'][t]]
            X = np.outer(a, a)
            X[1:, 1:] += path['covariance'][t]
            theta = state._gates.mean[i].numpy()
            B = np.outer(theta, theta) + state._gates.covariance[i].numpy()
            xi = np.sqrt(np.trace(X @ B))
            base = -np.logaddexp(xi / 2, -xi / 2)
            active = paths[:, t] == i
            j = paths[active, t + 1]
            redraw = base + a @ theta / 2 + log_pi[i, j]
            persist = np.where(j == i, base - a @ theta / 2, -np.inf)
            scores[active] += np.logaddexp(redraw, persist)
            # Independently reconstruct the Gaussian gate posterior at the
            # retained path, including the fractional redraws of self-edges.
            outgoing = state.respPair_last[t + 1, i].numpy()
            mass = outgoing.sum()
            d = outgoing[1 - i] + outgoing[i] * expit(a @ theta + log_pi[i, i])
            precision[i] += mass * np.tanh(xi / 2) / (2 * xi) * X
            linear[i] += (d - mass / 2) * a
        np.testing.assert_allclose(state._gates.covariance, np.linalg.inv(precision), atol=1e-6)
        np.testing.assert_allclose(state._gates.mean, np.linalg.solve(precision, linear[..., None])[..., 0],
                                   atol=1e-6)
        probability = np.exp(scores - logsumexp(scores))
        for t in range(10):
            expected = np.bincount(paths[:, t], probability, minlength=2)
            np.testing.assert_allclose(state.resp_last[t], expected, atol=1e-6, rtol=0)
            if t:
                edges = np.zeros((2, 2))
                np.add.at(edges, (paths[:, t-1], paths[:, t]), probability)
                np.testing.assert_allclose(state.respPair_last[t], edges, atol=1e-6, rtol=0)

    def test_one_cluster_reproduces_the_cluster_clock(self):
        # A single cluster owns every frame, so both clocks describe the same chain. The
        # cluster clock inflates the noise of the first frame's score by one percent.
        config, data = koopman()
        config = section(config, hdp=dict(max_models=1))
        fits = [HDPGPC(section(config, dynamics=dict(clock=clock))).fit(data)
                for clock in ('cluster-clock', 'shared-clock')]
        first, second = (fit._backend.gpmodels[0][0] for fit in fits)
        for name in ('A', 'b', 'Gamma', 'C', 'Sigma'):
            torch.testing.assert_close(getattr(first, name)[-1], getattr(second, name)[-1], atol=1e-6, rtol=1e-6)
        self.assertAlmostEqual(float(fits[0]._backend._split_merge_score),
                               float(fits[1]._backend._split_merge_score), delta=.05)

    def test_fixed_decoders_learn_cluster_noise(self):
        config, data = fixed_decoder()
        model = HDPGPC(config).fit(data)
        state = model._backend
        self.assertGreater(state.M, 1)
        noises = [gp.Sigma[-1] for gp in state.gpmodels[0]]
        self.assertFalse(torch.allclose(noises[0], noises[1]))
        self.assertTrue(np.isfinite(float(state._split_merge_score)))

    def test_recovers_dynamics_that_no_single_frame_reveals(self):
        # One continuous path, two rotation speeds: the marginal distribution of a frame is the same.
        rng = np.random.default_rng(0)
        turn = lambda a: .99 * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        speeds, labels = (turn(.05), turn(.6)), np.repeat(np.arange(6) % 2, 50)
        x = np.zeros((300, 2))
        x[0] = 1.
        for t in range(1, 300):
            x[t] = speeds[labels[t]] @ x[t-1] + .14 * rng.normal(size=2)
        loading = np.linalg.qr(rng.normal(size=(6, 2)))[0]
        data = (x @ loading.T + .05 * rng.normal(size=(300, 6)))[..., None]
        config = with_fixed_observation_model(recipe('split_merge', data), decoder(data))
        config = shared(config, it_limit=8, hdp=dict(max_models=2, gamma=None, trans_alpha=None, start_alpha=None,
                                                     kappa=None, hdp_hyp='more_sticky'))
        found = HDPGPC(config).fit(data).labels_
        accuracy = max(np.mean(found == labels), np.mean(found == 1 - labels))
        self.assertGreater(accuracy, .95)

    def test_recipes_and_unsupported_combinations(self):
        config, data = koopman()
        self.assertEqual(HDPGPCConfig.from_yaml(config.to_yaml()).dynamics.clock, 'shared-clock')
        with self.assertRaisesRegex(ValueError, 'shared-clock'):
            config.build_model(schedule='online')
        for sections, message in (
                (dict(inference=dict(schedule='online', it_limit=None)), 'offline'),
                (dict(inference=dict(offline_strategy='legacy')), 'split_merge'),
                (dict(dynamics=dict(lds_update='conjugate_sequential')), 'conjugate_batch'),
                (dict(hdp=dict(transition_topology='left_to_right')), 'ergodic'),
                (dict(multi_output=dict(use_snr=True)), 'one output')):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                section(config, **sections).build_model()
        with self.assertRaisesRegex(ValueError, 'learned per-cluster A'):
            section(fixed_decoder('fixed')[0], dynamics=dict(
                A_policy=MatrixPolicyConfig(mode='fixed', value=np.eye(2)))).build_model()
        with self.assertRaisesRegex(ValueError, 'Koopman affine'):
            shared(with_mfa_emission(recipe('split_merge', data), decoder(data), dynamic=True)).build_model()
        backend = config.build_model(schedule='offline')
        for call in (lambda: backend.offline.classify_batch(data, data), lambda: backend.offline.fit_labels(data, data, None, 2)):
            with self.assertRaisesRegex(ValueError, 'shared-clock'):
                call()

    def test_runner_saves_the_path_and_the_gates(self):
        rng = np.random.default_rng(8)
        x = np.linspace(0., 2 * np.pi, 8)
        values = np.stack([np.sin(x), np.cos(x)], axis=1)[None].repeat(12, axis=0)
        values[6:] *= -1
        values += rng.normal(scale=.02, size=values.shape)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.save(root / '207.npy', values)
            np.save(root / '207_labels.npy', np.repeat(['N', 'V'], 6))
            report, = records.run_records(records.build_parser('mitbih', 'pca').parse_args([
                '--data-dir', directory, '--output-dir', str(root / 'out'), '--records', '207', '--channels', '0',
                '--components', '2', '--calibration-samples', '12', '--iterations', '1', '--exploration-steps', '1',
                '--max-clusters', '2', '--offline-strategy', 'split_merge', '--lds-update', 'conjugate_batch',
                '--dynamics-clock', 'shared-clock', '--hdp-preset', 'max', '--persistence-gate', 'recurrent',
                '--no-fit-gp', '--alignment', 'none', '--no-plots', '--verbose', 'silent']))
            self.assertEqual(report['status'], 'ok', report.get('error'))
            output = Path(report['output_directory'])
            with np.load(output / 'shared_path.npz') as path, np.load(output / 'persistence_gates.npz') as gates:
                self.assertEqual((path['mean'].shape, path['covariance'].shape), ((12, 2), (12, 2, 2)))
                self.assertEqual(gates['weights'].shape, (report['clusters'], 2))

    def test_every_frame_is_a_step_of_a_cluster_visited_in_bouts(self):
        config, data = fixed_decoder()
        model = HDPGPC(config).fit(data)
        self.assertGreater(np.count_nonzero(np.diff(model.labels_)), 1)
        records_ = affine_dynamics_diagnostics(model, model_latent_trajectories(model), .5 * np.arange(len(data)),
                                               samples=0, seed=0, interpretation='')
        self.assertGreater(len(records_), 1)
        for record in records_:
            self.assertEqual(record['step_seconds'], .5)


if __name__ == '__main__':
    unittest.main()
