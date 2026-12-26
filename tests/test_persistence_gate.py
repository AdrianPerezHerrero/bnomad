"""Contracts of the state-dependent persistence gate (docs/persistence_gate.md)."""
from itertools import product
import pickle
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from scipy.special import expit, logsumexp
import torch

from hdpgpc import HDPGPC, HDPGPCConfig
from hdpgpc.config import HDPConfig, with_koopman_emission, with_mfa_emission, with_pca_emission
from hdpgpc.emissions import estimate_koopman_observation, estimate_mfa_observation, estimate_pca_observation
from hdpgpc.experiments import records
from hdpgpc.experiments._arguments import validate_common
from hdpgpc.hdp._recurrence import PersistenceGates
from hdpgpc.inference import _split_merge
from hdpgpc.inference._assignments import from_labels
from hdpgpc.inference._messages import assignment_messages, coupled_state_coef, state_log_weights
from test_koopman import initialized
from test_schedule_compatibility import recipe, section, switching

NATIVE = dict(gamma=None, trans_alpha=None, start_alpha=None, kappa=None)


def gated(kind, hard=True, clock='cluster-clock-jump', **inference):
    config, data = initialized('split_merge', hard)
    return section(config, alignment=dict(policy='none'),
                   hdp=dict(NATIVE, hdp_hyp='max', persistence_gate=kind),
                   dynamics=dict(clock=clock, constant_input=True), inference=inference), data


def moments(points, variance=0.):
    """Moments of [1, x] for Gaussian latent states with one isotropic variance."""
    x = torch.as_tensor(points, dtype=torch.float64)
    augmented = torch.cat((x.new_ones((len(x), 1)), x), 1)
    second = augmented[:, :, None] * augmented[:, None, :]
    second[:, 1:, 1:] += variance * torch.eye(x.shape[1], dtype=x.dtype)
    return augmented, second


def prior(count, dimension, recurrent=True, scale=1.):
    return PersistenceGates.prior(count, torch.ones(dimension, dtype=torch.float64), scale, recurrent)


def random_case(frames=60, count=3, dimension=2, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.repeat(rng.integers(count, size=frames), rng.integers(1, 6, size=frames))[:frames]
    _, pair = from_labels(labels, count, torch.zeros(1, dtype=torch.float64))
    log_pi = torch.as_tensor(np.log(rng.dirichlet(np.ones(count), size=count)))
    return [moments(rng.normal(size=(frames, dimension)), .1) for _ in range(count)], pair, log_pi


class GateFactorTests(unittest.TestCase):
    def test_balanced_events_still_update_the_variance(self):
        gates = prior(2, 1, recurrent=False)
        pair = torch.zeros((21, 2, 2), dtype=torch.float64)
        pair[1:11, 0, 0] = pair[11:, 0, 1] = 1.
        never = torch.full((2, 2), -1e6, dtype=torch.float64)
        self.assertTrue(gates.fit([moments(np.zeros((21, 1)))] * 2, pair, never))
        self.assertEqual(float(gates.mean[0, 0]), 0.)
        # Solve the scalar variance fixed point independently of the gate update.
        from scipy.optimize import brentq
        variance = brentq(lambda v: 1 / v - 1 / 25 - 10 * np.tanh(np.sqrt(v) / 2) / np.sqrt(v), .01, 25.)
        self.assertAlmostEqual(float(gates.covariance[0, 0, 0]), variance, places=7)

    def test_opposite_redraw_changes_do_not_cancel(self):
        before = torch.zeros((3, 2, 2), dtype=torch.float64)
        before[1, 0, 0], before[2, 1, 1] = .25, .75
        after = before.clone()
        after[1, 0, 0], after[2, 1, 1] = .75, .25
        self.assertEqual(_split_merge._redraw_change(after, before), .5)

    def test_long_bout_without_exits_settles_within_the_gate_budget(self):
        gates = prior(1, 1)
        case = moments(np.zeros((3100, 1)), .1)
        pair = torch.ones((3100, 1, 1), dtype=torch.float64)
        pair[0] = 0
        log_pi = pair.new_full((1, 1), -100.)
        previous = -np.inf
        for _ in range(50):
            settled = gates.fit([case], pair, log_pi)
            redraws = gates.redraws(pair, log_pi)
            value = float(gates.elbo(pair, redraws) + (redraws * log_pi).sum())
            self.assertGreaterEqual(value, previous - 1e-8)
            previous = value
            if settled:
                break
        self.assertTrue(settled)
        self.assertLess(float(gates.mean[0, 0]), -9.)

    def test_bound_is_below_the_exact_evidence_and_close_to_it(self):
        # One regime left with known events: integrate the bias and weight on a grid.
        rng = np.random.default_rng(1)
        x = rng.normal(size=(40, 1))
        left = rng.random(40) < expit(-1.5 + 1.2 * x[:, 0])
        pair = torch.zeros((41, 2, 2), dtype=torch.float64)
        pair[1:, 0, 1], pair[1:, 0, 0] = torch.as_tensor(left * 1.), torch.as_tensor(~left * 1.)
        never = torch.full((2, 2), -1e6, dtype=torch.float64)  # no self-transition is a redraw
        gates = prior(2, 1)
        cases = [moments(np.vstack((x, x[-1:])))] * 2
        gates.fit(cases, pair, never)
        value = float(gates.elbo(pair, gates.redraws(pair, never)))
        b, w = np.meshgrid(np.linspace(-20, 20, 801), np.linspace(-6, 6, 401), indexing='ij')
        psi = b[..., None] + w[..., None] * x[:, 0]
        joint = np.where(left, -np.logaddexp(0, -psi), -np.logaddexp(0, psi)).sum(-1)
        joint += -.5 * (b / 5) ** 2 - np.log(5) - .5 * w ** 2 - np.log(2 * np.pi)
        exact = logsumexp(joint) + np.log(40 / 800 * 12 / 400)
        self.assertLess(value, exact)
        self.assertLess(exact - value, 1.)

    def test_each_update_raises_the_bound(self):
        cases, pair, log_pi = random_case()
        values = []
        for steps in range(1, 8):
            gates = prior(3, 2)
            with mock.patch('hdpgpc.hdp._recurrence.STEPS', steps):
                gates.fit(cases, pair, log_pi)
            redraws = gates.redraws(pair, log_pi)
            values.append(float(gates.elbo(pair, redraws) + (redraws[1:].sum(0) * log_pi).sum()))
        self.assertTrue(np.all(np.diff(values) >= -1e-9), values)
        self.assertGreater(values[-1], values[0])

    def test_messages_and_objective_share_one_transition_potential(self):
        # Optimal q(u) turns the split objective back into the message potentials.
        cases, pair, log_pi = random_case()
        gates = prior(3, 2)
        gates.fit(cases, pair, log_pi)
        redraws = gates.redraws(pair, log_pi)
        objective = gates.elbo(pair, redraws) + (redraws[1:].sum(0) * log_pi).sum()
        divergence = sum(gates._kl(k) for k in range(3))
        potentials = (pair[1:] * gates.transitions(log_pi)).sum()
        torch.testing.assert_close(objective + divergence, potentials)
        # Every label change is a redraw; a self-transition only partly.
        off = ~torch.eye(3, dtype=bool)
        torch.testing.assert_close(redraws[:, off], pair[:, off])
        self.assertTrue(bool((redraws <= pair + 1e-15).all()))

    def test_constant_gate_ignores_the_latent_state(self):
        cases, pair, log_pi = random_case()
        gates = prior(3, 2, recurrent=False)
        gates.fit([(a[:, :1], s[:, :1, :1]) for a, s in cases], pair, log_pi)
        self.assertEqual(gates.mean.shape, (3, 1))
        torch.testing.assert_close(gates.log_leave, gates.log_leave[:1].expand(59, 3))

    def test_recurrent_gate_recovers_a_hyperplane_and_wins_only_when_it_exists(self):
        rng = np.random.default_rng(3)
        frames, log_pi = 1500, torch.log(torch.tensor([[1e-9, 1.], [1., 1e-9]], dtype=torch.float64))
        x = rng.normal(size=(frames, 3))
        for dependent in (True, False):
            leave = expit(-4 + 3 * x[:, 0]) if dependent else np.full(frames, .06)
            labels = np.zeros(frames, dtype=int)
            for t in range(1, frames):
                labels[t] = labels[t - 1] ^ (rng.random() < leave[t - 1])
            _, pair = from_labels(labels, 2, torch.zeros(1, dtype=torch.float64))
            values = {}
            for recurrent in (False, True):
                gates = prior(2, 3, recurrent)
                case = moments(x)
                gates.fit([case if recurrent else (case[0][:, :1], case[1][:, :1, :1])] * 2, pair, log_pi)
                values[recurrent] = float(gates.elbo(pair, gates.redraws(pair, log_pi)))
            if dependent:
                self.assertGreater(values[True], values[False] + 10)
                direction = gates.mean[:, 1:] / gates.mean[:, 1:].norm(dim=1, keepdim=True)
                self.assertGreater(float(direction[:, 0].min()), .9)
            else:
                self.assertLess(values[True], values[False])

    def test_selected_slots_are_independent(self):
        gates = prior(2, 1)
        gates.mean[1] = 3.
        children = gates.select([0, 1, 1])
        children.mean[2] = 7.
        self.assertEqual(children.mean[:, 0].tolist(), [0., 3., 7.])
        self.assertEqual(gates.mean[:, 0].tolist(), [0., 3.])


class StepwiseMessageTests(unittest.TestCase):
    def setUp(self):
        self.owner = SimpleNamespace(hmm_switch=True, compute_trans_pi=lambda count, start: start)

    def test_rejects_misaligned_transition_tables(self):
        with self.assertRaisesRegex(ValueError, 'adjacent pair'):
            assignment_messages(self.owner, torch.zeros(2), torch.zeros(4, 2, 2), torch.zeros(4, 2))

    def test_marginals_match_enumeration(self):
        rng = np.random.default_rng(0)
        start, evidence = rng.normal(size=3), rng.normal(size=(5, 3))
        tables = rng.normal(size=(4, 3, 3)) * 3
        paths = np.array(list(product(range(3), repeat=5)))
        score = start[paths[:, 0]] + evidence[np.arange(5), paths].sum(1)
        score += tables[np.arange(4), paths[:, :-1], paths[:, 1:]].sum(1)
        weight = np.exp(score - logsumexp(score))
        tensors = [torch.as_tensor(value) for value in (start, tables, evidence)]
        alpha, beta, logs = assignment_messages(self.owner, *tensors)
        states = torch.softmax(state_log_weights(alpha, beta, logs), 1).numpy()
        pairs = coupled_state_coef(self.owner, alpha, beta, tensors[1], tensors[2], logs).exp().numpy()
        for t in range(5):
            np.testing.assert_allclose(states[t], np.bincount(paths[:, t], weight, 3), atol=1e-12)
        for t in range(1, 5):
            expected = np.zeros((3, 3))
            np.add.at(expected, (paths[:, t - 1], paths[:, t]), weight)
            np.testing.assert_allclose(pairs[t], expected, atol=1e-12)

    def test_repeated_table_equals_the_stationary_path(self):
        rng = np.random.default_rng(2)
        start, table, evidence = (torch.as_tensor(rng.normal(size=s)) for s in ((3,), (3, 3), (8, 3)))
        from hdpgpc.inference._messages import _log_messages
        fixed = _log_messages(start, table, evidence)
        stepwise = _log_messages(start, table.expand(7, 3, 3), evidence)
        torch.testing.assert_close(fixed.forward, stepwise.forward)
        torch.testing.assert_close(fixed.backward, stepwise.backward)


class GateIntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_redraw_hdp_ignores_padding_row_but_keeps_remainder_column(self):
        config, data = gated('constant', False)
        b = HDPGPC(config).fit(data)._backend
        k = b.M
        theta, start = b.transTheta, b.startTheta
        self.assertEqual(theta.shape, (k + 1, k + 1))
        changed = theta.clone()
        changed[-1] = torch.arange(1, k + 2, dtype=theta.dtype)
        for value, other in zip(b.find_optimum_rhoOmega(start, theta),
                                b.find_optimum_rhoOmega(start, changed)):
            torch.testing.assert_close(value, other, atol=0, rtol=0)
        def score(rows):
            return b.calcELBO_LinearTerms(
                b.rho.numpy(), b.omega.numpy(), b.transAlpha, b.startAlpha, b.kappa, b.gamma,
                rows.numpy(), start.numpy(), np.pad(b.startStateCount_last.numpy(), (0, 1)),
                np.pad(b.transStateCount_last.numpy(), ((0, 1), (0, 1))))
        self.assertAlmostEqual(score(theta), score(changed))
        changed[0, -1] += 1
        self.assertNotAlmostEqual(score(theta), score(changed))

    def test_fits_score_and_restore(self):
        for kind, hard, clock in (('recurrent', True, 'cluster-clock-jump'), ('constant', True, 'cluster-clock'),
                                  ('recurrent', False, 'cluster-clock')):
            with self.subTest(kind=kind, hard=hard, clock=clock):
                config, data = gated(kind, hard, clock)
                model = HDPGPC(HDPGPCConfig.from_yaml(config.to_yaml())).fit(data)
                backend, gates = model._backend, model.persistence_gates_
                parts = backend._split_merge_parts
                total = sum(v for k, v in parts.items() if k != 'lds_raw')
                self.assertAlmostEqual(total, float(backend._split_merge_score), places=8)
                self.assertEqual(gates['kind'], kind)
                self.assertEqual(gates['bias'].shape, (backend.M,))
                self.assertEqual(gates['weights'].shape, (backend.M, 2 if kind == 'recurrent' else 0))
                self.assertEqual(gates['redraw_probability'].shape, (len(data) - 1, backend.M))
                self.assertTrue(np.all((gates['redraw_probability'] > 0) & (gates['redraw_probability'] < 1)))
                # HDP counts are the redraws: label changes, plus a share of the self-transitions.
                counts = backend.transStateCount_last
                changes = backend.respPair_last[1:].sum(0)
                off = ~torch.eye(backend.M, dtype=bool)
                torch.testing.assert_close(counts[off], changes[off])
                self.assertTrue(bool((counts.diagonal() <= changes.diagonal() + 1e-9).all()))
                restored = pickle.loads(pickle.dumps(model))
                np.testing.assert_array_equal(restored.persistence_gates_['mean'], gates['mean'])

    def test_other_affine_emissions(self):
        data, grid = switching(), np.arange(6)
        pca = estimate_pca_observation(data, grid, components=2)
        mfa = estimate_mfa_observation(data, grid, components=2)
        base = section(recipe('split_merge', data, True), alignment=dict(policy='none'), inference=dict(it_limit=1))
        for name, config in (('pca', with_pca_emission(base, pca)), ('mfa', with_mfa_emission(base, mfa, dynamic=True)),
                             ('static mfa', with_mfa_emission(base, mfa))):
            with self.subTest(name):
                config = section(config, hdp=dict(NATIVE, hdp_hyp='max', hmm_switch=True, persistence_gate='recurrent'))
                gates = HDPGPC(config).fit(data).persistence_gates_
                self.assertEqual(gates['weights'].shape[1], 2)
                self.assertTrue(np.isfinite(gates['mean']).all())

    def test_split_and_merge_keep_one_gate_per_cluster(self):
        config, data = gated('recurrent', split_merge_refine_steps=1)
        model = HDPGPC(config).fit(data)
        accepted = [item for item in model.split_merge_history_ if item['accepted']]
        self.assertTrue(any(item['kind'] == 'split' for item in accepted))
        self.assertTrue(all('gate' in item['proposal_parts'] for item in accepted))
        self.assertEqual(len(model._backend._gates.mean), model._backend.M)

    def test_disabled_gate_leaves_recipes_and_results_alone(self):
        config, data = gated('none')
        self.assertFalse({'persistence_gate', 'gate_weight_scale'} & set(config.to_dict()['hdp']))
        model = HDPGPC(config).fit(data)
        self.assertIsNone(model.persistence_gates_)
        self.assertNotIn('gate', model._backend._split_merge_parts)

    def test_recipe_round_trip(self):
        config, _ = gated('recurrent')
        config = section(config, hdp=dict(gate_weight_scale=2.))
        restored = HDPGPCConfig.from_yaml(config.to_yaml())
        self.assertEqual(restored.hdp.persistence_gate, 'recurrent')
        self.assertEqual(restored.hdp.gate_weight_scale, 2.)

    def test_unsupported_combinations_are_rejected(self):
        config, _ = gated('recurrent')
        for change, message in ((dict(hdp=dict(hdp_hyp='more_sticky')), 'sticky'),
                                (dict(hdp=dict(kappa=5.)), 'sticky'),
                                (dict(hdp=dict(hmm_switch=False)), 'HMM'),
                                (dict(hdp=dict(transition_topology='left_to_right')), 'ergodic'),
                                (dict(dynamics=dict(clock='physical-clock')), 'physical-clock'),
                                (dict(inference=dict(offline_strategy='legacy')), 'split_merge'),
                                (dict(hdp=dict(persistence_gate='other')), 'persistence_gate'),
                                (dict(hdp=dict(gate_weight_scale=0.)), 'gate_weight_scale')):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                section(config, **change)
        section(config, hdp=dict(hdp_hyp='more_sticky', kappa=0.))
        waveform = HDPGPCConfig(x_basis=np.arange(4.)[:, None], inference=config.inference,
                                hdp=HDPConfig(hdp_hyp='max', persistence_gate='constant'))
        with self.assertRaisesRegex(ValueError, 'affine'):
            waveform.build_model()

    def test_runner_options_reach_the_model(self):
        # Runners build the recipe before they attach the affine decoder.
        rng = np.random.default_rng(0)
        values, grid = rng.normal(size=(60, 5, 1)), np.arange(5.)[:, None]
        initial = estimate_koopman_observation(values, grid, components=2)
        parser = records.build_parser('test', 'autoencoder', defaults=dict(offline_strategy='split_merge'))
        base = ['--sigma-mode', 'shared_diagonal', '--dynamics-clock', 'cluster-clock-jump', '--lds-degrees', '5']
        args = parser.parse_args([*base, '--persistence-gate', 'recurrent', '--gate-weight-scale', '2'])
        config = with_koopman_emission(records.make_config(grid, args, decoder=initial), initial)
        state = config.build_model()
        self.assertEqual((state.persistence_gate, state.gate_weight_scale), ('recurrent', 2.))
        for extra, message in ((['--hdp-preset', 'more_sticky'], 'sticky'), (['--schedule', 'online'], 'offline')):
            options = parser.parse_args([*base, '--persistence-gate', 'constant', *extra])
            with self.assertRaisesRegex(ValueError, message):
                validate_common(options)
        with self.assertRaisesRegex(ValueError, 'requires --persistence-gate'):
            validate_common(parser.parse_args([*base, '--gate-weight-scale', '2']))


if __name__ == '__main__':
    unittest.main()
