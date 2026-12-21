"""Stationary Koopman rotation updates and the split/merge stopping rules."""
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from hdpgpc import HDPGPC
from hdpgpc._defaults import KOOPMAN_STEPS
from hdpgpc.emissions._koopman import (ROTATION_TOLERANCE, _ProfiledObjective, _minimize_rotation,
                                       _pullback, _trust_region_step)
from hdpgpc.inference import _split_merge
from hdpgpc.inference._proposal_quotas import FAMILIES, period, select
from test_koopman import initialized
from test_schedule_compatibility import section


def rotation_problem(seed, rows=7, k=3, features=11):
    """The profiled objective sum_j log(s_j + v_j H v_j.T) with v = D Q - C, and Q = I.

    Basis columns span two decades, like a whitened calibration basis.
    """
    g = torch.Generator().manual_seed(seed)
    def normal(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float64)
    basis = normal(features, rows) * torch.logspace(0, -2, rows, dtype=torch.float64)
    target = normal(features, k)
    scatter = torch.rand(features, generator=g, dtype=torch.float64) + .1
    root = normal(k, k)
    schur = root @ root.T + torch.eye(k, dtype=torch.float64)

    return _ProfiledObjective(basis, target, scatter, schur), torch.eye(rows, k, dtype=torch.float64)


def tangent_norm(objective, q):
    point = q.detach().requires_grad_()
    gradient, = torch.autograd.grad(objective(point), point)
    inner = q.T @ gradient
    return float(torch.linalg.vector_norm(gradient - q @ ((inner + inner.T) / 2)))


def rotated(q, scale, generator):
    skew = torch.randn(len(q), len(q), generator=generator, dtype=q.dtype)
    return torch.linalg.matrix_exp(scale * (skew - skew.T)) @ q


class RotationUpdateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_closed_form_derivatives_match_automatic_differentiation(self):
        # Including no skew block (k = 1) and no complement (k = rows).
        for seed, (rows, k, features) in enumerate([(5, 1, 4), (5, 5, 7), (6, 2, 9), (9, 4, 30)]):
            with self.subTest(rows=rows, k=k):
                objective, _ = rotation_problem(seed, rows, k, features)
                q, _ = torch.linalg.qr(torch.randn(rows, k, generator=torch.Generator().manual_seed(seed),
                                                   dtype=torch.float64))
                full, _ = torch.linalg.qr(q, mode='complete')
                perp, upper = full[:, k:], torch.triu_indices(k, k, 1)

                def pulled(x):
                    a = x.new_zeros((k, k)).index_put((upper[0], upper[1]), x[:upper.shape[1]] * np.sqrt(.5))
                    a, b = a - a.T, x[upper.shape[1]:].reshape(rows - k, k)
                    return objective(q + q @ a + perp @ b + .5 * (q @ (a @ a - b.T @ b) + perp @ (b @ a)))

                origin = q.new_zeros(upper.shape[1] + (rows - k) * k)
                gradient, hessian = _pullback(objective, q, perp)
                torch.testing.assert_close(gradient, torch.func.grad(pulled)(origin), rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(hessian, torch.func.hessian(pulled)(origin), rtol=1e-12, atol=1e-12)
                # Coordinates are orthonormal: the gradient norm is the Riemannian one.
                self.assertAlmostEqual(float(gradient.norm()), tangent_norm(objective, q), places=12)

    def test_update_reaches_a_local_minimum_on_the_stiefel_manifold(self):
        for seed in range(5):
            with self.subTest(seed=seed):
                objective, initial = rotation_problem(seed)
                start = float(objective(initial))
                q, gain, info = _minimize_rotation(objective, initial, 500)
                np.testing.assert_allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-12)
                self.assertGreater(gain, 0)
                self.assertAlmostEqual(start - float(objective(q)), gain, places=12)
                self.assertLess(info['iterations'], 500)
                self.assertLessEqual(info['gradient'], ROTATION_TOLERANCE)
                self.assertAlmostEqual(info['gradient'], tangent_norm(objective, q), delta=1e-9)
                # No nearby feasible point is lower, and a repeat finds nothing to do.
                value, nearby = float(objective(q)), torch.Generator().manual_seed(seed)
                for scale in (1e-4, 1e-3, 1e-2):
                    for _ in range(20):
                        self.assertGreaterEqual(float(objective(rotated(q, scale, nearby))), value - 1e-12)
                again, repeat_gain, repeat = _minimize_rotation(objective, q, 500)
                self.assertEqual((repeat['iterations'], repeat_gain), (0, 0.))
                torch.testing.assert_close(again, q, rtol=0, atol=0)

    def test_capped_updates_descend_and_a_zero_cap_freezes(self):
        objective, initial = rotation_problem(1)
        start = float(objective(initial))
        frozen, gain, info = _minimize_rotation(objective, initial, 0)
        torch.testing.assert_close(frozen, initial, rtol=0, atol=0)
        self.assertEqual((gain, info['iterations']), (0., 0))
        self.assertAlmostEqual(info['gradient'], tangent_norm(objective, initial), delta=1e-9)
        previous = 0.
        for steps in (1, 2, 5, 20):
            q, gain, info = _minimize_rotation(objective, initial, steps)
            self.assertLessEqual(info['iterations'], steps)
            self.assertGreaterEqual(gain, previous)
            self.assertLessEqual(float(objective(q)), start)
            np.testing.assert_allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-12)
            previous = gain

    def test_trust_region_step_solves_the_model_in_the_ball(self):
        rng = np.random.default_rng(0)
        cases = []
        for definite in (True, False):
            values = np.sort(rng.uniform(.1, 5., 6) if definite else rng.uniform(-2., 5., 6))
            cases.append((values, rng.normal(size=6)))
        # Hard case: no gradient along the most negative curvature.
        hard = rng.normal(size=6)
        hard[0] = 0.
        cases.append((np.array([-1., .5, 1., 2., 3., 4.]), hard))
        for (values, gradient), radius in product(cases, (1e-3, .1, 1., 100.)):
            with self.subTest(values=values[0], radius=radius):
                step, predicted = _trust_region_step(values, gradient, radius)
                model = lambda p: gradient @ p + .5 * (values * p) @ p
                self.assertLessEqual(np.linalg.norm(step), radius * (1 + 1e-9))
                self.assertAlmostEqual(predicted, -model(step), places=12)
                self.assertGreater(predicted, 0)
                trials = rng.normal(size=(500, 6))
                trials *= radius * rng.uniform(size=(500, 1)) ** (1 / 6) / np.linalg.norm(trials, axis=1, keepdims=True)
                self.assertLessEqual(model(step), min(model(p) for p in trials) + 1e-12 * max(1, radius**2))
                if values[0] < 0:
                    self.assertAlmostEqual(np.linalg.norm(step), radius, delta=1e-9 * radius)
        values, gradient = cases[0]
        step, _ = _trust_region_step(values, gradient, 1e6)
        np.testing.assert_allclose(step, -gradient / values)


def state(score, gains=None):
    resp = torch.eye(2, dtype=torch.float64)[[0, 0, 1]]
    policies = [] if gains is None else [
        SimpleNamespace(last_gain=gain) if gain is not None else SimpleNamespace() for gain in gains]
    return SimpleNamespace(_split_merge_score=torch.tensor(score, dtype=torch.float64), resp_last=resp,
                           respPair_last=torch.zeros(2, 2, 2, dtype=torch.float64),
                           observation_policies=policies)


class StoppingRuleTests(unittest.TestCase):
    def test_encoder_gain_must_be_within_the_score_tolerance(self):
        previous = state(-100.)
        # Tolerance 1e-6 + 1e-3 * 100.05; the score change alone passes.
        for gains, streak, gain in [(None, 1, None), ([None], 1, None), ([.05], 1, .05),
                                    ([.2], 0, .2), ([.01, .2], 0, .2)]:
            with self.subTest(gains=gains):
                count, convergence = _split_merge._convergence(previous, state(-100.05, gains), False, 0)
                self.assertEqual(count, streak)
                self.assertEqual(convergence['encoder_gain'], gain)
        count, _ = _split_merge._convergence(previous, state(-100.5, [0.]), False, 2)
        self.assertEqual(count, 0)

    def test_selection_repeats_after_its_period(self):
        self.assertEqual([period(w) for w in ((1, 1, 1), (1, 1, 0), (2, 0, 1), (0, 0, 1), (1, 0, 0), (0, 0, 0))],
                         [3, 6, 6, 1, 1, 1])
        pools = {family: [f'{family}{i}' for i in range(4)] + ['shared'] for family in FAMILIES}
        for weights in product((0., 1., 2.), repeat=3):
            for budget, offset in product(range(1, 6), range(12)):
                again = offset + period(weights)
                self.assertEqual(select(pools, budget, weights, offset, str)[0],
                                 select(pools, budget, weights, again, str)[0])

    def test_fit_stops_once_nothing_can_change(self):
        config, data = initialized()
        config = section(config, alignment=dict(policy='none'),
                         inference=dict(it_limit=20, split_merge_refine_steps=1,
                                        split_merge_stability_patience=10))
        # No refinement or move is ever accepted, so the state never changes.
        with patch('hdpgpc.inference._offline._reallocation_improves', return_value=False):
            model = HDPGPC(config).fit(data)
        convergence = model.split_merge_convergence_
        self.assertEqual(convergence['reason'], 'stalled')
        self.assertEqual(convergence['iteration'], 3)
        self.assertEqual((convergence['stalled_iterations'], convergence['stall_limit']), (3, 3))
        self.assertEqual(convergence['score_change'], 0.)
        self.assertEqual(convergence['encoder_gain'], model.observation_parameters_['last_gain'])

    def test_fit_without_a_learned_encoder_reports_none(self):
        config, data = initialized()
        config = section(config, alignment=dict(policy='none'), observation=dict(
            family='factor_analysis', koopman_basis=None, koopman_steps=KOOPMAN_STEPS),
            inference=dict(it_limit=2, split_merge_refine_steps=1))
        model = HDPGPC(config).fit(data)
        self.assertIsNone(model.split_merge_convergence_['encoder_gain'])
        self.assertIn('stall_limit', model.split_merge_convergence_)


if __name__ == '__main__':
    unittest.main()
