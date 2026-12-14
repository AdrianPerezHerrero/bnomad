"""Cross-schedule invariants independent of archived inference snapshots."""

import itertools
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from hdpgpc import HDPGPC
from hdpgpc.config import with_fixed_observation_model
from hdpgpc.emissions import AffineGaussianObservation, _training
from hdpgpc.examples import configuration, waveforms
from hdpgpc.inference import _messages, _online
from hdpgpc.hdp import _optimizer
from test_dynamics_clock import recipe


def config(schedule="offline", *, hard=True, initial=None, cap=4, sticky=0.0):
    base = configuration("offline")
    return replace(
        base,
        verbose="silent",
        hdp=replace(base.hdp, M=initial, max_models=cap, kappa=sticky),
        inference=replace(
            base.inference,
            schedule=schedule,
            hard_assignments=hard,
            it_limit=2 if schedule == "offline" else None,
        ),
    )


class StreamingInvariants(unittest.TestCase):
    def test_posterior_counts_include_last_active_cluster_and_allow_next_birth(self):
        for schedule, sticky in itertools.product(("online", "online_fast"), (0.0, 2.0)):
            with self.subTest(schedule=schedule, sticky=sticky):
                state = config(schedule, sticky=sticky).build_model()
                update = state.online.update if schedule == "online" else state.online.update_fast
                for t, label in enumerate([0, 1, 0, 2, 1, 2]):
                    update(np.arange(5.0)[:, None], waveforms()[t], force_model=label)
                    k = state.M
                    self.assertEqual(len(state.rho), k)
                    self.assertEqual(len(state.omega), k)
                    self.assertEqual(state.transTheta.shape, (k + 1, k + 1))
                    self.assertTrue(torch.isfinite(state.compute_trans_A(k + 1)[:k, k]).all())
                    labels = state.resp_assigned[-1].tolist()
                    counts = torch.zeros_like(state.transTheta)
                    for a, b in zip(labels, labels[1:]):
                        counts[a, b] += 1
                    mass = state.rho2beta(state.rho)
                    counts[:k, :k] += sticky * torch.eye(k)
                    torch.testing.assert_close(state.transTheta, counts + state.transAlpha * mass)
                    start = state.startAlpha * mass
                    start[labels[0]] += 1
                    torch.testing.assert_close(state.startTheta, start)
                    self.assertEqual(len(state.q), t + 1)
                    self.assertEqual(len(state.resp_assigned), t + 1)

    def test_multichannel_ownership_and_read_only_classification(self):
        for schedule, hard in itertools.product(("online", "online_fast"), (True, False)):
            with self.subTest(schedule=schedule, hard=hard):
                c = config(schedule, initial=2, hard=hard)
                c = replace(c, multi_output=replace(c.multi_output, n_outputs=2))
                data = waveforms(2)
                b = HDPGPC(c).fit(data)._backend
                for groups in (b.gpmodels, b.wp_sys):
                    self.assertEqual([len(g) for g in groups], [b.M, b.M])
                    self.assertIsNot(groups[0], groups[1])
                    self.assertTrue(all(a is not z for a, z in zip(*groups)))
                np.testing.assert_array_equal(b.y_train.cpu().numpy(), data)
                before = [b.T, len(b.q), len(b.y), len(b.x_train)]
                theta = b.transTheta.clone()
                update = b.online.update if schedule == "online" else b.online.update_fast
                _, probabilities, _ = update(c.x_basis, data[1], classify=True)
                self.assertAlmostEqual(probabilities.sum(), 1.0)
                self.assertEqual(before, [b.T, len(b.q), len(b.y), len(b.x_train)])
                torch.testing.assert_close(b.transTheta, theta)

    def test_output_reduction_freezes_channels_at_fit(self):
        for schedule in ("online", "online_fast"):
            c = config(schedule)
            c = replace(
                c,
                multi_output=replace(
                    c.multi_output, n_outputs=2, reduce_outputs=True, reduce_outputs_ratio=0.5
                ),
            )
            data = waveforms(2)
            model = HDPGPC(c)
            with self.assertRaisesRegex(ValueError, "initial fit"):
                model.update(data[0])
            model.fit(data[:4])
            self.assertEqual(model.selected_outputs_, (0,))
            model.update(data[-1])
            self.assertEqual(model.predictive(0).mean.shape, (5, 1))
            self.assertEqual(model.selected_outputs_, (0,))

    def test_single_slot_fast_scores_do_not_depend_on_verbosity(self):
        from contextlib import redirect_stdout
        import io

        c = config("online_fast", cap=1)
        with redirect_stdout(io.StringIO()):
            full = HDPGPC(replace(c, verbose="debug")).fit(waveforms())._backend
            fast = HDPGPC(c).fit(waveforms())._backend
        for field in (
            "q_last",
            "q_lat_last",
            "resp_last",
            "respPair_last",
            "transTheta",
            "startTheta",
            "rho",
            "omega",
        ):
            torch.testing.assert_close(getattr(fast, field), getattr(full, field))
        for name in ("f_star", "cov_f", "A", "Gamma", "C", "Sigma"):
            torch.testing.assert_close(
                getattr(fast.gpmodels[0][0], name), getattr(full.gpmodels[0][0], name)
            )

    def test_retained_score_failure_is_visible(self):
        def fail(*args):
            raise FloatingPointError("singular update")

        for score in (fail, lambda *args: float("nan"), lambda *args: float("inf")):
            gp = SimpleNamespace(indexes=[1], log_lat_error=score)
            previous = torch.ones(2)
            _online._update_q_lat_tail(None, gp, previous, [0])
            with self.assertRaises(FloatingPointError):
                _online._update_q_lat_tail(None, gp, previous, [1])

    def test_cap_and_repeated_limited_learning(self):
        for hard in (True, False):
            with self.subTest(hard=hard):
                x = waveforms()
                b = HDPGPC(config(hard=hard, cap=1)).fit(x)._backend
                self.assertEqual(b.M, 1)
                for size in (8, 10):
                    b.offline.classify_batch(
                        np.repeat(np.arange(5.0)[None, :, None], 2, 0),
                        x[:2],
                        learning=True,
                        it_limit=1,
                    )
                    self.assertEqual(b.T, size)
                    self.assertEqual(b.M, 1)
                    for field in (
                        "x_train",
                        "y_train",
                        "q_last",
                        "q_lat_last",
                        "resp_last",
                        "respPair_last",
                        "snr_norm",
                    ):
                        self.assertEqual(len(getattr(b, field)), size, field)
                    self.assertAlmostEqual(float(b.respPair_last[1:].sum()), size - 1)

    def test_unlimited_learning_stops_when_assignments_repeat(self):
        # Without it_limit, learning ends at the repeated-assignment stop, which used to
        # read a variable that was never set in classify_batch.
        x = waveforms()
        b = HDPGPC(config(cap=1)).fit(x)._backend
        b.offline.classify_batch(np.repeat(np.arange(5.0)[None, :, None], 2, 0), x[:2], learning=True)
        self.assertEqual(b.T, 8)
        self.assertEqual(len(b.y_train), 8)

    def test_legacy_fit_continues_after_an_emergency_deletion(self):
        # Removing an empty candidate inside a legacy step lowers M; the HDP
        # update after the step used to receive the previous cluster count.
        rng = np.random.default_rng(1)
        grid = np.linspace(0, 1, 12)
        shapes = [3 * np.sin(2 * np.pi * grid), -3 * np.sin(2 * np.pi * grid),
                  3 * np.exp(-((grid - .5) / .12) ** 2)]
        regimes = np.repeat([0, 1, 0, 2, 1, 2], 10)
        data = np.asarray([shapes[r] + rng.normal(0, .05, 12) for r in regimes])[:, :, None]
        c = configuration("offline")
        basis = np.arange(12.0)[:, None]
        c = replace(c, verbose="silent", x_basis=basis,
                    alignment=replace(c.alignment, x_basis_warp=basis),
                    hdp=replace(c.hdp, max_models=None),
                    dynamics=replace(c.dynamics, model_type="static"),
                    inference=replace(c.inference, it_limit=None, n_explore_steps=4,
                                      offline_strategy="legacy"))
        model = HDPGPC(c).fit(data)
        b = model._backend
        self.assertEqual(b.M, len(b.gpmodels[0]))
        self.assertEqual(len(set(np.asarray(model.labels_)[regimes == 0])), 1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_end_to_end(self):
        for schedule, strategy in [
            ("offline", "legacy"),
            ("offline", "split_merge"),
            ("online", "legacy"),
            ("online_fast", "legacy"),
        ]:
            with self.subTest(schedule=schedule, strategy=strategy):
                c = config(schedule)
                c = replace(c, inference=replace(c.inference, offline_strategy=strategy))
                cpu = HDPGPC(c).fit(waveforms())
                gpu = HDPGPC(replace(c, numerics=replace(c.numerics, cuda=True))).fit(waveforms())
                np.testing.assert_array_equal(cpu.labels_, gpu.labels_)
                for k in cpu.cluster_ids_:
                    np.testing.assert_allclose(
                        cpu.predictive(k).mean, gpu.predictive(k).mean, rtol=1e-6, atol=1e-8
                    )


class NumericalInvariants(unittest.TestCase):
    def test_hmm_matches_enumeration_with_extreme_and_impossible_edges(self):
        b = config(initial=2).build_model()
        for gap in (1.0, 1000.0, float("inf")):
            with self.subTest(gap=gap):
                start = torch.zeros(2)
                trans = torch.tensor([[0.0, -2 * gap], [-2 * gap, 0.0]])
                q = torch.tensor([[0.0, -900.0], [-1000.0, 0.0], [0.0, -2.0]])
                paths = list(itertools.product(range(2), repeat=len(q)))
                logits = torch.stack(
                    [
                        sum(q[t, k] for t, k in enumerate(path))
                        + sum(trans[i, j] for i, j in zip(path, path[1:]))
                        for path in paths
                    ]
                )
                expected = torch.zeros(len(q), 2, 2)
                for weight, path in zip(logits.softmax(0), paths):
                    for t in range(1, len(path)):
                        expected[t, path[t - 1], path[t]] += weight
                a, z, scales = _messages.assignment_messages(b, start, trans, q)
                pairs = b.coupled_state_coef(a, z, trans, q, scales).exp()
                states = _messages.state_log_weights(a, z, scales).softmax(1)
                torch.testing.assert_close(pairs, expected)
                torch.testing.assert_close(states[1:], expected[1:].sum(1))
                torch.testing.assert_close(states[:-1], expected[1:].sum(2))

    def test_hdp_posterior_has_zero_residual_including_padding(self):
        for k, sticky in itertools.product((1, 2, 3), (0.0, 10.0)):
            with self.subTest(k=k, sticky=sticky):
                b = config(initial=k, sticky=sticky).build_model()
                counts = torch.arange(k * k, dtype=torch.float64).reshape(k, k)
                start = torch.eye(k)[0]
                theta, pi = b._calcThetaFull(counts, start, k + 1)
                rho, omega = b.rho.numpy(), b.omega.numpy()
                args = (rho, omega, b.transAlpha, b.startAlpha, b.kappa, b.gamma)
                reference = b.L_top(*args) - b.c_Dir(theta.numpy()) - b.c_Dir(pi.numpy())
                score = b.calcELBO_LinearTerms(
                    *args,
                    theta.numpy(),
                    pi.numpy(),
                    np.pad(start.numpy(), (0, 1)),
                    np.pad(counts.numpy(), ((0, 1), (0, 1))),
                )
                self.assertAlmostEqual(score, reference, places=9)

    def test_single_stick_objective_and_gradient_match_general_path(self):
        rng = np.random.default_rng(42)
        for gamma in (0.1, 1.0, 1000.0):
            for _ in range(20):
                params = rng.normal(size=2) * 2
                log_pi, start = -rng.random((2, 2)) * 10
                expected = _optimizer.objFunc_unconstrained(
                    params,
                    sumLogPi=log_pi,
                    startAlphaLogPi=start,
                    nDoc=2,
                    gamma=gamma,
                    alpha=1.0,
                    kappa=0.0,
                    sumLogPiRemVec=None,
                )
                actual = _optimizer._single_stick_objective(
                    params, log_pi / 2 + start / 2, 2, gamma
                )
                for fast, general in zip(actual, expected):
                    np.testing.assert_allclose(fast, general, atol=1e-12, rtol=1e-12)

    def test_ml_transition_score_uses_A(self):
        prior = config().build_model().gpmodels[0][0].gp
        means = [torch.full((5, 1), i, dtype=torch.float64) for i in range(3)]
        eye = torch.eye(5)

        def likelihood(a):
            return float(
                _training.log_likelihood(
                    prior, 1, 2, means, [torch.zeros_like(eye)] * 3, a, eye, means, eye, eye
                )
            )

        self.assertAlmostEqual(likelihood(2 * eye) - likelihood(0 * eye), 10.0)

    def test_fixed_grid_and_implicit_offline_batch(self):
        decoder = AffineGaussianObservation(
            np.array([[0.5], [1.5]]),
            0.2 * np.eye(2),
            np.arange(2.0)[:, None],
            np.full(2, 0.25),
            np.eye(1),
        )
        np.testing.assert_allclose(decoder.decode([2]).numpy().ravel(), [1.25, 3.25])
        c = recipe()
        c = replace(c, inference=replace(c.inference, schedule=None))
        self.assertEqual(
            with_fixed_observation_model(c, decoder).dynamics.lds_update, "conjugate_batch"
        )
        m = HDPGPC(c).fit(np.ones((4, 2)))
        self.assertEqual(m.predictive(0).mean.shape, (2, 1))
        for grid in ([0.0, 1.0, 2.0], [1.0, 2.0]):
            with self.assertRaisesRegex(ValueError, "grid"):
                m.predictive(0, grid=grid)
