"""Independent checks for LDS learning, online execution and experiment metadata."""

import csv
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import invwishart, matrix_normal
import torch

from hdpgpc import HDPGPC
from hdpgpc.dynamics import _learning, _trajectory
from hdpgpc.dynamics._distributions import matrix_normal_inv_wishart, parameter_log_density
from hdpgpc.emissions import _training
from hdpgpc.examples import waveforms
from hdpgpc.experiments._runs import append_summary, runtime_manifest
from test_inference_invariants import config
from dynamics_cases import setup


class RetainedLearningTests(unittest.TestCase):
    def test_smoothed_statistics_match_conditioning_a_joint_gaussian(self):
        # Build three latent states and measurements in one joint Gaussian.
        # Direct conditioning gives an independent reference for every RTS block.
        A = np.array([[0.7, 0.2], [-0.3, 0.5]])
        Q = np.diag([0.2, 0.4])
        C = np.array([[1.0, -0.1], [0.2, 1.0]])
        R = np.diag([0.1, 0.2])
        y = np.array([[0.4, 0.9], [1.0, -0.3], [0.2, 0.6]])
        F = np.eye(6)
        F[2:4, :2] = A
        F[4:, :2] = A @ A
        F[4:, 2:4] = A
        prior = F @ np.diag([1.0, 1.0, 0.2, 0.4, 0.2, 0.4]) @ F.T
        H = np.kron(np.eye(3), C)
        S = H @ prior @ H.T + np.kron(np.eye(3), R)

        def condition(n):
            gain = prior @ H[:n].T @ np.linalg.inv(S[:n, :n])
            return prior - gain @ H[:n] @ prior

        covariance = condition(6)
        mean = (prior @ H.T @ np.linalg.solve(S, y.ravel())).reshape(3, 2)

        def matrix(x):
            return torch.as_tensor(x, dtype=torch.float64)

        blocks = [slice(2 * i, 2 * i + 2) for i in range(3)]
        cov = [matrix(covariance[b, b]) for b in blocks]
        filt = [matrix(condition(b.stop)[b, b]) for b in blocks]
        means = [matrix(v[:, None]) for v in mean]
        lags = []
        for i in (0, 1):
            lag = _learning.lag_covariance(matrix(A), matrix(Q), filt[i], cov[i + 1])
            expected = covariance[blocks[i + 1], blocks[i]]
            self.assertFalse(np.allclose(expected, expected.T))
            np.testing.assert_allclose(lag, expected, atol=1e-12)
            lags.append(lag)

        moments = covariance + np.outer(mean.ravel(), mean.ravel())
        xx = sum(moments[b, b] for b in blocks[:2])
        yy = sum(moments[b, b] for b in blocks[1:])
        yx = sum(moments[blocks[i + 1], blocks[i]] for i in (0, 1))
        a = yx @ np.linalg.inv(xx)
        q = (yy - a @ yx.T) / 2
        c = (y.T @ mean) @ np.linalg.inv(sum(moments[b, b] for b in blocks))
        r = (y.T @ y - c @ mean.T @ y) / 3
        fit = _learning.estimate_lds_parameters(
            None,
            matrix(A),
            matrix(Q),
            matrix(C),
            matrix(R),
            matrix(y),
            means,
            cov,
            filtered_covars=filt,
        )
        for actual, expected in zip(fit, (a, q, c, r)):
            np.testing.assert_allclose(actual, expected, atol=1e-11)

        # The first transition and last observation each enter exactly once.
        e = y - mean @ C.T
        emission = e.T @ e + C @ sum(covariance[b, b] for b in blocks) @ C.T
        transition = yy - A @ yx.T - yx @ A.T + A @ xx @ A.T

        def density(noise, scatter, count):
            return -0.5 * (
                count * (2 * np.log(2 * np.pi) + np.linalg.slogdet(noise)[1])
                + np.trace(np.linalg.solve(noise, scatter))
            )

        actual = _training.log_likelihood(
            None,
            0,
            2,
            means,
            cov,
            matrix(A),
            matrix(Q),
            matrix(y),
            matrix(C),
            matrix(R),
            lag_covars=lags,
        )
        self.assertAlmostEqual(
            float(actual), density(Q, transition, 2) + density(R, emission, 3), places=11
        )

    def test_retained_window_uses_destination_mass_and_skips_bout_start(self):
        eye = torch.eye(2, dtype=torch.float64)
        state = SimpleNamespace(
            N=4,
            indexes=[0, 1, 7, 8],
            dynamics_clock="cluster-clock-jump",
            _retained_weights=[0.5, 0.4, 0.7, 0.2],
            f_star_sm=[torch.full((2, 1), float(i), dtype=eye.dtype) for i in range(5)],
            cov_f_sm=[eye * 0.1] * 5,
            cov_f=[eye * 0.2] * 5,
            A=[eye] * 5,
            Gamma=[eye * 0.2] * 5,
            C=[eye],
            _chol_spd=torch.linalg.cholesky,
            y_train=[torch.ones((2, 1), dtype=eye.dtype) * i for i in range(4)],
            direct_observation_offset=torch.zeros((2, 1), dtype=eye.dtype),
        )
        trans, obs, _, _ = _trajectory._retained_statistics(state, 1, 4)
        self.assertAlmostEqual(obs[0], 1.3)
        self.assertAlmostEqual(trans[0], 0.2)
        torch.testing.assert_close(trans[1], state.f_star_sm[4] * np.sqrt(0.2))
        torch.testing.assert_close(trans[2], state.f_star_sm[3] * np.sqrt(0.2))
        torch.testing.assert_close(trans[5], eye * 0.01)
        torch.testing.assert_close(obs[3], torch.zeros_like(eye))
        torch.testing.assert_close(obs[5], torch.zeros_like(eye))
        trans, obs, _, _ = _trajectory._retained_statistics(state, 3, 4)
        self.assertIsNone(trans)
        self.assertAlmostEqual(obs[0], 0.2)

    def test_explicit_refit_has_no_prior_lag_or_double_count(self):
        for kind in ("static", "linear"):
            gp, x, y, *_ = setup(kind)
            for i in range(3):
                gp.condition_observation(i, x, y * (1 - i * 0.1))
                gp.bayesian_new_params(1.0, model_type="static" if kind == "static" else "dynamic")
            gp.backwards()
            gp.bayesian_new_params(1.0, full_data=True)
            self.assertEqual(gp.observation_params.n0, gp.free_deg_MNIV + 3)
            self.assertEqual(
                gp.internal_params.n0, gp.free_deg_MNIV + (2 if kind == "linear" else 0)
            )
            expected = [getattr(gp, k)[-1].clone() for k in ("A", "Gamma", "C", "Sigma")]
            gp.bayesian_new_params(1.0, full_data=True)
            for k, value in zip(("A", "Gamma", "C", "Sigma"), expected):
                torch.testing.assert_close(getattr(gp, k)[-1], value)

    def test_normalized_reset_density_matches_scipy(self):
        mean = torch.tensor([[0.2, 0.3], [0.1, 0.4]], dtype=torch.float64)
        precision = torch.tensor([[1.0, 0.1], [0.1, 0.7]], dtype=mean.dtype)
        noise = torch.diag(mean.new_tensor([0.4, 0.7]))
        prior = matrix_normal_inv_wishart(mean, precision, 6, noise)
        M = mean + 0.1
        S = noise * 1.3
        actual = parameter_log_density(prior, M, S)
        expected = invwishart.logpdf(
            S.numpy(), df=9, scale=6 * noise.numpy()
        ) + matrix_normal.logpdf(
            M.numpy(), mean=mean.numpy(), rowcov=S.numpy(), colcov=np.linalg.inv(precision.numpy())
        )
        self.assertAlmostEqual(float(actual), expected, places=11)

    def test_ml_fits_static_and_dynamic_all_schedules(self):
        for kind in ("static", "dynamic"):
            for schedule, strategy in (
                ("offline", "legacy"),
                ("offline", "split_merge"),
                ("online", "legacy"),
                ("online_fast", "legacy"),
            ):
                with self.subTest(kind=kind, schedule=schedule, strategy=strategy):
                    c = config(schedule, cap=1)
                    c = replace(
                        c,
                        dynamics=replace(
                            c.dynamics, bayesian_params=False, model_type=kind, annealing=False
                        ),
                        emission=replace(c.emission, fit_gp=False),
                        inference=replace(c.inference, offline_strategy=strategy),
                    )
                    fit = HDPGPC(c).fit(waveforms())
                    gp = fit._backend.gpmodels[0][0]
                    self.assertTrue(np.isfinite(fit.predictive(0).mean).all())
                    self.assertGreater(torch.linalg.eigvalsh(gp.Sigma[-1]).min().item(), 0.0)
                    if kind == "static":
                        torch.testing.assert_close(gp.Gamma[-1], torch.zeros_like(gp.Gamma[-1]))
                        torch.testing.assert_close(gp.A[-1], gp.A_def)
                    else:
                        self.assertGreater(torch.linalg.eigvalsh(gp.Gamma[-1]).min().item(), 0.0)

    def test_single_state_ml_preserves_unobserved_transition(self):
        eye = torch.eye(2, dtype=torch.float64)
        fit = _learning.estimate_lds_parameters(
            None, eye * 0.8, eye * 0.2, eye, eye, [eye[:, 0]], [eye[:, 1]], [eye * 0.3]
        )
        torch.testing.assert_close(fit[0], eye * 0.8)
        torch.testing.assert_close(fit[1], eye * 0.2)


class OnlineStorageTests(unittest.TestCase):
    def test_optimizer_matches_four_reference_steps(self):
        for k in (1, 2, 4):
            for sticky in (0.0, 5.0):
                c = config("online_fast", initial=k, sticky=sticky)
                a, b = c.build_model(), c.build_model()
                torch.manual_seed(13)
                resp = torch.rand(9, k, dtype=torch.float64)
                resp /= resp.sum(1, keepdim=True)
                pairs = resp.new_zeros((len(resp), k, k))
                pairs[1:] = resp[:-1, :, None] * resp[1:, None, :]
                counts = b.hdp.transition_counts(pairs)
                b.transTheta, b.startTheta = b._calcThetaFull(counts, resp[0], k + 1)
                for _ in range(4):
                    b.rho, b.omega = b.find_optimum_rhoOmega()
                    b.transTheta, b.startTheta = b._calcThetaFull(counts, resp[0], k + 1)
                a.hdp.commit_online(resp, pairs)
                for attr in ("rho", "omega", "startTheta", "transTheta"):
                    torch.testing.assert_close(getattr(a, attr), getattr(b, attr), rtol=0, atol=0)

    def test_history_limit_preserves_fitted_and_continued_state(self):
        for schedule in ("online", "online_fast"):
            for hard in (True, False):
                c = config(schedule, hard=hard)
                limited = replace(c, inference=replace(c.inference, online_history_limit=2))
                self.assertEqual(
                    type(c).from_dict(limited.to_dict()).inference.online_history_limit, 2
                )
                data = waveforms()
                a, b = (HDPGPC(recipe).fit(data[:-1]) for recipe in (c, limited))
                for model in (a, b):
                    model.update(data[-1])
                np.testing.assert_array_equal(a.labels_, b.labels_)
                self.assertEqual(b._backend.T, len(data))
                for field in ("q", "resp_assigned"):
                    full = getattr(a._backend, field)
                    kept = getattr(b._backend, field)
                    self.assertEqual(len(kept), 2)
                    for x, y in zip(full[-2:], kept):
                        torch.testing.assert_close(x, y, rtol=0, atol=0)
                for k in a.cluster_ids_:
                    np.testing.assert_array_equal(a.predictive(k).mean, b.predictive(k).mean)
                metadata = runtime_manifest(b)
                self.assertEqual(metadata["inference"]["online_history_limit"], 2)
                self.assertEqual(metadata["dynamics"]["free_deg_MNIV"], b._backend.free_deg_MNIV)

    def test_invalid_limit_fails_at_validation(self):
        for value in (0, -1, True, 1.5):
            c = config("online")
            with self.assertRaises(ValueError):
                replace(c, inference=replace(c.inference, online_history_limit=value)).validate()
        c = config()
        with self.assertRaises(ValueError):
            replace(c, inference=replace(c.inference, online_history_limit=1)).validate()

    def test_history_limit_checks_implicit_schedule(self):
        c = config("online")
        c = replace(c, inference=replace(c.inference, schedule=None, online_history_limit=1))
        with self.assertRaisesRegex(ValueError, "online_history_limit"):
            HDPGPC(c).fit(waveforms())
        model = HDPGPC(c)
        for v in waveforms()[:2]:
            model.update(v)
        self.assertEqual(len(model._backend.q), 1)
        self.assertEqual(len(model.labels_), 2)

    def test_experiment_builders_propagate_same_explicit_inference_options(self):
        from hdpgpc.experiments import records, ucr

        # Domain defaults intentionally differ. Match them explicitly for this comparison.
        self.assertTrue(records.build_parser().parse_args([]).hard_assignments)
        self.assertFalse(ucr.build_parser("waveform").parse_args([]).hard_assignments)
        options = [
            "--hard-assignments",
            "--schedule",
            "online_fast",
            "--online-history-limit",
            "3",
            "--offline-representer-selection",
            "fixed",
            "--alignment",
            "none",
            "--no-birth-lds-kl-per-dimension",
            "--seed",
            "73",
        ]
        grid = np.arange(5.0)[:, None]
        record = records.make_config(grid, records.build_parser().parse_args(options))
        series = ucr.make_config(grid, ucr.build_parser("waveform").parse_args(options))
        self.assertEqual(record.inference, series.inference)
        self.assertEqual(record.numerics, series.numerics)
        self.assertEqual(series.inference.offline_representer_selection, "fixed")
        self.assertEqual(series.inference.online_history_limit, 3)
        self.assertFalse(series.inference.birth_lds_kl_per_dimension)
        self.assertFalse(series.hdp.hmm_switch)

    def test_parallel_summary_retains_all_completed_runs(self):
        with tempfile.TemporaryDirectory() as root:

            def save(i):
                append_summary(root, dict(dataset="test", run_id=str(i % 10), status="ok"))

            with ThreadPoolExecutor(max_workers=5) as pool:
                list(pool.map(save, range(40)))
            with (Path(root) / "results.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(sorted(r["run_id"] for r in rows), [str(i) for i in range(10)])
