"""Batched assignment scores and cached filter steps reproduce the per-state computations."""
import contextlib
import io
import unittest

import numpy as np
import torch

from hdpgpc import HDPGPC
from hdpgpc.config import NoisePolicyConfig, with_fixed_observation_model
from hdpgpc.emissions import AffineGaussianObservation
from hdpgpc.emissions._factor_analysis import FactorAnalysisEmission
from hdpgpc.emissions._fixed_observation import _AffineConditioner
from test_koopman import initialized
from test_schedule_compatibility import decoder, recipe, section


def scalar_latent_score(gp, i, h_ini):
    """The per-state formula compute_q_lat_all applied, one retained state at a time."""
    mean_cur = gp.f_star_sm[i + 1].reshape(-1, 1)
    cov_cur = gp.cov_f_sm[i + 1]
    jump = gp.dynamics_clock == 'cluster-clock-jump'
    if i == 0 or (jump and gp.indexes[i] != gp.indexes[i - 1] + 1):  # first state or bout start
        residual = mean_cur - gp.f_star_sm[0].reshape(-1, 1)
        residual_cov = cov_cur
        logdet_conditional = 2.0 * torch.log(torch.diag(gp._chol_spd(cov_cur))).sum()
        noise_cov = gp.cov_f_sm[0] * h_ini
    else:
        mean_prev = gp.f_star_sm[i].reshape(-1, 1)
        filtered_prev = gp.cov_f[i]
        A_q = gp.A[i] if i < len(gp.A) else gp.A[-1]
        Gamma_q = gp.Gamma[i] if i < len(gp.Gamma) else gp.Gamma[-1]
        final = gp.lds_scoring == 'final'
        noise_cov, A = (gp.Gamma[-1], gp.A[-1]) if final else (Gamma_q, A_q)
        predicted_cov = A_q @ filtered_prev @ A_q.T + Gamma_q
        gain = torch.cholesky_solve(A_q @ filtered_prev, gp._chol_spd(predicted_cov)).T
        eye = torch.eye(len(filtered_prev), dtype=filtered_prev.dtype)
        projection = eye - gain @ A_q
        reverse_conditional = projection @ filtered_prev @ projection.T + gain @ Gamma_q @ gain.T
        cov_prev_pair = reverse_conditional + gain @ cov_cur @ gain.T
        residual = mean_cur - A @ mean_prev
        if gp.constant_input:
            residual = residual - gp.b[-1 if final else min(i, len(gp.b) - 1)]
        residual_projection = eye - A @ gain
        residual_cov = (residual_projection @ cov_cur @ residual_projection.T
                        + A @ reverse_conditional @ A.T)
        logdiag = lambda matrix: torch.log(torch.diag(gp._chol_spd(matrix))).sum()
        logdet_conditional = 2.0 * (logdiag(cov_cur) + logdiag(reverse_conditional)
                                    - logdiag(cov_prev_pair))
    L_noise = gp._chol_spd(noise_cov)
    logdet_noise = 2.0 * torch.log(torch.diag(L_noise)).sum()
    quadratic = torch.sum(residual * torch.cholesky_solve(residual, L_noise))
    trace = torch.trace(torch.cholesky_solve(residual_cov, L_noise))
    d, log2pi = residual.shape[0], np.log(2 * np.pi)
    return (-0.5 * (quadratic + trace + logdet_noise + d * log2pi)
            + 0.5 * (d * (1.0 + log2pi) + logdet_conditional))


def fitted_emissions(kind):
    """Fitted clusters with a constant input.

    'koopman': factor-analysis observations, final scoring and jump-clock bouts.
    'historical': a fixed affine decoder scored under each state's own parameters,
    which factor analysis and the jump clock do not admit.
    """
    config, data = initialized()
    if kind == 'koopman':
        config = section(config, dynamics=dict(clock='cluster-clock-jump', constant_input=True),
                         alignment=dict(policy='none'))
    else:
        config = section(with_fixed_observation_model(recipe('split_merge', data), decoder(data),
                                                      sigma_policy=NoisePolicyConfig(mode='cluster')),
                         dynamics=dict(constant_input=True, lds_scoring='historical',
                                       lds_update='conjugate_batch'))
    with contextlib.redirect_stdout(io.StringIO()):
        model = HDPGPC(config).fit(data)
    values = torch.as_tensor(data, dtype=torch.float64)
    emissions = [gp for gp in model._backend.gpmodels[0] if gp.N > 1]
    grids = emissions[0].direct_observation_grid[None].expand(len(values), -1, -1)
    return emissions, grids, values


class BatchedScoringTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_latent_scores_match_the_per_state_formula(self):
        for kind in ('koopman', 'historical'):
            with self.subTest(kind=kind):
                emissions, grids, _ = fitted_emissions(kind)
                for gp in emissions:
                    jump = gp.dynamics_clock == 'cluster-clock-jump'
                    starts = sum(i == 0 or (jump and gp.indexes[i] != gp.indexes[i - 1] + 1)
                                 for i in range(gp.N))
                    self.assertLess(starts, gp.N)  # both state kinds are exercised
                    if jump:
                        self.assertGreater(starts, 1)
                    expected = torch.zeros(len(grids), dtype=torch.float64)
                    for j, index in enumerate(gp.indexes):
                        expected[index] = scalar_latent_score(gp, j, 1.0)
                    torch.testing.assert_close(gp.compute_q_lat_all(grids).double(), expected,
                                               rtol=1e-12, atol=1e-12)
                    torch.testing.assert_close(gp.log_lat_error(gp.N - 1, 1.0),
                                               expected[gp.indexes[-1]], rtol=1e-12, atol=1e-12)

    def test_factor_observation_scores_match_the_per_state_loop(self):
        emissions, grids, values = fitted_emissions('koopman')
        for gp in emissions:
            self.assertIs(type(gp.fixed_observation_model), FactorAnalysisEmission)
            batched = gp.compute_sq_err_all(grids, values)
            # Factor scores ignore the noise argument, so the per-state loop that
            # historical scoring takes is the computation the batch replaced.
            gp.lds_scoring = 'historical'
            try:
                looped = gp.compute_sq_err_all(grids, values)
            finally:
                gp.lds_scoring = 'final'
            torch.testing.assert_close(batched, looped, rtol=1e-12, atol=1e-12)

    def check_conditioner(self, model, noise):
        rng = np.random.default_rng(0)
        d = model.latent_dim
        covariances = []
        for _ in range(4):
            root = rng.normal(size=(d, d))
            covariances.append(torch.as_tensor(root @ root.T + d * np.eye(d)))
        conditioner = _AffineConditioner(model, covariances[0], noise)
        returned = []
        # Repeated prior covariances take the reused covariance half.
        for step, covariance in enumerate(covariances + covariances[::-1] + covariances):
            mean = torch.as_tensor(rng.normal(size=(d, 1)))
            y = torch.as_tensor(rng.normal(size=(model.observation_dim, 1)))
            weight = (1.0, .4)[step % 2]
            got = conditioner.condition(mean, covariance, y, responsibility=weight)
            want = model.condition(mean, covariance, y, responsibility=weight, noise=noise)
            self.assertTrue(torch.equal(got[0], want[0]) and torch.equal(got[1], want[1]))
            returned.append(got[1])
        self.assertLessEqual(len(conditioner._covariance_steps), 2 * len(covariances))
        self.assertEqual(len({id(covariance) for covariance in returned}), len(returned))

    def test_cached_filter_step_is_the_models_own_step(self):
        emissions, _, _ = fitted_emissions('koopman')
        gp = emissions[0]
        self.check_conditioner(gp.fixed_observation_model, gp.Sigma[-1])
        full_noise = np.array([[.3, .1, 0.], [.1, .4, .05], [0., .05, .2]])
        affine = AffineGaussianObservation(np.array([[1., 0.], [.5, 1.], [-.3, .2]]), full_noise,
                                           np.arange(3.)[:, None], np.array([.1, 0., -.1]),
                                           np.eye(2))
        self.check_conditioner(affine, torch.as_tensor(full_noise))
        self.check_conditioner(affine, torch.diag(torch.tensor([.3, .4, .2], dtype=torch.float64)))


if __name__ == '__main__':
    unittest.main()
