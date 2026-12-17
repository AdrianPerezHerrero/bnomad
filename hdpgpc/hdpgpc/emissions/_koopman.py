"""One shared affine autoencoder, updated from native smoothed state moments."""
from dataclasses import dataclass

import numpy as np
import torch

from ._factor_analysis import FactorAnalysisPosterior, refresh_factor_observation
from ._fixed_observation import AffineGaussianObservation
from ._observation import ObservationHistory
from ._pca import _calibration_svd
from ._shared_factor_analysis import SharedFactorAnalysisPolicy


@dataclass(frozen=True)
class KoopmanInitialization(AffineGaussianObservation):
    basis: np.ndarray
    indices: tuple[int, ...]


def estimate_koopman_observation(observations, grid, *, components, max_samples=400,
                                 sampling='uniform', random_state=0, noise_floor=1e-6,
                                 whitening_components=None):
    """Initialize a whitened subspace and residual noise without labels or temporal pairs."""
    # Reuse the PCA sampler and sign convention. Keep extra directions available
    # to the M-step, including when the number of features is small.
    values = np.asarray(observations, dtype=float)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if (type(components) is not int or components < 1 or values.ndim != 2
            or components > values.shape[1] or type(max_samples) is not int
            or min(max_samples, len(values)) <= components):
        raise ValueError('Koopman requires positive components within the feature and calibration rank')
    if whitening_components is None:
        whitening_components = max(64, components)
    if type(whitening_components) is not int or whitening_components < components:
        raise ValueError('whitening_components must be at least components')
    rank = min(whitening_components, values.shape[1], max_samples - 1, len(values) - 1)
    grid, indices, mean, centered, singular, directions = _calibration_svd(
        values, grid, rank, max_samples, random_state, sampling, noise_floor, full_rank=True)
    scales = singular[:rank] / np.sqrt(len(indices) - 1)
    rank = int(np.count_nonzero(scales > scales[0] * 1e-8))
    if rank < components:
        raise ValueError(f'Koopman calibration rank {rank} is smaller than components={components}')
    basis = directions[:, :rank] * scales[:rank]
    axes = directions[:, :components]
    residual = centered - (centered @ axes) @ axes.T
    noise = np.maximum(residual.var(axis=0, ddof=1), noise_floor)
    return KoopmanInitialization(basis[:, :components], np.diag(noise), grid,
        mean, np.eye(components), basis, tuple(map(int, indices)))


def _minimize_rotation(objective, initial, steps):
    """Finite descent on Q.T Q = I. Differentiate only the emission objective.

    Polar retraction preserves orientation locally. Backtracking always includes
    the current feasible point so a failed step cannot spoil this coordinate.
    """
    q = initial.detach()
    start = value = float(objective(q))
    if not np.isfinite(start):
        raise FloatingPointError('Nonfinite Koopman observation objective')
    for _ in range(steps):
        with torch.enable_grad():
            point = q.detach().requires_grad_()
            gradient, = torch.autograd.grad(objective(point), point)
        inner = q.T @ gradient
        direction = gradient - q @ ((inner + inner.T) * .5)
        norm = float(torch.linalg.vector_norm(direction))
        if not np.isfinite(norm):
            raise FloatingPointError('Nonfinite Koopman observation gradient')
        if norm <= 1e-12:
            break
        direction /= norm
        step = 1.
        for _ in range(30):
            left, _, right = torch.linalg.svd(q - step * direction, full_matrices=False)
            trial = left @ right
            loss = float(objective(trial))
            if loss <= value - 1e-4 * step * norm:
                q, value = trial, loss
                break
            step *= .5
        else:
            break
    return q, start - value


class KoopmanPolicy(SharedFactorAnalysisPolicy):
    """Normal/inverse-gamma rows with a constrained variational loading mean.

    There is one shared intercept. No per-cluster intercept is born, removed
    or permuted. Only the posterior mean is constrained, so the existing
    Gaussian conditioning, parameter uncertainty and shared KL still apply.
    """
    family = 'koopman'

    def __init__(self, *args, basis, steps, **kwargs):
        super().__init__(*args, **kwargs)
        self.intercepts = 1
        self.prior = self.posterior = self._prior(1)
        self.basis = self.C.new_tensor(basis)
        self.rotation = torch.eye(self.basis.shape[1], self.C.shape[1], dtype=self.C.dtype)
        self.steps = steps
        self.updates = 0
        self.last_gain = 0.

    @property
    def encoder(self):
        # The dual of D, not the pseudoinverse of DQ. E.T @ C = I.
        return torch.linalg.pinv(self.basis).T @ self.rotation

    def follow(self, source_order):
        self.slots = [0] * len(source_order)

    def _regression_prior(self, count, online):
        return (self.posterior if online else self.prior), [0] * count

    def _fit_mean(self, base, precision, information, Y, U, latent_cov, mass):
        # Complete the square at the unrestricted solution, then profile the
        # shared intercept and inverse-gamma scales. The variable part of the
        # negative row ELBO is a * log(b). No observations in the inner loop.
        optimum = super()._fit_mean(base, precision, information, Y, U, latent_cov, mass)
        error, delta = Y - optimum @ U, optimum - base.m_mean
        scatter = (base.n0 * base.scale.diag() + error.square().sum(1)
                   + ((optimum @ latent_cov) * optimum).sum(1)
                   + ((delta @ base.m_r_cov) * delta).sum(1))
        slope = precision[1:, :1] / precision[0, 0]
        schur = precision[1:, 1:] - slope @ precision[:1, 1:]

        def objective(q):
            diff = self.basis @ q - optimum[:, 1:]
            return (scatter + ((diff @ schur) * diff).sum(1)).log().sum()

        self.rotation, gain = _minimize_rotation(objective, self.rotation, self.steps)
        self.last_gain = ((base.n0 + mass) / 2 + 1) * gain
        self.updates += 1
        C = self.basis @ self.rotation
        offset = optimum[:, :1] - (C - optimum[:, 1:]) @ slope
        return torch.cat((offset, C), 1)

    def attach(self, emission):
        posterior = self.posterior
        emission.observation_policy = self
        emission.C = ObservationHistory(self, 'C', emission)
        emission.Sigma = ObservationHistory(self, 'Sigma', emission)
        emission.C_def, emission.Sigma_def = self.initial_C, self.initial_Sigma
        emission.observation_params = FactorAnalysisPosterior(
            posterior.m_mean, posterior.m_r_cov, posterior.n0, self.Sigma, noise='diagonal')
        refresh_factor_observation(emission)
        emission.y_var[-1:] = [self.Sigma.diag().sqrt().reshape(-1, 1)]
        emission.gp.assign_alpha_ini(self.Sigma, emission.Gamma[0])

    def _publish(self, emissions, online):
        for emission in emissions:
            self.attach(emission)
            if not online and emission.indexes:
                from ..dynamics._trajectory import refresh_affine_trajectory
                refresh_affine_trajectory(emission)
