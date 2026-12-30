"""One shared affine autoencoder, updated from native smoothed state moments."""
from dataclasses import dataclass

import numpy as np
import torch

from ._factor_analysis import FactorAnalysisPosterior, refresh_factor_observation
from ._fixed_observation import AffineGaussianObservation
from ._observation import ObservationHistory
from ._pca import _calibration_svd
from ._shared_factor_analysis import SharedFactorAnalysisPolicy


# Riemannian gradient norm at which a rotation update counts as stationary.
ROTATION_TOLERANCE = 1e-6
_MAX_RADIUS = np.pi


@dataclass(frozen=True)
class KoopmanInitialization(AffineGaussianObservation):
    basis: np.ndarray
    indices: tuple[int, ...]
    drift: dict | None = None


def estimate_koopman_observation(observations, grid, *, components, max_samples=400,
                                 sampling='uniform', random_state=0, noise_floor=1e-6,
                                 whitening_components=None, separate_drift=False, drift_timescale=None,
                                 drift_lag=None, drift_threshold=.5):
    """Initialize a whitened affine Koopman observation.

    Background separation and its optional recurrent gate are experimental
    and have not been thoroughly tested.

    With separate_drift=True, supply a single ordered, regularly sampled record.
    Learn separate signal and background coordinates from adjacent calibration pairs.
    Only the signal (components dimensions) is available to switching dynamics.
    The drift time constant is in samples and defaults to sqrt(calibration rows).

    Set drift_lag, in samples, to call background only the directions still
    correlated above drift_threshold after that delay. Choose it above typical
    regime visits and below the time in which the drift itself decorrelates. The
    signal is then taken from the rest by sensor variance predictable one step ahead.
    This rule looks at 2 * components whitened directions unless whitening_components
    says otherwise, and matches the time constant to the measured decay.
    """
    # Reuse the PCA sampler and sign convention. Keep extra directions available
    # to the M-step, including when the number of features is small.
    values = np.asarray(observations, dtype=float)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if (type(components) is not int or components < 1 or values.ndim != 2
            or components > values.shape[1] or type(max_samples) is not int
            or min(max_samples, len(values)) <= components):
        raise ValueError('Koopman requires positive components within the feature and calibration rank')
    if type(separate_drift) is not bool:
        raise ValueError('separate_drift must be boolean')
    if whitening_components is None:
        # A long lag leaves few independent pairs. Search a small leading subspace.
        whitening_components = (max(64, components + int(separate_drift)) if drift_lag is None
                                else max(components + 1, 2*components))
    if type(whitening_components) is not int or whitening_components < components:
        raise ValueError('whitening_components must be at least components')
    rank = min(whitening_components, values.shape[1], max_samples - 1, len(values) - 1)
    if drift_timescale is not None and not separate_drift:
        raise ValueError('drift_timescale requires separate_drift=True')
    if drift_lag is not None and not separate_drift:
        raise ValueError('drift_lag requires separate_drift=True')
    if separate_drift:
        from ._koopman_drift import calibrate
        if sampling not in ('uniform', 'prefix'):
            raise ValueError('sampling must be uniform or prefix')
        return calibrate(values, grid, components, max_samples, rank, sampling, random_state,
                         noise_floor, drift_timescale, drift_lag, drift_threshold)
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


class _ProfiledObjective:
    """The variable part sum_j log(u_j), u_j = s_j + v_j H v_j.T with V = D Q - C, of the bound."""

    def __init__(self, basis, target, scatter, schur):
        self.basis, self.target, self.scatter, self.schur = basis, target, scatter, schur

    def __call__(self, q):
        residual = self.basis @ q - self.target
        return (self.scatter + ((residual @ self.schur) * residual).sum(1)).log().sum()

    def derivatives(self, q, moves):
        """Euclidean gradient at q, and second derivatives d2f[E_e, E_f] along the moves E."""
        residual = self.basis @ q - self.target
        weighted = residual @ self.schur
        u = self.scatter + (weighted * residual).sum(1)
        gradient = 2 * self.basis.T @ (weighted / u[:, None])
        # d2 log u = d2u / u - (du / u)^2 with du_j = 2 D_j E H v_j.T and d2u_j = 2 D_j E H E.T D_j.T.
        flat = moves.reshape(len(moves), -1)
        metric = self.basis.T @ (self.basis / u[:, None])
        curvature = 2 * (metric @ moves @ self.schur).reshape(len(moves), -1) @ flat.T
        slopes = flat @ (self.basis[:, :, None] * weighted[:, None, :]).reshape(len(u), -1).T
        return gradient, curvature - 4 * (slopes / u**2) @ slopes.T


def _pullback(objective, q, perp):
    """Gradient and Hessian at 0 of x -> f(q + qA + perp B + (q(A^2 - B.T B) + perp B A) / 2).

    That map agrees to second order with [q, perp] exp([[A, -B.T], [B, 0]])[:, :k].
    x holds the upper entries of A times sqrt(2), then B row by row, so its
    Euclidean norm is the Frobenius norm of the tangent move qA + perp B.
    """
    rows, k = q.shape
    upper = torch.triu_indices(k, k, 1, device=q.device)
    split, eye = upper.shape[1], torch.eye(k, dtype=q.dtype, device=q.device)
    skew = q.new_zeros((split, k, k))
    skew[torch.arange(split), upper[0], upper[1]] = np.sqrt(.5)
    skew = skew - skew.transpose(1, 2)
    moves = torch.cat((q @ skew, (perp.T[:, None, :, None] * eye[None, :, None, :]).reshape(-1, rows, k)))
    gradient, hessian = objective.derivatives(q, moves)
    # The second-order part of the map meets the gradient: with M = q.T G and
    # N = perp.T G it contributes <M, A^2> - <M, B.T B> + <N, B A>.
    inner, outer = q.T @ gradient, perp.T @ gradient
    pairs = torch.einsum('il,eim,fml->ef', inner, skew, skew)
    hessian[:split, :split] += .5 * (pairs + pairs.T)
    hessian[split:, split:] -= torch.kron(torch.eye(rows - k, dtype=q.dtype, device=q.device), .5 * (inner + inner.T))
    mixed = .5 * torch.einsum('cl,fil->cif', outer, skew).reshape((rows - k) * k, split)
    hessian[split:, :split] += mixed
    hessian[:split, split:] += mixed.T
    return moves.reshape(len(moves), -1) @ gradient.reshape(-1), .5 * (hessian + hessian.T)


def _trust_region_step(values, gradient, radius):
    """Minimize g.p + p.diag(values).p/2 subject to |p| <= radius, in eigencoordinates.

    Returns the step and the decrease the quadratic model predicts for it.
    """
    floor = max(0., -values[0])
    if values[0] > 0:
        step = -gradient / values
        if np.linalg.norm(step) <= radius:
            return step, -(gradient @ step + .5 * (values * step) @ step)

    def length(shift):
        return np.linalg.norm(gradient / (values + shift))

    norm = np.linalg.norm(gradient)
    low, high = floor, floor + norm / radius
    if values[0] <= 0 and length(floor + 1e-12 * max(1., abs(values).max())) < radius:
        # Hard case: the model's lowest curvature reaches the boundary on its own.
        keep = values + floor > 1e-12 * max(1., abs(values).max())
        step = np.zeros_like(gradient)
        step[keep] = -gradient[keep] / (values[keep] + floor)
        step[0] += np.sqrt(max(radius**2 - step @ step, 0.))
    else:
        for _ in range(100):
            middle = .5 * (low + high)
            low, high = (middle, high) if length(middle) > radius else (low, middle)
            if high - low <= 1e-13 * high:
                break
        step = -gradient / (values + high)
    return step, -(gradient @ step + .5 * (values * step) @ step)


def _minimize_rotation(objective, initial, steps, tolerance=ROTATION_TOLERANCE):
    """Minimize the emission objective on Q.T Q = I to a stationary point.

    Riemannian trust-region Newton: around the current Q the moves
    Q(A, B) = [Q, Q_perp] exp([[A, -B.T], [B, 0]])[:, :k] are feasible, and the
    exact gradient and Hessian in (A, B), in closed form (_pullback), give a
    quadratic model that is minimized within a trust radius. The coordinates
    are orthonormal in the Frobenius metric, so the coordinate gradient is the
    Riemannian gradient. The search stops once that gradient is below
    `tolerance`, when the model can no longer predict a decrease resolvable in
    double precision, or after `steps` trial steps. `objective` is a
    _ProfiledObjective. Returns the rotation, the objective decrease, the trial
    steps used and the gradient left at the returned rotation.
    """
    q = initial.detach()
    start = value = float(objective(q))
    if not np.isfinite(start):
        raise FloatingPointError('Nonfinite Koopman observation objective')
    rows, k = q.shape
    upper = torch.triu_indices(k, k, 1, device=q.device)
    split = upper.shape[1]

    def blocks(x):
        a = x.new_zeros((k, k)).index_put((upper[0], upper[1]), x[:split] * np.sqrt(.5))
        return a - a.T, x[split:].reshape(rows - k, k)

    radius, trials, fresh, gradient = 1., 0, True, 0.
    while split + (rows - k) * k:
        if fresh:
            full, _ = torch.linalg.qr(q, mode='complete')
            frame, perp = torch.cat((q, full[:, k:]), 1), full[:, k:]
            g, hessian = _pullback(objective, q, perp)
            gradient = float(torch.linalg.vector_norm(g))
            if not (np.isfinite(gradient) and bool(torch.isfinite(hessian).all())):
                raise FloatingPointError('Nonfinite Koopman observation derivatives')
            if gradient <= tolerance:
                break
        if trials >= steps:
            break
        if fresh:
            values, vectors = (part.cpu().numpy() for part in torch.linalg.eigh(hessian))
            projected, fresh = vectors.T @ g.cpu().numpy(), False
        step, predicted = _trust_region_step(values, projected, radius)
        if not predicted > 1e-15 * max(1., abs(value)):
            break
        a, b = blocks(q.new_tensor(vectors @ step))
        generator = q.new_zeros((rows, rows))
        generator[:k, :k], generator[k:, :k], generator[:k, k:] = a, b, -b.T
        left, _, right = torch.linalg.svd(frame @ torch.linalg.matrix_exp(generator)[:, :k],
                                          full_matrices=False)
        trial = left @ right
        candidate = float(objective(trial))
        trials += 1
        ratio = (value - candidate) / predicted if np.isfinite(candidate) else -np.inf
        length = np.linalg.norm(step)
        if ratio < .25:
            radius = .25 * length
        elif ratio > .75 and length > .99 * radius:
            radius = min(2 * radius, _MAX_RADIUS)
        if ratio > 1e-4 and candidate < value:
            q, value, fresh = trial, candidate, True
        elif radius <= 1e-12:
            break
    return q, start - value, dict(iterations=trials, gradient=gradient)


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
        self.last_iterations, self.last_gradient = 0, None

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
        if hasattr(self, 'baseline_scatter'):
            scatter = scatter + self.baseline_scatter
        slope = precision[1:, :1] / precision[0, 0]
        schur = precision[1:, 1:] - slope @ precision[:1, 1:]

        objective = _ProfiledObjective(self.basis, optimum[:, 1:], scatter, schur)
        self.rotation, gain, solve = _minimize_rotation(objective, self.rotation, self.steps)
        # In ELBO units at the fixed state moments: the split/merge stopping rule
        # compares it with its score tolerance.
        self.last_gain = ((base.n0 + mass) / 2 + 1) * gain
        self.last_iterations, self.last_gradient = solve['iterations'], solve['gradient']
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
