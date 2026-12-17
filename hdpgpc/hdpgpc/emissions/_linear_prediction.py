"""Reconstructive, linearly predictive calibration for fixed affine emissions."""

from dataclasses import dataclass

import numpy as np
import torch

from ._fixed_observation import AffineGaussianObservation
from ._predictive_basis import prepare_space, optimize_basis


@dataclass(frozen=True)
class LinearPredictionObservationEstimate:
    """Frozen affine decoder plus raw encoder and calibration diagnostics.

    Raw codes are (y-model.offset) @ encoder. predictor uses column vectors:
    z_next = predictor @ z. It is a calibration tool, not the LDS matrix A.
    losses has columns total, normalized reconstruction, normalized prediction
    residual and normalized predictor ridge. Row zero is a PCA control; later
    rows are optimizer steps. The returned model uses the best recorded basis.
    """

    model: AffineGaussianObservation
    encoder: np.ndarray
    predictor: np.ndarray
    indices: np.ndarray
    pair_indices: np.ndarray
    pair_durations: np.ndarray
    losses: np.ndarray
    best_iteration: int
    numerical_rank: int
    whitening_dimension: int
    prediction_weight: float
    prediction_ridge: float

    def transform(self, observations):
        """Return raw normalized features; Gaussian LDS states remain uncertain."""
        values = np.asarray(observations, dtype=np.float64)
        if values.ndim == 3 and values.shape[-1] == 1:
            values = values[..., 0]
        if (values.ndim != 2 or values.shape[1] != self.model.observation_dim
                or not np.isfinite(values).all()):
            raise ValueError('Linear prediction transform requires finite matching observation rows')
        return (values - self.model.offset) @ self.encoder


def estimate_linear_prediction_observation(observations, grid, *, components=10,
        max_samples=400, epochs=250, learning_rate=.02, prediction_weight=1.,
        prediction_ridge=1e-6, whitening_components=None, rank_tolerance=1e-6,
        sampling='uniform', random_state=42, lag=1, times=None, segment_ids=None,
        noise_floor=1e-6):
    """Fit affine features balancing reconstruction and linear predictability.

    On centered calibration rows X, enforce population covariance E[z z.T]=I
    exactly through SVD whitening and a QR-orthonormal learned basis Q. Fit C
    and the calibration predictor B by least squares for each Q. Optimize

      reconstruction_RSS / sum(X**2)
      + prediction_weight * (prediction_RSS / pair_count
                             + prediction_ridge * ||B||_F**2) / latent_dim.

    This is a normalized version of reconstruction plus latent prediction loss,
    with an explicit small ridge on B for stability. It is not an extra ELBO
    term. Only Q is optimized by Adam; C/B are profiled out analytically using
    small covariance matrices. The objective is nonconvex; no global optimum
    is claimed. A PCA basis is recorded as a control, and the best objective
    encountered is returned. Weight zero returns that PCA subspace directly.

    Uniform/prefix temporal sampling is shared with Linear SFA, never forming
    pairs across segment boundaries. A single B requires constant lag duration;
    irregular durations are rejected instead of being silently treated as equal.
    Effective dimensions are capped by covariance rank and pair count.

    Returned C/offset are fixed. Sigma is diagonal sample reconstruction
    variance with an absolute floor and P0=I. Installing model with the standard
    fixed observation helper preserves exact affine Gaussian LDS inference.
    Its likelihood encoder generally differs from these raw calibration codes.
    """
    space = prepare_space(observations, grid, components=components, max_samples=max_samples,
        epochs=epochs, learning_rate=learning_rate, prediction_weight=prediction_weight,
        prediction_ridge=prediction_ridge, whitening_components=whitening_components,
        rank_tolerance=rank_tolerance, sampling=sampling, random_state=random_state, lag=lag,
        times=times, segment_ids=segment_ids, noise_floor=noise_floor)
    values, coordinates, mean = space.values, space.coordinates, space.mean
    indices, pairs, durations = space.indices, space.pairs, space.durations
    whitening, decoder_basis = space.whitening, space.decoder_basis
    dimension, white_dim = space.dimension, len(space.scales)
    centered = values[indices] - mean
    source = (values[pairs[:, 0]] - mean) @ whitening
    target = (values[pairs[:, 1]] - mean) @ whitening
    source_cov = torch.as_tensor(source.T @ source / len(pairs), dtype=torch.float64)
    target_cov = torch.as_tensor(target.T @ target / len(pairs), dtype=torch.float64)
    cross_cov = torch.as_tensor(target.T @ source / len(pairs), dtype=torch.float64)
    variance = torch.as_tensor(space.scales ** 2, dtype=torch.float64)
    total_variance = space.total_variance
    eye = torch.eye(dimension, dtype=torch.float64)

    def objective(basis):
        s00 = basis.T @ source_cov @ basis
        s11 = basis.T @ target_cov @ basis
        s10 = basis.T @ cross_cov @ basis
        predictor = torch.linalg.solve(s00 + prediction_ridge * eye, s10.T).T
        reconstruction = 1. - torch.sum(variance[:, None] * basis.square()) / total_variance
        prediction = (torch.trace(s11) - 2 * torch.sum(predictor * s10)
                      + torch.sum((predictor @ s00) * predictor)) / dimension
        ridge = prediction_ridge * predictor.square().sum() / dimension
        total = reconstruction + prediction_weight * (prediction + ridge)
        return torch.stack((total, reconstruction, prediction, ridge))

    # A local RNG does not alter the model's global random state.
    baseline = torch.eye(white_dim, dimension, dtype=torch.float64)
    basis, history, best_iteration = optimize_basis(baseline, objective,
        epochs=epochs if prediction_weight else 0, learning_rate=learning_rate,
        random_state=random_state)
    encoder = whitening @ basis
    signs = np.sign(encoder[np.abs(encoder).argmax(axis=0), np.arange(dimension)])
    encoder *= signs
    decoder = (decoder_basis @ basis) * signs
    source_codes, target_codes = source @ basis * signs, target @ basis * signs
    s00 = source_codes.T @ source_codes / len(pairs)
    s10 = target_codes.T @ source_codes / len(pairs)
    predictor = np.linalg.solve(s00 + prediction_ridge * np.eye(dimension), s10.T).T
    codes = centered @ encoder
    residual = centered - codes @ decoder.T
    sigma = np.diag(np.maximum(residual.var(axis=0, ddof=1), noise_floor))
    model = AffineGaussianObservation(C=decoder, Sigma=sigma, observation_grid=coordinates,
                                      offset=mean, latent_covariance=np.eye(dimension))
    return LinearPredictionObservationEstimate(model=model, encoder=encoder, predictor=predictor,
        indices=indices, pair_indices=pairs, pair_durations=durations,
        losses=np.asarray(history), best_iteration=best_iteration, numerical_rank=space.rank,
        whitening_dimension=white_dim, prediction_weight=float(prediction_weight),
        prediction_ridge=float(prediction_ridge))
