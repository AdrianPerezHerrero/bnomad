"""Common whitening, temporal sampling and subspace optimizer for affine encoders."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch

from ._temporal import calibration_pairs


@dataclass(frozen=True)
class PredictiveSpace:
    values: np.ndarray
    coordinates: np.ndarray
    indices: np.ndarray
    pairs: np.ndarray
    durations: np.ndarray
    mean: np.ndarray
    rank: int
    dimension: int
    whitening: np.ndarray
    decoder_basis: np.ndarray
    scales: np.ndarray
    total_variance: float


def prepare_space(observations, grid, *, components, max_samples, epochs, learning_rate,
                  prediction_weight, prediction_ridge, whitening_components, rank_tolerance,
                  sampling, random_state, lag, times, segment_ids, noise_floor):
    values = np.asarray(observations, dtype=np.float64)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    coordinates = np.asarray(grid, dtype=np.float64)
    if coordinates.ndim == 1:
        coordinates = coordinates[:, None]
    if (values.ndim != 2 or len(values) < 2 or values.shape[1] < 2
            or coordinates.shape != (values.shape[1], 1)
            or not np.isfinite(values).all() or not np.isfinite(coordinates).all()):
        raise ValueError('Linear prediction calibration requires finite ordered rows, one output and a matching grid')
    for name, value, minimum in (('components', components, 1), ('max_samples', max_samples, 2),
                                  ('epochs', epochs, 1), ('lag', lag, 1)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    if components > values.shape[1] or lag >= len(values):
        raise ValueError('Components cannot exceed observation dimension; lag must be smaller than row count')
    if whitening_components is not None and (
            isinstance(whitening_components, bool) or not isinstance(whitening_components, Integral)
            or whitening_components < components):
        raise ValueError('whitening_components must be None or an integer >= components')
    if sampling not in ('uniform', 'prefix'):
        raise ValueError('Calibration sampling must be uniform or prefix')
    if not np.isfinite(prediction_weight) or prediction_weight < 0:
        raise ValueError('prediction_weight must be finite and nonnegative')
    if any(not np.isfinite(x) or x <= 0 for x in (learning_rate, prediction_ridge, noise_floor)):
        raise ValueError('Learning rate, predictor ridge and noise floor must be finite and positive')
    if not np.isfinite(rank_tolerance) or not 0 < rank_tolerance < 1:
        raise ValueError('rank_tolerance must lie strictly between zero and one')
    indices, pairs, durations = calibration_pairs(len(values), max_samples=max_samples,
        sampling=sampling, random_state=random_state, lag=lag, times=times, segment_ids=segment_ids)
    if not np.allclose(durations, durations[0], rtol=1e-6, atol=1e-9):
        raise ValueError('A single calibration predictor requires constant lag duration; resample or split irregular data')
    batch = values[indices]
    mean = batch.mean(axis=0)
    centered = batch - mean
    _, singular, right = np.linalg.svd(centered, full_matrices=False)
    rank = int(np.sum(singular > rank_tolerance * singular[0]))
    if not rank:
        raise ValueError('Linear prediction calibration has zero numerical covariance rank')
    white_dim = min(rank, len(pairs), rank if whitening_components is None else int(whitening_components))
    dimension = min(int(components), white_dim)
    scales = singular[:white_dim] / np.sqrt(len(batch))
    whitening = right[:white_dim].T / scales
    decoder_basis = right[:white_dim].T * scales
    return PredictiveSpace(values, coordinates, indices, pairs, durations, mean, rank,
                           dimension, whitening, decoder_basis, scales,
                           float(np.sum(singular ** 2) / len(batch)))


def optimize_basis(baseline, objective, *, epochs, learning_rate, random_state=None, warm_start=False):
    """Keep the best iterate. A warm start preserves the orientation of the fitted LDS."""
    def orthogonalize(raw):
        q, r = torch.linalg.qr(raw, mode='reduced')
        if warm_start:
            # Positive QR diagonal keeps a warm-started basis continuous near its origin.
            q = q * torch.where(r.diagonal() < 0, -1., 1.)
        return q

    with torch.no_grad():
        initial = objective(baseline)
    if not bool(torch.isfinite(initial).all()):
        raise ValueError('Linear prediction calibration produced a nonfinite initial objective')
    history = [initial.numpy().copy()]
    best_basis, best_loss, best_iteration = baseline.clone(), float(initial[0]), 0
    if epochs and baseline.shape[1] < baseline.shape[0]:
        start = baseline.clone()
        if not warm_start:
            rng = np.random.default_rng(random_state)
            start += torch.as_tensor(.01 * rng.standard_normal(baseline.shape), dtype=torch.float64)
        raw = torch.nn.Parameter(start)
        optimizer = torch.optim.Adam([raw], lr=learning_rate)
        for iteration in range(1, int(epochs) + 1):
            optimizer.zero_grad()
            basis = orthogonalize(raw)
            losses = objective(basis)
            if not bool(torch.isfinite(losses).all()):
                raise ValueError('Nonfinite calibration objective; reduce learning_rate or whitening rank')
            losses[0].backward()
            if raw.grad is None or not bool(torch.isfinite(raw.grad).all()):
                raise ValueError('Nonfinite calibration gradient; reduce learning_rate or whitening rank')
            optimizer.step()
            with torch.no_grad():
                basis = orthogonalize(raw)
                losses = objective(basis)
                if not bool(torch.isfinite(losses).all()):
                    raise ValueError('Nonfinite calibration step; reduce learning_rate or whitening rank')
                history.append(losses.numpy().copy())
                if float(losses[0]) < best_loss:
                    best_basis, best_loss, best_iteration = basis.clone(), float(losses[0]), iteration
    return best_basis.numpy(), np.asarray(history), best_iteration
