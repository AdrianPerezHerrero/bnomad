"""An invertible quadratic map of the observations, for the nonlinear Koopman emission.

One additive coupling layer (NICE, arXiv:1410.8516) with fixed features and
learned linear weights. Half of the channels, u, pass through and drive
quadratic features phi(u); the other half, v, is shifted:

    f(u, v) = (u, v + W phi(u)),    f^-1(u, v) = (u, v - W phi(u)),    |det df/dy| = 1.

The affine Gaussian emission then models f(y). Its likelihood is a density of y
without a Jacobian term, and stays conjugate given W.
"""
from dataclasses import dataclass, fields, replace
from itertools import combinations
from math import comb

import numpy as np
import torch


# Most principal scores of u that enter the products: at most 55 features.
MAX_SCORES = 10
# Channel splits compared at calibration: all C(8, 4) halves of eight channels.
MAX_SPLITS = 70


@dataclass(frozen=True)
class QuadraticCoupling:
    """f(y) = y + W phi(y), with W zero on every channel that phi reads.

    With scores p = (y - center) directions, phi holds the products p_i p_j
    (i <= j) minus their calibration regression on (1, p), at unit calibration
    variance. The affine emission therefore keeps the linear structure and W
    carries only curvature. A row of weights has the prior N(0, variance_j I),
    where variance_j is the calibration variance of channel j, or zero on the
    channels that phi reads. Tensors are never modified in place.
    """
    center: torch.Tensor      # (channels,)
    directions: torch.Tensor  # (channels, scores)
    linear: torch.Tensor      # (1 + scores, features)
    scale: torch.Tensor       # (features,)
    variance: torch.Tensor    # (channels,)
    weights: torch.Tensor     # (channels, features)

    def __post_init__(self):
        for field in fields(self):
            value = torch.as_tensor(np.array(getattr(self, field.name), dtype=float))
            object.__setattr__(self, field.name, value)
        if self.directions.ndim != 2:
            raise ValueError('Coupling directions must be a (channels, scores) matrix')
        channels, scores = self.directions.shape
        size = scores * (scores + 1) // 2
        shapes = dict(center=(channels,), linear=(1 + scores, size), scale=(size,),
                      variance=(channels,), weights=(channels, size))
        if scores < 1 or any(tuple(getattr(self, name).shape) != shape for name, shape in shapes.items()):
            raise ValueError('Coupling arrays have inconsistent shapes')
        if not all(bool(torch.isfinite(getattr(self, field.name)).all()) for field in fields(self)):
            raise ValueError('Coupling arrays must be finite')
        if bool((self.scale <= 0).any()) or bool((self.variance < 0).any()):
            raise ValueError('Coupling scales must be positive and variances nonnegative')
        read, fixed = self.directions.ne(0).any(1), self.variance == 0
        if bool((read & ~fixed).any()) or bool(self.weights[fixed].any()):
            raise ValueError('Coupling weights must be zero on the channels its features read')

    def __deepcopy__(self, memo):
        return self

    def state_dict(self):
        return {field.name: getattr(self, field.name).numpy().copy() for field in fields(self)}

    @classmethod
    def from_state_dict(cls, state):
        if not isinstance(state, dict) or set(state) != {field.name for field in fields(cls)}:
            raise ValueError('Unknown or malformed Koopman coupling')
        return cls(**state)

    @property
    def _pairs(self):
        return torch.triu_indices(self.directions.shape[1], self.directions.shape[1])

    def features(self, centered):
        """phi for rows of y - center."""
        scores = centered @ self.directions
        i, j = self._pairs
        return (scores[..., i] * scores[..., j] - self.linear[0] - scores @ self.linear[1:]) / self.scale

    def _shift(self, values, sign):
        rows = torch.as_tensor(values, dtype=self.weights.dtype)
        # phi reads only channels that the shift leaves alone, so the same
        # features serve f and its inverse.
        result = rows + sign * self.features(rows - self.center) @ self.weights.T
        return result if torch.is_tensor(values) else result.numpy()

    def forward(self, values):
        """f for rows of observations (..., channels)."""
        return self._shift(values, 1.)

    def inverse(self, values):
        """f^-1 for rows (..., channels)."""
        return self._shift(values, -1.)

    def inverse_moments(self, mean, covariance):
        """Exact mean and covariance of f^-1(x) for x ~ N(mean, covariance)."""
        mean = mean.reshape(-1)
        weights = self.weights / self.scale
        # f^-1(x) = D x - weights q + constant, with q the products of p = T.T (x - center).
        D = torch.eye(len(mean), dtype=mean.dtype) + weights @ self.linear[1:].T @ self.directions.T
        m = (mean - self.center) @ self.directions
        S = self.directions.T @ covariance @ self.directions
        i, j = self._pairs
        # Gaussian third and fourth moments (Isserlis).
        to_scores = covariance @ self.directions
        cross = to_scores[:, i] * m[j] + to_scores[:, j] * m[i]
        second = S + torch.outer(m, m)
        products = (second[i][:, i] * second[j][:, j] + second[i][:, j] * second[j][:, i]
                    - 2 * torch.outer(m[i] * m[j], m[i] * m[j]))
        result_mean = (self.inverse(mean) - weights @ S[i, j]).reshape(-1, 1)
        mixed = D @ cross @ weights.T
        result = D @ covariance @ D.T - mixed - mixed.T + weights @ products @ weights.T
        return result_mean, .5 * (result + result.T)

    @property
    def penalty(self):
        """-log prior density of the weights, relative to W = 0."""
        learned = self.variance > 0
        return .5 * (self.weights[learned].square().sum(1) / self.variance[learned]).sum()

    def fitted(self, error, features, precision):
        """The weights maximizing the bound at fixed states, decoder and noise, and their gain.

        error holds sqrt(r) (y - E[decoder mean]) in columns, features holds
        sqrt(r) phi, and precision the expected noise precision of each channel.
        Each channel is one ridge regression on the same features:
        min_w  precision_j |error_j + w features|^2 / 2 + |w|^2 / (2 variance_j).
        """
        values, vectors = torch.linalg.eigh(features @ features.T)
        values = values.clamp_min(0.)
        strength = (precision * self.variance)[:, None]
        rotated = -strength * (error @ features.T @ vectors) / (1 + strength * values)
        result = replace(self, weights=rotated @ vectors.T)
        # The objective is quadratic and minimal at the result.
        moved, learned = rotated - self.weights @ vectors, self.variance > 0
        gain = .5 * (precision[:, None] * moved.square() * values).sum()
        gain = gain + .5 * (moved[learned].square().sum(1) / self.variance[learned]).sum()
        return result, float(gain)


def _identity(centered, mean, chosen, components):
    """The map with zero weights whose features read the chosen channels."""
    rows, channels = centered.shape
    _, singular, right = np.linalg.svd(centered[:, chosen], full_matrices=False)
    scores = min(components, MAX_SCORES, int(np.count_nonzero(singular > singular[0] * 1e-8)))
    directions = np.zeros((channels, scores))
    directions[chosen] = right[:scores].T * (np.sqrt(rows - 1) / singular[:scores])
    p = centered @ directions
    i, j = torch.triu_indices(scores, scores).numpy()
    products, design = p[:, i] * p[:, j], np.column_stack((np.ones(rows), p))
    linear = np.linalg.lstsq(design, products, rcond=None)[0]
    scale = (products - design @ linear).std(0)
    variance = centered.var(0, ddof=1)
    variance[chosen] = 0.
    return QuadraticCoupling(mean, directions, linear, np.where(scale > 1e-8, scale, 1.),
                             variance, np.zeros((channels, len(scale))))


def _calibrated(coupling, centered, components):
    """Twice the per-row negative log-likelihood of the calibration rows, up to a
    constant, and the map with the ridge weights that remove phi from them.

    The likelihood is probabilistic PCA of f(y). It is one of y, because the
    map preserves volume, so it compares splits at any number of components.
    """
    rows = torch.as_tensor(centered)
    features = coupling.features(rows)
    spread = rows.var(0)
    fitted, _ = coupling.fitted(rows.T, features.T, 1 / torch.where(spread > 0, spread, 1.))
    mapped = rows + features @ fitted.weights.T
    count, channels = mapped.shape
    gram = mapped.T @ mapped if channels <= count else mapped @ mapped.T
    spectrum = torch.linalg.eigvalsh(gram).flip(0) / (count - 1)
    spectrum = spectrum.clamp_min(torch.finfo(spectrum.dtype).eps * spectrum[0])
    cost, rest = spectrum[:components].log().sum(), channels - components
    if rest:
        cost = cost + rest * (spectrum[components:].sum() / rest).log()
    return float(cost), fitted


def calibrate_coupling(centered, mean, components, random_state=0):
    """Choose the channels that phi reads, and initial weights, from centered calibration rows.

    The split matters: reading channels that are themselves curved can hide the
    latent state. Among halves of the channels, keep the one whose fitted map
    makes an affine emission of this rank most likely. All halves are tried up
    to eight channels, and MAX_SPLITS random ones beyond.
    """
    channels = centered.shape[1]
    if channels < 2:
        raise ValueError('A nonlinear Koopman emission requires at least two channels')
    half = channels // 2
    if comb(channels, half) <= MAX_SPLITS:
        splits = map(list, combinations(range(channels), half))
    else:
        generator = np.random.default_rng(random_state)
        splits = (np.sort(generator.permutation(channels)[:half]) for _ in range(MAX_SPLITS))
    candidates = (_calibrated(_identity(centered, mean, chosen, components), centered, components)
                  for chosen in splits if centered[:, chosen].any())
    return min(candidates, key=lambda candidate: candidate[0])[1]
