"""Masked integrated Brownian-velocity smoothing for the Kalman–SINDy comparison."""

from functools import lru_cache

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.sparse import block_diag, diags, hstack


# State order [position, displacement per sample]. In physical time the
# corresponding measurement/process variance ratio is alpha * dt**3.
ALPHAS = np.logspace(-4, 5, 10)


@lru_cache(maxsize=12)
def brownian_penalty(length):
    move = np.array([[1., 1.], [0., 1.]])
    innovation = np.array([[1 / 3, .5], [.5, 1.]])
    left = block_diag([-move] * (length - 1), format="csc")
    right = diags(np.ones(2 * (length - 1)), format="csc")
    pad = left[:, :2] * 0
    difference = hstack([left, pad]) + hstack([pad, right])
    penalty = (difference.T @ block_diag([np.linalg.inv(innovation)] * (length - 1), format="csc") @ difference)
    bands = np.zeros((4, 2 * length))
    for j in range(4):
        bands[j, :2 * length - j] = penalty.diagonal(-j)
    return bands


def solve_brownian(values, members, alpha, *, trace=False):
    observed = 2 * np.flatnonzero(members)
    if len(observed) < 2:
        raise ValueError("Brownian velocity smoothing needs two observations")
    bands = alpha * brownian_penalty(len(values))
    bands[0, observed] += 1.
    factor = cholesky_banded(bands, lower=True, check_finite=False)
    rhs = np.zeros((2 * len(values), values.shape[1]))
    rhs[observed] = values[members]
    result = cho_solve_banded((factor, True), rhs, check_finite=False)
    if not trace:
        return result[::2], result[1::2]
    impulses = np.zeros((2 * len(values), len(observed)))
    indices = np.arange(len(observed))
    impulses[observed, indices] = 1.
    influence = cho_solve_banded((factor, True), impulses, check_finite=False)[observed, indices]
    return result[::2], result[1::2], influence.sum()


def fit_brownian(values, members, dt):
    """Select an independent smoothing strength per channel by training-only grid GCV."""
    outputs, scores = [], []
    for alpha in ALPHAS:
        states, slopes, dof = solve_brownian(values, members, alpha, trace=True)
        residual = states[members] - values[members]
        score = np.mean(residual**2, axis=0) / max(1. - dof / members.sum(), 1e-12)**2
        outputs.append((states, slopes))
        scores.append(score)
    selected = np.argmin(scores, axis=0)
    positions = np.column_stack([outputs[j][0][:, k] for k, j in enumerate(selected)])
    velocities = np.column_stack([outputs[j][1][:, k] for k, j in enumerate(selected)]) / dt
    return positions, velocities, ALPHAS[selected]


def apply_brownian(values, members, alphas):
    return np.column_stack([solve_brownian(values[:, [k]], members, alpha)[0][:, 0]
                            for k, alpha in enumerate(alphas)])
