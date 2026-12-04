"""Affine synthetic controls and a reference masked-observation LDS."""

import numpy as np
from scipy.linalg import expm

from gp_reconstruction import affine_discrete


AFFINE = (np.array([[0.0, 1.0], [-1.3**2, -2 * 0.12 * 1.3]]), np.array([0.0, 1.3**2 * 0.8]))


def oscillator(frequency, damping, equilibrium):
    return (np.array([[0.0, 1.0], [-frequency**2, -2 * damping * frequency]]),
            np.array([0.0, frequency**2 * equilibrium]))


def affine_path(F, g, initial, times):
    matrix = np.zeros((len(g) + 1, len(g) + 1))
    matrix[:-1, :-1], matrix[:-1, -1] = F, g
    current = np.r_[initial, 1.0]
    states = np.empty((len(times), len(g)))
    states[0] = initial
    step = expm(matrix * (times[1] - times[0]))
    for i in range(1, len(times)):
        current = step @ current
        states[i] = current[:-1]
    return states


def parallel_data(times, seed, block_bounds, *, initial=((-0.46, 0.22), (0.44, 0.15)), separation=1.0):
    systems = [oscillator(1.0, 0.02, -separation), oscillator(1.8, 0.04, separation)]
    states = np.stack([affine_path(F, g, x, times) for (F, g), x in zip(systems, initial)], axis=1)
    labels = selection_schedule(len(times), seed, block_bounds)
    observed = states[np.arange(len(times)), labels]
    return observed, states, labels, systems


def selection_schedule(ticks, seed, block_bounds):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    labels = np.empty(ticks, dtype=int)
    tick, component = 0, int(rng.integers(2))
    while tick < ticks:
        end = tick + int(rng.integers(block_bounds[0], block_bounds[1] + 1))
        labels[tick:end] = component
        tick, component = end, 1 - component
    return labels


def filter_smooth(values, observed, A, b, Q, R, prior_mean, prior_covariance, *, H=None):
    """Reference fixed-parameter Kalman filter and RTS smoother on all ticks."""
    dimension = len(b)
    m = np.empty((len(values), dimension), dtype=values.dtype)
    p = np.empty((len(values), dimension, dimension))
    mp, pp = np.empty_like(m), np.empty_like(p)
    identity = np.eye(dimension)
    for t in range(len(m)):
        mp[t] = A @ m[t - 1] + b if t else prior_mean
        pp[t] = A @ p[t - 1] @ A.T + Q if t else prior_covariance
        if observed[t]:
            if H is None:
                gain = np.linalg.solve(pp[t] + R, pp[t]).T
                innovation = values[t] - mp[t]
                projection = identity - gain
            else:
                projected_covariance = H @ pp[t]
                gain = np.linalg.solve(projected_covariance @ H.T + R, projected_covariance).T
                innovation = values[t] - H @ mp[t]
                projection = identity - gain @ H
            m[t] = mp[t] + gain @ innovation
            p[t] = projection @ pp[t] @ projection.T + gain @ R @ gain.T
        else:
            m[t], p[t] = mp[t], pp[t]
    smooth_m, smooth_p = m.copy(), p.copy()
    lag = np.empty_like(p[1:])
    for t in range(len(m) - 2, -1, -1):
        gain = np.linalg.solve(pp[t + 1], A @ p[t]).T
        smooth_m[t] = m[t] + gain @ (smooth_m[t + 1] - mp[t + 1])
        smooth_p[t] = p[t] + gain @ (smooth_p[t + 1] - pp[t + 1]) @ gain.T
        lag[t] = smooth_p[t + 1] @ gain.T
    return m, p, mp, pp, smooth_m, smooth_p, lag


def oracle_lds(values, mask, noise_sd, iterations=12, *, structure="full"):
    """Fit an affine LDS by maximum-likelihood EM on the supplied observation mask."""
    if structure not in ("full", "diagonal_process", "diagonal"):
        raise ValueError(f"Unknown LDS structure {structure!r}")
    ends = np.flatnonzero(mask)
    keep = slice(ends[0], ends[-1] + 1)
    consecutive = mask[:-1] & mask[1:]
    starts, targets = values[:-1][consecutive], values[1:][consecutive]
    design = np.column_stack((starts, np.ones(len(starts))))
    coefficients = np.linalg.lstsq(design, targets, rcond=None)[0].T
    dimension = values.shape[1]
    identity = np.eye(dimension)
    independent = np.column_stack((np.arange(dimension), np.full(dimension, dimension)))
    if structure == "diagonal":
        coefficients.fill(0.)
        for index, columns in enumerate(independent):
            coefficients[index, columns] = np.linalg.lstsq(design[:, columns], targets[:, index], rcond=None)[0]
    Q, R = identity * 0.003, np.diag(noise_sd**2)
    position = values[ends[0]]
    for _ in range(iterations):
        *_, m, P, lag = filter_smooth(values[keep], mask[keep], coefficients[:, :-1],
                                      coefficients[:, -1], Q, R, position, identity)
        design = np.column_stack((m[:-1], np.ones(len(m) - 1)))
        xx, yx, yy = design.T @ design, m[1:].T @ design, m[1:].T @ m[1:]
        xx[:-1, :-1] += P[:-1].sum(axis=0)
        yx[:, :-1] += lag.sum(axis=0)
        yy += P[1:].sum(axis=0)
        if structure == "diagonal":
            for index, columns in enumerate(independent):
                coefficients[index, columns] = np.linalg.solve(xx[np.ix_(columns, columns)], yx[index, columns])
        else:
            coefficients = np.linalg.solve(xx, yx.T).T
        estimate = (yy - coefficients @ yx.T) / len(design)
        Q = (estimate + estimate.T) / 2 + 1e-8 * identity
        if structure != "full":
            Q = np.diag(np.diag(Q))
    return coefficients[:, :-1], coefficients[:, -1], Q
