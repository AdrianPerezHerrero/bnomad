"""Predictive hard assignment for two persistent, intermittently observed processes."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter
from sklearn.preprocessing import PolynomialFeatures


def continuity_blocks(values, noise_sd, bounds):
    """Initialize alternating labels from jumps and an explicit dwell prior."""
    lower, upper = bounds
    differences = np.diff(values, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(differences), axis=0), np.sqrt(2) * noise_sd)
    jump = 0.5 * np.sum((differences / scale)**2, axis=1)
    reward = np.r_[0., np.minimum(jump, 30.) - 9.]
    n = len(values)
    score = np.full(n + 1, -np.inf)
    predecessor = np.full(n + 1, -1, dtype=int)
    score[0] = 0.
    for end in range(lower, n + 1):
        first = max(0, end - upper)
        last = end - (1 if end == n else lower)
        starts = np.arange(first, last + 1)
        candidate = score[starts] + reward[starts]
        best = np.argmax(candidate)
        score[end], predecessor[end] = candidate[best], starts[best]
    cuts = [n]
    while cuts[-1] > 0:
        cuts.append(predecessor[cuts[-1]])
    if cuts[-1] != 0:
        raise ValueError("No dwell-compatible initialization")
    labels = np.empty(n, dtype=int)
    for i, (start, end) in enumerate(zip(cuts[::-1][:-1], cuts[::-1][1:])):
        labels[start:end] = i % 2
    return labels


def local_derivatives(values, labels, dt):
    cuts = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, len(labels)]
    states, derivatives, groups = [], [], []
    for start, stop in zip(cuts[:-1], cuts[1:]):
        window = min(11, 2 * ((stop - start - 1) // 2) + 1)
        if window < 5:
            continue
        interior = slice(window // 2, -(window // 2))
        path = values[start:stop]
        states.append(savgol_filter(path, window, 3, axis=0)[interior])
        slopes = savgol_filter(path, window, 3, deriv=1, delta=dt, axis=0)[interior]
        derivatives.append(slopes)
        groups.append(np.full(len(slopes), labels[start]))
    return np.concatenate(states), np.concatenate(derivatives), np.concatenate(groups)


@dataclass(frozen=True)
class Motion:
    powers: np.ndarray
    coefficients: np.ndarray
    step_noise: np.ndarray
    prior_mean: np.ndarray
    prior_cov: np.ndarray

    def velocity_and_jacobian(self, state):
        # Bound polynomial extrapolation to keep decoders with weak initializations usable.
        x = np.clip(state, -4., 4.)
        features = np.prod(x[..., None, :]**self.powers, axis=-1)
        gradients = np.stack([
            self.powers[:, i] * np.prod(x[..., None, :]**np.maximum(self.powers - delta, 0), axis=-1)
            for i, delta in enumerate(np.eye(x.shape[-1], dtype=int))
        ], axis=-1)
        velocity = features @ self.coefficients
        jacobian = np.einsum("...ki,kj->...ji", gradients, self.coefficients)
        return np.clip(velocity, -20., 20.), np.clip(jacobian, -20., 20.)

    def step(self, state, covariance, dt):
        slope, jacobian = self.velocity_and_jacobian(state)
        midpoint = state + 0.5 * dt * slope
        middle_slope, _ = self.velocity_and_jacobian(midpoint)
        A = np.eye(state.shape[-1]) + dt * jacobian
        return state + dt * middle_slope, A @ covariance @ A.swapaxes(-1, -2) + self.step_noise


def learn_motions(values, labels, dt, *, shared=False):
    states, targets, groups = local_derivatives(values, labels, dt)
    transform = PolynomialFeatures(3)
    matrix = transform.fit_transform(states)
    motions = []
    for k in (0, 1):
        members = labels == k
        keep = np.ones(len(groups), dtype=bool) if shared else groups == k
        X, y = matrix[keep], targets[keep]
        if len(X) < matrix.shape[1] or members.sum() < 3:
            raise ValueError("Too few consecutive observations for a motion fit")
        scale = np.sqrt(np.mean(X**2, axis=0)).clip(0.1)
        design = X / scale
        regularizer = np.eye(design.shape[1]) * (0.005 * len(y))
        slopes = np.linalg.solve(design.T @ design + regularizer, design.T @ y) / scale[:, None]
        residual = X @ slopes - y
        step_sd = np.maximum(0.5 * dt * np.sqrt(np.mean(residual**2, axis=0)), 0.015)
        motions.append(Motion(transform.powers_, slopes, np.diag(step_sd**2), values[members].mean(axis=0),
                              np.cov(values[members].T) + 0.1 * np.eye(values.shape[1])))
    return motions


def predict_track(motion, means, covariance, dt):
    predicted, variance = motion.step(means, covariance, dt)
    # Reacquire a track from its diffuse training prior when the extrapolated
    # model leaves the measured coordinates far behind.
    lost = (np.max(np.abs(predicted), axis=-1) > 20.) | (np.trace(variance, axis1=-2, axis2=-1) > 1e6)
    predicted[lost] = motion.prior_mean
    variance[lost] = 4. * motion.prior_cov
    return predicted, variance


def beam_assign(values, ticks, dt, motions, noise_sd, *, beam_width=24, mean_dwell=30.):
    """Rank label hypotheses by predicted Gaussian innovation and selector persistence."""
    if len(values) != len(ticks) or not len(ticks) or np.any(np.diff(ticks) <= 0):
        raise ValueError("Observations require matching, strictly increasing tick indices")
    means = np.stack([motion.prior_mean for motion in motions])[None, ...]
    covariance = np.stack([motion.prior_cov for motion in motions])[None, ...]
    scores, last = np.zeros(1), np.zeros(1, dtype=int)
    parents, chosen, causal = [], [], np.empty(len(values), dtype=int)
    measurement = np.diag(noise_sd**2)
    identity = np.eye(values.shape[1])
    switch = 1. / mean_dwell
    transition = np.array([[1. - switch, switch], [switch, 1. - switch]])
    for i, (tick, observed) in enumerate(zip(ticks, values)):
        elapsed = int(tick - ticks[i - 1]) if i else 0
        for _ in range(elapsed):
            for k, motion in enumerate(motions):
                means[:, k], covariance[:, k] = predict_track(motion, means[:, k], covariance[:, k], dt)
        innovation = observed - means
        S = covariance + measurement
        solved = np.linalg.solve(S, innovation[..., None])[..., 0]
        evidence = -0.5 * (np.sum(innovation * solved, axis=-1) + np.linalg.slogdet(S)[1])
        prior = np.log(np.linalg.matrix_power(transition, elapsed))[last] if elapsed else np.log(0.5)
        ranking = (scores[:, None] + evidence + prior).reshape(-1)
        indices = np.argsort(-ranking, kind="stable")[:beam_width]
        source, target = np.divmod(indices, len(motions))
        scores = ranking[indices] - ranking[indices[0]]
        means, covariance = means[source].copy(), covariance[source].copy()
        rows = np.arange(len(indices))
        P = covariance[rows, target]
        gain = np.linalg.solve(S[source, target], P).swapaxes(-1, -2)
        means[rows, target] += (gain @ innovation[source, target, :, None])[..., 0]
        residual = identity - gain
        covariance[rows, target] = residual @ P @ residual.swapaxes(-1, -2) + gain @ measurement @ gain.swapaxes(-1, -2)
        parents.append(source)
        chosen.append(target)
        last = target
        causal[i] = target[0]
    path = np.empty(len(values), dtype=int)
    index = 0
    for i in range(len(values) - 1, -1, -1):
        path[i] = chosen[i][index]
        index = parents[i][index]
    return path, causal
