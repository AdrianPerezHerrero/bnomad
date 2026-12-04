"""Known-count particle data association with Gaussian conditional track states."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from dynamics_assignment import learn_motions, predict_track
from linear_pilots import oracle_lds


@dataclass(frozen=True)
class AffineTrack:
    A: np.ndarray
    b: np.ndarray
    Q: np.ndarray
    prior_mean: np.ndarray
    prior_cov: np.ndarray

    def step(self, means, covariance, _):
        return means @ self.A.T + self.b, self.A @ covariance @ self.A.T + self.Q


def learn_affine(values, labels, noise_sd):
    models = []
    for source in (0, 1):
        members = labels == source
        retained = values[members]
        adjacent = members[:-1] & members[1:]
        if adjacent.sum() < values.shape[1] + 1:
            raise ValueError("too few adjacent points for the inferred source's affine fit")
        # The existing masked linear-Gaussian EM estimator sees inferred masks here.
        A, b, Q = oracle_lds(values, members, noise_sd, iterations=8)
        models.append(AffineTrack(A, b, Q, retained.mean(axis=0),
                                  np.cov(retained.T) + 0.1 * np.eye(values.shape[1])))
    return models


@dataclass(frozen=True)
class Association:
    offline: np.ndarray
    causal: np.ndarray
    average_log_density: float
    resampling_fraction: float
    final_ancestry_fraction: float


def systematic_resample(weights, rng):
    cdf = np.cumsum(weights)
    cdf[-1] = 1.
    positions = (rng.random() + np.arange(len(weights))) / len(weights)
    return np.searchsorted(cdf, positions, side="right")


def particle_assign(values, ticks, dt, tracks, noise_sd, rng, *, particles=128, mean_dwell=30.):
    """Integrate track states analytically for affine models, using EKF for cubic models."""
    if len(tracks) != 2 or particles < 2 or len(values) != len(ticks) or not len(ticks):
        raise ValueError("Expected two tracks, at least two particles, and matched observed ticks")
    if np.any(np.diff(ticks) <= 0) or np.any(noise_sd <= 0):
        raise ValueError("Physical tick indices must increase and observation noise must be positive")
    means = np.repeat(np.stack([track.prior_mean for track in tracks])[None], particles, axis=0)
    P = np.repeat(np.stack([track.prior_cov for track in tracks])[None], particles, axis=0)
    identity = np.eye(values.shape[1])
    measurement = np.diag(noise_sd**2)
    log_uniform = -np.log(particles)
    log_weight = np.full(particles, log_uniform)
    log_joint = np.zeros(particles)
    parents = np.empty((len(values), particles), dtype=int)
    labels = np.empty_like(parents)
    causal = np.empty(len(values), dtype=int)
    log_likelihood = 0.
    resamples = 0
    switch = 1. / mean_dwell
    transition = np.array([[1. - switch, switch], [switch, 1. - switch]])
    population = np.arange(particles)
    for i, (tick, measurement_value) in enumerate(zip(ticks, values)):
        elapsed = int(tick - ticks[i - 1]) if i else 0
        for _ in range(elapsed):
            for k, track in enumerate(tracks):
                means[:, k], P[:, k] = predict_track(track, means[:, k], P[:, k], dt)
        residual = measurement_value - means
        S = P + measurement
        innovation = np.linalg.solve(S, residual[..., None])[..., 0]
        log_emission = -0.5 * (np.sum(residual * innovation, axis=-1) + np.linalg.slogdet(S)[1]
                               + values.shape[1] * np.log(2 * np.pi))
        prior = np.log(np.linalg.matrix_power(transition, elapsed))[labels[i - 1]] if i else np.log(0.5)
        branches = prior + log_emission
        evidence = logsumexp(branches, axis=1)
        updated = log_weight + evidence
        normalizer = logsumexp(updated)
        log_likelihood += normalizer
        log_weight = updated - normalizer
        weight = np.exp(log_weight)
        if 1. / (weight @ weight) < particles / 2.:
            ancestors = systematic_resample(weight, rng)
            log_weight.fill(log_uniform)
            resamples += 1
        else:
            ancestors = population
        # After weighting ancestors by their predictive density, draw a label
        # from its exact conditional distribution given the new observation.
        probability_zero = np.exp(branches[ancestors, 0] - evidence[ancestors])
        target = (rng.random(particles) >= probability_zero).astype(int)
        log_joint = log_joint[ancestors] + branches[ancestors, target]
        means, P = means[ancestors].copy(), P[ancestors].copy()
        covariance = P[population, target]
        gain = np.linalg.solve(S[ancestors, target], covariance).swapaxes(-1, -2)
        means[population, target] += (gain @ residual[ancestors, target, :, None])[..., 0]
        correction = identity - gain
        P[population, target] = (correction @ covariance @ correction.swapaxes(-1, -2)
                                 + gain @ measurement @ gain.swapaxes(-1, -2))
        labels[i], parents[i] = target, ancestors
        causal[i] = int(np.exp(log_weight[target == 1]).sum() > 0.5)
    offline = np.empty(len(values), dtype=int)
    best = np.argmax(log_joint)
    surviving = population
    for i in range(len(values) - 1, -1, -1):
        offline[i] = labels[i, best]
        best = parents[i, best]
        surviving = np.unique(parents[i, surviving])
    return Association(offline, causal, float(log_likelihood / len(values)), resamples / len(values),
                       len(surviving) / particles)


def fit_particle_tracker(values, ticks, dt, noise_sd, initial, dynamics, seed, *, particles=128):
    """Fit using only observed training positions. Select refits by validation density."""
    rngs = np.random.SeedSequence([seed, 177]).spawn(3)

    def decode(split, models):
        rng = np.random.default_rng(rngs[("train", "validation", "test").index(split)])
        return particle_assign(values[split], ticks[split], dt, models, noise_sd, rng, particles=particles)

    best = None
    labels = initial
    log = []
    for index in range(3):
        try:
            if dynamics == "affine":
                models = learn_affine(values["train"], labels, noise_sd)
            else:
                models = learn_motions(values["train"], labels, dt)
        except (ValueError, np.linalg.LinAlgError) as error:
            log.append({"refit": index, "status": str(error)})
            break
        predicted = {split: decode(split, models) for split in ("train", "validation")}
        loss = predicted["validation"].average_log_density
        occupied = all(len(np.unique(result.offline)) == 2 for result in predicted.values())
        log.append({"refit": index, "validation_log_density": loss, "two_tracks_occupied": occupied})
        if occupied and (best is None or loss > best[0]):
            best = (loss, models, predicted, index)
        if not occupied or np.array_equal(predicted["train"].offline, labels):
            break
        labels = predicted["train"].offline
    if best is None:
        raise ValueError(f"No particle fit retained two sources. Refit diagnostics: {log}")
    _, models, decoded, refit = best
    decoded["test"] = decode("test", models)
    return models, decoded, {"selected_refit": refit, "candidates": log}
