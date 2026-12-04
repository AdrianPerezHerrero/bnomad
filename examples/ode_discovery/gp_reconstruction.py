"""Temporal RBF conditioning, its analytical derivative, and a state-space GP."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.signal import savgol_filter
from scipy.spatial.distance import cdist


def load_ode(path):
    """Load a fitted field export as a SciPy-compatible RHS in physical units."""
    with np.load(path) as export:
        field = VectorFieldGP(export["centres"], export["weights"], export["offset"],
                              export["length"], float(export["ridge"]))
        mean, scale = export["coordinate_mean"], export["coordinate_scale"]

    def rhs(_, state):
        return field.predict((state - mean) / scale)[0] * scale

    return rhs


def rbf(query, centres, length):
    return np.exp(-0.5 * cdist(query / length, centres / length, "sqeuclidean"))


def rbf_gradient(query, centres, length):
    difference = query[:, None, :] - centres[None, :, :]
    return -difference * rbf(query, centres, length)[..., None] / np.square(length)


def field_covariance(query, centres, length, kernel):
    if kernel == "rbf":
        return rbf(query, centres, length)
    distance_squared = cdist(query / length, centres / length, "sqeuclidean")
    if kernel == "matern32":
        distance = np.sqrt(3 * distance_squared)
        return (1 + distance) * np.exp(-distance)
    if kernel == "matern52":
        distance = np.sqrt(5 * distance_squared)
        return (1 + distance + distance**2 / 3) * np.exp(-distance)
    if kernel == "rq":
        return 1 / (1 + distance_squared / 2)
    raise ValueError(f"Unknown field kernel {kernel}")


def field_covariance_gradient(query, centres, length, kernel):
    if kernel == "rbf":
        return rbf_gradient(query, centres, length)
    difference = query[:, None, :] - centres[None, :, :]
    distance_squared = np.sum((difference / length)**2, axis=-1)
    if kernel == "matern32":
        factor = 3 * np.exp(-np.sqrt(3 * distance_squared))
    elif kernel == "matern52":
        distance = np.sqrt(5 * distance_squared)
        factor = 5 / 3 * (1 + distance) * np.exp(-distance)
    elif kernel == "rq":
        factor = (1 + distance_squared / 2)**-2
    else:
        raise ValueError(f"Unknown field kernel {kernel}")
    return -difference * factor[..., None] / np.square(length)


def temporal_mixed_derivative(times, other_times, length):
    difference = times[:, None] - other_times[None, :]
    return (length**-2 - difference**2 * length**-4) * rbf(
        times[:, None], other_times[:, None], length,
    )


def temporal_operator(times, length, observation_variance, *, query=None):
    """Linear maps from observations to conditional state and derivative moments."""
    coordinates = times[:, None]
    target = coordinates if query is None else query[:, None]
    cov = rbf(coordinates, coordinates, length)
    K = cov if query is None else rbf(target, coordinates, length)
    D = rbf_gradient(target, coordinates, length)[..., 0]
    factor = cho_factor(cov + observation_variance * np.eye(len(times)), lower=True)
    state = cho_solve(factor, K.T).T
    derivative = cho_solve(factor, D.T).T
    state_var = 1 - np.einsum("ij,ij->i", state, K)
    derivative_var = length**-2 - np.einsum("ij,ij->i", derivative, D)
    cross = -np.einsum("ij,ij->i", state, D)
    return state, derivative, np.maximum(state_var, 0), np.maximum(derivative_var, 0), cross


def direct_temporal(times, values, length, noise_sd):
    states, derivatives = np.empty_like(values), np.empty_like(values)
    for channel, noise in enumerate(noise_sd):
        state, derivative, _, _, _ = temporal_operator(times, length, noise**2)
        states[:, channel] = state @ values[:, channel]
        derivatives[:, channel] = derivative @ values[:, channel]
    return states, derivatives


def space_filling(states, count):
    selected = np.empty(min(count, len(states)), dtype=int)
    selected[0] = np.argmin(np.linalg.norm(states - states.mean(axis=0), axis=1))
    nearest = np.full(len(states), np.inf)
    for i in range(1, len(selected)):
        distance = np.sum((states - states[selected[i - 1]])**2, axis=1)
        nearest = np.minimum(nearest, distance)
        nearest[selected[i - 1]] = -np.inf
        selected[i] = np.argmax(nearest)
    return selected


@dataclass(frozen=True)
class VectorFieldGP:
    centres: np.ndarray
    weights: np.ndarray
    offset: np.ndarray
    length: np.ndarray
    ridge: float
    kernel: str = "rbf"

    @classmethod
    def fit(cls, states, derivatives, length, ridge, indices=None, *, kernel="rbf", mean="empirical"):
        if mean not in ("empirical", "zero"):
            raise ValueError(f"Unknown field prior mean {mean}")
        if indices is None:
            indices = space_filling(states, 150)
        centres, targets = states[indices], derivatives[indices]
        K = field_covariance(centres, centres, length, kernel)
        factor = cho_factor(K + ridge * np.eye(len(K)), lower=True)
        offset = targets.mean(axis=0) if mean == "empirical" else np.zeros(targets.shape[1])
        return cls(centres, cho_solve(factor, targets - offset), offset, np.asarray(length), ridge, kernel)

    def predict(self, states):
        return self.offset + field_covariance(np.atleast_2d(states), self.centres, self.length, self.kernel) @ self.weights

    def jacobian(self, states):
        gradient = field_covariance_gradient(np.atleast_2d(states), self.centres, self.length, self.kernel)
        return np.einsum("nkj,ki->nij", gradient, self.weights)


def rollout(predict, initial, times):
    """Integrate a learned field with fixed-step RK4 on the evaluation grid."""
    states = np.empty((len(times), len(initial)))
    states[0] = initial
    for n, dt in enumerate(np.diff(times)):
        x = states[n]
        k1 = predict(x)[0]
        k2 = predict(x + dt * k1 / 2)[0]
        k3 = predict(x + dt * k2 / 2)[0]
        k4 = predict(x + dt * k3)[0]
        states[n + 1] = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.isfinite(states[n + 1]).all() or np.max(np.abs(states[n + 1])) > 100:
            states[n + 1:] = np.nan
            break
    return states


def affine_discrete(values):
    design = np.column_stack((values[:-1], np.ones(len(values) - 1)))
    parameters = np.linalg.lstsq(design, values[1:], rcond=None)[0]
    return parameters[:-1].T, parameters[-1]


def local_affine_maps(states, assignment, radius=0.5):
    """Weighted fits on genuinely consecutive observations inside each neighborhood."""
    maps, diagnostics = [], {}
    for label in np.unique(assignment):
        subset = states[assignment == label]
        # Pick the measured point minimizing the sum of distances to the component.
        medoid = subset[np.argmin(cdist(subset, subset).sum(axis=1))]
        distance = np.linalg.norm(states - medoid, axis=1)
        pairs = (assignment[:-1] == label) & (distance[:-1] <= radius) & (distance[1:] <= radius)
        indices = np.flatnonzero(pairs)
        row = {"pairs": len(indices), "centre": medoid.tolist(),
               "visits": int(1 + np.sum(np.diff(indices) > 1)) if len(indices) else 0}
        diagnostics[int(label)] = row
        if len(indices) < 25:
            row["excluded"] = "fewer than 25 local consecutive pairs"
            continue
        weight = np.exp(-0.25 * (distance[indices] / radius)**2)[:, None]
        design = np.column_stack((states[indices] - medoid, np.ones(len(indices)))) * weight
        target = (states[indices + 1] - medoid) * weight
        rank, condition = np.linalg.matrix_rank(design), np.linalg.cond(design)
        row.update(rank=int(rank), condition=float(condition) if np.isfinite(condition) else None)
        if rank != design.shape[1] or condition >= 1e3:
            row["excluded"] = "poorly conditioned weighted affine design"
            continue
        parameters = np.linalg.lstsq(design, target, rcond=None)[0]
        maps.append((int(label), medoid, parameters[:-1].T, parameters[-1]))
    return maps, diagnostics


def validation_score(predict, validation, times, mask=None):
    if validation.ndim == 3:
        return float(np.mean([validation_score(predict, record, times, mask) for record in validation]))
    forecast = rollout(predict, validation[0], times)
    if not np.isfinite(forecast).all():
        return np.inf
    residual = forecast[1:] - validation[1:]
    if mask is not None:
        residual = residual[mask[1:]]
    return float(np.mean(residual**2)) if residual.size else np.inf


def choose_field(candidates, validation, times, *, validation_mask=None, prediction_map=None):
    """Use the same validation-only RBF search across dense-label methods."""
    dimension = validation.shape[-1]
    lengths = tuple(np.full(dimension, scale) for scale in (0.5, 1., 2.))
    if dimension == 2:
        lengths += (np.array([0.7, 1.4]), np.array([1.4, 0.7]))
    ridges = (1e-3, 1e-2)
    best_score = np.inf
    best = None
    for setting, states, derivatives in candidates:
        indices = space_filling(states, 150)
        for length, ridge in product(lengths, ridges):
            field = VectorFieldGP.fit(states, derivatives, length, ridge, indices)
            predict = field.predict if prediction_map is None else prediction_map(field)
            score = validation_score(predict, validation, times, validation_mask)
            if score < best_score:
                best_score = score
                best = (field, setting, score)
    if best is None:
        raise RuntimeError("Every GP candidate failed validation")
    return best


def reconstruction(times, noisy_training, noise_sd, clock, validation, validation_times):
    dt = times[1] - times[0]
    sg = ((window, savgol_filter(noisy_training, window, 3, axis=0),
           savgol_filter(noisy_training, window, 3, deriv=1, delta=dt, axis=0))
          for window in (9, 15, 21))
    temporal_lengths = (0.30, 0.50, 0.75, 1.00)
    direct = ((length, *direct_temporal(times, noisy_training, length, noise_sd))
              for length in temporal_lengths)
    posterior_fd = [(None, (clock.mean[:-1] + clock.mean[1:]) / 2, np.diff(clock.mean, axis=0) / dt)]
    projection_variance = 1e-4
    operators = {length: temporal_operator(times, length, projection_variance) for length in temporal_lengths}
    projected = ((length, operators[length][0] @ clock.mean, operators[length][1] @ clock.mean)
                 for length in temporal_lengths)
    candidates = {"savgol_gp": sg, "direct_temporal_gp": direct,
                  "bnomad_secant_gp": posterior_fd, "bnomad_temporal_gp": projected}
    results = {method: choose_field(options, validation, validation_times)
               for method, options in candidates.items()}
    length = results["bnomad_temporal_gp"][1]
    return results, operators[length]
