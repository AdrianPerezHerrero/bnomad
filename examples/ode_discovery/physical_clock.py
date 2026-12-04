"""Fixed-coordinate BNOMAD fits and conditional physical-clock moments."""

from copy import copy
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm, logm
from sklearn.gaussian_process.kernels import RBF
import torch

from hdpgpc import HDPGPC
from hdpgpc.config import (
    AlignmentConfig, DynamicsConfig, GPEmissionConfig, HDPConfig, HDPGPCConfig,
    InferenceConfig, NumericalConfig, with_fixed_observation_model,
)
from hdpgpc.dynamics import _clock
from hdpgpc.emissions import AffineGaussianObservation


def fixed_decoder_config(noise_sd, seed, cap, clock):
    grid = np.arange(len(noise_sd), dtype=float)[:, None]
    identity = np.eye(len(grid))
    decoder = AffineGaussianObservation(identity, np.diag(noise_sd**2), grid,
                                        np.zeros(len(grid)), identity)
    config = HDPGPCConfig(
        x_basis=grid,
        verbose=False,
        emission=GPEmissionConfig(kernels=[RBF()], fit_gp=False),
        dynamics=DynamicsConfig(clock=clock, constant_input=True, annealing=False,
                                ini_gamma=0.003, lds_update="conjugate_batch"),
        hdp=HDPConfig(M=1, max_models=cap),
        alignment=AlignmentConfig(policy="none"),
        inference=InferenceConfig(schedule="offline", it_limit=3, n_explore_steps=2,
                                  offline_strategy="split_merge", split_merge_refine_steps=2),
        numerics=NumericalConfig(seed=seed, dtype="float64", num_threads=1),
    )
    return with_fixed_observation_model(config, decoder)


def fit_bnomad(values, noise_sd, seed, *, cap=1, clock="physical-clock"):
    """Fit one 2D state per component through the public offline API."""
    config = fixed_decoder_config(noise_sd, seed, cap, clock)
    model = HDPGPC(config)
    with torch.no_grad():
        model.fit(values[..., None], grid=config.observation.fixed_grid)
    if cap == 1 and model.n_clusters_ != 1:
        raise RuntimeError("One-component control returned multiple components")
    for component in model.cluster_ids_:
        emission = component_emission(model, component)
        fitted = emission.fixed_observation_model
        identity = np.eye(values.shape[1])
        np.testing.assert_allclose(fitted.C, identity)
        np.testing.assert_allclose(fitted.offset, 0)
        if emission.A[-1].shape != identity.shape:
            raise RuntimeError("BNOMAD fit did not retain a coupled state space")
    return model


def component_emission(model, component):
    component = int(component)
    if model._backend.model_type[component] != "dynamic":
        raise ValueError("ODE extraction requires dynamic states")
    return model._backend.gpmodels[0][component]


def as_array(value):
    return value.detach().cpu().numpy().copy()


def final_parameters(emission):
    return as_array(emission.A[-1]), as_array(emission.b[-1]).ravel(), as_array(emission.Gamma[-1])


def regular_step(times):
    steps = np.diff(times)
    if not len(steps) or not np.isfinite(times).all() or steps[0] <= 0:
        raise ValueError("A finite regular physical clock with two or more ticks is required")
    if not np.allclose(steps, steps[0], rtol=1e-9, atol=1e-12):
        raise ValueError("Irregular sampling is unsupported")
    return float(steps[0])


def gaussian_sample(covariance, rng, size):
    matrix = (covariance + covariance.T) * 0.5
    eigenvalues, directions = np.linalg.eigh(matrix)
    if np.min(eigenvalues) < -1e-10:
        raise ValueError("Covariance is not positive semidefinite")
    factor = directions * np.sqrt(np.maximum(eigenvalues, 0))
    return rng.standard_normal((size, len(matrix))) @ factor.T


@dataclass(frozen=True)
class ClockPosterior:
    mean: np.ndarray
    covariance: np.ndarray
    gain: np.ndarray
    reverse_covariance: np.ndarray
    observed: np.ndarray
    observation_weight: np.ndarray
    historical_a: np.ndarray
    historical_b: np.ndarray
    historical_q: np.ndarray

    def finite_difference(self, times):
        """Report moments of (state at the left tick, one-tick secant)."""
        dt = regular_step(times)
        if len(times) != len(self.mean):
            raise ValueError("Time grid and clock history have different lengths")
        lag = self.covariance[1:] @ self.gain.transpose(0, 2, 1)
        derivative_cov = (self.covariance[:-1] + self.covariance[1:]
                          - lag - lag.transpose(0, 2, 1)) / dt**2
        return {
            "state_mean": self.mean[:-1],
            "state_covariance": self.covariance[:-1],
            "lag_covariance_next_current": lag,
            "derivative_mean": np.diff(self.mean, axis=0) / dt,
            "derivative_covariance": (derivative_cov + derivative_cov.transpose(0, 2, 1)) / 2,
            "state_derivative_covariance": (lag.transpose(0, 2, 1) - self.covariance[:-1]) / dt,
            "interval_start": times[:-1],
            "interval_end": times[1:],
            "both_observed": self.observed[:-1] & self.observed[1:],
        }

    def sample_paths(self, rng, size):
        """Draw coherent trajectories by simulating backward through the smoother."""
        paths = np.empty((size, *self.mean.shape))
        paths[:, -1] = self.mean[-1] + gaussian_sample(self.covariance[-1], rng, size)
        for tick in range(len(self.mean) - 2, -1, -1):
            innovation = gaussian_sample(self.reverse_covariance[tick], rng, size)
            paths[:, tick] = (self.mean[tick] + (paths[:, tick + 1] - self.mean[tick + 1])
                              @ self.gain[tick].T + innovation)
        return paths


def extract_posterior(emission):
    state = getattr(emission, "_sampling_trajectory", None)
    if not _clock.enabled(emission) or state is None or len(state.means) < 2:
        raise ValueError("Saved coupled physical-clock histories require at least two ticks")
    # Use the same regularized factorization as the fitted smoother without
    # sharing its RTS or identity-matrix caches.
    proxy = copy(emission)
    proxy._eye_cache = {}
    gains, reverse = zip(*(_clock._rts_terms(proxy, state, t) for t in range(1, len(state.means))))
    weights = np.zeros(len(state.means))
    for tick, (_, _, weight) in state.observations.items():
        weights[tick] = weight
    return ClockPosterior(
        np.stack([as_array(v).ravel() for v in state.means]),
        np.stack([as_array(v) for v in state.covariances]),
        np.stack([as_array(v) for v in gains]),
        np.stack([as_array(v) for v in reverse]),
        weights > 0, weights,
        np.stack([as_array(v) for v in state.matrices]),
        (np.stack([as_array(v).ravel() for v in state.offsets]) if state.offsets
         else np.zeros((len(weights), len(state.prior_mean)))),
        np.stack([as_array(v) for v in state.noises]),
    )


def generator(A, b, dt):
    """Return the real principal affine generator when numerically admissible."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    dimension = len(b)
    if A.shape != (dimension, dimension) or not np.isfinite(A).all() or not np.isfinite(b).all():
        raise ValueError("A and b must be finite with compatible shapes")
    matrix = np.eye(dimension + 1)
    matrix[:-1, :-1], matrix[:-1, -1] = A, b
    eigenvalues = np.linalg.eigvals(A)
    singular = np.linalg.svd(A, compute_uv=False)
    diagnostics = {
        "eigenvalues": [[float(v.real), float(v.imag)] for v in eigenvalues],
        "min_singular_value": float(singular[-1]),
        "condition": float(singular[0] / singular[-1]) if singular[-1] else None,
        "near_branch_cut": bool(np.any(np.abs(np.angle(eigenvalues)) > 0.9 * np.pi)),
        "stable_discrete": bool(np.all(np.abs(eigenvalues) < 1)),
        "valid": False,
    }
    if singular[-1] <= 1e-12 * max(singular[0], 1):
        diagnostics["reason"] = "singular or ill-conditioned transition"
        return None, None, diagnostics
    log_matrix, _ = logm(matrix, disp=False)
    diagnostics.update(
        imaginary_norm=float(np.linalg.norm(log_matrix.imag)),
        bottom_row_error=float(np.linalg.norm(log_matrix[-1])),
        round_trip=float(np.linalg.norm(expm(log_matrix.real) - matrix) / np.linalg.norm(matrix)),
    )
    if (diagnostics["imaginary_norm"] > 1e-8 or diagnostics["bottom_row_error"] > 1e-8
            or diagnostics["round_trip"] > 1e-7 or not np.isfinite(log_matrix).all()):
        diagnostics["reason"] = "principal logarithm failed real affine round-trip checks"
        return None, None, diagnostics
    diagnostics["valid"] = True
    F, g = log_matrix[:-1, :-1].real / dt, log_matrix[:-1, -1].real / dt
    return F, g, diagnostics
