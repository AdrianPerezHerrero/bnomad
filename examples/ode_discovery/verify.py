"""P0 numerical gates used by the ODE discovery runner."""

import numpy as np
from scipy.linalg import expm
import torch

from hdpgpc.dynamics import _clock
from gp_reconstruction import rbf, rbf_gradient, temporal_mixed_derivative, temporal_operator
from linear_pilots import AFFINE, filter_smooth
from physical_clock import extract_posterior, fixed_decoder_config, generator


def verify_generator():
    dt = 0.05
    systems = (AFFINE, (np.zeros((2, 2)), [0.1, 0.2]), (np.array([[-0.7, 4], [0, -1]]), [0.3, -0.1]))
    errors = []
    for F, g in systems:
        augmented = np.zeros((3, 3))
        augmented[:2, :2], augmented[:2, 2] = F, g
        M = expm(augmented * dt)
        recovered_f, recovered_g, info = generator(M[:2, :2], M[:2, 2], dt)
        assert info["valid"]
        errors.append(float(np.linalg.norm(recovered_f - F) + np.linalg.norm(recovered_g - g)))
    assert max(errors) < 1e-7
    for A in (np.diag([1., 0.]), np.diag([1., -0.8]), np.diag([1., 1e-14])):
        assert not generator(A, np.zeros(2), dt)[2]["valid"]
    fast = np.array([[0, -1.2], [1.2, 0]]) * (np.pi / dt)
    alias, _, info = generator(expm(fast * dt), np.zeros(2), dt)
    assert info["valid"] and info["round_trip"] < 1e-7 and np.linalg.norm(alias - fast) > np.pi / dt
    near_cut = expm(np.array([[0, -0.97], [0.97, 0]]) * np.pi)
    assert generator(near_cut, np.zeros(2), dt)[2]["near_branch_cut"]
    return {"max_generator_absolute_error": max(errors), "aliasing_control": True}


def verify_joint_moments():
    A = np.array([[0.88, 0.12], [-0.15, 0.81]])
    b, Q, R = np.array([0.17, -0.1]), np.eye(2) * 0.13, np.eye(2) * 0.07
    mean, cov = np.array([-0.5, 0.6]), np.array([[0.7, 0.1], [0.1, 0.9]])
    rng = np.random.default_rng(13)
    values = rng.normal(size=(6, 2))
    mask = np.array([True, False, True, False, False, True])
    f, p, fp, pp, *_ = filter_smooth(values, mask, A, b, Q, R, mean, cov)
    emission = fixed_decoder_config(np.sqrt(np.diag(R)), 11, 1, "physical-clock").build_model().gpmodels[0][0]
    tensor = torch.as_tensor
    state = _clock.SamplingTrajectory(tensor(mean[:, None]), tensor(cov))
    state.filtered_means = [tensor(x[:, None]) for x in f]
    state.predicted_means = [tensor(x[:, None]) for x in fp]
    state.filtered_covariances, state.predicted_covariances = list(map(tensor, p)), list(map(tensor, pp))
    state.matrices, state.noises, state.offsets = [[tensor(x)] * len(values) for x in (A, Q, b[:, None])]
    state.observations = {t: (emission.direct_observation_grid, tensor(values[t, :, None]), 1.)
                          for t in np.flatnonzero(mask)}
    emission._sampling_trajectory = state
    _clock.smooth(emission)
    original_mean_ids = [id(x) for x in state.means]
    posterior = extract_posterior(emission)
    assert original_mean_ids == [id(x) for x in state.means]

    full_mean = np.empty_like(values)
    covariance = np.zeros((len(values), len(values), 2, 2))
    full_mean[0], covariance[0, 0] = mean, cov
    for t in range(1, len(values)):
        full_mean[t] = A @ full_mean[t - 1] + b
        for s in range(t):
            covariance[t, s] = A @ covariance[t - 1, s]
            covariance[s, t] = covariance[t, s].T
        covariance[t, t] = A @ covariance[t - 1, t - 1] @ A.T + Q
    full_cov = covariance.transpose(0, 2, 1, 3).reshape(12, 12)
    observation = np.flatnonzero(mask.repeat(2))
    conditioning = full_cov[np.ix_(observation, observation)] + np.kron(np.eye(mask.sum()), R)
    cross = full_cov[:, observation]
    dense_mean = full_mean.ravel() + cross @ np.linalg.solve(conditioning, (values - full_mean)[mask].ravel())
    dense_cov = full_cov - cross @ np.linalg.solve(conditioning, cross.T)
    times = np.arange(len(values)) * 0.2
    finite = posterior.finite_difference(times)
    derivative = np.diff(np.eye(len(values)), axis=0)
    derivative = np.kron(derivative, np.eye(2)) / 0.2
    diff_cov = derivative @ dense_cov @ derivative.T
    state_diff = dense_cov @ derivative.T
    diag_blocks = lambda x: np.stack([x[i:i + 2, i:i + 2] for i in range(0, 10, 2)])
    errors = [np.max(np.abs(posterior.mean.ravel() - dense_mean)),
              np.max(np.abs(finite["derivative_mean"].ravel() - derivative @ dense_mean)),
              np.max(np.abs(finite["derivative_covariance"] - diag_blocks(diff_cov))),
              np.max(np.abs(finite["state_derivative_covariance"] - diag_blocks(state_diff)))]
    assert max(errors) < 1e-7
    draws = posterior.sample_paths(rng, 25000).reshape(-1, 12)
    draw_error = np.linalg.norm(np.cov(draws, rowvar=False) - dense_cov) / np.linalg.norm(dense_cov)
    assert draw_error < 0.04
    return {"max_joint_absolute_error": float(max(errors)), "sampled_covariance_relative_error": float(draw_error)}


def verify_gp():
    times = np.linspace(-1, 1, 30)
    length = 0.41
    step = 1e-5
    points = times[:, None]
    K = rbf(points, points, length)
    D = rbf_gradient(points, points, length)[..., 0]
    numeric = (rbf(points + step, points, length) - rbf(points - step, points, length)) / (2 * step)
    mixed = temporal_mixed_derivative(times, times, length)
    numeric_mixed = (rbf_gradient(points, points + step, length) - rbf_gradient(points, points - step, length)) / (2 * step)
    errors = [np.max(np.abs(D - numeric)), np.max(np.abs(mixed - numeric_mixed[..., 0]))]
    points_2d = np.column_stack((times, np.sin(times)))
    length_2d = np.array([0.35, 1.7])
    gradient = rbf_gradient(points_2d, points_2d, length_2d)
    for col, delta in enumerate(np.eye(2) * step):
        numeric = (rbf(points_2d + delta, points_2d, length_2d)
                   - rbf(points_2d - delta, points_2d, length_2d)) / (2 * step)
        errors.append(np.max(np.abs(gradient[..., col] - numeric)))
    eigenvalue = np.linalg.eigvalsh(np.block([[K, D.T], [D, mixed]])).min()
    _, op, *_ = temporal_operator(times, length, 1e-6)
    sine_error = np.linalg.norm((op @ np.sin(times) - np.cos(times))[2:-2]) / np.linalg.norm(np.cos(times)[2:-2])
    assert max(errors) < 1e-4 and eigenvalue > -1e-10 and sine_error < 0.01
    return {"max_kernel_derivative_error": float(max(errors)), "sinusoid_derivative_error": float(sine_error)}


def analytical_checks():
    return {**verify_generator(), **verify_joint_moments(), **verify_gp()}
