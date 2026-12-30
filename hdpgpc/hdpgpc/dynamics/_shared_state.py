"""One latent path common to all clusters: a switching linear dynamical system.

    x_1 ~ N(m, P),   x_t = A_k x_{t-1} + b_k + N(0, Gamma_k),   y_t ~ emission(x_t),   k = z_t.

Under the other clocks a state belongs to a cluster, so two clusters are never compared
on the same state and entering a cluster restarts from its prior. Here a label only
selects the dynamics that moved the path into its frame. The path carries over switches.

Labels and path factorize, q(z) q(x). Given q(z) and the other variational factors,
q(x) is a Gaussian smoother with label-averaged dynamics and optional gate potentials.
Given q(x), a frame scores every cluster by E log N(x_t; A_k x_{t-1} + b_k, Gamma_k),
which replaces the per-cluster latent scores in the messages and in the objective.

The clusters keep views of the path at their own frames, in the layout of the other
clocks, for the shared emission update, results and plots.

The optional background gate extends q(x) to q(x, r). Only the gate uses the
joint state. Regime dynamics and signal measurements use the x marginal.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

LOG2PI = float(np.log(2 * np.pi))


def enabled(owner):
    return getattr(owner, 'dynamics_clock', None) == 'shared-clock'


@dataclass(frozen=True)
class SharedPath:
    """Moments of q(x) for every frame, and of the state before the first one."""
    prior_mean: np.ndarray
    prior_covariance: np.ndarray
    means: np.ndarray                 # (frames, d)
    covariances: np.ndarray           # (frames, d, d)
    lag: np.ndarray                   # Cov(x_t, x_{t-1}); zero for the first frame
    filtered_means: np.ndarray        # given the frames up to t
    filtered_covariances: np.ndarray
    entropy: np.ndarray               # path entropy, centered on ungated drift entropy if applicable
    joint_means: np.ndarray | None = None  # optional [signal, gated drift] state
    joint_covariances: np.ndarray | None = None
    drift_log_density: float = 0.      # E log p(r|b) + ungated drift entropy

    def __deepcopy__(self, memo):
        return self  # never modified: proposals and clusters share it


def _array(value):
    return torch.as_tensor(value).detach().cpu().numpy().astype(np.float64)


def _dynamics(emission):
    A = _array(emission.A[-1])
    b = _array(emission.b[-1]).reshape(-1) if emission.constant_input else np.zeros(len(A))
    return A, b, _array(emission.Gamma[-1])


def _transpose(stack):
    return np.swapaxes(stack, -1, -2)


def _symmetric(stack):
    return .5 * (stack + _transpose(stack))


def close(previous, current, tolerance=1e-7):
    """The two moments consumed by the outgoing gate must both settle."""
    if current.joint_means is not None:
        return (np.allclose(previous.joint_means, current.joint_means, atol=tolerance, rtol=tolerance)
                and np.allclose(previous.joint_covariances, current.joint_covariances,
                                atol=tolerance, rtol=tolerance))
    return (np.allclose(previous.means, current.means, atol=tolerance, rtol=tolerance)
            and np.allclose(previous.covariances, current.covariances, atol=tolerance, rtol=tolerance))


def smooth(emissions, observations, weights, *, gate_potential=None, drift_gate=None):
    """Each record starts at the same prior. Gate potentials index outgoing edges."""
    layout = getattr(emissions[0], '_population', None)
    if layout is None:
        return _smooth(emissions, observations, weights, gate_potential=gate_potential, drift_gate=drift_gate)
    parts = []
    for person, s in zip(layout.patient_index, layout.slices):
        potential = None if gate_potential is None else tuple(v[s.start:s.stop - 1] for v in gate_potential)
        parts.append(_smooth(emissions, observations[s], weights[s], person=person, gate_potential=potential))
    joined = {n: np.concatenate([getattr(q, n) for q in parts]) for n in (
        'means', 'covariances', 'lag', 'filtered_means', 'filtered_covariances', 'entropy')}
    return SharedPath(parts[0].prior_mean, parts[0].prior_covariance, **joined)


def _smooth(emissions, observations, weights, *, person=None, gate_potential=None, drift_gate=None):
    """Exact q(x) for these label probabilities and current parameters.

    The joint precision of the path is block tridiagonal. Eliminating frames forwards
    and substituting backwards gives every marginal and lag-one covariance.
    """
    weights = _array(weights)
    reference = emissions[0]
    prior_mean = _array(reference.f_star_sm[0]).reshape(-1)
    prior_covariance = _array(reference.cov_f_sm[0])
    frames, size = len(weights), len(prior_mean)
    diagonal = np.zeros((frames, size, size))
    coupling = np.zeros((frames, size, size))   # block (t, t-1) of the precision
    information = np.zeros((frames, size))
    ahead = np.zeros((frames, size, size))      # what frame t+1 says about x_t
    ahead_information = np.zeros((frames, size))
    values = observations.T
    try:
        prior_precision = np.linalg.inv(prior_covariance)
        for k, emission in enumerate(emissions):
            w = weights[:, k]
            precision, encode = emission.fixed_observation_model._pass_factors(values, emission.Sigma[-1])
            diagonal += w[:, None, None] * _array(precision)
            information += w[:, None] * _array(encode(values)).T
            A, b, Gamma = _dynamics(emission)
            if person is not None and getattr(emission, '_local', None) is not None:
                D = emission._local['D'][person]
                A, b = A + D[:, :-1], b + D[:, -1]
            noise = _symmetric(np.linalg.inv(Gamma))
            moved, entering = noise @ A, w[1:, None]
            diagonal[1:] += entering[:, None] * noise
            coupling[1:] -= entering[:, None] * moved
            information[1:] += entering * (noise @ b)
            ahead[:-1] += entering[:, None] * (A.T @ moved)
            ahead_information[:-1] -= entering * (moved.T @ b)
        diagonal[0] += prior_precision
        information[0] += prior_precision @ prior_mean
        if drift_gate is not None:
            diagonal, coupling, information, ahead, ahead_information = drift_gate.extend(
                diagonal, coupling, information, ahead, ahead_information)
        if gate_potential is not None:
            # The outgoing switch is observed at t+1. Like the next dynamics
            # factor, include it in smoothing but exclude it from filtering at t.
            precision, linear = gate_potential
            ahead[:-1] += _array(precision)
            ahead_information[:-1] += _array(linear)
        diagonal = _symmetric(diagonal + ahead)
        information = information + ahead_information

        reduced, reduced_information = diagonal.copy(), information.copy()
        inverse = np.empty_like(diagonal)
        inverse[0] = np.linalg.inv(reduced[0])
        for t in range(1, frames):
            gain = coupling[t] @ inverse[t-1]
            reduced[t] -= gain @ coupling[t].T
            reduced_information[t] -= gain @ reduced_information[t-1]
            inverse[t] = np.linalg.inv(.5 * (reduced[t] + reduced[t].T))
        factor = np.linalg.cholesky(_symmetric(reduced))  # also checks that the precision is positive

        means = np.einsum('tij,tj->ti', inverse, reduced_information)
        covariances, lag = _symmetric(inverse), np.zeros_like(inverse)
        for t in range(frames - 2, -1, -1):
            gain = -inverse[t] @ coupling[t+1].T
            means[t] += gain @ means[t+1]
            lag[t+1] = covariances[t+1] @ gain.T
            covariances[t] += gain @ lag[t+1]
        filtered_covariances = np.linalg.inv(_symmetric(reduced - ahead))
    except np.linalg.LinAlgError as error:
        raise torch.linalg.LinAlgError(f'Shared latent path: {error}') from error
    filtered_means = np.einsum('tij,tj->ti', filtered_covariances, reduced_information - ahead_information)
    entropy = .5 * means.shape[1] * (1 + LOG2PI) - np.log(np.diagonal(factor, axis1=1, axis2=2)).sum(1)
    if not (np.isfinite(means).all() and np.isfinite(covariances).all()):
        raise FloatingPointError('Nonfinite shared latent path')
    covariances = _symmetric(covariances)
    if drift_gate is not None:
        # Only the signal block participates in the regime-specific LDS updates.
        return SharedPath(prior_mean, prior_covariance, means[:, :size], covariances[:, :size, :size],
                          lag[:, :size, :size], filtered_means[:, :size],
                          _symmetric(filtered_covariances[:, :size, :size]), entropy - drift_gate.entropy,
                          means, covariances, drift_gate.conditional_log_density(means, covariances, lag)
                          + drift_gate.entropy.sum())
    return SharedPath(prior_mean, prior_covariance, means, covariances, lag,
                      filtered_means, _symmetric(filtered_covariances), entropy)


def _expected_log_normal(residual, covariance, noise):
    """E log N(r; 0, noise) for residuals with these means and covariances."""
    precision = np.linalg.inv(noise)
    return -.5 * (len(noise) * LOG2PI + np.linalg.slogdet(noise)[1]
                  + np.einsum('ti,ij,tj->t', residual, precision, residual)
                  + np.einsum('ij,tji->t', precision, covariance))


def latent_scores(emission):
    """Expected transition score and entropy, with a prior at every record start."""
    path = emission._shared_path
    A, b, Gamma = _dynamics(emission)
    layout = getattr(emission, '_population', None)
    sections = (slice(0, len(path.means)),) if layout is None else layout.slices
    local = getattr(emission, '_local', None)
    scores = np.empty(len(path.means))
    for s in sections:
        start = slice(s.start, s.start + 1)
        prev, curr = slice(s.start, s.stop - 1), slice(s.start + 1, s.stop)
        scores[start] = _expected_log_normal(path.means[start] - path.prior_mean,
                                             path.covariances[start], path.prior_covariance)
        F, c = A, b
        if local is not None:
            D = local['D'][layout.person[s.start]]
            F, c = A + D[:, :-1], b + D[:, -1]
        crossed = F @ _transpose(path.lag[curr])
        scores[curr] = _expected_log_normal(
            path.means[curr] - path.means[prev] @ F.T - c,
            path.covariances[curr] - crossed - _transpose(crossed) + F @ path.covariances[prev] @ F.T, Gamma)
    return torch.as_tensor(scores + path.entropy)


def observation_scores(emission, observations):
    """Every frame's expected log likelihood; only a cluster's own emission can tell clusters apart."""
    path = emission._shared_path
    return emission.fixed_observation_model.expected_log_likelihood_batch(
        observations, torch.as_tensor(path.means)[..., None], torch.as_tensor(path.covariances),
        noise=emission.Sigma[-1])


def statistics(emission, first, stop, *, resp=None):
    """The regressions of _trajectory._retained_statistics, with x_{t-1} from the path.

    A frame that follows another cluster is a transition of the cluster it enters.
    """
    path, indexes = emission._shared_path, np.asarray(emission.indexes[first:stop], dtype=int)
    weights = (np.asarray(emission._retained_weights[first:stop]) if resp is None else _array(resp)[indexes])
    indexes, weights = indexes[weights > 0], weights[weights > 0]

    def moments(rows, w):
        return (torch.as_tensor(np.sqrt(w)[None] * path.means[rows].T),
                torch.as_tensor(np.einsum('t,tij->ij', w, path.covariances[rows])))

    transitions = observations = None
    layout = getattr(emission, '_population', None)
    moved = indexes > 0 if layout is None else ~np.isin(indexes, layout.starts)
    entering, w = indexes[moved], weights[moved]
    transition_roots, observation_roots = np.sqrt(w).tolist(), np.sqrt(weights).tolist()
    if len(entering):
        (y, yy), (x, xx) = moments(entering, w), moments(entering - 1, w)
        yx = torch.as_tensor(np.einsum('t,tij->ij', w, path.lag[entering]))
        q = getattr(emission, '_local', None)
        if q is not None:       # the population explains what is left of each person's deviation
            y, yy, yx = y.clone(), yy + torch.as_tensor(q['prior']), yx.clone()
            person = layout.person[entering]
            for p in np.unique(person):
                t, D = np.flatnonzero(person == p), torch.as_tensor(q['D'][p])
                M, c = D[:, :-1], D[:, -1:]
                y[:, t] -= M @ x[:, t] + c * torch.as_tensor(np.sqrt(w[t]))[None]
                blocks = (path.lag[entering[t]], path.covariances[entering[t] - 1])
                lag, before = (torch.as_tensor(np.einsum('t,tij->ij', w[t], v)) for v in blocks)
                yy = yy - M @ lag.T - lag @ M.T + M @ before @ M.T
                yx -= M @ before
        transitions = (float(w.sum()), y, x, yy, xx, yx)
    if len(indexes) and getattr(emission, 'observation_policy', None) is None:
        x, xx = moments(indexes, weights)
        positions = {index: position for position, index in enumerate(emission.indexes)}
        y = torch.cat([root * (emission.y_train[positions[index]].reshape(-1, 1) - emission.direct_observation_offset)
                       for index, root in zip(indexes, observation_roots)], 1)
        observations = (float(weights.sum()), y, x, y.new_zeros((len(y), len(y))), xx, y.new_zeros((len(y), len(x))))
    return transitions, observations, transition_roots, observation_roots


def _publish(state, path, resp):
    """Give every cluster the path, and its own frames in the native list layout."""
    column = lambda values, rows: [torch.as_tensor(values[t]).reshape(-1, 1) for t in rows]
    matrix = lambda values, rows: [torch.as_tensor(values[t]) for t in rows]
    for k, emission in enumerate(state.gpmodels[0]):
        rows = emission._active_weighted_indices(resp[:, k]).tolist()
        emission._shared_path = path
        emission.indexes, emission.N = rows, len(rows)
        emission._retained_weights = [float(resp[t, k]) for t in rows]
        emission.x_train = [state.x_train[t] for t in rows]
        emission.y_train = [state._split_merge_y[t, :, :1] for t in rows]
        emission.f_star = emission.f_star[:1] + column(path.filtered_means, rows)
        emission.f_star_sm = emission.f_star_sm[:1] + column(path.means, rows)
        emission.cov_f = emission.cov_f[:1] + matrix(path.filtered_covariances, rows)
        emission.cov_f_sm = emission.cov_f_sm[:1] + matrix(path.covariances, rows)


def fit(state, resp, *, initial, gate_potential=None):
    """Path, dynamics, shared emission, and the path again under the updated parameters.

    Starts from the parameters each cluster brings along, as the native batch pass does.
    """
    from . import _trajectory
    emissions, observations = state.gpmodels[0], state._split_merge_y[:, :, 0]
    for emission in emissions:
        if hasattr(state, '_population'):
            emission._population = state._population
        emission.reinit_LDS(save_last=False, warm_start=not initial)
        emission.reinit_GP(save_last=False)
    drift_gate = getattr(state, '_drift_gate', None)
    path = smooth(emissions, observations, resp, gate_potential=gate_potential, drift_gate=drift_gate)
    if hasattr(state, '_population') and state._population.options.baseline_scale:
        from ..population import _update_baselines
        _update_baselines(state, path)
        observations = state._split_merge_y[:, :, 0]
    _publish(state, path, resp)
    if getattr(state, '_personal_active', False):
        from ._population import fit_local
        fit_local(state, emissions, _array(resp))
    for k, emission in enumerate(emissions):
        for _ in emission.indexes:
            _trajectory.hold_lds_params(emission)  # one parameter slot per frame, as the native pass keeps
        _trajectory.bayesian_batch_params(emission, resp[:, k])
    state.update_shared_observation(resp)
    _publish(state, smooth(emissions, observations, resp, gate_potential=gate_potential, drift_gate=drift_gate), resp)
