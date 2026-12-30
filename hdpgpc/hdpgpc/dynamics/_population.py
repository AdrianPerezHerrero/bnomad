"""Grouped affine regression adapted from the shared_states own_dynamics experiment.

Integrate the patient blocks by Schur complement. Use the resulting point
deviations to condition the native population transition update.
"""

import numpy as np
import torch


def _penalty(options, tau):
    centers = (options.operator_precision, options.offset_precision)
    start = int(options.local_dynamics == 'offset')
    return .5 * sum((np.log(t / center) / 1.5)**2 for t, center in zip(tau[start:], centers[start:]))


def person_moments(emission, weights):
    """Weighted E[z z'], E[x_t z'] and E[x_t x_t'] of each person, z = [x_{t-1}, 1], recording starts excluded."""
    path, w = emission._shared_path, np.asarray(weights, float).copy()
    layout = emission._population
    # The native M-step trims a negligible tail of soft responsibilities.
    # Both blocks of the joint solve must use exactly the retained rows.
    retained = np.zeros(len(w), dtype=bool)
    retained[emission.indexes] = True
    w[~retained] = 0.
    w[layout.starts] = 0.
    person, d, n = layout.person, path.means.shape[1], len(layout.patients)
    S, Q, Y = np.zeros((n, d + 1, d + 1)), np.zeros((n, d, d + 1)), np.zeros((n, d, d))
    for p in np.unique(person[w > 0]):
        t = np.flatnonzero((person == p) & (w > 0))
        z, y, v = np.c_[path.means[t - 1], np.ones(len(t))], path.means[t], w[t]
        S[p], Q[p], Y[p] = (z.T * v) @ z, (y.T * v) @ z, (y.T * v) @ y + np.einsum('t,tij->ij', v, path.covariances[t])
        S[p, :d, :d] += np.einsum('t,tij->ij', v, path.covariances[t - 1])
        Q[p, :, :d] += np.einsum('t,tij->ij', v, path.lag[t])
    return S, Q, Y


def solve_local(S, Q, Y, mean, precision, tau, mode):
    """Joint posterior means of the population coefficients G and the deviations D_p, with D_p ~ MN(0, Gamma, 1/tau).

    Returns G, D (padded), the residual scatter R including both priors, and the log-determinant paid for D
    beyond the one of G alone. A state with one person pays almost nothing, since D adds no freedom there.
    """
    d = len(mean)
    J = np.arange(d + 1) if mode == 'full' else np.array([d])
    T = np.r_[np.full(d, tau[0]), tau[1]][J]
    H = np.linalg.inv(np.diag(T) + S[:, J][:, :, J])
    SJ, QJ = S[:, :, J], Q[:, :, J]
    schur = S - SJ @ H @ np.swapaxes(SJ, 1, 2)
    left = precision + schur.sum(0)
    G = np.linalg.solve(left, (mean @ precision + (Q - QJ @ H @ np.swapaxes(SJ, 1, 2)).sum(0)).T).T
    D = np.zeros_like(Q)
    D[:, :, J] = (QJ - G @ SJ) @ H
    B = G + D
    R = (Y - B @ np.swapaxes(Q, 1, 2) - Q @ np.swapaxes(B, 1, 2) + B @ S @ np.swapaxes(B, 1, 2)).sum(0)
    prior = np.einsum('pij,j,pkj->ik', D[:, :, J], T, D[:, :, J])
    R = R + prior + (G - mean) @ precision @ (G - mean).T
    logdet = (-np.linalg.slogdet(H)[1].sum() - len(S) * np.log(T).sum() + np.linalg.slogdet(left)[1]
              - np.linalg.slogdet(precision + S.sum(0))[1])
    return G, D, R, logdet, prior


def fit_local(state, emissions, resp):
    """Population and personal coefficients of every state, and the spread that all states share."""
    d = emissions[0]._shared_path.means.shape[1]
    options = state._population.options
    data = []
    for k, e in enumerate(emissions):
        q = e.internal_params                        # the prior: fit() has just reset it
        data.append((*person_moments(e, resp[:, k]), _numpy(q.m_mean), _numpy(q.m_r_cov), np.linalg.inv(_numpy(e.Gamma[-1]))))

    def objective(tau):
        value = -_penalty(options, tau)
        for S, Q, Y, M, L, precision in data:
            _, _, R, logdet, _ = solve_local(S, Q, Y, M, L, tau, options.local_dynamics)
            value -= .5 * np.sum(precision * R) + .5 * d * logdet
        return value

    tau = getattr(state, '_local_tau', (options.operator_precision, options.offset_precision))
    if options.learn_precision:
        best = objective(tau)
        for step in (4., 2., 1.4, 1.15):
            for axis in range(int(options.local_dynamics == 'offset'), 2):
                for factor in (step, 1 / step):
                    trial = tuple(float(np.clip(t * factor, .2, 1e5)) if i == axis else t for i, t in enumerate(tau))
                    value = objective(trial)
                    if value > best + 1e-9:
                        best, tau = value, trial
                        break
    state._local_tau = tau
    for e, (S, Q, Y, M, L, _) in zip(emissions, data):
        G, D, _, logdet, prior = solve_local(S, Q, Y, M, L, tau, options.local_dynamics)
        e._local = dict(D=D, prior=prior, logdet=logdet, G=G)


def _numpy(value):
    return torch.as_tensor(value).detach().cpu().numpy().astype(float)


def local_cost(emission, dimension):
    """Description length of the deviations, on the scale the library uses for the parameters of a state."""
    q = getattr(emission, '_local', None)
    if q is None:
        return 0.
    d = len(q['prior'])
    return (.5 * np.sum(np.linalg.inv(_numpy(emission.Gamma[-1])) * q['prior']) + .5 * d * q['logdet']) / dimension


def cost(state, dimension):
    options = state._population.options
    penalty = _penalty(options, state._local_tau) if options.learn_precision else 0.
    return penalty + sum(local_cost(gp, dimension) for gp in state.gpmodels[0] if gp.indexes)
