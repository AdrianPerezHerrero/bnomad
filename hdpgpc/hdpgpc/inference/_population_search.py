"""Propose patient label moves by integrated affine evidence, then refit jointly."""

from copy import copy

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.special import multigammaln

from ..dynamics._population import _numpy, person_moments, solve_local
from ..dynamics._trajectory import transition_prior


def evidence(S, Q, Y, count, prior, tau, mode):
    """Closed-form evidence of the transitions of one state, its A, b, Gamma and all deviations integrated out."""
    M, L, n0, scale = prior
    d, n = len(M), count.sum()
    nu, psi = n0 + d + 1, n0 * scale
    _, _, R, extra, _ = solve_local(S, Q, Y, M, L, tau, mode)
    logdet = extra + np.linalg.slogdet(L + S.sum(0))[1] - np.linalg.slogdet(L)[1]
    return (.5 * nu * np.linalg.slogdet(psi)[1] - .5 * (nu + n) * np.linalg.slogdet(psi + R)[1]
            + multigammaln((nu + n) / 2, d) - multigammaln(nu / 2, d) - .5 * d * logdet)


def matches(state):
    """For every person, the assignment of its states to the shared ones that the evidence prefers, best gain first."""
    emissions, resp = state.gpmodels[0], _numpy(state.resp_last)
    layout = state._population
    e, K, P = emissions[0], state.M, len(layout.patients)
    mode = layout.options.local_dynamics
    q = transition_prior(e, e.A_def, e.Gamma_def)
    prior, tau = (_numpy(q.m_mean), _numpy(q.m_r_cov), float(q.n0), _numpy(q.scale)), state._local_tau
    stats = [person_moments(gp, resp[:, k]) for k, gp in enumerate(emissions)]
    S, Q, Y = (np.stack([s[i] for s in stats], 1) for i in range(3))        # person, state, ...
    n = S[:, :, -1, -1]  # mass of retained transitions from the intercept column
    found = []
    for p in range(P):
        gain = np.zeros((K, K))
        for k in range(K):
            s, c, y, m = S[:, k].copy(), Q[:, k].copy(), Y[:, k].copy(), n[:, k].copy()
            s[p], c[p], y[p], m[p] = 0., 0., 0., 0.
            base = evidence(s, c, y, m, prior, tau, mode)
            for j in np.flatnonzero(n[p] > 0):
                s[p], c[p], y[p], m[p] = S[p, j], Q[p, j], Y[p, j], n[p, j]
                gain[j, k] = evidence(s, c, y, m, prior, tau, mode) - base
        target = linear_sum_assignment(-gain)[1]
        better = gain[np.arange(K), target].sum() - np.trace(gain)
        if better > 1e-6 and (target != np.arange(K))[n[p] > 0].any():
            found.append((better, p, tuple(int(v) for v in target)))
        best = (1e-6, None)
        for j in np.flatnonzero(n[p] > 0):
            for k in np.flatnonzero(n[p] > 0):
                if j != k:
                    s, c, y, m = S[:, k].copy(), Q[:, k].copy(), Y[:, k].copy(), n[:, k].copy()
                    base = evidence(s, c, y, m, prior, tau, mode) + gain[j, j]
                    s[p] += S[p, j]
                    c[p] += Q[p, j]
                    y[p] += Y[p, j]
                    m[p] += n[p, j]
                    value = evidence(s, c, y, m, prior, tau, mode) - base
                    if value > best[0]:
                        best = (value, tuple(int(k) if v == j else v for v in range(K)))
        if best[1] is not None:
            found.append((best[0], p, best[1]))
    return sorted(found, reverse=True)


def align(state, limit):
    """Try the matches one person at a time. A proposal is kept only if the full score improves after its refit."""
    from . import _split_merge as sm
    person, failed, tries = state._population.person, set(), 0
    progress = True
    while progress and tries < limit:
        progress = False
        for gain, p, target in matches(state):
            if (p, target) in failed or tries >= limit:
                continue
            tries += 1
            resp, rows = state.resp_last.clone(), torch.as_tensor(np.flatnonzero(person == p))
            moved = torch.zeros_like(resp[rows])
            moved.index_add_(1, torch.as_tensor(target), resp[rows])
            resp[rows] = moved
            keep = torch.where(resp.sum(0) > 0)[0].tolist()
            previous = copy(state)
            previous.gpmodels = [[copy(e) for e in state.gpmodels[0]]]
            # Keep each patient's initial effective operator under the proposed name.
            present = state.resp_last[rows].sum(0)
            for k in torch.argsort(present).tolist():
                if present[k] == 0:
                    continue
                source = state.gpmodels[0][k]._local
                dest = previous.gpmodels[0][target[k]]
                D = dest._local['D'].copy()
                D[p] = source['G'] + source['D'][p] - dest._local['G']
                if state._population.options.local_dynamics == 'offset':
                    D[p, :, :-1] = 0.
                dest._local = dict(dest._local, D=D)
            resp = resp[:, keep]
            # Remap the joint pair marginals, including for soft assignments.
            mapping = torch.nn.functional.one_hot(torch.as_tensor(target), state.M).to(resp)
            pair = state.respPair_last.clone()
            pair[rows] = mapping.T @ pair[rows] @ mapping
            pair = pair[:, keep][:, :, keep]
            try:
                proposal = sm._stage(previous, resp, pair, keep, force=True)
                proposal = None if proposal is None else sm._refine(proposal, max(2, state.split_merge_refine_steps))
            except (torch.linalg.LinAlgError, FloatingPointError):
                proposal = None
            accepted = proposal is not None and bool(sm.legacy._reallocation_improves(
                state._split_merge_score, proposal._split_merge_score))
            entry = (int(p), target, float(gain),
                     None if proposal is None else float(proposal._split_merge_score - state._split_merge_score),
                     accepted)
            if accepted:
                proposal._alignment_history.append(entry)
                state, progress, failed = proposal, True, set()
                break
            state._alignment_history.append(entry)
            failed.add((p, target))
    return state


def shared_split(state, width):
    """One extra split spanning patients, screened on within-patient variation.

    Local ridge fits summarize disjoint windows of the current shared latent
    path. Within each parent we subtract the patient's average operator before
    projecting onto the most variable direction. Require both groups in two
    patients so an isolated record cannot supply the entire new regime.
    """
    from ._proposal_search import split_partition
    layout = state._population
    if len(layout.patients) < 2 or state.M >= min(state.T, state.max_models or state.T):
        return
    resp = state.resp_last
    path = state.gpmodels[0][0]._shared_path
    x = path.means
    labels = resp.argmax(1).numpy()
    best = None
    for parent in range(state.M):
        windows, estimates, weights, people = [], [], [], []
        for p, s in zip(layout.patient_index, layout.slices):
            for start in range(s.start, s.stop, width):
                stop = min(start + width, s.stop)
                rows = np.arange(start + 1, stop)
                rows = rows[(labels[rows] == parent) & (labels[rows - 1] == parent)]
                if len(rows) < x.shape[1] + 2:
                    continue
                z = np.c_[x[rows - 1], np.ones(len(rows))]
                w = _numpy(resp[rows, parent] * resp[rows - 1, parent])
                xx = (z.T * w) @ z
                xy = (z.T * w) @ x[rows]
                xx[:-1, :-1] += np.einsum('t,tij->ij', w, path.covariances[rows - 1])
                xy[:-1] += np.einsum('t,tji->ij', w, path.lag[rows])
                fit = np.linalg.solve(xx + np.eye(len(xx)), xy)
                windows.append(slice(start, stop))
                estimates.append(fit.ravel())
                weights.append(w.sum())
                people.append(p)
        if len(set(people)) < 2:
            continue
        vectors, weights, people = map(np.asarray, (estimates, weights, people))
        for p in np.unique(people):
            rows = people == p
            vectors[rows] -= np.average(vectors[rows], axis=0, weights=weights[rows])
        _, singular, directions = np.linalg.svd(np.sqrt(weights[:, None]) * vectors, full_matrices=False)
        if singular[0] < 1e-8:
            continue
        projection = vectors @ directions[0]
        if len(set(people[projection > 1e-8]) & set(people[projection < -1e-8])) < 2:
            continue
        # The sign of a singular vector is arbitrary. Split off the smaller side.
        if weights[projection > 0].sum() > weights.sum() / 2:
            projection *= -1
        score = float(singular[0]**2)
        if best is None or score > best[0]:
            allocation = resp.new_zeros(len(resp))
            for s, value in zip(windows, projection):
                if value > 1e-8:
                    allocation[s] = 1.
            best = score, parent, allocation
    if best is not None:
        score, parent, allocation = best
        seed = int(torch.argmax(resp[:, parent] * allocation))
        proposed, pair = split_partition(resp, state.respPair_last, parent, allocation)
        description = dict(kind='split', clusters=[parent], seed=seed, proposal='shared_windows',
                           window_size=width, operator_variation=score)
        yield description, proposed, pair, list(range(state.M)) + [parent]
