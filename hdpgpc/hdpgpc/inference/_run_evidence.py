"""Integrated affine evidence for batches of candidate run and sub-run moves.

Adapted from the shared_states cut experiment. The shared smoother, prior
and personal precisions stay fixed throughout one proposal screen.
"""

import numpy as np
from scipy.special import multigammaln

from ..dynamics._population import _numpy
from ..dynamics._trajectory import transition_prior


def _person_terms(S, Q, Y, tau, mode):
    """Eliminate a patient's random coefficients before summing over patients."""
    n = S[..., -1, -1]
    if mode == 'none':
        return S, Q, Y, np.zeros_like(n), n
    d = S.shape[-1] - 1
    j = slice(d if mode == 'offset' else 0, None)
    precision = np.r_[np.full(d, tau[0]), tau[1]][j]
    A, B = S[..., :, j], Q[..., :, j]
    inner = S[..., j, j] + np.diag(precision)
    solved = np.linalg.solve(inner, np.concatenate([A, B], -2).swapaxes(-1, -2))
    left, right = solved[..., :d+1], solved[..., d+1:]
    return (S - A @ left, Q - B @ left, Y - B @ right,
            np.linalg.slogdet(inner)[1] - np.log(precision).sum(), n)


def _sums(path, starts):
    """Prefix sums of E[zz'], E[xz'], E[xx'] for z = [previous x, 1]."""
    x = path.means
    back = np.maximum(np.arange(len(x)) - 1, 0)
    z = np.c_[x[back], np.ones(len(x))]
    S = z[:, :, None] * z[:, None, :]
    S[:, :-1, :-1] += path.covariances[back]
    Q = x[:, :, None] * z[:, None, :]
    Q[:, :, :-1] += path.lag
    Y = x[:, :, None] * x[:, None, :] + path.covariances
    for m in (S, Q, Y):
        m[starts] = 0.
    return tuple(np.concatenate([np.zeros_like(m[:1]), m.cumsum(0)]) for m in (S, Q, Y))


def runs(labels, starts):
    first = np.r_[True, labels[1:] != labels[:-1]]
    first[starts] = True
    s = np.flatnonzero(first)
    return list(zip(s.tolist(), np.r_[s[1:], len(labels)].tolist()))


class RunEvidence:
    """Maintain per-state statistics, updating just the two affected states."""

    def __init__(self, state):
        gp = state.gpmodels[0][0]
        self.layout = state._population
        self.mode = self.layout.options.local_dynamics if state._personal_active else 'none'
        self.tau = getattr(state, '_local_tau', None)
        self.sums = _sums(gp._shared_path, self.layout.starts)
        self.labels = state.resp_last.argmax(1).cpu().numpy().copy()
        self.limit = state.max_models or len(self.labels)
        q = transition_prior(gp, gp.A_def, gp.Gamma_def)
        M, self.L = _numpy(q.m_mean), _numpy(q.m_r_cov)
        self.d = len(M)
        self.nu = float(q.n0) + self.d + 1
        self.ML = M @ self.L
        self.scale = float(q.n0) * _numpy(q.scale)
        self.scatter = self.scale + self.ML @ M.T
        self.constant = (.5 * self.nu * np.linalg.slogdet(self.scale)[1]
                         + .5 * self.d * np.linalg.slogdet(self.L)[1]
                         - multigammaln(self.nu / 2, self.d))
        self.stats, self.terms, self.values, self.version = {}, {}, {}, {}
        for k in range(state.M):
            self.update(k)

    def window(self, i, j):
        return tuple(m[j] - m[i] for m in self.sums)

    def _value(self, S, Q, Y, extra, n):
        """Matrix-normal inverse-Wishart marginal, omitting a constant per frame."""
        left, right = self.L + S, self.ML + Q
        residual = self.scatter + Y - right @ np.linalg.solve(left, right.swapaxes(-1, -2))
        df = self.nu + n
        return (self.constant + multigammaln(df / 2, self.d)
                - .5 * df * np.linalg.slogdet(residual)[1]
                - .5 * self.d * (extra + np.linalg.slogdet(left)[1]))

    def _terms(self, stats):
        return _person_terms(*stats, self.tau, self.mode)

    def grouped(self, stats):
        # Leading dimensions are [candidate, patient].
        return self._value(*(m.sum(axis=1) for m in self._terms(stats)))

    def update(self, k):
        self.version[k] = self.version.get(k, 0) + 1
        edges = [(s, e) for s, e in runs(self.labels, self.layout.starts) if self.labels[s] == k]
        if not edges:
            for table in (self.stats, self.terms, self.values):
                table.pop(k, None)
            return
        i, j = np.asarray(edges).T
        stats = []
        for m in self.window(i, j):
            grouped = np.zeros((len(self.layout.patients), *m.shape[1:]))
            np.add.at(grouped, self.layout.person[i], m)
            stats.append(grouped)
        self.stats[k] = stats
        self.terms[k] = self._terms(stats)
        self.values[k] = float(self._value(*(m.sum(0) for m in self.terms[k])))

    def change(self, k, patient, window, sign):
        """Marginal gain for many windows of one patient, other people cached."""
        if k not in self.stats:
            return self._value(*self._terms(window))
        after = [a[patient] + sign * b for a, b in zip(self.stats[k], window)]
        terms = self._terms(after)
        return self._value(*(m.sum(0) - m[patient] + t for m, t in zip(self.terms[k], terms))) - self.values[k]

    def move(self, i, j, target):
        source = int(self.labels[i])
        self.labels[i:j] = target
        self.update(source)
        self.update(target)

    def regroup(self, rounds=6):
        """Alternate individual whole-run reassignments and whole-state merges."""
        segments = runs(self.labels, self.layout.starts)
        initial = sum(self.values.values())
        for _ in range(rounds):
            before = sum(self.values.values())
            for _ in range(10):
                changed = False
                for i, j in segments:
                    a, p = int(self.labels[i]), self.layout.person[i]
                    targets = [k for k in self.values if k != a]
                    if len(self.values) < self.limit and np.count_nonzero(self.labels == a) > j - i:
                        targets.append(max(self.values) + 1)
                    if not targets:
                        continue
                    w = self.window(i, j)
                    joined = []
                    for h, m in enumerate(w):
                        block = np.stack([self.stats[k][h] if k in self.stats else
                                          np.zeros_like(self.stats[a][h]) for k in targets])
                        block[:, p] += m
                        joined.append(block)
                    gains = (self.grouped(joined) - [self.values.get(k, 0.) for k in targets]
                             + self.change(a, p, w, -1))
                    u = int(gains.argmax())
                    if gains[u] > 1e-6:
                        self.move(i, j, targets[u])
                        changed = True
                if not changed:
                    break
            while len(self.values) > 1:
                keys = np.asarray(list(self.values))
                left, right = np.triu_indices(len(keys), 1)
                blocks = [np.stack(m) for m in zip(*self.stats.values())]
                values = np.asarray(list(self.values.values()))
                gains = self.grouped([m[left] + m[right] for m in blocks]) - values[left] - values[right]
                u = int(gains.argmax())
                if gains[u] <= 1e-6:
                    break
                a, b = keys[left[u]], keys[right[u]]
                self.labels[self.labels == b] = a
                self.update(a)
                self.update(b)
            if sum(self.values.values()) <= before + 1e-6:
                break
        return sum(self.values.values()) - initial
