"""Coarse-to-fine window proposals inside a single population MAP run."""

import numpy as np

from ..dynamics._population import _numpy
from ._run_evidence import runs


class CutPenalty:
    """Global switch price or the change in the frozen variational chain score.

    Existing states use exactly the message-passing potentials. The extra slot
    approximates births using the residual redraw mass, empirical switch rate
    and mean stick weights. Only the complete refit can price a new regime.
    """

    def __init__(self, state, labels, screen):
        self.starts = np.zeros(len(labels) + 1, dtype=bool)
        self.starts[state._population.starts] = self.starts[-1] = True
        switches = np.count_nonzero((np.diff(labels) != 0) & ~self.starts[1:-1])
        rate = (switches + 1) / (len(labels) - len(state._population.starts) + 2)
        self.price = np.log((1 - rate) / rate) + np.log(max(state.M - 1, 1))
        self.table = None
        if screen == 'global':
            return
        from ._split_merge import _transition_table
        k = state.M
        self.table = np.zeros((len(labels) + 1, k + 1, k + 1))
        self.table[1:-1, :k, :k] = _numpy(_transition_table(state))
        theta = _numpy(state.transTheta[:k])
        if state._population.options.transition_concentration is not None:
            theta = _numpy(state._patient_theta)[state._population.person[1:]]
        residual = theta[..., -1] / theta.sum(-1)
        self.table[1:-1, :k, k] = _numpy(state._gates.log_leave) + np.log(residual.clip(1e-300))
        beta = _numpy(state.hdp.rho2beta(state.rho))
        self.table[1:-1, k, :] = np.log((rate * beta).clip(1e-300))
        stay = np.log(1 - rate + rate * beta[-1])
        self.table[1:-1, k, k] = stay
        self.fresh_switch = np.log(max(rate * beta[-1], 1e-300)) - stay
        self.table[self.starts] = 0.
        start = _numpy(state.startTheta)
        self.initial = np.r_[_numpy(state.hdp.expected_log_start(k, state.startTheta)),
                             np.log(max(start[k] / start.sum(), 1e-300))]
        # prefix[t] includes self-edges entering frames up to t-1.
        self.prefix = np.vstack([np.zeros(k+1), self.table.diagonal(axis1=1, axis2=2).cumsum(0)])

    def delta(self, labels, i, j, targets):
        """[window, target] chain change, for [i,j) inside one constant run."""
        a = labels[i[0]]
        left = labels[i-1, None]
        right = labels[np.minimum(j, len(labels)-1), None]
        if self.table is None:
            def switches(k):
                return (((left != k) & ~self.starts[i, None]).astype(int)
                        + ((right != k) & ~self.starts[j, None]))
            return self.price * (switches(a) - switches(targets))
        k = self.table.shape[-1] - 1
        def edge(t, u, v):
            value = self.table[t[:, None], np.minimum(u, k), np.minimum(v, k)]
            # Distinct unrefitted states share a residual slot, but an edge
            # between two of them is a redraw, never a self-persistence.
            distinct = (u >= k) & (v >= k) & (u != v) & ~self.starts[t, None]
            return value + self.fresh_switch * distinct

        def score(g):
            g = np.asarray(g)
            slot = np.minimum(g, k)
            return (edge(i, left, g) + edge(j, g, right)
                    + self.prefix[j[:, None], slot] - self.prefix[i[:, None]+1, slot]
                    + self.starts[i, None] * self.initial[slot])

        return score(targets) - score(a)


class Cutter:
    """Screen disjoint edits at fixed moments. All caches die with this screen."""

    def __init__(self, state, evidence, options):
        self.ev = evidence
        self.cost = CutPenalty(state, evidence.labels, options.run_screen)
        self.minimum, self.points = options.cut_min, options.cut_points
        self.cache = {}

    def gains(self, i, j, targets, cache):
        e = self.ev
        a, p = e.labels[i[0]], e.layout.person[i[0]]
        w = e.window(i, j)

        def change(k, sign):
            version = e.version.get(k, 0)
            if k not in cache or cache[k][0] != version:
                cache[k] = version, e.change(k, p, w, sign)
            return cache[k][1]

        dynamics = change(a, -1)[:, None] + np.column_stack([change(k, 1) for k in targets])
        return dynamics + self.cost.delta(e.labels, i, j, targets)

    def best(self, s, end):
        n = end - s
        if n <= self.minimum:
            return None
        e = self.ev
        a = int(e.labels[s])
        targets = sorted(k for k in e.values if k != a)
        if len(e.values) < e.limit:
            targets.append(max(e.values) + 1)
        if not targets:
            return None
        grid = np.unique(np.linspace(s, end, min(n, self.points) + 1).round().astype(int))
        i, j = (grid[v] for v in np.triu_indices(len(grid), 1))
        valid = (j-i >= self.minimum) & (j-i < n)
        i, j = i[valid], j[valid]
        if not len(i):
            return None
        gains = self.gains(i, j, targets, self.cache.setdefault((s, end, a), {}))
        w, c = np.unravel_index(gains.argmax(), gains.shape)
        target = targets[c]
        step = int(np.diff(grid).max())
        if step > 1:
            ii, jj = (v.ravel() for v in np.meshgrid(np.arange(max(s, i[w]-step), min(end, i[w]+step)+1),
                                                      np.arange(max(s, j[w]-step), min(end, j[w]+step)+1)))
            ok = (jj-ii >= self.minimum) & (jj-ii < n)
            i, j = ii[ok], jj[ok]
            c = 0
            gains = self.gains(i, j, [target], {})
            w = int(gains.argmax())
        return float(gains[w, c]), a, target, int(i[w]), int(j[w])

    def search(self, rounds=40):
        edits, e = [], self.ev
        for _ in range(rounds):
            candidates = [b for s, end in runs(e.labels, e.layout.starts)
                          if (b := self.best(s, end)) is not None and b[0] > 1e-6]
            if not candidates:
                break
            used, edges = set(), set()
            for gain, a, g, i, j in sorted(candidates, reverse=True):
                # Adjacent edits can share a transition even with disjoint states.
                if a in used or g in used or i in edges or j in edges:
                    continue
                edits.append(dict(gain=gain, source=a, target=g, start=i, stop=j, birth=g not in e.values))
                e.move(i, j, g)
                used.update((a, g))
                edges.update((i, j))
        return edits
