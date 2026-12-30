"""State-dependent persistence for the HDP-HMM transitions.

Before each transition, regime i draws u ~ Bernoulli(h_i(x_t)) from its own latent
state, h_i(x) = sigmoid(b_i + w_i.x). With u=0 the regime persists; with u=1 it is
redrawn from the HDP row pi_i, which may return i again:

    P(z_{t+1}=j | z_t=i, x_t) = (1-h_i(x_t)) [i=j] + h_i(x_t) pi_ij.

Only redraws are HDP counts. The gate therefore replaces the sticky mass kappa.
`constant` keeps b_i alone: a learned persistence per regime that ignores x_t,
which is the control for the effect of the latent state.

The logistic terms use the Polya-Gamma bound, whose optimum is the Jaakkola-Jordan
bound. The Gaussian weight posterior also supplies a quadratic potential for the
shared latent path. Cluster-specific clocks only supply moments to the gate.
With a background gate the latent vector in this module includes selected slow
coordinates after the signal, with a separate prior scale on their slopes.
"""
from __future__ import annotations

import torch
from scipy.optimize import brentq
from torch.nn.functional import logsigmoid

from ..dynamics import _shared_state

# Prior deviation of b_i. It spans dwell times from one frame to many thousands.
BIAS_SCALE = 5.0
# Coordinate updates of (xi, u, w) per fit; each is a small dense solve.
STEPS = 25
TOLERANCE = 1e-7


def enabled(state):
    return getattr(state, 'persistence_gate', 'none') != 'none'


def coupled(state):
    return _shared_state.enabled(state) and getattr(state, 'persistence_gate', 'none') == 'recurrent'


def _expected_omega(xi):
    """E[omega] of a PG(1, xi) variable; 1/4 at zero."""
    small = xi < 1e-4
    safe = torch.where(small, torch.ones_like(xi), xi)
    return torch.where(small, torch.full_like(xi, .25), torch.tanh(safe / 2) / (2 * safe))


def _binary_entropy(p):
    return -(torch.xlogy(p, p) + torch.xlogy(1 - p, 1 - p))


def path_moments(path):
    if getattr(path, 'joint_means', None) is not None:
        return _augmented(torch.as_tensor(path.joint_means), torch.as_tensor(path.joint_covariances))
    return _augmented(torch.as_tensor(path.means), torch.as_tensor(path.covariances))


def latent_moments(gp, observations):
    """Moments of [1, x_t] in one regime, for every frame: means and second moments.

    Members use their smoothed state. Any other frame has no state in this regime, so
    it uses the regime's initial state conditioned on that frame alone. Those values
    only guide the messages; the objective counts members. Under the shared clock every
    frame has one state, the same for all regimes.
    """
    if _shared_state.enabled(gp):
        return path_moments(gp._shared_path)
    model = gp.fixed_observation_model
    mean, covariance = model.condition_batch(
        gp.f_star_sm[0], gp.cov_f_sm[0], observations,
        responsibilities=observations.new_ones(len(observations)), noise=gp.Sigma[-1])
    mean, covariance = mean.reshape(len(observations), -1).clone(), covariance.clone()
    if gp.indexes:
        rows = torch.as_tensor(gp.indexes, dtype=torch.long, device=mean.device)
        mean[rows] = torch.stack(gp.f_star_sm[1:]).reshape(len(rows), -1)
        covariance[rows] = torch.stack(gp.cov_f_sm[1:])
    return _augmented(mean, covariance)


def _augmented(mean, covariance):
    augmented = torch.cat((mean.new_ones((len(mean), 1)), mean), 1)
    second = augmented[:, :, None] * augmented[:, None, :]
    second[:, 1:, 1:] += covariance
    return augmented, second


class PersistenceGates:
    """Gaussian posteriors of (b_i, w_i) for every regime, with one shared prior."""

    def __init__(self, mean, covariance, precision):
        self.mean, self.covariance, self.precision = mean, covariance, precision
        self.log_leave = self.log_stay = None
        self.patient_columns = None

    @classmethod
    def prior(cls, count, deviations, weight_scale, recurrent, drift_gate=None, layout=None):
        """b_i ~ N(0, BIAS_SCALE^2); w_i ~ N(0, weight_scale^2) per latent prior deviation."""
        scales = deviations.new_full((1,), BIAS_SCALE)
        if recurrent:
            scales = torch.cat((scales, weight_scale / deviations))
            if drift_gate is not None:
                scales = torch.cat((scales, scales.new_full((len(drift_gate.indices),), drift_gate.scale)))
        columns = None
        if layout is not None and layout.options.gate_bias_scale:
            columns = torch.nn.functional.one_hot(torch.as_tensor(layout.person), len(layout.patients)).to(scales)
            scales = torch.cat((scales, scales.new_full((columns.shape[1],), layout.options.gate_bias_scale)))
        gates = cls(scales.new_zeros((count, len(scales))),
                    torch.diag(scales.square()).repeat(count, 1, 1), scales.square().reciprocal())
        gates.patient_columns = columns
        return gates

    def select(self, sources):
        """Independent slots after a split, merge or reorder; children inherit their parent."""
        selected = PersistenceGates(self.mean[sources], self.covariance[sources], self.precision)
        selected.patient_columns = self.patient_columns
        if self.log_leave is not None:
            selected.log_leave = self.log_leave[:, sources]
            selected.log_stay = self.log_stay[:, sources]
            selected.omega = self.omega[:, sources]
        return selected

    def _response(self, cluster, augmented, second):
        """E[psi] and the optimal xi = sqrt(E[psi^2]) of one regime's frames."""
        m, V = self.mean[cluster], self.covariance[cluster]
        moment = V + m[:, None] * m[None, :]
        return augmented @ m, (second * moment).sum((1, 2)).clamp_min(0).sqrt()

    def _optimize_bias(self, cluster, psi, xi, mass, redraw):
        """Maximize the logistic bound over the intercept mean and local PG factors.

        For long bouts with few exits, ordinary Gaussian updates can require
        thousands of tiny intercept steps. Holding the slopes, covariance and
        q(u) fixed makes Var(psi) independent of the intercept. The profiled
        bound is concave, with a unique root of its derivative.
        """
        offset = psi - self.mean[cluster, 0]
        variance = (xi.square() - psi.square()).clamp_min(0)
        linear = (redraw - mass / 2).sum()
        precision = self.precision[0]

        def derivative(bias):
            shifted = offset + bias
            omega = _expected_omega((variance + shifted.square()).sqrt())
            return float(linear - precision * bias - (mass * omega * shifted).sum())

        # The magnitude of the likelihood derivative is bounded by sum(mass).
        radius = 1 + float(mass.sum() / precision)
        self.mean[cluster, 0] = brentq(derivative, -radius, radius, xtol=TOLERANCE / 10)

    def _fit_cluster(self, cluster, augmented, second, leave, stay, log_self):
        """Alternate q(omega), q(u) on self-transitions and q(b, w) for one regime."""
        mass = leave + stay
        for step in range(STEPS):
            psi, xi = self._response(cluster, augmented, second)
            redraw = leave + stay * torch.sigmoid(psi + log_self)
            if step == 8:  # accelerate only clusters that did not settle quickly
                self._optimize_bias(cluster, psi, xi, mass, redraw)
                psi, xi = self._response(cluster, augmented, second)
                redraw = leave + stay * torch.sigmoid(psi + log_self)
            weight = mass * _expected_omega(xi)
            precision = torch.diag(self.precision) + (weight[:, None, None] * second).sum(0)
            covariance = torch.cholesky_inverse(torch.linalg.cholesky(precision))
            mean = covariance @ ((redraw - mass / 2) @ augmented)
            stable = (torch.allclose(mean, self.mean[cluster], atol=TOLERANCE, rtol=TOLERANCE)
                      and torch.allclose(covariance, self.covariance[cluster], atol=TOLERANCE, rtol=TOLERANCE))
            self.mean[cluster], self.covariance[cluster] = mean, covariance
            if stable:
                return True
        return False

    def _kl(self, cluster):
        m, V = self.mean[cluster], self.covariance[cluster]
        return .5 * ((self.precision * (V.diagonal() + m.square())).sum() - len(m)
                     - torch.log(self.precision).sum() - torch.linalg.slogdet(V)[1])

    def fit(self, moments, pair, log_transitions):
        """Update every regime given the HDP rows; `pair[t]` is the transition t-1 to t."""
        width = self.mean.shape[1]
        converged = True
        for cluster, (augmented, second) in enumerate(moments):
            outgoing = pair[1:, cluster]
            stay = outgoing[:, cluster]
            leave = outgoing.sum(1) - stay
            rows = torch.where(leave + stay > 0)[0]
            log_self = (log_transitions[cluster, cluster] if log_transitions.ndim == 2
                        else log_transitions[rows, cluster, cluster])
            converged &= self._fit_cluster(cluster, augmented[rows, :width], second[rows, :width, :width],
                                           leave[rows], stay[rows], log_self)
        self.update_moments(moments)
        return converged

    def update_moments(self, moments):
        """Refresh q(omega) and the two log bounds at the current path and gate moments."""
        width = self.mean.shape[1]
        leave, stay, omega = [], [], []
        for cluster, (augmented, second) in enumerate(moments):
            psi, xi = self._response(cluster, augmented[:-1, :width], second[:-1, :width, :width])
            leave.append(logsigmoid(xi) + (psi - xi) / 2)
            stay.append(logsigmoid(xi) - (psi + xi) / 2)
            omega.append(_expected_omega(xi))
        self.log_leave, self.log_stay, self.omega = (torch.stack(rows, 1) for rows in (leave, stay, omega))

    def path_potential(self, pair, redraws):
        """Precision and information on x[t] from the outgoing edge pair[t+1].

        For each source, E[(u-1/2) psi - omega psi²/2] is quadratic in x.
        Integrate both the slope uncertainty and the bias/slope cross moment.
        """
        mass = pair[1:].sum(2)
        weight = mass * self.omega
        second = self.covariance + self.mean[:, :, None] * self.mean[:, None, :]
        extra = self.patient_columns
        stop = second.shape[1] - (0 if extra is None else extra.shape[1])
        precision = torch.einsum('tk,kij->tij', weight, second[:, 1:stop, 1:stop])
        information = ((redraws[1:].sum(2) - mass / 2) @ self.mean[:, 1:stop]
                       - weight @ second[:, 0, 1:stop])
        if extra is not None:
            # E[patient bias times slope] includes their posterior covariance.
            information -= torch.einsum('tk,tp,kpi->ti', weight, extra[:-1], second[:, stop:, 1:stop])
        return precision, information

    def _self_redraw(self, log_transitions):
        """q(u=1) of a transition from each regime to itself, for every frame."""
        return torch.sigmoid(self.log_leave - self.log_stay + log_transitions.diagonal(dim1=-2, dim2=-1))

    def redraws(self, pair, log_transitions):
        """The part of each transition drawn from the HDP row, as pair weights."""
        result = pair.clone()
        diagonal = torch.diagonal(result, dim1=1, dim2=2)
        diagonal[1:] *= self._self_redraw(log_transitions)
        return result

    def elbo(self, pair, redraws):
        """Bound on E log p(u|x), plus H[q(u)] minus the gates' KL."""
        leave = redraws[1:].sum(2)
        mass = pair[1:].sum(2)
        likelihood = torch.where(mass > 0, leave * self.log_leave + (mass - leave) * self.log_stay,
                                 torch.zeros_like(mass)).sum()
        stay = torch.diagonal(pair, dim1=1, dim2=2)[1:]
        redrawn = torch.diagonal(redraws, dim1=1, dim2=2)[1:]
        share = torch.where(stay > 0, redrawn / stay.clamp_min(1e-300), torch.zeros_like(stay))
        divergence = sum(self._kl(k) for k in range(len(self.mean)))
        return likelihood + (stay * _binary_entropy(share)).sum() - divergence

    def transitions(self, log_transitions):
        """Variational log transition potentials for every step: (frames-1, K, K)."""
        result = self.log_leave[:, :, None] + log_transitions
        diagonal = torch.diagonal(result, dim1=1, dim2=2)
        diagonal.copy_(torch.logaddexp(diagonal, self.log_stay))
        return result


def initial_gates(state):
    """Prior gates, with weights measured in the emission's latent prior deviations."""
    model = state.gpmodels[0][0].fixed_observation_model
    variance = torch.as_tensor(model.latent_covariance.copy()).diagonal()
    deviations = variance.sqrt().to(state._split_merge_y)
    return PersistenceGates.prior(state.M, deviations, state.gate_weight_scale,
                                  state.persistence_gate == 'recurrent', getattr(state, '_drift_gate', None),
                                  getattr(state, '_population', None))


def _with_patients(state, moments):
    """Append deterministic patient indicators to a shared Gaussian feature vector."""
    layout = getattr(state, '_population', None)
    if layout is None or not layout.options.gate_bias_scale:
        return moments
    mean, second = moments
    columns = torch.nn.functional.one_hot(torch.as_tensor(layout.person), len(layout.patients)).to(mean)
    full = torch.cat((mean, columns), 1)
    block = full[:, :, None] * full[:, None, :]
    block[:, :mean.shape[1], :mean.shape[1]] = second
    return full, block


def all_moments(state, *, path=None):
    """Latent moments of every regime; a constant gate only needs the leading one."""
    observations = state._split_merge_y[:, :, 0]
    if state.persistence_gate == 'constant':
        ones = observations.new_ones((len(observations), 1))
        return [_with_patients(state, (ones, ones[:, :, None]))] * state.M
    if coupled(state):
        if path is None:
            path = state.gpmodels[0][0]._shared_path
        return [_with_patients(state, path_moments(path))] * state.M
    return [latent_moments(gp, observations) for gp in state.gpmodels[0]]
