"""Experimental patient effects for joint, offline shared-clock Koopman fits."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np
import torch

RUN_SEARCHES = ('off', 'refine', 'runs', 'cuts', 'cut_regroup', 'runs_cuts')


@dataclass(frozen=True)
class PopulationConfig:
    """Optional layers of a population fit. Each recording starts a fresh chain.

    A zero baseline_scale disables sensor offsets. baseline_scope selects
    one per patient or per recording. A positive gate_bias_scale adds a
    shrunken patient intercept to each persistence gate. The value of
    transition_concentration controls pooling in each patient redraw row
    (None pools transitions exactly). local_dynamics selects shrunken differences
    in the latent intercept alone, or in both the operator and the intercept.
    warmup_steps reserves initial search passes for population dynamics.
    alignment_trials bounds extra fully scored patient moves per pass.
    window_size enables one further joint split per pass across patients.
    run_search optionally refits hard run proposals after the ordinary search
    ('final') or during each post-warmup pass ('each'). run_trials bounds
    refits per search stage. run_screen controls the cost of cuts.
    """

    baseline_scale: float = 1.
    baseline_scope: str = 'patient'
    transition_concentration: float | None = 10.
    gate_bias_scale: float = 0.
    local_dynamics: str = 'full'
    operator_precision: float = 10.
    offset_precision: float = 10.
    learn_precision: bool = True
    warmup_steps: int = 2
    alignment_trials: int = 2
    window_size: int | None = None
    run_search: str = 'off'
    run_schedule: str = 'final'
    run_screen: str = 'global'
    run_trials: int = 3
    cut_min: int = 5
    cut_points: int = 16

    def __post_init__(self):
        if self.run_search not in RUN_SEARCHES:
            raise ValueError(f'run_search must be one of {RUN_SEARCHES}')
        if self.run_schedule not in ('each', 'final'):
            raise ValueError("run_schedule must be 'each' or 'final'")
        if self.run_screen not in ('global', 'gate'):
            raise ValueError("run_screen must be 'global' or 'gate'")
        for key, minimum in (('run_trials', 1), ('cut_min', 1), ('cut_points', 2)):
            if type(getattr(self, key)) is not int or getattr(self, key) < minimum:
                raise ValueError(f'{key} must be an integer of at least {minimum}')
        if self.run_search == 'runs_cuts' and self.run_trials < 2:
            raise ValueError('runs_cuts needs at least two run_trials')
        if self.baseline_scope not in ('patient', 'record'):
            raise ValueError("baseline_scope must be 'patient' or 'record'")
        if self.window_size is not None and (type(self.window_size) is not int or self.window_size < 4):
            raise ValueError('window_size must be an integer of at least four')
        if self.local_dynamics not in ('none', 'offset', 'full'):
            raise ValueError("local_dynamics must be 'none', 'offset' or 'full'")
        if type(self.learn_precision) is not bool:
            raise ValueError('learn_precision must be boolean')
        for key in ('warmup_steps', 'alignment_trials'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 0:
                raise ValueError(key + ' must be a nonnegative integer')
        for key in ('baseline_scale', 'gate_bias_scale', 'transition_concentration', 'operator_precision', 'offset_precision'):
            value = getattr(self, key)
            if value is None and key == 'transition_concentration':
                continue
            if (isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
                    or value < 0 or (value == 0 and key not in ('baseline_scale', 'gate_bias_scale'))):
                raise ValueError('Invalid population ' + key)


@dataclass(frozen=True)
class _Layout:
    options: PopulationConfig
    patients: tuple
    patient_index: tuple
    slices: tuple
    starts: np.ndarray
    person: np.ndarray
    baseline_index: np.ndarray


def _prepare(records, patient_ids, population):
    from .model._api import _data
    options = PopulationConfig() if population is None else population
    if not isinstance(options, PopulationConfig):
        raise TypeError('population must be a PopulationConfig')
    arrays = [_data(y, 'record') for y in records]
    arrays = [y[..., 0] if y.ndim == 3 and y.shape[-1] == 1 else y for y in arrays]
    if not arrays or any(y.ndim != 2 or not y.size or y.shape[1] != arrays[0].shape[1] for y in arrays):
        raise ValueError('Expected nonempty records with shape (frames, common features)')
    if isinstance(patient_ids, (str, bytes)):
        raise ValueError('Provide a sequence of patient IDs')
    ids = tuple(range(len(arrays))) if patient_ids is None else tuple(patient_ids)
    if len(ids) != len(arrays) or any(isinstance(i, bool) or not isinstance(i, (str, int, np.integer)) for i in ids):
        raise ValueError('Provide one string or integer patient ID per record')
    patients = tuple(dict.fromkeys(ids))
    mapping = {key: i for i, key in enumerate(patients)}
    indices = tuple(mapping[key] for key in ids)
    lengths = [len(y) for y in arrays]
    bounds = np.cumsum([0] + lengths)
    sections = tuple(slice(a, b) for a, b in zip(bounds, bounds[1:]))
    person = np.repeat(indices, lengths)
    baseline = person if options.baseline_scope == 'patient' else np.repeat(np.arange(len(arrays)), lengths)
    layout = _Layout(options, patients, indices, sections, bounds[:-1], person, baseline)
    values = np.concatenate(arrays)
    # Start near the pooled mean. Later iterations condition on the decoder and path.
    means = np.zeros((int(baseline.max()) + 1, values.shape[1]))
    if options.baseline_scale:
        np.add.at(means, baseline, values - values.mean(0))
        means /= np.bincount(baseline)[:, None] + options.baseline_scale**-2
    return layout, values, means


def calibration_data(records, *, patient_ids=None, population=None):
    """Pooled initial sensor residuals for estimate_koopman_observation."""
    layout, values, means = _prepare(records, patient_ids, population)
    return values - means[layout.baseline_index]


def _validate(config, options):
    obs, inf, hdp = config.observation, config.inference, config.hdp
    if options.run_search != 'off' and not inf.hard_assignments:
        raise ValueError('Run search requires hard_assignments')
    if options.run_screen == 'gate' and hdp.persistence_gate != 'recurrent':
        raise ValueError("run_screen='gate' requires a recurrent persistence gate")
    if options.gate_bias_scale and hdp.persistence_gate == 'none':
        raise ValueError('gate_bias_scale requires a recurrent or constant persistence gate')
    if options.local_dynamics != 'none':
        A, gamma = config.dynamics.A_policy, config.dynamics.Gamma_policy
        if ((A is not None and A.mode not in ('cluster', 'shrinkage'))
                or (gamma is not None and gamma.mode != 'cluster')):
            raise ValueError('Personal dynamics require learned cluster operators and full cluster process noise')
    if (obs.family != 'koopman' or obs.deep_koopman is not None or obs.koopman_drift is not None
            or config.dynamics.clock != 'shared-clock' or not config.dynamics.constant_input
            or config.dynamics.lds_update != 'conjugate_batch' or config.multi_output.n_outputs != 1
            or inf.schedule not in (None, 'offline') or inf.offline_strategy != 'split_merge'
            or inf.warp or not hdp.hmm_switch or hdp.transition_topology != 'ergodic'):
        raise ValueError('Population fits require affine shared-clock Koopman with constant_input, '
                         'conjugate_batch, offline split_merge, an ergodic HMM and no warping')


def _update_baselines(state, path):
    """Mean-field diagonal Gaussian update conditional on the pooled decoder."""
    layout = state._population
    model = state.gpmodels[0][0].fixed_observation_model
    raw = state._population_raw
    precision = raw.new_tensor(model.expected_precision)
    prediction = raw.new_tensor(path.means @ model.C.T + np.asarray(model.offset).reshape(1, -1))
    group = torch.as_tensor(layout.baseline_index)
    total = state._baseline_mean.new_zeros(state._baseline_mean.shape)
    total.index_add_(0, group, raw - prediction)
    count = torch.bincount(group)[:, None]
    var = 1. / (layout.options.baseline_scale**-2 + count * precision)
    state._baseline_mean = var * precision * total
    state._baseline_variance = var
    state.observation_policies[0].baseline_scatter = (count * var).sum(0)
    state.y = state._split_merge_y = (raw - state._baseline_mean[group])[..., None]
    state.y_w = state.y.unsqueeze(-1).expand(-1, -1, -1, state.M)


def _baseline_cost(state):
    """KL to the sensor prior and the observation trace term, each counted once."""
    var, mean = state._baseline_variance, state._baseline_mean
    scale = state._population.options.baseline_scale
    precision = var.new_tensor(state.gpmodels[0][0].fixed_observation_model.expected_precision)
    kl = .5 * ((var + mean.square()) / scale**2 - 1 - torch.log(var / scale**2)).sum()
    return kl + .5 * state.static_factor * (state.observation_policies[0].baseline_scatter @ precision)


def _fit_rows(work, pair, fit_global):
    """Approximate the second Dirichlet level with expected table counts.

    Use a plug-in posterior mean for each population row. Local posteriors
    include the residual stick. Only actual redraws enter these statistics.
    """
    layout, k = work._population, work.M
    person = torch.as_tensor(layout.person)
    counts = pair.new_zeros((len(layout.patients), k, k))
    counts.index_add_(0, person, pair)
    tables = counts.sum(0)
    for step in range(3):
        fit_global(work, tables)
        rows = work.transTheta[:k]
        center = rows / rows.sum(1, keepdim=True)
        prior = layout.options.transition_concentration * center
        if step < 2:
            a = prior[:, :k]
            expected = a * (torch.digamma(a + counts) - torch.digamma(a))
            tables = torch.minimum(counts, expected.clamp_min(0)).sum(0)
    theta = prior + torch.nn.functional.pad(counts, (0, 1))
    log_rows = torch.digamma(theta) - torch.digamma(theta.sum(2, keepdim=True))
    work.trans_A = log_rows[person[1:], :, :k]
    work._patient_counts, work._patient_theta = counts, theta

    # Replace the table likelihood in the global score by the integrated
    # patient-row likelihood. This plug-in correction is approximate.
    def log_beta(x):
        return torch.lgamma(x).sum(-1) - torch.lgamma(x.sum(-1))

    global_log = torch.digamma(rows[:, :k]) - torch.digamma(rows.sum(1, keepdim=True))
    work._row_correction = (log_beta(theta) - log_beta(prior)).sum() - (tables * global_log).sum()


def _results(state):
    from .dynamics._shared_state import _dynamics
    layout = state._population

    def array(t):
        return t.detach().cpu().numpy().copy()

    emissions = state.gpmodels[0]
    A, b, gamma = (np.stack(group) for group in zip(*map(_dynamics, emissions)))
    delta = np.zeros((len(layout.patients), state.M, A.shape[1], A.shape[2] + 1))
    for k, gp in enumerate(emissions):
        if getattr(gp, '_local', None) is not None:
            delta[:, k] = gp._local['D']
    theta = getattr(state, '_patient_theta', None)
    masses = np.zeros((len(layout.patients), state.M))
    np.add.at(masses, layout.person, array(state.resp_last))
    return dict(patients=layout.patients, record_patient_index=layout.patient_index,
                patient_mass=masses, stick_weights=array(state.hdp.rho2beta(state.rho)),
                start_theta=array(state.startTheta), population_counts=array(state.transStateCount_last),
                baseline_scope=layout.options.baseline_scope, starts=layout.starts.copy(),
                baseline_mean=array(state._baseline_mean),
                baseline_variance=array(state._baseline_variance),
                population_A=A, population_b=b, Gamma=gamma,
                patient_A=A + delta[..., :-1], patient_b=b + delta[..., -1],
                precision=getattr(state, '_local_tau', None),
                start_counts=array(state.startStateCount_last),
                population_theta=array(state.transTheta[:state.M]),
                patient_theta=None if theta is None else array(theta),
                patient_counts=None if theta is None else array(state._patient_counts),
                warmup_steps=state._warmup_steps, alignment_history=list(state._alignment_history),
                run_history=deepcopy(state._run_history),
                score=float(state._split_merge_score), score_parts=dict(state._split_merge_parts))
