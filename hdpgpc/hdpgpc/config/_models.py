"""Typed scientific configuration. Numerical defaults retain their research meanings."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, fields
import json
from typing import Literal, TYPE_CHECKING, Union

from .._defaults import DEFAULT_SIGMA_PRIOR, DEFAULT_GAMMA_PRIOR, KOOPMAN_STEPS

if TYPE_CHECKING:
    from numpy import ndarray
    from sklearn.gaussian_process.kernels import Kernel

ScalarOption = Union[float, list[float], 'ndarray', None]
BoolOption = Union[bool, list[bool], 'ndarray']
Bounds = Union[tuple[float, float], list[tuple[float, float]], 'ndarray', None]


@dataclass(frozen=True)
class HDPConfig:
    """Concentration preset, initial truncation and dependence switch.

    With HMM assignments, every preset has gamma=1 and start_alpha=1, and
    trans_alpha is 30/10/3/0.01 for less/balanced/more/max (since 2026-12; max
    is unchanged). balanced_sticky and more_sticky keep their base values with
    kappa=1000; less_extra_sticky and more_extra_sticky use kappa=10000. See
    docs/hdp_presets.md for the calibration and the earlier values.
    With hmm_switch=False, gamma is 0.001/0.1/1/100 for less/balanced/more/max
    respectively, each sticky variant takes its base gamma, and kappa is
    inactive.
    transition_topology='left_to_right' requires HMM assignments and offline
    split/merge, using a reduced-simplex hierarchical transition prior.
    persistence_gate='recurrent' lets each regime's probability of being left
    depend on its current latent state; 'constant' learns one persistence per
    regime. Both replace kappa and require offline split/merge with affine
    observations. gate_weight_scale is the prior deviation of the recurrent
    weights per latent prior deviation. See docs/persistence_gate.md.
    """
    M: int | None = None
    hdp_hyp: Literal['less', 'less_extra_sticky', 'balanced', 'balanced_sticky', 'more', 'more_sticky',
                     'more_extra_sticky', 'max'] = 'balanced'
    hmm_switch: bool = True
    max_models: int | None = None
    transition_topology: Literal['ergodic', 'left_to_right'] = 'ergodic'
    # Explicit concentrations override the selected preset and survive recipe serialization.
    gamma: float | None = None
    trans_alpha: float | None = None
    start_alpha: float | None = None
    kappa: float | None = None
    persistence_gate: Literal['none', 'constant', 'recurrent'] = 'none'
    gate_weight_scale: float = 1.0


@dataclass(frozen=True)
class GPEmissionConfig:
    """Kernel/prior values; lists and arrays retain legacy per-cluster semantics."""
    kernels: list[Kernel] | None = None
    fit_gp: bool = True
    ini_lengthscale: ScalarOption = None
    bound_lengthscale: Bounds = None
    ini_sigma: ScalarOption = DEFAULT_SIGMA_PRIOR
    ini_outputscale: ScalarOption = None
    bound_sigma: Bounds = (1e-10, 1e10)
    inducing_points: BoolOption = False
    check_var: bool = False


@dataclass(frozen=True)
class MatrixPolicyConfig:
    """LDS map prior/ownership. Shrinkage uses a stronger I-centred MNIW prior."""
    mode: Literal['cluster', 'shrinkage', 'shared', 'fixed'] = 'cluster'
    value: ndarray | None = None
    strength: float = 1.0


@dataclass(frozen=True)
class NoisePolicyConfig:
    """LDS covariance posterior/ownership and optional fixed value."""
    mode: Literal['cluster', 'cluster_diagonal', 'shared',
                  'shared_diagonal', 'fixed'] = 'cluster'
    value: ndarray | None = None
    strength: float = 1.0


@dataclass(frozen=True)
class ObservationConfig:
    """Observation map policy. Ordinary fixed matrices use the LDS grid dimension.

    ``cluster`` retains the original per-cluster MNIW update. ``shared`` learns
    one MNIW posterior per output from all cluster responsibilities. ``fixed``
    holds the supplied map and noise covariance, defaulting to identity C and
    the emission's initial observation covariance. A calibrated PCA observation
    uses a rectangular fixed C and a separate waveform grid; Sigma can remain
    fixed or use one of the learned noise policies. A direct fixed affine
    decoder uses the generic `fixed_*` fields; the older `pca_*` fields remain
    readable for existing recipes. ``family='factor_analysis'`` uses the same
    affine grids but learns the intercept, rectangular C and diagonal Sigma.
    Factor-analysis policies can pair shared C/shared_diagonal Sigma while
    retaining cluster-specific intercepts (conjugate_batch, sequential online).
    The koopman family shares the intercept too and constrains the posterior
    loading mean to a learned orthonormal projection in a whitened basis.
    """
    scope: Literal['cluster', 'shared', 'fixed'] = 'cluster'
    C: ndarray | None = None
    Sigma: ndarray | None = None
    C_policy: MatrixPolicyConfig | None = None
    Sigma_policy: NoisePolicyConfig | None = None
    # Direct rectangular PCA observation y = pca_mean + C f + epsilon.
    # Set by with_pca_emission after independent minibatch calibration.
    pca_grid: ndarray | None = None
    pca_mean: ndarray | None = None
    pca_variances: ndarray | None = None
    # Generic fixed affine decoder metadata; PCA fields remain readable aliases.
    fixed_grid: ndarray | None = None
    fixed_offset: ndarray | None = None
    fixed_latent_covariance: ndarray | None = None
    # Factor analysis learns the affine decoder rather than freezing it.
    family: Literal['linear', 'factor_analysis', 'koopman'] = 'linear'
    factor_mean_precision: float = 1.0
    factor_loading_precision: float = 1.0
    # Fixed unwhitening basis. The learned rotation belongs to the fitted policy.
    koopman_basis: ndarray | None = None
    koopman_steps: int = KOOPMAN_STEPS
    koopman_freeze_rotation: bool = False
    # Neural front end to the identity observation. The network is learned at fit time.
    deep_koopman: dict | None = None
    # Optional sensor calibration for the disjoint switching and shared drift paths.
    koopman_drift: dict | None = None


@dataclass(frozen=True)
class DynamicsConfig:
    """Static/LDS controls; omitted MNIW degrees of freedom follow the schedule."""
    model_type: Literal['static', 'dynamic'] | list[Literal['static', 'dynamic']] | ndarray = 'dynamic'
    ini_gamma: ScalarOption = DEFAULT_GAMMA_PRIOR
    A_policy: MatrixPolicyConfig | None = None
    Gamma_policy: NoisePolicyConfig | None = None
    bound_gamma: Bounds = (1e-1, 1e2)
    annealing: BoolOption = True
    bayesian_params: bool = True
    estimation_limit: int | list[int | None] | ndarray | None = None
    # None selects a schedule-aware prior: 5 offline, 20 online.
    # An integer is always used exactly as supplied.
    free_deg_MNIV: int | None = None
    # conjugate_batch needs the whole sequence; online schedules apply the same
    # conjugate posterior one observation at a time (conjugate_sequential).
    lds_update: Literal['conjugate_sequential', 'conjugate_batch',
                        'natural_gradient', 'legacy'] = 'conjugate_sequential'
    lds_scoring: Literal['final', 'historical'] = 'final'
    # Fraction of each new batch's sufficient statistics in natural_gradient mode.
    lds_step_size: float = 0.2
    reest_conditions: list[int] = field(default_factory=lambda: [1, 20, 5])
    # Physical mode advances all component states on the shared observation grid.
    # Shared mode has one state path for all clusters; a label selects the dynamics moving it.
    clock: Literal['cluster-clock', 'cluster-clock-jump', 'physical-clock', 'shared-clock'] = 'cluster-clock'
    # Affine latent transition z_next = A z + b; b is zero when disabled.
    # When I-A is invertible its equilibrium is solve(I-A, b).
    constant_input: bool = False
    # Zero-centered Gaussian/matrix-normal intercept column prior precision.
    constant_input_strength: float = 1.0


@dataclass(frozen=True)
class AlignmentConfig:
    """Policy selection is separate from each inference call's warp request."""
    policy: Literal['gp', 'gp_flow', 'dtw_gp', 'none'] = 'gp'
    x_basis_warp: ndarray | list[ndarray] | None = None
    noise_warp: float = 0.05
    bound_noise_warp: Bounds = (1e-10, 1e10)
    recursive_warp: BoolOption = False
    warp_updating: BoolOption = False
    method_compute_warp: Literal['standard', 'greedy', 'greedy_bound'] = 'greedy'
    mode_warp: Literal['balanced', 'fine', 'rough'] = 'rough'
    flow_inducing: int = 10
    flow_features: int = 64
    flow_samples: int = 4
    flow_steps: int = 10
    flow_train_iter: int = 30
    flow_lengthscale: float = 0.2
    flow_amplitude: float = 0.1
    flow_lr: float = 0.03
    dtw_points: int = 24
    dtw_inducing: int = 10
    dtw_lengthscale: float = 0.2
    dtw_amplitude: float = 0.005
    dtw_anchor_noise: float = 0.0005


@dataclass(frozen=True)
class InferenceConfig:
    """Construction options and explicit dispatch to distinct existing schedules.

    schedule=None means select at the call site, as legacy experiments do.
    One warp flag controls alignment for either inference schedule.
    offline_strategy selects the batch optimizer independently of LDS updates.
    Options that tune the offline optimizer (offline_strategy, it_limit,
    n_explore_steps, the candidate-search and split_merge settings) are ignored by
    the online schedules, so one recipe runs under every schedule. Online-only
    requests (force_model, minibatch, classify, online_history_limit) are errors
    offline, because they cannot be honoured there.
    """
    batch: int | None = None
    reestimate_initial_params: bool = False
    n_explore_steps: int = 10
    offline_representer_selection: Literal['sorted', 'fixed'] = 'sorted'
    schedule: Literal['online', 'online_fast', 'offline'] | None = None
    hard_assignments: bool = True
    warp: bool = False
    force_model: int | None = None
    minibatch: int = 0
    classify: bool = False
    it_limit: int | None = None
    # Structure decisions (birth, absorb, reallocation, split/merge) divide each
    # output's LDS parameter KL by d ** birth_lds_kl_exponent, d being that
    # output's latent state dimension: 1 is the per-dimension score, 0.5 a
    # square-root tempering, 0 the raw KL. False scores with the raw ELBO.
    # Reported ELBOs and parameter posteriors are never tempered.
    birth_lds_kl_per_dimension: bool = True
    birth_lds_kl_exponent: float = 1.0
    offline_strategy: Literal['legacy', 'split_merge'] = 'legacy'
    offline_candidate_search: Literal['score_guided', 'noise_aware', 'dynamics', 'combined', 'legacy'] = 'combined'
    # Relative split/merge screening quotas: score_guided, noise_aware, dynamics.
    proposal_family_weights: tuple[float, float, float] = (1., 1., 1.)
    split_merge_refine_steps: int = 3
    split_merge_stability_patience: int = 3
    split_merge_score_rtol: float = 1e-3
    # Global stick solver of the left_to_right topology; inactive with ergodic.
    # The default since 2026-12. A recipe without the field means 'quadrature',
    # the solver of every recipe saved before then, so those replay unchanged.
    ordered_hdp_solver: Literal['quadrature', 'row_ratio'] = 'row_ratio'
    # Number of complete online prefix snapshots retained for diagnostics.
    online_history_limit: int | None = None
    # Reverse a selected batch or shift the first round of family quotas.
    proposal_order: Literal['standard', 'reverse', 'noise_first', 'dynamics_first'] = 'standard'
    # Optional cheap structural screening. The retained posterior is still refined.
    gate_screen_rounds: int | None = None

    def __post_init__(self):
        if self.offline_candidate_search == 'legacy':
            object.__setattr__(self, 'offline_candidate_search', 'score_guided')

    def run(self, model, x, y):
        """Run one existing entry point; never combine or reorder schedules."""
        from ._validation import validate_inference
        validate_inference(self)
        from ..inference import OnlineInference, OfflineInference
        if self.schedule == 'offline':
            return OfflineInference(model).fit(x, y, self.it_limit, self.warp)
        if self.schedule in ('online', 'online_fast'):
            engine = OnlineInference(model)
            method = engine.update if self.schedule == 'online' else engine.update_fast
            return method(x, y, self.warp, self.force_model, self.minibatch, self.classify)
        raise ValueError('Select an inference schedule before calling run()')


@dataclass(frozen=True)
class MultiOutputConfig:
    """Output count, existing weighting, shared fitting and output reduction."""
    n_outputs: int = 1
    share_gp: bool = False
    use_snr: bool = True
    reduce_outputs: bool = False
    reduce_outputs_ratio: float = 1.0


@dataclass(frozen=True)
class NoisePriorConfig:
    """Where the centres of the LDS noise priors come from.

    ``'given'`` keeps the Sigma/Gamma values the recipe supplies. ``'d0'`` estimates them from the data
    passed to fit (``hdpgpc.model_selection._noise_base``): within-regime one-step increments of the latent
    codes give D0, and Gamma_hat = floor(D0 + 2 D1). Then Sigma = sigma * (C D0 C^T + c P_perp) and
    Gamma = gamma * Gamma_hat. sigma and gamma are the --sigma-prior/--gamma-prior multipliers; their ratio
    sets how much of the observed change the dynamics must explain. 'd0' needs a dynamic LDS with explicit
    observation policies, one output, and a fit batch (not a first online update).
    """
    base: Literal['given', 'd0'] = 'given'
    sigma: float = 1.0
    gamma: float = 1.0
    trim: float = 16.0
    floor: float = 1e-3
    max_components: int = 20


@dataclass(frozen=True)
class NumericalConfig:
    """Legacy CUDA flag plus opt-in process-wide reproducibility controls.

    None does not reset an existing RNG, thread count, dtype or determinism flag.
    Jitter/solver settings remain internal constants rather than new variation.
    """
    cuda: bool = False
    seed: int | None = None
    num_threads: int | None = None
    dtype: Literal['float64'] | None = None
    deterministic: bool | None = None

    def apply(self):
        from ._validation import validate_numerics
        validate_numerics(self)
        if all(v is None for v in (self.seed, self.num_threads, self.dtype, self.deterministic)):
            return
        import torch
        if self.seed is not None:
            import random
            import numpy as np
            import pyro
            random.seed(self.seed)
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)
            pyro.set_rng_seed(self.seed)
        if self.num_threads is not None:
            torch.set_num_threads(self.num_threads)
        if self.dtype is not None:
            torch.set_default_dtype(torch.float64)
        if self.deterministic is not None:
            torch.use_deterministic_algorithms(self.deterministic)


SECTIONS = {'hdp': HDPConfig, 'emission': GPEmissionConfig, 'observation': ObservationConfig,
            'dynamics': DynamicsConfig,
            'alignment': AlignmentConfig, 'inference': InferenceConfig,
            'multi_output': MultiOutputConfig, 'numerics': NumericalConfig,
            'noise_prior': NoisePriorConfig}
NON_CONSTRUCTOR = {'alignment': {'policy', 'flow_inducing', 'flow_features',
                                 'flow_samples', 'flow_steps', 'flow_train_iter',
                                 'flow_lengthscale', 'flow_amplitude', 'flow_lr',
                                 'dtw_points', 'dtw_inducing',
                                 'dtw_lengthscale', 'dtw_amplitude', 'dtw_anchor_noise'},
                   'inference': {'schedule', 'warp', 'force_model', 'minibatch', 'classify', 'it_limit'},
                   'numerics': {'seed', 'num_threads', 'dtype', 'deterministic'},
                   'observation': {'C_policy', 'Sigma_policy',
                                   'family', 'factor_mean_precision', 'factor_loading_precision',
                                   'koopman_basis', 'koopman_steps', 'koopman_freeze_rotation', 'koopman_drift', 'deep_koopman',
                                   'pca_grid', 'pca_mean', 'pca_variances',
                                   'fixed_grid', 'fixed_offset', 'fixed_latent_covariance'},
                   'dynamics': {'A_policy', 'Gamma_policy'},
                   'noise_prior': {'base', 'sigma', 'gamma', 'trim', 'floor', 'max_components'}}


def resolved_lds_policies(config):
    """Translate the older paired observation scope into independent policies."""
    obs, dynamics = config.observation, config.dynamics
    A = dynamics.A_policy or MatrixPolicyConfig()
    Gamma = dynamics.Gamma_policy or NoisePolicyConfig()
    if obs.C_policy is not None or obs.Sigma_policy is not None:
        C = obs.C_policy or MatrixPolicyConfig()
        Sigma = obs.Sigma_policy or NoisePolicyConfig()
    else:
        C = MatrixPolicyConfig(mode=obs.scope, value=obs.C)
        Sigma = NoisePolicyConfig(mode=obs.scope, value=obs.Sigma)
    return {'A': A, 'Gamma': Gamma, 'C': C, 'Sigma': Sigma}


@dataclass(frozen=True, eq=False)
class HDPGPCConfig:
    """Serializable construction recipe, not a fitted model or checkpoint.

    Compose typed sections for an experiment. build_model creates native state.
    Missing scientific
    initialization values stay None until supplied, and fail clearly at build.
    """
    x_basis: ndarray | list[ndarray] | None = None
    verbose: Literal['silent', 'progress', 'debug'] | bool = False
    hdp: HDPConfig = field(default_factory=HDPConfig)
    emission: GPEmissionConfig = field(default_factory=GPEmissionConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    multi_output: MultiOutputConfig = field(default_factory=MultiOutputConfig)
    numerics: NumericalConfig = field(default_factory=NumericalConfig)
    noise_prior: NoisePriorConfig = field(default_factory=NoisePriorConfig)

    def __post_init__(self):
        self.validate()

    def __eq__(self, other):
        if not isinstance(other, HDPGPCConfig):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    __hash__ = None

    def validate(self, *, for_build=False):
        from ._validation import validate
        validate(self, for_build=for_build)
        return self




    def build_model(self, *, schedule=None):
        """Construct native state; pass a schedule for an unselected online call."""
        self.validate(for_build=True)
        from ..model._state import ModelState
        self.numerics.apply()
        return ModelState(self, schedule=schedule)

    def to_dict(self):
        from ._codec import encode
        self.validate()
        memo = {}
        return {'schema_version': 1, 'x_basis': encode(self.x_basis, memo), 'verbose': encode(self.verbose, memo),
                **{name: {f.name: encode(getattr(getattr(self, name), f.name), memo) for f in fields(typ)
                       if not (name == 'inference' and (
                           (f.name == 'online_history_limit' and self.inference.online_history_limit is None)
                           or (f.name == 'offline_candidate_search' and self.inference.offline_candidate_search == 'combined')
                           # omitted 'quadrature' is how recipes saved before 2026-12 spell it
                           or (f.name == 'ordered_hdp_solver' and self.inference.ordered_hdp_solver == 'quadrature')
                           or (f.name == 'gate_screen_rounds' and self.inference.gate_screen_rounds is None)
                           or (f.name == 'proposal_order' and self.inference.proposal_order == 'standard')
                           or (f.name == 'proposal_family_weights' and tuple(self.inference.proposal_family_weights) == (1.,1.,1.))
                           or (f.name == 'birth_lds_kl_exponent' and self.inference.birth_lds_kl_exponent == 1.0)))
                       and not (name == 'hdp' and (
                           (f.name == 'persistence_gate' and self.hdp.persistence_gate == 'none')
                           or (f.name == 'gate_weight_scale' and self.hdp.gate_weight_scale == 1.0)))
                       and not (name == 'observation' and self.observation.family != 'koopman'
                                and f.name in ('koopman_basis', 'koopman_steps'))
                       and not (name == 'observation' and f.name == 'koopman_freeze_rotation'
                                and not self.observation.koopman_freeze_rotation)
                       and not (name == 'observation' and f.name == 'koopman_drift'
                                and self.observation.koopman_drift is None)
                       and not (name == 'observation' and f.name == 'deep_koopman'
                                and self.observation.deep_koopman is None)
                       and not (name == 'dynamics' and (
                           (f.name == 'clock' and self.dynamics.clock == 'cluster-clock')
                           or (f.name == 'constant_input' and not self.dynamics.constant_input)
                           or (f.name == 'constant_input_strength'
                               and self.dynamics.constant_input_strength == 1.0)))}
                   for name, typ in SECTIONS.items()
                   # the default noise prior is left out, so earlier recipes serialize unchanged
                   if not (name == 'noise_prior' and self.noise_prior == NoisePriorConfig())}}

    @classmethod
    def from_dict(cls, data):
        from ._codec import decode
        if not isinstance(data, dict) or type(data.get('schema_version')) is not int or data['schema_version'] != 1:
            raise ValueError('Expected configuration schema_version=1')
        unknown = set(data) - {'schema_version', 'x_basis', 'verbose'} - set(SECTIONS)
        if unknown:
            raise ValueError('Unknown configuration sections: ' + ', '.join(sorted(unknown)))
        memo = {}
        options = {k: decode(data[k], memo) for k in ('x_basis', 'verbose') if k in data}
        for name, typ in SECTIONS.items():
            section = data.get(name, {})
            if name == 'inference' and isinstance(section, dict):
                old_key = 'birth_lds_kl_per_sqrt_point'
                new_key = 'birth_lds_kl_per_dimension'
                if old_key in section:
                    section = dict(section)
                    old_value = section.pop(old_key)
                    if new_key in section and section[new_key] != old_value:
                        raise ValueError('Conflicting LDS dimension normalization settings')
                    section.setdefault(new_key, old_value)
                if 'ordered_hdp_solver' not in section:
                    # Recipes saved before row_ratio became the default omit their quadrature solver.
                    section = {**section, 'ordered_hdp_solver': 'quadrature'}
            if not isinstance(section, dict) or set(section) - {f.name for f in fields(typ)}:
                raise ValueError('Unknown or malformed configuration section: ' + name)
            options[name] = typ(**{f.name: decode(section[f.name], memo) for f in fields(typ) if f.name in section})
        return cls(**options)

    def to_yaml(self):
        """Emit stable JSON syntax, a YAML 1.2 subset, without a YAML dependency."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + '\n'

    @classmethod
    def from_yaml(cls, text):
        """Read emitted YAML; general block YAML requires optional PyYAML."""
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            try:
                import yaml
            except ImportError as error:
                raise ImportError('Block YAML requires PyYAML; emitted JSON-form YAML needs no extra dependency') from error
            data = yaml.safe_load(text)
        return cls.from_dict(data)


def _initialization_options(config, *, schedule=None):
    """Private expansion into algorithm locals; preserve cross-field aliasing."""
    config.validate(for_build=True)
    if schedule is None:
        schedule = config.inference.schedule or 'offline'
    if schedule not in ('offline', 'online', 'online_fast'):
        raise ValueError('Unknown inference schedule')
    if config.observation.deep_koopman is not None and schedule != 'offline':
        raise ValueError('Deep Koopman requires offline split_merge')
    if config.observation.koopman_drift is not None and schedule != 'offline':
        raise ValueError('Koopman drift requires offline split_merge')
    if config.inference.online_history_limit is not None and schedule == 'offline':
        raise ValueError('online_history_limit requires an online schedule')
    if config.hdp.transition_topology == 'left_to_right' and schedule != 'offline':
        raise ValueError('left_to_right currently requires offline split_merge inference')
    if config.hdp.persistence_gate != 'none' and schedule != 'offline':
        raise ValueError('persistence_gate requires offline split_merge inference')
    if config.dynamics.clock == 'shared-clock' and schedule != 'offline':
        raise ValueError('shared-clock requires offline split_merge inference')
    result = {'x_basis': config.x_basis, 'verbose': config.verbose}
    for name in SECTIONS:
        section = getattr(config, name)
        result.update({f.name: getattr(section, f.name) for f in fields(section)
                       if f.name not in NON_CONSTRUCTOR.get(name, ())})
    # Schedule-aware resolution of model options whose form depends on the schedule.
    if result['free_deg_MNIV'] is None:
        result['free_deg_MNIV'] = 5 if schedule == 'offline' else 20
    if schedule != 'offline' and result['lds_update'] == 'conjugate_batch':
        result['lds_update'] = 'conjugate_sequential'
    from ..alignment import GPAlignment, NoAlignment
    if config.alignment.policy == 'none':
        result['alignment'] = NoAlignment()
    elif config.alignment.policy == 'gp_flow':
        from ..alignment._flow_integration import GPFlowAlignment
        result['alignment'] = GPFlowAlignment(config.alignment)
    elif config.alignment.policy == 'dtw_gp':
        from ..alignment._dtw_integration import DTWGPAlignment
        result['alignment'] = DTWGPAlignment(config.alignment)
    else:
        result['alignment'] = GPAlignment()
    return deepcopy(result)
