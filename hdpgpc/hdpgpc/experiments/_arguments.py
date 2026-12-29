"""Common experiment controls; these are example defaults, not model defaults."""
import argparse
import math

NOISE_MODES = ('fixed', 'cluster', 'cluster_diagonal', 'shared', 'shared_diagonal')


class ExplicitValue(argparse.Action):
    """Store the value and record that it was given on the command line (``<dest>_explicit``).

    --sigma-prior and --gamma-prior hold the runner's given centres by default; under the d0 base an
    unset flag falls back to the runner's d0 multiplier instead, so the two defaults can differ.
    """

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f'{self.dest}_explicit', True)


def _explicit(args, name):
    return bool(getattr(args, f'{name}_explicit', False))


def ordered_solver(args):
    """The stick solver actually used: the flag's value for left_to_right, inactive quadrature otherwise."""
    if getattr(args, 'transition_topology', 'ergodic') != 'left_to_right':
        return 'quadrature'
    return getattr(args, 'ordered_hdp_solver', 'row_ratio')


def noise_multipliers(args):
    """The --noise-base d0 multipliers: explicit flags, otherwise the runner's d0 defaults."""
    from .._defaults import D0_SIGMA_PRIOR, D0_GAMMA_PRIOR
    sigma = args.sigma_prior if _explicit(args, 'sigma_prior') else getattr(args, 'd0_sigma_prior', D0_SIGMA_PRIOR)
    gamma = (args.gamma_prior if _explicit(args, 'gamma_prior') and args.gamma_prior is not None
             else getattr(args, 'd0_gamma_prior', D0_GAMMA_PRIOR))
    return float(sigma), float(gamma)


def add_dynamics_clock_argument(parser):
    parser.add_argument('--dynamics-clock', '--dynamical-clock',
                        choices=('cluster-clock', 'cluster-clock-jump', 'physical-clock', 'shared-clock'),
                        default='cluster-clock', help='Retained observations, contiguous bouts with independent starts, '
                        'one chain per cluster on a regular sampling clock, or one state path shared by all clusters '
                        '(shared-clock: offline split_merge with an affine decoder).')


def with_noise_prior(config, args):
    """Install the d0 noise base with its multipliers (see noise_multipliers).

    A static arm (A fixed at 0, or model_type static) has no one-step change to measure and keeps the
    runner's own centres, so one invocation can fit dynamic and static arms side by side. By default
    (--noise-base not given) d0 also skips arms without a calibrated affine map, such as GP waveforms,
    where it has not been studied; an explicit --noise-base d0 installs it on every dynamic arm.
    """
    from dataclasses import replace
    import numpy as np
    from ..config import NoisePriorConfig
    if getattr(args, 'noise_base', 'given') == 'given':
        return config
    dynamics = config.dynamics
    types = dynamics.model_type if isinstance(dynamics.model_type, (list, np.ndarray)) else [dynamics.model_type]
    A = dynamics.A_policy
    if any(t == 'static' for t in types) or (
            A is not None and A.mode == 'fixed' and A.value is not None and not np.any(A.value)):
        return config
    C = config.observation.C_policy
    if not _explicit(args, 'noise_base') and (C is None or C.value is None or config.alignment.policy not in ('none', None)):
        return config
    sigma, gamma = noise_multipliers(args)
    return replace(config, noise_prior=NoisePriorConfig(base=args.noise_base, sigma=sigma, gamma=gamma))


def add_model_arguments(parser):
    """HDP, dynamics and proposal controls shared by batch experiment runners."""
    from ..inference._proposal_quotas import canonical_name
    parser.add_argument('--offline-candidate-search', '--candidate-search', type=canonical_name,
                        choices=('score_guided', 'noise_aware', 'dynamics', 'combined'), default='combined',
                        help='Candidate screening family; combined shares quotas (default). legacy aliases score_guided.')
    parser.add_argument('--proposal-family-weights', type=float, nargs=3, default=(1.,1.,1.),
                        metavar=('SCORE', 'NOISE', 'DYNAMICS'),
                        help='Combined screening quotas in family order (default: 1 1 1); zero disables a family.')
    parser.add_argument('--offline-representer-selection', choices=('sorted', 'fixed'), default='sorted',
                        help='Reselect offline representatives by score, or preserve their initial seeds.')
    parser.add_argument('--split-merge-refine-steps', type=int, default=3,
                        help='Local refinement passes per split/merge branch (default: %(default)s).')
    parser.add_argument('--split-merge-stability-patience', type=int, default=3,
                        help='Consecutive stable outer iterations required to stop (default: 3).')
    parser.add_argument('--split-merge-score-rtol', type=float, default=1e-3,
                        help='Relative score-change tolerance with stable responsibilities (default: 0.001).')
    parser.add_argument('--iterations', type=int, default=30)
    parser.add_argument('--max-clusters', type=int, default=30)
    parser.add_argument('--hdp-preset', choices=(
        'less', 'less_extra_sticky', 'balanced', 'balanced_sticky', 'more', 'more_sticky',
        'more_extra_sticky', 'max'), default='max',
        help='HDP concentration preset. With HMM assignments: gamma=1 and transAlpha 30/10/3/0.01 for '
             'less/balanced/more/max; *_sticky adds kappa=1000 and *_extra_sticky kappa=10000. Finer '
             'states come mainly from a smaller --sigma-prior. See docs/hdp_presets.md.')
    parser.add_argument('--transition-topology', '--topology', choices=('ergodic', 'left_to_right'), default='ergodic',
                        help='Left-to-right requires HMM assignments and offline split_merge; regimes cannot recur.')
    parser.add_argument('--persistence-gate', choices=('none', 'constant', 'recurrent'), default='none',
                        help="Replace the sticky mass by a learned gate: 'recurrent' lets the latent state set the "
                             "probability of leaving a regime, 'constant' learns one probability per regime. Needs "
                             'affine observations, offline split_merge and a preset without _sticky.')
    parser.add_argument('--gate-weight-scale', type=float, default=1.0,
                        help='Prior deviation of the recurrent gate weights (default: 1).')
    parser.add_argument('--ordered-hdp-solver', '--ordered-hpd-solver',
                        choices=('quadrature', 'row_ratio'), default='row_ratio', action=ExplicitValue,
                        help='Global stick update for left_to_right: row_ratio (default since 2026-12; direct '
                             'gradient, audited, with quadrature as its fallback) or quadrature (finite differences; '
                             'much slower on left-to-right fits). Inactive with ergodic topology. '
                             'See docs/transition_topology.md.')
    parser.add_argument('--lds-degrees', '--lds-degrees-of-freedom', type=int, default=10)
    add_dynamics_clock_argument(parser)
    from .._defaults import D0_SIGMA_PRIOR, D0_GAMMA_PRIOR
    parser.add_argument('--noise-base', choices=('given', 'd0'), default='d0', action=ExplicitValue,
                        help="Centres of the LDS noise priors (default: d0). 'd0' estimates them from the fitted "
                        'data (within-regime one-step latent change); --sigma-prior and --gamma-prior then multiply '
                        'those estimates in every domain alike, defaulting to the runner\'s d0 multipliers '
                        "(generally 1 and 0.1). 'given' restores the runner's own centres. Static arms (A fixed at 0) "
                        "always keep 'given'; arms without a calibrated affine map (GP waveforms) keep it unless "
                        "d0 is passed explicitly.")
    parser.set_defaults(d0_sigma_prior=D0_SIGMA_PRIOR, d0_gamma_prior=D0_GAMMA_PRIOR)
    parser.add_argument('--constant-input', '--latent-equilibrium', dest='constant_input',
                        action=argparse.BooleanOptionalAction, default=False,
                        help='Learn an affine latent transition A z + b; a stable A permits a learned equilibrium.')
    parser.add_argument('--constant-input-strength', '--latent-equilibrium-strength',
                        dest='constant_input_strength', type=float, default=1.0,
                        help='Zero-centered latent intercept prior precision (default: 1).')
    parser.add_argument('--exploration-steps', type=int, default=10)
    parser.add_argument('--hard-assignments', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--birth-lds-kl-per-dimension', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--birth-lds-kl-exponent', type=float, default=1.0,
                        help='Structure scores divide the LDS KL by state dimension ** this (default: 1).')
    parser.add_argument('--verbose', choices=('silent', 'progress', 'debug'), default='progress')


def add_common_arguments(parser, *, defaults=None, ordered=False):
    from ._prior_screen import add_screen_arguments
    add_screen_arguments(parser)
    parser.add_argument('--schedule', choices=('offline', 'online', 'online_fast'), default='offline')
    parser.add_argument('--offline-strategy', choices=('legacy', 'split_merge'), default='legacy',
                        help='Offline optimizer: sequential birth/deletion or transactional group split/merge.')
    add_model_arguments(parser)
    parser.add_argument('--lds-update', choices=('conjugate_batch', 'conjugate_sequential',
                                               'natural_gradient', 'legacy'), default=None)
    parser.add_argument('--lds-scoring', choices=('final', 'historical'), default='final')
    parser.add_argument('--lds-step-size', type=float, default=.2)
    parser.add_argument('--online-history-limit', type=int, default=None,
                        help='Keep this many full streaming score and label snapshots.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fit-gp', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--fixed-gp-hyperparameters', dest='fit_gp', action='store_false', help=argparse.SUPPRESS)
    parser.add_argument('--alignment', choices=('none', 'dtw_gp', 'gp_flow', 'gp'), default='none')
    parser.add_argument('--warp', action=argparse.BooleanOptionalAction, default=None,
                        help='Enable alignment (DTW-GP when none selected); --no-warp disables it.')
    parser.add_argument('--normalize-samples', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--plots', '--save-plots', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--min-cluster-samples', type=int, default=1,
                        help='Minimum final assigned sample count for cluster detail plots (default: 1).')
    parser.add_argument('--projection-plots', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--projection-3d', action=argparse.BooleanOptionalAction, default=False,
                        help='Save an interactive HTML projection for single-output fixed affine fits.')
    parser.add_argument('--lds-plots', '--plot-lds', action=argparse.BooleanOptionalAction, default=ordered)
    parser.add_argument('--lds-dynamics-plots', '--plot-lds-dynamics',
                        action=argparse.BooleanOptionalAction, default=ordered)
    parser.add_argument('--warp-plots', '--plot-warps', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--birth-plots', type=int, default=0)
    parser.add_argument('--resume', action='store_true')
    if defaults:
        parser.set_defaults(**defaults)
    return parser


def inference_config(args, *, schedule, warp, refine_default=3, patience_default=3):
    """Build the shared inference section while preserving study-specific defaults."""
    from ..config import InferenceConfig
    return InferenceConfig(
        schedule=schedule, warp=warp, hard_assignments=args.hard_assignments,
        online_history_limit=getattr(args, 'online_history_limit', None),
        offline_strategy=getattr(args, 'offline_strategy', 'legacy'),
        ordered_hdp_solver=ordered_solver(args),
        offline_candidate_search=getattr(args, 'offline_candidate_search', 'combined'),
        gate_screen_rounds=getattr(args, 'gate_screen_rounds', None),
        proposal_order=getattr(args, 'proposal_order', 'standard'),
        proposal_family_weights=tuple(getattr(args, 'proposal_family_weights', (1., 1., 1.))),
        offline_representer_selection=getattr(args, 'offline_representer_selection', 'sorted'),
        split_merge_refine_steps=getattr(args, 'split_merge_refine_steps', refine_default),
        split_merge_stability_patience=getattr(args, 'split_merge_stability_patience', patience_default),
        split_merge_score_rtol=getattr(args, 'split_merge_score_rtol', 1e-3),
        birth_lds_kl_per_dimension=args.birth_lds_kl_per_dimension,
        birth_lds_kl_exponent=getattr(args, 'birth_lds_kl_exponent', 1.0),
        n_explore_steps=args.exploration_steps,
        it_limit=args.iterations if schedule == 'offline' else None)


def persistence_gate_options(args):
    """HDPConfig fields of the persistence gate."""
    return dict(persistence_gate=getattr(args, 'persistence_gate', 'none'),
                gate_weight_scale=getattr(args, 'gate_weight_scale', 1.0))


def numerical_config(args):
    """Use the same reproducible CPU settings across experiment families."""
    from ..config import NumericalConfig
    return NumericalConfig(seed=args.seed, num_threads=1, dtype='float64', deterministic=True)


def alignment_policy(args):
    if args.warp is False:
        return 'none'
    return 'dtw_gp' if args.warp and args.alignment == 'none' else args.alignment


def lds_update(args):
    update = args.lds_update or ('conjugate_batch' if args.schedule == 'offline' else 'conjugate_sequential')
    if update == 'conjugate_batch' and args.schedule != 'offline':
        raise ValueError('conjugate_batch requires --schedule offline')
    return update


def validate_common(args):
    history = getattr(args, 'online_history_limit', None)
    if history is not None and (history < 1 or args.schedule == 'offline'):
        raise ValueError('--online-history-limit requires a positive value and an online schedule')
    from ._prior_screen import validate_screen_arguments
    validate_screen_arguments(args)
    weights = getattr(args, 'proposal_family_weights', (1.,1.,1.))
    if len(weights) != 3 or any(not math.isfinite(value) or value < 0 for value in weights) or not any(weights):
        raise ValueError('proposal-family-weights requires three finite nonnegative values with positive total')
    strength = getattr(args, 'constant_input_strength', 1.0)
    if not math.isfinite(strength) or strength <= 0:
        raise ValueError('constant-input-strength must be finite and positive')
    topology = getattr(args, 'transition_topology', 'ergodic')
    if (_explicit(args, 'ordered_hdp_solver') and getattr(args, 'ordered_hdp_solver', None) == 'row_ratio'
            and topology != 'left_to_right'):
        raise ValueError('--ordered-hdp-solver row_ratio requires --transition-topology left_to_right')
    if topology == 'left_to_right' and (
            args.schedule != 'offline' or args.offline_strategy != 'split_merge'):
        raise ValueError('left_to_right requires --schedule offline --offline-strategy split_merge')
    gate = getattr(args, 'persistence_gate', 'none')
    scale = getattr(args, 'gate_weight_scale', 1.0)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('gate-weight-scale must be finite and positive')
    if gate != 'recurrent' and scale != 1.0:
        raise ValueError('--gate-weight-scale requires --persistence-gate recurrent')
    if gate != 'none' and getattr(args, 'dynamics_clock', None) == 'physical-clock':
        raise ValueError('--persistence-gate does not support physical-clock')
    if (gate != 'none' or getattr(args, 'dynamics_clock', None) == 'shared-clock') and topology != 'ergodic':
        raise ValueError('Persistence gates and shared-clock require ergodic topology')
    if gate != 'none' and (args.schedule != 'offline' or args.offline_strategy != 'split_merge'):
        raise ValueError('--persistence-gate requires --schedule offline --offline-strategy split_merge')
    if gate != 'none' and 'sticky' in args.hdp_preset:
        raise ValueError('--persistence-gate replaces the sticky mass: use --hdp-preset less, balanced, more or max')
    if getattr(args, 'min_cluster_samples', 1) < 1:
        raise ValueError('min_cluster_samples must be a positive integer')
    if (args.iterations < 1 or (args.max_clusters is not None and args.max_clusters < 1) or args.lds_degrees < 3
            or args.exploration_steps < 1 or args.birth_plots < 0
            or not math.isfinite(args.lds_step_size) or not 0 < args.lds_step_size <= 1
            or not 0 <= args.seed < 2**32):
        raise ValueError('Invalid iteration, cluster, LDS, exploration or seed controls')
    lds_update(args)
    if getattr(args, 'split_merge_refine_steps', 3) < 1:
        raise ValueError('split_merge_refine_steps must be positive')
    if getattr(args, 'split_merge_stability_patience', 3) < 1:
        raise ValueError('split_merge_stability_patience must be positive')
    score_rtol = getattr(args, 'split_merge_score_rtol', 1e-3)
    if not math.isfinite(score_rtol) or score_rtol < 0:
        raise ValueError('split_merge_score_rtol must be finite and nonnegative')
    if getattr(args, 'offline_strategy', 'legacy') == 'split_merge' and args.schedule != 'offline':
        raise ValueError('split_merge strategy requires --schedule offline')


def validate_affine(args):
    if alignment_policy(args) != 'none' or args.fit_gp:
        raise ValueError('Fixed affine observations require --no-warp and --no-fit-gp')
    if args.lds_scoring != 'final' or args.lds_update == 'legacy':
        raise ValueError('Fixed affine observations require final LDS scoring and a non-legacy update')
