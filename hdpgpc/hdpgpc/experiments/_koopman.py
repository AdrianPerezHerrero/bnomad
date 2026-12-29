"""Common argument and artifact handling for the in-fit Koopman emission."""
from dataclasses import replace

import numpy as np

from .._defaults import KOOPMAN_STEPS
from ..config import with_koopman_emission
from ..emissions import estimate_koopman_observation
from ..emissions._deep_koopman import weight_start


def add_arguments(parser, *, select_deep=True):
    from argparse import SUPPRESS
    parser.add_argument('--koopman-steps', type=int, default=SUPPRESS,
                        help='Maximum trust-region steps per shared emission update; each update stops earlier '
                             f'once its rotation is stationary (default {KOOPMAN_STEPS}).')
    parser.add_argument('--koopman-rank', type=int, default=SUPPRESS,
                        help='Whitening rank cap before fitting the subspace (default max(64, components)).')
    if select_deep:
        parser.add_argument('--koopman-deep', action='store_true', default=SUPPRESS,
                            help='Use a variational neural code with identity C (offline split_merge).')
    parser.add_argument('--deep-epochs', type=int, default=SUPPRESS, help='Reconstruction pretraining epochs (100).')
    parser.add_argument('--deep-initialization', choices=('random', 'pca'), default=SUPPRESS,
                        help='Initial MLP weights before pretraining (default pca).')
    parser.add_argument('--deep-pretrain-seed', type=int, default=SUPPRESS,
                        help='Seed calibration rows, random weights or feature directions, and pretraining order '
                             '(default: --seed).')
    parser.add_argument('--deep-init-seed', type=int, default=SUPPRESS,
                        help='Override only the initial MLP weights of --deep-initialization random '
                             '(default: --deep-pretrain-seed).')
    parser.add_argument('--deep-steps', type=int, default=SUPPRESS,
                        help='Neural gradient steps per retained partition (5). Zero freezes the network.')
    parser.add_argument('--deep-rounds', type=int, default=SUPPRESS, help='Maximum neural update rounds (10).')
    parser.add_argument('--deep-samples', type=int, default=SUPPRESS, help='MC samples per observation (2).')
    parser.add_argument('--deep-learning-rate', type=float, default=SUPPRESS, help='Neural Adam rate (0.001).')
    parser.add_argument('--deep-beta-features', type=int, default=SUPPRESS,
                        help='Use a beta-process residual with this many candidate features. '
                             'Zero selects an affine code. PCA replaces MLP pretraining.')
    parser.add_argument('--deep-beta-mass', type=float, default=SUPPRESS,
                        help='Beta-process mass per decoder channel (2).')
    parser.add_argument('--deep-slab-scale', type=float, default=SUPPRESS,
                        help='Active weight prior SD relative to each channel SD (0.3).')


def validate(args):
    if getattr(args, 'koopman_deep', False):
        if not hasattr(args, 'deep_beta_features') and (
                hasattr(args, 'deep_beta_mass') or hasattr(args, 'deep_slab_scale')):
            raise ValueError('Adaptive prior options require --deep-beta-features')
        if hasattr(args, 'deep_beta_features') and (
                getattr(args, 'deep_initialization', 'pca') != 'pca' or hasattr(args, 'deep_init_seed')):
            raise ValueError('--deep-beta-features always starts from PCA. --deep-initialization random '
                             'and --deep-init-seed only apply to the MLP')
        if hasattr(args, 'deep_init_seed') and getattr(args, 'deep_initialization', None) != 'random':
            raise ValueError('--deep-init-seed requires --deep-initialization random')
        for key in ('deep_init_seed', 'deep_pretrain_seed'):
            if not 0 <= getattr(args, key, 0) < 2**32:
                raise ValueError(f"--{key.replace('_', '-')} must be in [0, 2**32)")
        if (args.schedule != 'offline' or args.offline_strategy != 'split_merge'
                or args.lds_update not in (None, 'conjugate_batch')):
            raise ValueError('--koopman-deep requires offline split_merge and conjugate_batch')
        if getattr(args, 'c_mode', None) not in (None, 'fixed') or args.sigma_mode != 'shared_diagonal':
            raise ValueError('--koopman-deep uses --c-mode fixed and --sigma-mode shared_diagonal')
        if any(hasattr(args, name) for name in ('koopman_rank', 'koopman_steps', 'koopman_freeze_rotation')):
            raise ValueError('Affine rotation controls are incompatible with --koopman-deep')
        if getattr(args, 'screen_priors', False):
            raise ValueError('Prior screening is unavailable for joint deep fits')
        return
    if any(key.startswith('deep_') for key in vars(args)):
        raise ValueError('Deep training controls require --koopman-deep')
    if getattr(args, 'koopman_steps', KOOPMAN_STEPS) < 1:
        raise ValueError('--koopman-steps must be positive')
    if getattr(args, 'c_mode', None) not in (None, 'shared') or args.sigma_mode != 'shared_diagonal':
        raise ValueError('Koopman uses --c-mode shared and --sigma-mode shared_diagonal')
    if args.schedule == 'offline' and args.lds_update not in (None, 'conjugate_batch'):
        raise ValueError('The shared Koopman emission requires --lds-update conjugate_batch offline')
    if args.schedule != 'offline' and args.lds_update not in (None, 'conjugate_sequential'):
        raise ValueError('The shared Koopman emission uses sequential updates online')


def initialize(values, grid, args, components):
    if getattr(args, 'koopman_deep', False):
        from ..emissions import deep_koopman_observation
        return deep_koopman_observation(grid, components=components,
            max_samples=args.calibration_samples, sampling=args.calibration_sampling or 'uniform',
            random_state=args.seed, noise_floor=args.noise_floor,
            **{k[5:]: v for k, v in vars(args).items() if k.startswith('deep_')})
    drift = getattr(args, 'separate_drift', False)
    return estimate_koopman_observation(values, grid, components=components, separate_drift=drift,
        **{k: getattr(args, k) for k in ('drift_timescale', 'drift_lag', 'drift_threshold')
           if drift and getattr(args, k, None) is not None},
        max_samples=args.calibration_samples, sampling=args.calibration_sampling or 'uniform',
        random_state=args.seed, noise_floor=args.noise_floor,
        whitening_components=getattr(args, 'koopman_rank', None))


def configure(config, decoder, args):
    """The calling recipe already scaled Sigma and selected the dynamics."""
    scaled = replace(decoder, Sigma=config.observation.Sigma_policy.value)
    if getattr(args, 'koopman_deep', False):
        from ..config import with_deep_koopman_emission
        learned = with_deep_koopman_emission(config, scaled)
    else:
        learned = with_koopman_emission(config, scaled, steps=getattr(args, 'koopman_steps', KOOPMAN_STEPS),
            drift_gate_scale=getattr(args, 'drift_gate_scale', 0.),
            drift_gate_components=getattr(args, 'drift_gate_components', 3))
    return replace(learned, dynamics=replace(learned.dynamics,
        A_policy=config.dynamics.A_policy, Gamma_policy=config.dynamics.Gamma_policy))


def save_fit(model, values, directory, metadata):
    """Export fitted affine or neural codes and deterministic reconstructions."""
    fitted = model.observation_parameters_
    if fitted['family'] == 'deep_koopman':
        neural = model._backend.deep_koopman
        codes = fitted['codes']
        reconstruction = neural.net.reconstruct(codes)
        y = values[:, :, 0]
        total = np.sum((y - y.mean(0))**2)
        r2 = float(1 - np.sum((y - reconstruction)**2) / total) if total > 0 else None
        updates = sum(row['accepted'] for row in neural.history)
        metadata.update(koopman_deep=True, koopman_updates=updates, neural_history=neural.history,
                        deep_initialization=weight_start(neural.options),
                        calibration_fit_rows=neural.indices.tolist(), reconstruction_r2_in_sample=r2,
                        decoder_is_fixed=neural.options['steps'] == 0,
                        reconstruction_entropy_mc=neural.local_score)
        if 'beta_bernoulli' in fitted:
            metadata['beta_bernoulli'] = fitted['beta_bernoulli']
        np.savez_compressed(directory / 'koopman.npz', reconstruction=reconstruction,
            **{k: fitted[k] for k in ('codes', 'code_variance', 'C', 'Sigma')},
            **{'network_' + k: v for k, v in fitted['network'].items()})
        print(f'Deep Koopman neural updates={updates}/{len(neural.history)}, reconstruction R²={r2}')
        return neural.net, None, codes
    codes = (values[:, :, 0] - fitted['offset']) @ fitted['encoder']
    reconstruction = codes @ fitted['C'].T + fitted['offset']
    extra = {}
    if 'signal_parameters' in fitted:
        drift = model.drift_path_
        reconstruction += drift['contribution']
        extra.update(drift=drift['mean'], drift_variance=drift['variance'],
                     background=drift['contribution'], lag=fitted['lag'])
        metadata.update(drift_persistence=drift['persistence'], drift_log_likelihood=drift['log_likelihood'])
    residual = np.sum((values[:, :, 0] - reconstruction)**2)
    total = np.sum((values[:, :, 0] - values[:, :, 0].mean(0))**2)
    r2 = float(1 - residual / total) if total > 0 else None
    metadata.update(koopman_freeze_rotation=model.config.observation.koopman_freeze_rotation,
                    koopman_updates=fitted['updates'], koopman_last_gain=fitted['last_gain'],
                    koopman_last_iterations=fitted['last_iterations'],
                    koopman_last_gradient=fitted['last_gradient'],
                    whitening_dimension=len(fitted.get('lag', fitted['rotation'])),
                    decoder_is_fixed=False,  # The intercept is learned even with frozen axes.
                    reconstruction_r2_in_sample=r2)
    posterior = fitted.get('signal_parameters', fitted)['posterior']
    np.savez_compressed(directory / 'koopman.npz', codes=codes, reconstruction=reconstruction, **extra,
        **{key: fitted[key] for key in ('encoder', 'C', 'Sigma', 'offset', 'rotation', 'updates', 'last_gain')},
        **{key: posterior[key] for key in (
            'column_covariance', 'expected_precision', 'expected_log_precision')})
    print(f"Koopman shared updates={fitted['updates']}, reconstruction R²={r2}, "
          f"last update gain={fitted['last_gain']:.6g} after {fitted['last_iterations']} steps, "
          f"gradient left={fitted['last_gradient']}")
    return model._backend.gpmodels[0][0].fixed_observation_model, fitted['encoder'], codes
