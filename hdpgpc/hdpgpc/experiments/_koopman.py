"""Common argument and artifact handling for the in-fit Koopman emission."""
from dataclasses import replace

import numpy as np

from .._defaults import KOOPMAN_STEPS
from ..config import with_koopman_emission
from ..emissions import estimate_koopman_observation


def add_arguments(parser):
    from argparse import SUPPRESS
    parser.add_argument('--koopman-steps', type=int, default=SUPPRESS,
                        help='Maximum trust-region steps per shared emission update; each update stops earlier '
                             f'once its rotation is stationary (default {KOOPMAN_STEPS}).')
    parser.add_argument('--koopman-rank', type=int, default=SUPPRESS,
                        help='Whitening rank cap before fitting the subspace (default max(64, components)).')
    parser.add_argument('--koopman-nonlinear', action='store_true', default=SUPPRESS,
                        help='Learn an invertible quadratic map of the observations before the affine emission.')


def validate(args):
    if getattr(args, 'koopman_steps', KOOPMAN_STEPS) < 1:
        raise ValueError('--koopman-steps must be positive')
    if getattr(args, 'c_mode', None) not in (None, 'shared') or args.sigma_mode != 'shared_diagonal':
        raise ValueError('Koopman uses --c-mode shared and --sigma-mode shared_diagonal')
    if args.schedule == 'offline' and args.lds_update not in (None, 'conjugate_batch'):
        raise ValueError('The shared Koopman emission requires --lds-update conjugate_batch offline')
    if args.schedule != 'offline' and args.lds_update not in (None, 'conjugate_sequential'):
        raise ValueError('The shared Koopman emission uses sequential updates online')
    if getattr(args, 'koopman_nonlinear', False) and args.schedule != 'offline':
        raise ValueError('--koopman-nonlinear requires offline inference')


def initialize(values, grid, args, components):
    return estimate_koopman_observation(values, grid, components=components,
        max_samples=args.calibration_samples, sampling=args.calibration_sampling or 'uniform',
        random_state=args.seed, noise_floor=args.noise_floor,
        whitening_components=getattr(args, 'koopman_rank', None),
        nonlinear=getattr(args, 'koopman_nonlinear', False))


def configure(config, decoder, args):
    """The calling recipe already scaled Sigma and selected the dynamics."""
    scaled = replace(decoder, Sigma=config.observation.Sigma_policy.value)
    learned = with_koopman_emission(config, scaled, steps=getattr(args, 'koopman_steps', KOOPMAN_STEPS))
    return replace(learned, dynamics=replace(learned.dynamics,
        A_policy=config.dynamics.A_policy, Gamma_policy=config.dynamics.Gamma_policy))


def save_fit(model, values, directory, metadata):
    """Use the final dual encoder for projections and the posterior mean for decoding."""
    fitted = model.observation_parameters_
    decoder, coupling = model._backend.gpmodels[0][0].fixed_observation_model, fitted['coupling']
    codes = (decoder.to_affine(values[:, :, 0]) - fitted['offset']) @ fitted['encoder']
    reconstruction = decoder.from_affine(codes @ fitted['C'].T + fitted['offset'])
    residual = np.sum((values[:, :, 0] - reconstruction)**2)
    total = np.sum((values[:, :, 0] - values[:, :, 0].mean(0))**2)
    r2 = float(1 - residual / total) if total > 0 else None
    metadata.update(koopman_freeze_rotation=model.config.observation.koopman_freeze_rotation,
                    koopman_updates=fitted['updates'], koopman_last_gain=fitted['last_gain'],
                    koopman_last_iterations=fitted['last_iterations'],
                    koopman_last_gradient=fitted['last_gradient'],
                    whitening_dimension=len(fitted['rotation']), decoder_is_fixed=False,
                    reconstruction_r2_in_sample=r2)
    arrays = {key: value for key, value in fitted['posterior'].items() if key.startswith('coupling_')}
    if coupling is not None:
        metadata.update(koopman_nonlinear=True, koopman_coupling_features=len(coupling.scale),
                        koopman_coupling_penalty=float(coupling.penalty))
    np.savez_compressed(directory / 'koopman.npz', codes=codes, reconstruction=reconstruction,
        **{key: fitted[key] for key in ('encoder', 'C', 'Sigma', 'offset', 'rotation', 'updates', 'last_gain')},
        **{key: fitted['posterior'][key] for key in (
            'column_covariance', 'expected_precision', 'expected_log_precision')}, **arrays)
    print(f"Koopman shared updates={fitted['updates']}, reconstruction R²={r2}, "
          f"last update gain={fitted['last_gain']:.6g} after {fitted['last_iterations']} steps, "
          f"gradient left={fitted['last_gradient']}")
    return decoder, fitted['encoder'], codes
