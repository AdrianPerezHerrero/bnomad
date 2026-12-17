"""Shared experiment controls and evidence for the affine Koopman encoder."""
from dataclasses import fields
from time import perf_counter

import numpy as np

from ..emissions import KoopmanAutoencoder
from ._runs import write_json


def add_koopman_arguments(parser):
    group = parser.add_argument_group('Koopman affine autoencoder (offline, hard assignments)')
    group.add_argument('--koopman-rounds', type=int, default=2,
                       help='Maximum encoder updates. Zero runs only the frozen control.')
    group.add_argument('--koopman-trigger', choices=('round', 'birth'), default='round',
                       help='Update after a completed fit or immediately after an accepted birth.')
    group.add_argument('--koopman-initialization', choices=('partition', 'fresh'), default='partition',
                       help='Seed each refit with the previous assignments (default) or restart search.')
    group.add_argument('--koopman-feedback', choices=('lds', 'profiled'), default='lds',
                       help='Use fitted A and b, or regress a predictor per inferred regime.')
    group.add_argument('--prediction-weight', type=float, default=1.)
    group.add_argument('--posterior-weight', type=float, default=.1,
                       help='Squared distance from encoder codes to smoothed latent means.')
    group.add_argument('--koopman-min-pairs', type=int, default=2)
    group.add_argument('--prediction-whitening-components', type=int, default=64)
    group.add_argument('--prediction-rank-tolerance', type=float, default=1e-6)
    group.add_argument('--prediction-ridge', type=float, default=1e-6,
                       help='Ridge for the profiled prediction loss only.')


def validate_koopman(a):
    if a.schedule != 'offline' or not a.hard_assignments or a.a_mode not in (None, 'cluster'):
        raise ValueError('Koopman requires offline hard assignments and learned per-cluster A')
    if a.koopman_trigger == 'birth' and a.koopman_initialization != 'partition':
        raise ValueError('--koopman-trigger birth requires --koopman-initialization partition')
    if a.koopman_rounds < 0:
        raise ValueError('--koopman-rounds must be nonnegative')


def prepare_koopman(values, grid, a, *, times=None, segment_ids=None):
    validate_koopman(a)
    return KoopmanAutoencoder(values, grid, components=a.components or 5,
        max_samples=a.calibration_samples, epochs=a.epochs, learning_rate=a.learning_rate,
        prediction_weight=a.prediction_weight, posterior_weight=a.posterior_weight,
        feedback=a.koopman_feedback, prediction_ridge=a.prediction_ridge,
        min_pairs=a.koopman_min_pairs, whitening_components=a.prediction_whitening_components,
        rank_tolerance=a.prediction_rank_tolerance, sampling=a.calibration_sampling or 'uniform',
        random_state=a.seed, times=times, segment_ids=segment_ids, noise_floor=a.noise_floor)


def fit_koopman(trainer, values, build_config, a, run):
    """Fit once per basis and persist both the incoming feedback and final calibration."""
    start = perf_counter()
    fit = trainer.fit(build_config, rounds=a.koopman_rounds, initialization=a.koopman_initialization,
                      trigger=a.koopman_trigger, birth_diagnostic_limit=a.birth_plots)
    seconds = perf_counter() - start
    codes = fit.transform(values)
    decoder = fit.observation
    arrays = dict(encoder=fit.encoder, codes=codes, C=decoder.C, offset=decoder.offset,
                  Sigma_unscaled=decoder.Sigma, initial_encoder=trainer.initial_encoder,
                  indices=trainer.indices, pair_indices=trainer.pair_indices,
                  loss_columns=np.asarray(trainer.loss_columns))
    history = []
    for i, step in enumerate(fit.steps, 1):
        for field in fields(step):
            arrays[f'round_{i}_{field.name}'] = getattr(step, field.name)
        history.append(dict(round=i, source_fit=step.source_fit, source_iteration=step.source_iteration,
            source_clusters=len(step.cluster_ids),
            calibration_pairs=len(step.pair_indices), minimum_pairs=step.minimum_pairs,
            skipped_clusters=step.cluster_ids[step.pair_counts < step.minimum_pairs],
            best_iteration=step.best_iteration, refit_iterations=step.refit_iterations,
            refit_clusters=step.refit_clusters,
            initial=step.losses[0], selected=step.losses[step.best_iteration]))
    np.savez_compressed(run.path / 'koopman_calibration.npz', **arrays)
    x = np.asarray(values).reshape(len(values), -1)
    rss = np.sum((x - decoder.offset - codes @ decoder.C.T)**2)
    variance = np.sum((x - x.mean(0))**2)
    metadata = dict(encoder='koopman', koopman_feedback=a.koopman_feedback,
        koopman_initialization=a.koopman_initialization, koopman_trigger=a.koopman_trigger,
        koopman_searches=fit.searches,
        koopman_stop=fit.stop_reason, koopman_fit_seconds=seconds,
        koopman_loss_columns=trainer.loss_columns, koopman_history=history,
        numerical_rank=trainer.numerical_rank, whitening_dimension=trainer.whitening_dimension,
        reconstruction_r2_in_sample=float(1-rss/variance), raw_encoder_is_gaussian_measurement=False)
    write_json(run.path / 'koopman_history.json', metadata)
    if a.verbose != 'silent':
        for i, search in enumerate(fit.searches, 1):
            changes = ('initial' if search['unchanged_partition'] is None else
                       'unchanged' if search['unchanged_partition'] else 'changed')
            moves = ''
            if 'split' in search:
                moves = ', accepted/scored ' + ', '.join(
                    f"{kind}s={search[kind]['accepted']}/{search[kind]['scored']}"
                    for kind in ('split', 'merge'))
            print(f"Koopman fit {i}: K={search['clusters']}, iterations={search['iterations']}, "
                  f"partition={changes}{moves}")
        print(f'Koopman: {fit.stop_reason}, {len(fit.steps)} encoder step(s), '
              f'in-sample reconstruction R²={metadata["reconstruction_r2_in_sample"]:.4f}')
    return fit, codes, metadata
