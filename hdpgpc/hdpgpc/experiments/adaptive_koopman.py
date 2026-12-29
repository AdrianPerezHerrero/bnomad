"""Matched offline Koopman experiments on CMU MoCap6 and Kato recordings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, homogeneity_completeness_v_measure
import torch

from hdpgpc import HDPGPC
from hdpgpc.experiments import _affine, _koopman
from hdpgpc.experiments._arguments import ExplicitValue, add_model_arguments, validate_common
from hdpgpc.experiments._runs import save_switching_posteriors
from hdpgpc.experiments.celegans.metrics import boundaries


RECORDS = ('13_29', '13_30', '13_31', '14_06', '14_14', '14_20', 'worm1', 'worm2')
ARMS = ('affine', 'deep', 'linear-code', 'adaptive', 'adaptive-cold', 'adaptive-tempered')
DRIFT_ARMS = ('drift', 'drift-gate')


def load_record(record, args):
    if record.startswith('worm'):
        with np.load(args.worm_dir / f'{record}.npz') as data:
            return data['x'][:, data['identified']], data['labels'], data['seconds']
    with (args.mocap_dir / 'metadata_per_seq.csv').open() as meta:
        ids = {row['file_name']: int(row['seq_id']) for row in csv.DictReader(meta)}
    i = ids[record]
    with np.load(args.mocap_dir / 'dataset.npz') as data:
        lo, hi = data['doc_range'][i:i+2]
        x = data['X'][lo:hi]
        x = (x - x.mean(0)) / x.std(0).clip(min=1e-8)
        return x, data['TrueZ'][lo:hi].astype(str), np.arange(len(x)) / 10.


def record_clock(args, record):
    """The requested clock, or the one that segments this domain best (docs/adaptive_koopman.md)."""
    return args.dynamics_clock or ('shared-clock' if record.startswith('worm') else 'cluster-clock')


def record_arguments(args, record, arm, count):
    """Resolve the domain defaults and keep each arm's options independent."""
    opts = argparse.Namespace(**vars(args))
    opts.dynamics_clock = record_clock(args, record)
    opts.d0_sigma_prior = 1. if record.startswith('worm') else .1
    if opts.sigma_prior is None:
        opts.sigma_prior = opts.d0_sigma_prior
    if opts.calibration_samples is None:
        opts.calibration_samples = count
    opts.separate_drift = arm in DRIFT_ARMS
    if arm != 'drift-gate':
        opts.drift_gate_scale = 0.
    opts.koopman_deep = arm != 'affine' and not opts.separate_drift
    if not opts.koopman_deep:
        for key in list(vars(opts)):
            if key.startswith('deep_'):
                delattr(opts, key)
    else:
        for key in ('koopman_steps', 'koopman_rank'):
            vars(opts).pop(key, None)
        if arm == 'deep':
            for key in ('deep_beta_features', 'deep_beta_mass', 'deep_slab_scale'):
                delattr(opts, key)
        else:
            # Weight starts only apply to the MLP. The other codes always start from PCA.
            for key in ('deep_initialization', 'deep_init_seed'):
                vars(opts).pop(key, None)
            if arm == 'linear-code':
                opts.deep_beta_features = 0
    return opts


def configuration(x, args):
    if not 1 <= args.components < min(x.shape):
        raise ValueError('Expected fewer components than observations and channels')
    _koopman.validate(args)
    grid = np.arange(x.shape[1])[:, None]
    init = _koopman.initialize(x[..., None], grid, args, args.components)
    cfg = _affine.make_config(args, init, dynamic=True)
    return _koopman.configure(cfg, init, args)


def fit_directory(args, record, arm):
    """Resolve the output folder before a fit, including optional gate settings."""
    name = f'{record}-{arm}-s{args.seed}'
    clock = record_clock(args, record)
    # Folders without a clock hold ungated jump-clock runs, the former default.
    if args.persistence_gate != 'none' or clock != 'cluster-clock-jump':
        name += f'-{clock}-{args.persistence_gate}'
        if args.persistence_gate == 'recurrent':
            name += f'-w{args.gate_weight_scale}'
    if arm in DRIFT_ARMS and args.drift_lag is not None:
        name += f'-l{args.drift_lag}-t{args.drift_threshold:g}'
    if arm == 'drift-gate':
        name += f'-d{args.drift_gate_components}-s{args.drift_gate_scale}'
    if args.gate_screen_rounds is not None:
        name += f'-screen{args.gate_screen_rounds}'
    if args.proposal_order != 'standard':
        name += f'-{args.proposal_order}'
    return args.output_dir / name


def run(job, *, record_data=None):
    record, arm, args = job
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    t0 = perf_counter()
    x, ref, seconds = load_record(record, args) if record_data is None else record_data
    args = record_arguments(args, record, arm, len(x))
    config = configuration(x, args)
    schedule = tuple(args.temperatures) if arm.endswith('-tempered') else ()
    if arm == 'adaptive-cold':
        schedule = (1.,) * len(args.temperatures)
    model = HDPGPC(config).fit(x, temperatures=schedule)
    labels = np.asarray(model.labels_)
    valid = ref != 'nostate'
    truth, assignment = ref[valid], labels[valid]
    h, c, _ = homogeneity_completeness_v_measure(truth, assignment)
    result = dict(record=record, arm=arm, seed=args.seed, frames=len(x), channels=x.shape[1],
                  components=args.components, sigma=args.sigma_prior, gamma=args.gamma_prior,
                  noise_base=config.noise_prior.base, hdp_preset=config.hdp.hdp_hyp,
                  persistence_gate=config.hdp.persistence_gate, gate_weight_scale=config.hdp.gate_weight_scale,
                  max_clusters=config.hdp.max_models, transition_topology=config.hdp.transition_topology,
                  hard_assignments=config.inference.hard_assignments, dynamics_clock=config.dynamics.clock,
                  constant_input=config.dynamics.constant_input, lds_degrees=config.dynamics.free_deg_MNIV,
                  offline_strategy=config.inference.offline_strategy,
                  candidate_search=config.inference.offline_candidate_search,
                  gate_screen_rounds=config.inference.gate_screen_rounds,
                  explore=config.inference.n_explore_steps, proposal_order=config.inference.proposal_order,
                  split_merge_refine_steps=config.inference.split_merge_refine_steps,
                  iterations=args.iterations, reference_states=len(np.unique(truth)),
                  states=len(np.unique(labels)), ari=adjusted_rand_score(truth, assignment),
                  homogeneity=h, completeness=c, **boundaries(ref, labels, seconds),
                  convergence=model.split_merge_convergence_,
                  score=float(model._backend._split_merge_score), temperatures=schedule)
    obs = model.observation_parameters_
    extra = {}
    if not args.koopman_deep:
        codes = (x - obs['offset']) @ obs['encoder']
        recon = codes @ obs['C'].T + obs['offset']
        axes = model.koopman_axes_
        extra.update(encoder=obs['encoder'], decoder=obs['C'], offset=obs['offset'],
                     axis_rotation=axes['rotation'], axis_lag=axes['lag'])
        if axes['gates'] is not None and axes['gates']['kind'] == 'recurrent':
            extra.update(axis_gate_weights=axes['gates']['weights'])
        if args.separate_drift:
            drift = model.drift_path_
            result['signal_only_r2'] = 1 - float(np.sum((x-recon)**2) / np.sum((x-x.mean(0))**2))
            recon += drift['contribution']
            result.update(drift_persistence=drift['persistence'],
                          drift_log_likelihood=drift['log_likelihood'])
            extra.update(drift=drift['mean'], drift_variance=drift['variance'],
                         background=drift['contribution'], lag=obs['lag'])
            if args.drift_lag is not None:
                result.update(drift_lag=args.drift_lag, drift_threshold=args.drift_threshold,
                              drift_axes=int(np.count_nonzero(drift['stationary_variance'])))
                extra.update(long_lag=obs['long_lag'], drift_axes=drift['stationary_variance'] > 0)
            path = model.shared_path_
            if path is not None:
                extra.update(signal=path['mean'] @ obs['C'].T)
            if arm == 'drift-gate':
                gates = axes['gates']
                index = gates['drift_indices']
                logit = drift['mean'][:-1, index] @ gates['drift_weights'].T
                active = logit[np.arange(len(logit)), labels[:-1]]
                result.update(drift_gate_scale=args.drift_gate_scale,
                              drift_gate_components=args.drift_gate_components,
                              drift_gate_used=len(index),
                              drift_logit_rms=float(np.sqrt(np.mean(active**2))))
                extra.update(drift_logit=logit, joint_covariance=drift['joint_covariance'])
    else:
        codes = obs['codes']
        recon = model._backend.deep_koopman.net.reconstruct(codes)
        result.update(history=obs['history'], updates=sum(row['accepted'] for row in obs['history']))
        if 'beta_bernoulli' in obs:
            result.update(features=args.deep_beta_features, mass=args.deep_beta_mass,
                          slab=args.deep_slab_scale, **obs['beta_bernoulli'])
    result.update(reconstruction_r2=1 - float(np.sum((x-recon)**2) / np.sum((x-x.mean(0))**2)),
                  tempered=model.tempering_history_, seconds=perf_counter()-t0)
    out = fit_directory(args, record, arm)
    out.mkdir(parents=True, exist_ok=True)
    save_switching_posteriors(model, out)
    trace = [{k: v for k, v in row.items() if k in (
        'iteration', 'kind', 'clusters', 'seed', 'candidate_family', 'accepted',
        'reason', 'error', 'baseline_score', 'proposal_score')} for row in model.split_merge_history_]
    (out / 'proposals.json').write_text(json.dumps(trace, indent=2, allow_nan=False) + '\n')
    (out / 'config.json').write_text(json.dumps(config.to_dict(), indent=2, allow_nan=False) + '\n')
    if args.trajectory_plots:
        from matplotlib import pyplot as plt
        from hdpgpc.diagnostics import plot_latent_trajectories
        fig = plot_latent_trajectories(model, times=seconds, title=f'{record} {arm}', time_label='Time (s)')
        fig.savefig(out / 'latent_trajectories.png')
        plt.close(fig)
    np.savez_compressed(out / 'fit.npz', labels=labels, codes=codes, **extra,
                        **{f'network_{k}': v for k, v in obs.get('network', {}).items()})
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    gate = result['convergence'].get('gate', {})
    status = ''
    if 'coupled_converged' in gate:
        status = (f" coupled_converged={gate['coupled_converged']}"
                  f" assignment_residual={gate['assignment_residual']:.3g}")
    print(f"{record} {arm} {args.dynamics_clock} gate={args.persistence_gate} "
          f"ARI {result['ari']:.3f} F1@1s {result['f1_1s']:.3f} "
          f"{result['states']} states in {result['seconds']:.1f}s{status}", flush=True)


def summarize(output):
    """Keep record and seed as the paired units, giving each record equal weight."""
    rows = []
    for path in sorted(output.glob('*/result.json')):
        row = json.loads(path.read_text())
        # Older pilot runs used the jump clock and no persistence gate.
        row.setdefault('dynamics_clock', 'cluster-clock-jump')
        row.setdefault('persistence_gate', 'none')
        row.setdefault('gate_weight_scale', 1.)
        gate = row['convergence'].get('gate', {})
        row.update(gate_converged=gate.get('converged'), coupled_converged=gate.get('coupled_converged'),
                   assignment_residual=gate.get('assignment_residual'))
        attempts = row.pop('tempered')
        row.update(domain='celegans' if row['record'].startswith('worm') else 'mocap6',
                   attempts=len(attempts), accepted=sum(t['accepted'] for t in attempts),
                   stop=row.pop('convergence')['reason'])
        row.pop('history', None)
        rows.append(row)
    if not rows:
        raise ValueError(f'No runs in {output}')
    runs = pd.DataFrame(rows)
    runs.to_csv(output / 'runs.csv', index=False)
    metrics = ['ari', 'f1_1s', 'homogeneity', 'completeness', 'states', 'switches',
               'reference_switches', 'reconstruction_r2', 'signal_only_r2', 'active_features', 'active_links',
               'attempts', 'accepted']
    keys = ['domain', 'arm', 'dynamics_clock', 'persistence_gate', 'gate_weight_scale']
    for key in ('candidate_search', 'explore'):
        if key in runs:
            runs[key] = runs[key].fillna('unknown')
            keys.append(key)
    if 'gate_screen_rounds' in runs:
        runs['gate_screen_rounds'] = runs['gate_screen_rounds'].fillna(0)
        keys.append('gate_screen_rounds')
    if 'proposal_order' in runs:
        runs['proposal_order'] = runs['proposal_order'].fillna('standard')
        keys.append('proposal_order')
    if 'drift_lag' in runs:
        for key in ('drift_lag', 'drift_threshold'):
            runs[key] = runs[key].fillna(0)
            keys.append(key)
    if 'drift_gate_scale' in runs:
        for key in ('drift_gate_scale', 'drift_gate_components'):
            runs[key] = runs[key].fillna(0)
            keys.append(key)
    grouped = runs.groupby(keys + ['record'])[[k for k in metrics if k in runs]].mean()
    summary = grouped.groupby(keys).mean()
    summary.insert(0, 'records', grouped.groupby(keys).size())
    summary.insert(1, 'fits', runs.groupby(keys).size())
    summary.to_csv(output / 'summary.csv')
    print(summary.round(3).to_string())


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        'Without --dynamics-clock, worms use shared-clock and MoCap uses cluster-clock.'))
    add_model_arguments(parser)
    _koopman.add_arguments(parser, select_deep=False)
    parser.add_argument('--gate-screen-rounds', type=int,
                        help='Opt into bounded gate updates during search and only the requested assignment '
                             'refits. Finish coupled inference on the winner. Omit for standard search.')
    parser.add_argument('--proposal-order', default='standard',
                        choices=('standard', 'reverse', 'noise_first', 'dynamics_first'),
                        help='Reverse the chosen batch or shift the starting family of combined search.')
    parser.add_argument('--schedule', choices=('offline',), default='offline')
    parser.add_argument('--offline-strategy', choices=('split_merge',), default='split_merge')
    parser.add_argument('--lds-update', choices=('conjugate_batch',), default='conjugate_batch')
    parser.add_argument('--sigma-prior', type=float, action=ExplicitValue,
                        help='Observation noise multiplier (MoCap 0.1, worms 1).')
    parser.add_argument('--gamma-prior', type=float, default=.1, action=ExplicitValue,
                        help='Process noise multiplier for d0 or variance for given (0.1).')
    parser.add_argument('--explore', dest='exploration_steps', type=int, help='Alias for --exploration-steps.')
    parser.add_argument('--calibration-samples', type=int, help='Default is the entire recording.')
    parser.add_argument('--calibration-sampling', choices=('uniform', 'prefix'), default='uniform')
    parser.add_argument('--noise-floor', type=float, default=1e-6)
    parser.add_argument('--trajectory-plots', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--records', nargs='+', default=RECORDS, choices=RECORDS+('worm3', 'worm4', 'worm5'))
    parser.add_argument('--arms', nargs='+', default=ARMS, choices=ARMS+DRIFT_ARMS,
                        help='Select emissions and search controls. Deep and adaptive emissions and '
                             'the optional background models are experimental and have not been thoroughly tested.')
    parser.add_argument('--drift-timescale', type=float,
                        help='Background AR(1) time constant in samples for --arms drift.')
    parser.add_argument('--drift-lag', type=int,
                        help='Background keeps only directions still correlated after this many samples. '
                             'Choose it above typical regime visits and below the decay of the drift. '
                             'Default: the one-step rule.')
    parser.add_argument('--drift-threshold', type=float, default=.5,
                        help='Smallest autocorrelation at --drift-lag that counts as background.')
    parser.add_argument('--drift-gate-scale', type=float, default=.5,
                        help='Gaussian prior SD of background slopes for drift-gate.')
    parser.add_argument('--drift-gate-components', type=int, default=3,
                        help='Maximum number of slow background axes used by drift-gate.')
    parser.add_argument('--mocap-dir', type=Path, default=Path('.bnomad/mocap6'))
    parser.add_argument('--worm-dir', type=Path, default=Path('.bnomad/celegans/data'))
    parser.add_argument('--output-dir', type=Path, default=Path('benchmarks/adaptive'))
    parser.add_argument('--summary-only', action='store_true',
                        help='Aggregate the completed runs in this output directory without fitting.')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--seed', type=int, nargs='+', default=[0])
    parser.add_argument('--components', type=int, default=5)
    parser.add_argument('--features', dest='deep_beta_features', type=int, default=16,
                        help='Alias for --deep-beta-features (16).')
    parser.add_argument('--mass', dest='deep_beta_mass', type=float, default=2.,
                        help='Alias for --deep-beta-mass (2).')
    parser.add_argument('--slab', dest='deep_slab_scale', type=float, default=.3,
                        help='Alias for --deep-slab-scale (0.3).')
    parser.add_argument('--temperatures', type=float, nargs='+', default=(3., 1.8, 1.25, 1.))
    parser.set_defaults(iterations=20, max_clusters=None, exploration_steps=12,
                        offline_candidate_search='combined', split_merge_refine_steps=1,
                        dynamics_clock=None, constant_input=True, lds_degrees=5,
                        representation='koopman', sigma_mode='shared_diagonal', hmm_switch=True,
                        lds_step_size=.2, birth_plots=0, verbose='silent', d0_gamma_prior=.1)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.summary_only:
        return summarize(args.output_dir)
    if args.deep_beta_features < 1:
        parser.error('Use --arms linear-code for the zero-feature control')
    if args.drift_timescale is not None and (not set(DRIFT_ARMS).intersection(args.arms)
            or not np.isfinite(args.drift_timescale) or args.drift_timescale <= 0):
        parser.error('--drift-timescale requires a positive time constant and a drift arm')
    if args.drift_lag is not None and (not set(DRIFT_ARMS).intersection(args.arms) or args.drift_lag < 2):
        parser.error('--drift-lag requires at least two samples and a drift arm')
    if not 0 < args.drift_threshold <= 1:
        parser.error('--drift-threshold must lie in (0, 1]')
    clocks = {record_clock(args, record) for record in args.records}
    shared_gate = args.persistence_gate == 'recurrent' and clocks == {'shared-clock'}
    if args.gate_screen_rounds is not None and not shared_gate:
        parser.error('--gate-screen-rounds requires --persistence-gate recurrent --dynamics-clock shared-clock')
    if 'drift-gate' in args.arms:
        if not shared_gate:
            parser.error('drift-gate requires --persistence-gate recurrent --dynamics-clock shared-clock')
        if (not np.isfinite(args.drift_gate_scale) or args.drift_gate_scale <= 0
                or args.drift_gate_components < 1):
            parser.error('drift-gate requires a positive scale and component count')
    if {'adaptive-tempered', 'adaptive-cold'}.intersection(args.arms):
        if args.hard_assignments or args.transition_topology != 'ergodic':
            parser.error('adaptive-tempered and adaptive-cold require soft assignments and ergodic topology')
        ts = args.temperatures
        if (len(ts) < 2 or not np.isfinite(ts).all() or ts[0] <= 1 or ts[-1] != 1
                or any(t < u for t, u in zip(ts, ts[1:]))):
            parser.error('Supply a nonincreasing cooling schedule starting above 1 and ending at 1')
    for key in ('sigma_prior', 'gamma_prior', 'noise_floor', 'deep_beta_mass', 'deep_slab_scale'):
        value = getattr(args, key)
        if value is not None and (not np.isfinite(value) or value <= 0):
            parser.error(f"--{key.replace('_', '-')} must be finite and positive")
    seeds = [argparse.Namespace(**dict(vars(args), seed=s)) for s in dict.fromkeys(args.seed)]
    for seed, clock in product(seeds, sorted(clocks)):
        try:
            validate_common(argparse.Namespace(**dict(vars(seed), dynamics_clock=clock)))
        except ValueError as exc:
            parser.error(str(exc))
    jobs = product(dict.fromkeys(args.records), dict.fromkeys(args.arms), seeds)
    if args.workers == 1:
        for job in jobs:
            run(job)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(run, jobs))
    summarize(args.output_dir)


if __name__ == '__main__':
    main()
