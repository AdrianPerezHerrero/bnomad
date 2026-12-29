"""Matched tuning and held-out comparisons of three recurrent affine emissions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
from pathlib import Path

import pandas as pd

from hdpgpc.experiments import adaptive_koopman as experiment

ROOT = Path(__file__).resolve().parents[2]
RECORDS = dict(celegans=('worm1', 'worm2', 'worm3', 'worm4', 'worm5'),
               mocap6=('13_29', '13_30', '13_31', '14_06', '14_14', '14_20'))
ARMS = ('affine', 'drift', 'drift-gate')
PRESETS = ('max', 'more')
MULTIPLIERS = (.1, 1.)
KEYS = ['domain', 'arm', 'hdp_preset', 'sigma', 'gamma']
METRICS = ['ari', 'f1_1s', 'homogeneity', 'completeness', 'states', 'switches', 'reference_switches']


def job(args, domain, arm, record, params):
    preset, sigma, gamma = params
    folder = args.output / domain / f'{preset}-s{sigma:g}-g{gamma:g}'
    recipe = experiment.build_parser().parse_args([
        '--mocap-dir', str(args.mocap_dir), '--worm-dir', str(args.worm_dir),
        '--arms', arm, '--output-dir', str(folder), '--components', '5',
        '--hard-assignments', '--exploration-steps', '2', '--split-merge-refine-steps', '1',
        '--dynamics-clock', 'shared-clock', '--persistence-gate', 'recurrent',
        '--candidate-search', 'dynamics', '--constant-input', '--iterations', '20',
        '--noise-base', 'd0', '--hdp-preset', preset,
        '--sigma-prior', str(sigma), '--gamma-prior', str(gamma)])
    recipe.seed = 0
    experiment.validate_common(recipe)
    return record, arm, recipe


def run_one(item):
    record, arm, opts = item
    location = experiment.fit_directory(opts, record, arm)
    file = location / 'result.json'
    if not file.exists():
        experiment.run(item)
    row = json.loads(file.read_text())
    expected = dict(record=record, arm=arm, sigma=opts.sigma_prior, gamma=opts.gamma_prior,
                    explore=opts.exploration_steps, candidate_search=opts.offline_candidate_search)
    for key in ('seed', 'hdp_preset', 'iterations', 'components', 'dynamics_clock', 'persistence_gate',
                'noise_base', 'gate_weight_scale', 'hard_assignments', 'split_merge_refine_steps',
                'constant_input', 'lds_degrees', 'offline_strategy'):
        expected[key] = getattr(opts, key)
    if arm == 'drift-gate':
        expected.update(drift_gate_scale=opts.drift_gate_scale, drift_gate_components=opts.drift_gate_components)
    for name, value in expected.items():
        if row[name] != value:
            raise ValueError(f'Inconsistent cached {name} in {file}')
    stop = row['convergence']
    gate = stop.get('gate', {})
    row.update(domain='celegans' if record.startswith('worm') else 'mocap6',
               stop=stop['reason'], coupled=gate.get('coupled_converged'),
               residual=gate.get('assignment_residual'), path=str(location))
    return {k: v for k, v in row.items() if not isinstance(v, (list, dict))}


def run_jobs(pool, jobs):
    tasks = {pool.submit(run_one, j): j for j in jobs}
    rows = []
    for task in as_completed(tasks):
        row = task.result()
        rows.append(row)
        print(len(rows), '/', len(tasks), *(row[k] for k in ('record', 'arm', 'hdp_preset', 'sigma', 'gamma')),
              round(row['ari'], 4), round(row['f1_1s'], 4), row['stop'], flush=True)
    return pd.DataFrame(rows).sort_values(KEYS + ['record'])


def select(tuning):
    """Use only the first two records, with equal record weight and lexicographic ties."""
    for keys, block in tuning.groupby(KEYS):
        if sorted(block.record) != sorted(RECORDS[keys[0]][:2]):
            raise ValueError(f'Invalid tuning records for {keys}')
    means = tuning.groupby(KEYS, as_index=False)[METRICS].mean()
    ranked = means.sort_values(['domain', 'arm', 'ari', 'f1_1s'] + KEYS[2:],
                               ascending=[True, True, False, False, True, True, True])
    return ranked, ranked.drop_duplicates(['domain', 'arm'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'benchmarks/drift-gate')
    parser.add_argument('--mocap-dir', type=Path, default=ROOT/'.bnomad/mocap6')
    parser.add_argument('--worm-dir', type=Path, default=ROOT/'.bnomad/celegans/data')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    parser.add_argument('--hdp-preset', nargs='+', choices=('less', 'balanced', 'more', 'max'),
                        default=PRESETS)
    parser.add_argument('--sigma-prior', nargs='+', type=float, default=MULTIPLIERS)
    parser.add_argument('--gamma-prior', nargs='+', type=float, default=MULTIPLIERS)
    parser.add_argument('--tune-only', action='store_true')
    args = parser.parse_args()
    args.arms = tuple(dict.fromkeys(args.arms))
    grid = tuple(dict.fromkeys(product(args.hdp_preset, args.sigma_prior, args.gamma_prior)))
    folders = {f'{p}-s{s:g}-g{g:g}' for p, s, g in grid}
    if len(folders) != len(grid):
        parser.error('Choose distinct multipliers at six significant digits')
    args.output.mkdir(exist_ok=True, parents=True)
    suffix = '' if args.arms == ARMS else '-' + '-'.join(args.arms)
    with ProcessPoolExecutor(args.workers) as pool:
        tuning = run_jobs(pool, [job(args, domain, arm, rec, params) for domain in RECORDS
                                 for params in grid for arm in args.arms for rec in RECORDS[domain][:2]])
        tuning.to_csv(args.output / f'tuning{suffix}.csv', index=False)
        ranked, winners = select(tuning)
        ranked.to_csv(args.output / f'ranked{suffix}.csv', index=False)
        winners.to_csv(args.output / f'selected{suffix}.csv', index=False)
        print(winners.round(4).to_string(index=False), flush=True)
        if args.tune_only:
            return
        evaluation = run_jobs(pool, [job(args, r.domain, r.arm, rec, (r.hdp_preset, r.sigma, r.gamma))
                                     for r in winners.itertuples() for rec in RECORDS[r.domain][2:]])
        evaluation.to_csv(args.output / f'held_out{suffix}.csv', index=False)
        summary = evaluation.groupby(KEYS)[METRICS].mean()
        summary.to_csv(args.output / f'summary{suffix}.csv')
        print(summary.round(4).to_string())
        if {'drift', 'drift-gate'}.issubset(args.arms):
            # Isolate adding the background slopes from changing hyperparameters.
            matched = run_jobs(pool, [job(args, r.domain, arm, rec, (r.hdp_preset, r.sigma, r.gamma))
                                      for r in winners.itertuples() if r.arm == 'drift'
                                      for rec in RECORDS[r.domain][2:] for arm in ('drift', 'drift-gate')])
            matched.to_csv(args.output / f'matched{suffix}.csv', index=False)
            print(matched.groupby(KEYS)[METRICS].mean().round(4).to_string())
            # Compare all representations at the gated arm's tuning winner too.
            common = run_jobs(pool, [job(args, r.domain, arm, rec, (r.hdp_preset, r.sigma, r.gamma))
                                     for r in winners.itertuples() if r.arm == 'drift-gate'
                                     for rec in RECORDS[r.domain][2:] for arm in args.arms])
            common.to_csv(args.output / f'common{suffix}.csv', index=False)
            print(common.groupby(KEYS)[METRICS].mean().round(4).to_string())


if __name__ == '__main__':
    main()
