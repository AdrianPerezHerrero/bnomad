"""Fit, tune or evaluate the three bnomad emissions on individual Kato recordings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
import json
import os
from pathlib import Path

if __name__ == '__main__':
    for variable in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[variable] = '1'
    os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import pandas as pd

from hdpgpc.experiments._runs import code_digest, source_digest, write_json

from hdpgpc.datasets.celegans import STUDY
from .fit import ARMS, Setting, fit
from .metrics import probe, scores

DEFAULT_GRID = [Setting(), Setting(components=6), Setting(gamma=1.), Setting(sigma=3.)]
MEASURES = ['ari', 'ami', 'matched', 'f1_0.5s', 'f1_1s', 'f1_2s', 'turn_recall',
            'reference_switches', 'switches', 'states', 'probe', 'r2', 'seconds']


def plan(stage, worms, seeds, grid, lock):
    if stage == 'evaluate':
        if not lock or grid is not None:
            raise ValueError('Evaluation requires selection.json from tuning and accepts no grid')
        excluded = set(lock['worms'])
        if worms is None:
            worms = sorted(set(range(1, 6)) - excluded)
        if excluded.intersection(worms):
            raise ValueError('Cannot evaluate a tuning worm')
        grid = [Setting(**lock['selected'])]
        seeds = seeds or lock['seeds']
    else:
        worms = [1, 2] if worms is None else worms
        seeds = seeds or [42]
        grid = DEFAULT_GRID if grid is None else grid
    for name, items in [('worms', worms), ('seeds', seeds), ('settings', grid)]:
        if not items or len(set(items)) != len(items):
            raise ValueError(f'Provide nonempty, distinct {name}')
    if any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError('Seeds must be in [0, 2**32)')
    return worms, seeds, grid


def score_fit(data_dir, fit_path):
    report = json.loads((fit_path / 'results.json').read_text())
    meta = report['metadata']
    with np.load(data_dir / f"worm{meta['worm']}.npz") as data, np.load(fit_path / 'labels.npz') as pred:
        reference, seconds = data['labels'], data['seconds']
        metrics = scores(reference, pred['labels'], seconds)
        with np.load(fit_path / ('ae.npz' if meta['arm'] == 'ae' else 'koopman.npz')) as emission:
            metrics['probe'] = probe(reference, emission['codes'], seconds)
    if not np.isclose(metrics['ari'], report['metrics']['adjusted_rand_index']):
        raise ValueError(f'Score mismatch for {fit_path}')
    return dict(run_id=report['run_id'], **{k: meta[k] for k in ('worm', 'seed', 'arm')},
                **metrics, r2=meta['reconstruction_r2_in_sample'], seconds=report['seconds'],
                stop=report['split_merge_convergence'].get('reason'))


def summarize(rows, grid, worms, seeds):
    """Require the full design. Average restarts first, then give each worm equal weight."""
    keys = ['candidate', 'arm', 'worm', 'seed']
    expected = pd.MultiIndex.from_product([range(len(grid)), ARMS, worms, seeds], names=keys)
    runs = pd.DataFrame(rows).set_index(keys, verify_integrity=True).sort_index()
    if not runs.index.equals(expected.sort_values()) or not np.isfinite(runs.ari).all():
        raise ValueError('Incomplete grid or missing ARI, refusing to select a setting')
    per_worm = runs.groupby(keys[:3])[MEASURES].mean()
    summary = per_worm.groupby(keys[:2]).mean().reset_index()
    return summary


def select(summary, grid):
    """Lock each arm's best setting on the development worms. Earlier rows break ties."""
    best = summary.loc[summary.groupby('arm').ari.idxmax()]
    return {row.arm: asdict(grid[row.candidate]) for row in best.itertuples()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['fit', 'tune', 'evaluate'],
                        help='fit only caches runs, tune selects by joint ARI, evaluate uses the locked setting')
    parser.add_argument('--worms', nargs='+', type=int, choices=range(1, 6))
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--independent', action='store_true',
                        help="Evaluate each control at its own tuning winner instead of the joint winner")
    parser.add_argument('--data', type=Path, default=STUDY / 'data')
    parser.add_argument('--output', type=Path, default=STUDY / 'runs' / 'pilot')
    parser.add_argument('--grid', type=Path, help='JSON array of settings with components, sigma, gamma, preset')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if args.independent and args.stage != 'evaluate':
        parser.error('--independent applies only to evaluation')
    path = args.output / 'selection.json'
    lock = json.loads(path.read_text()) if path.exists() else None
    try:
        grid = [Setting(**s) for s in json.loads(args.grid.read_text())] if args.grid else None
        worms, seeds, grid = plan(args.stage, args.worms, args.seeds, grid, lock)
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    versions = dict(package=code_digest(), **{name: source_digest(Path(__file__).with_name(name))
                                              for name in ('fit.py', 'run.py', 'metrics.py')})
    design = dict(worms=worms, seeds=seeds, grid=[asdict(s) for s in grid], versions=versions,
                  data={str(w): source_digest(args.data / f'worm{w}.npz') for w in worms})
    if args.stage == 'tune' and lock and any(lock[k] != v for k, v in design.items()):
        parser.error('This output already contains a different selection. Choose a new --output.')
    if args.stage == 'evaluate' and lock['versions'] != versions:
        parser.error('Code changed since tuning. Reproduce the pilot before evaluation.')

    settings = {(i, arm): Setting(**lock['by_arm'][arm]) if args.independent else setting
                for i, setting in enumerate(grid) for arm in ARMS}
    tasks = list(product(settings.items(), worms, seeds))
    print(f'{args.stage} on worms {worms}, {len(tasks)} fits including cache hits', flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks))) as pool:
        jobs = [(i, setting, pool.submit(fit, args.data, args.output / 'fits', w, arm, setting, seed))
                for ((i, arm), setting), w, seed in tasks]
        for i, setting, job in jobs:
            rows.append(dict(candidate=i, **score_fit(args.data, job.result()), **asdict(setting)))
    summary = summarize(rows, grid, worms, seeds)
    parameters = pd.DataFrame([dict(candidate=i, arm=arm, **asdict(s)) for (i, arm), s in settings.items()])
    summary = summary.merge(parameters, on=['candidate', 'arm'], validate='one_to_one')
    stage = 'independent' if args.independent else args.stage
    tag = stage + '_' + '-'.join(map(str, worms)) + '_seeds_' + '-'.join(map(str, seeds))
    pd.DataFrame(rows).to_csv(args.output / f'{tag}.csv', index=False)
    summary.to_csv(args.output / f'{tag}_summary.csv', index=False)
    print(summary.round(4).to_string(index=False))
    if args.stage == 'tune':
        winners = select(summary, grid)
        selection = dict(design, metric='mean ARI across worms after averaging seeds',
                         selected=winners['joint'], by_arm=winners)
        if lock and lock != selection:
            raise RuntimeError('Results disagree with the existing selection')
        write_json(path, selection)
        print(f'Selected {winners} in {path}')


if __name__ == '__main__':
    main()
