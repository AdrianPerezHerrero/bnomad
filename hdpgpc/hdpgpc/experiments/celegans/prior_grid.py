"""Tune joint Koopman on Kato worms 1 and 2, then apply one setting to worms 3–5."""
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
from hdpgpc.hdp._variational import HDP_PRESETS, HDP_TRANS_ALPHA

from hdpgpc.datasets.celegans import STUDY
from .fit import Setting, fit
from .run import MEASURES, score_fit


PRESETS = ('max', 'more', 'balanced', 'less', 'more_sticky', 'balanced_sticky',
           'more_extra_sticky', 'less_extra_sticky')
GRID = [Setting(10, sigma, gamma, preset) for sigma, gamma, preset
        in product((1., .1, 3.), (.1, .01, 1.), PRESETS)]
DEV = (1, 2)
SEED = 42


def design(data):
    return dict(worms=list(DEV), seeds=[SEED], arm='joint',
                metric='mean ARI across worms, ties by grid order',
                grid=[asdict(s) for s in GRID], package=code_digest(),
                data={str(w): source_digest(data / f'worm{w}.npz') for w in DEV},
                scripts={s: source_digest(Path(__file__).with_name(s))
                         for s in ('fit.py', 'metrics.py', 'run.py')})


def checked_scores(data, directory, setting, worm):
    runtime = json.loads((directory / 'runtime.json').read_text())
    noise = runtime['noise_prior']
    base, kappa = HDP_PRESETS[setting.preset]
    hdp = runtime['hdp']
    if ((noise['base'], noise['sigma'], noise['gamma'], noise['latent_dim']) !=
            ('d0', setting.sigma, setting.gamma, setting.components)
            or (hdp['transAlpha'], hdp['kappa'], hdp['gamma'], hdp['startAlpha']) !=
            (HDP_TRANS_ALPHA[base], kappa, 1., 1.)
            or runtime['seed'] != SEED
            or runtime['dynamics']['clock'] != 'cluster-clock-jump'):
        raise ValueError(f'Unexpected runtime configuration in {directory}')
    row = score_fit(data, directory)
    if (row['worm'], row['arm'], row['seed']) != (worm, 'joint', SEED):
        raise ValueError(f'Unexpected fit in {directory}')
    return dict(**row, **asdict(setting))


def rank(rows, grid):
    """Each candidate must have one finite ARI for each development worm."""
    keys = ['candidate', 'worm']
    expected = pd.MultiIndex.from_product([range(len(grid)), DEV], names=keys)
    runs = pd.DataFrame(rows).set_index(keys, verify_integrity=True).sort_index()
    if not runs.index.equals(expected) or not np.isfinite(runs.ari).all():
        raise ValueError('Incomplete development grid or nonfinite ARI')
    table = pd.DataFrame([asdict(s) for s in grid]).rename_axis('candidate')
    for metric in ('ari', 'f1_1s', 'states'):
        table = table.join(runs[metric].unstack().add_prefix(f'{metric}_worm'))
    table = table.join(runs[MEASURES].groupby('candidate').mean())
    return table.reset_index().sort_values(['ari', 'candidate'], ascending=[False, True])


def selection_record(manifest, ranking, spec):
    winner = ranking.iloc[0]
    i = int(winner.candidate)
    return dict(design_sha256=source_digest(manifest), worms=list(DEV), seed=SEED,
                metric=spec['metric'], candidate=i, selected=asdict(GRID[i]),
                mean_ari=float(winner.ari))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['tune', 'evaluate'])
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--data', type=Path, default=STUDY / 'data')
    parser.add_argument('--output', type=Path, default=STUDY / 'runs' / 'prior_grid')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    out = args.output.resolve()
    manifest, lock = out / 'design.json', out / 'selection.json'
    spec = design(args.data)
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        parser.error('Data, code or design changed. Use a fresh --output directory.')
    if args.stage == 'tune':
        out.mkdir(parents=True, exist_ok=True)
        write_json(manifest, spec)
        write_json(out / 'grid.json', spec['grid'])
        candidates, worms = enumerate(GRID), DEV
    else:
        if not manifest.exists() or not lock.exists() or not (out / 'tuning.csv').exists():
            parser.error('Run tune before evaluation')
        chosen = json.loads(lock.read_text())
        saved = pd.read_csv(out / 'tuning.csv', float_precision='round_trip')
        if chosen != selection_record(manifest, rank(saved, GRID), spec):
            parser.error('Selection does not match the saved design and development scores')
        i = chosen['candidate']
        candidates, worms = [(i, GRID[i])], (3, 4, 5)

    tasks = list(product(candidates, worms))
    print(f'{args.stage} on worms {worms}, {len(tasks)} fits including cache hits', flush=True)
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks))) as pool:
        jobs = [(i, s, w, pool.submit(fit, args.data, out / 'fits', w, 'joint', s, SEED))
                for (i, s), w in tasks]
        rows = [dict(candidate=i, **checked_scores(args.data, job.result(), s, w))
                for i, s, w, job in jobs]
    results = pd.DataFrame(rows)
    if args.stage == 'evaluate':
        results.to_csv(out / 'evaluation.csv', index=False)
        print(results[['worm', 'ari', 'ami', 'f1_1s', 'states']].to_string(index=False))
        print(results[MEASURES].mean().round(4))
        return

    ranking = rank(rows, GRID)
    selection = selection_record(manifest, ranking, spec)
    if lock.exists() and json.loads(lock.read_text()) != selection:
        raise ValueError('New selection differs from the existing lock')
    results.to_csv(out / 'tuning.csv', index=False)
    ranking.to_csv(out / 'ranking.csv', index=False)
    write_json(out / 'winner_grid.json', [selection['selected']])
    write_json(lock, selection)
    print(ranking.head(5).round(4).to_string(index=False))


if __name__ == '__main__':
    main()
