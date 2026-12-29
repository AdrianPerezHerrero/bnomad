"""Build paired contrasts for the three synthetic runs described in README.md."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import json

import run
import numpy as np
import pandas as pd

from score import KEY


def load(folder, groups, hard, refine):
    settings = json.loads((folder/'settings.json').read_text())
    assert settings.get('hard', False) == hard and settings.get('refine', 1) == refine
    scores = pd.read_csv(folder/'scores.csv')
    expected = {tuple(vars(j)[k] for k in KEY) for g in groups for j in run.design(g)
                if not (hard and j.arm in run.SEARCH)}
    for seed, part in scores.groupby('seed'):
        missing = expected-set(part[KEY].itertuples(index=False, name=None))
        if missing:
            raise ValueError(f'{folder}, seed {seed} missing {len(missing)} fits')
    return scores.set_index(KEY+['seed']).sort_index(), settings


def arm(frame, name, model='adaptive', gate='recurrent', **kwargs):
    j = run.Job(name, model, gate, **kwargs)
    return frame.loc[tuple(vars(j)[k] for k in KEY)].select_dtypes('number')


def contrasts(soft, hard, refined):
    for model in run.EMISSIONS:
        for visible, hidden in [('linear', 'yoked'), ('twist', 'yoked_twist')]:
            changes = []
            for name in (visible, hidden):
                change = arm(soft, name, model) - arm(soft, name, model, 'constant')
                yield 'recurrent - constant', name, model, change
                changes.append(change)
            yield 'gate gain visible - hidden', visible, model, changes[0]-changes[1]
    for model in ('affine', 'adaptive'):
        gains = []
        for name in ('linear', 'yoked'):
            gain = arm(soft, name, model) - arm(refined, name, model, 'constant')
            yield 'recurrent - refined constant', name, model, gain
            gains.append(gain)
        yield 'refined gate gain visible - hidden', 'linear', model, gains[0]-gains[1]
    for name in run.CORE:
        for left, right in [('deep', 'frozen'), ('adaptive', 'linear-code'), ('adaptive', 'affine'),
                            ('adaptive-tempered', 'adaptive-cold'), ('adaptive-cold', 'adaptive')]:
            yield f'{left} - {right}', name, 'soft', (
                arm(soft, name, left) - arm(soft, name, right))
    for name in ('linear', 'yoked', 'noisy', 'yoked_noisy'):
        yield 'feedback on - off', name, 'adaptive', (
            arm(soft, name) - arm(soft, name, feedback=False))
    for name in ('constant', 'restart', 'resume'):
        for clock in ('cluster-clock', 'cluster-clock-jump'):
            yield f'shared-clock - {clock}', name, 'adaptive', (
                arm(soft, name, gate='constant') - arm(soft, name, gate='constant', clock=clock))
    for name in ('drift', 'identical'):
        yield 'intercept on - off', name, 'adaptive', (
            arm(soft, name, gate='constant') - arm(soft, name, gate='constant', intercept=False))
    for name in ('constant3', 'destination'):
        yield 'recurrent - constant', name, 'adaptive', (
            arm(soft, name) - arm(soft, name, gate='constant'))
    for name in ('brief', 'brief3', 'brief3_twist'):
        yield 'combined - dynamics', name, 'adaptive', (
            arm(hard, name, search='combined') - arm(hard, name))
    for name in ('linear', 'cubic', 'log', 'twist', 'one_twist', 'flow_cubic', 'flow_log'):
        for right in ('linear-code', 'affine', 'deep'):
            yield f'adaptive - {right}', name, 'hard', (
                arm(hard, name) - arm(hard, name, right))


def summarize(soft, hard, refined):
    # Resample whole seed differences. Enumerate the bootstrap for small n.
    rng = np.random.default_rng(42)
    rows = []
    for contrast, name, variant, delta in contrasts(soft, hard, refined):
        for metric in ('ari', 'f1_3', 'precision', 'recall', 'k', 'switches', 'homogeneity',
                       'completeness', 'exit_ap', 'state_mse', 'driver_mse', 'exit_mse',
                       'entry_mse', 'brief_recall', 'brief_onsets', 'r2'):
            if metric not in delta or delta[metric].isna().any():
                continue
            x = delta[metric].to_numpy()
            n = len(x)
            idx = np.array(list(product(range(n), repeat=n))) if n <= 5 else rng.integers(n, size=(10000, n))
            lo, hi = np.quantile(x[idx].mean(axis=1), [.025, .975])
            rows.append(dict(contrast=contrast, name=name, variant=variant, metric=metric,
                             mean=x.mean(), low=lo, high=hi, positive=(x>1e-10).sum(),
                             negative=(x< -1e-10).sum(), n=n,
                             **{f'seed_{s}': v for s, v in zip(delta.index, x)}))
    return pd.DataFrame(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ('soft', 'hard', 'refined', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    soft, a = load(args.soft, ('core', 'mechanisms'), False, 1)
    hard, b = load(args.hard, ('paired', 'nonlinear', 'stress'), True, 1)
    refined, c = load(args.refined, ('refinement',), False, 25)
    for k in ('frames', 'iterations', 'explore', 'sigma', 'gamma', 'features', 'mass', 'slab', 'package'):
        assert a[k] == b[k] == c[k], k
    assert len({frozenset(d.index.get_level_values('seed')) for d in (soft, hard, refined)}) == 1
    args.output.mkdir(exist_ok=True, parents=True)
    summarize(soft, hard, refined).to_csv(args.output/'contrasts.csv', index=False)
    all_scores = pd.concat({'soft': soft, 'hard': hard, 'refined': refined}, names=['protocol']).reset_index()
    all_scores.to_csv(args.output/'fits.csv', index=False)
    grouped = all_scores.groupby(['protocol', *KEY])
    means = grouped.mean(numeric_only=True).drop(columns=['seed'])
    means.insert(0, 'fits', grouped.size())
    means.to_csv(args.output/'means.csv')
    print(pd.crosstab(all_scores.protocol, all_scores.stop))


if __name__ == '__main__':
    main()
