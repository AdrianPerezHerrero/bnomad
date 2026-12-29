"""Paired offline lag, recurrence, search budget and proposal-order experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
from hdpgpc.experiments import adaptive_koopman as experiment
if __package__:
    from .lag_selection import background, grid, select
else:
    from lag_selection import background, grid, select

MOCAP = experiment.RECORDS[:6]
WORMS = tuple(f'worm{i}' for i in range(1, 6))


def crop(record_data, version):
    """Keep the original time base and slice observations and annotations together."""
    n = len(record_data[0]) // 10
    bounds = {'full': slice(None), 'no-start': slice(n, None), 'no-end': slice(0, len(record_data[0])-n)}
    return tuple(values[bounds[version]] for values in record_data)


@dataclass(frozen=True)
class Job:
    record: str
    variant: str
    lag: int
    search: str
    steps: int
    order: str
    screen: int
    iterations: int
    out: Path
    mocap: Path
    worm: Path
    version: str = 'full'

    @property
    def arm(self):
        if self.variant == 'affine':
            return 'affine'
        return 'drift-gate' if self.variant.endswith('-gate') else 'drift'

    def options(self):
        name = f'{self.record}_{self.variant}_l{self.lag}_{self.search}_{self.steps}_{self.order}'
        root = self.out if self.version == 'full' else self.out.parent/'crops'/self.version
        output = root / f'screen{self.screen}-it{self.iterations}' / name
        argv = ['--records', self.record, '--arms', self.arm, '--components', '5',
                '--noise-base', 'd0', '--sigma-prior', '1', '--gamma-prior', '1', '--hdp-preset', 'more',
                '--constant-input', '--lds-degrees', '5', '--hard-assignments',
                '--persistence-gate', 'recurrent', '--dynamics-clock', 'shared-clock',
                '--candidate-search', self.search, '--proposal-order', self.order,
                '--exploration-steps', str(self.steps), '--iterations', str(self.iterations),
                '--split-merge-refine-steps', '1', '--output-dir', str(output),
                '--worm-dir', str(self.worm), '--mocap-dir', str(self.mocap)]
        if self.screen:
            argv += ['--gate-screen-rounds', str(self.screen)]
        if self.lag:
            argv += ['--drift-lag', str(self.lag), '--drift-threshold',
                     '1' if self.variant == 'control' else '0.5']
        args = experiment.build_parser().parse_args(argv)
        args.seed = 0
        experiment.validate_common(args)
        return args


def run_job(job):
    args = job.options()
    dest = experiment.fit_directory(args, job.record, job.arm)
    key = dict(vars(job), out=str(job.out), worm=str(job.worm), mocap=str(job.mocap))
    if job.version == 'full':
        key.pop('version')  # maintain compatibility with the first study
    marker = dest / 'job.json'
    if marker.is_file() and all((dest / file).exists() for file in
                                ('fit.npz', 'result.json', 'proposals.json', 'config.json')):
        if json.loads(marker.read_text()) != key:
            raise ValueError(f'Incompatible cached job at {dest}')
        return 'cached', dest
    start = time.monotonic()
    print('start', job.version, dest.parent.name, flush=True)
    data = crop(experiment.load_record(job.record, args), job.version)
    experiment.run((job.record, job.arm, args), record_data=data)
    temporary = marker.with_suffix('.tmp')
    temporary.write_text(json.dumps(key, indent=2))
    temporary.replace(marker)
    return f'{time.monotonic()-start:.1f}s', dest


def jobs(args):
    for worms, records in ((True, WORMS), (False, MOCAP)):
        chosen = [r for r in records if r in args.records]
        if not chosen:
            continue
        def data(rec):
            x, _, t = experiment.load_record(rec, args)
            return x, t
        seconds, table = select({r: data(r) for r in records[:2]}, grid(worms))
        domain = 'worms' if worms else 'mocap'
        table.to_csv(args.out/f'stability-{domain}.csv', index=False)
        print(domain, 'selected lag in seconds', seconds, flush=True)
        for record, version in product(chosen, args.versions):
            x, t = crop(data(record), version)
            for variant in args.variants:
                if variant.startswith('fixed') and not worms:
                    continue
                duration = 60. if worms and variant.startswith('fixed') else seconds
                lag = round(duration / np.median(np.diff(t))) if variant not in (
                    'affine','original','original-gate') else 0
                if lag and variant.endswith('-gate') and not background(x, lag).shape[1]:
                    print('empty background', record, variant, flush=True)
                    continue
                for search in args.search:
                    for steps in args.steps:
                        for order in args.orders:
                            if order.endswith('_first') and search != 'combined':
                                continue
                            yield Job(record, variant, lag, search, steps, order, args.screen,
                                      args.iterations, args.out, args.mocap_dir, args.worm_dir, version)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', nargs='+', choices=WORMS+MOCAP, default=WORMS[:2]+MOCAP[:2])
    parser.add_argument('--versions', nargs='+', choices=('full','no-start','no-end'), default=['full'],
                        help='Use whole records or remove the first or last 10 percent after loading.')
    parser.add_argument('--variants', nargs='+', choices=('affine','original','original-gate','control',
                        'lag','lag-gate','fixed','fixed-gate'), default=['affine','control','lag','lag-gate'])
    parser.add_argument('--search', nargs='+', choices=('combined','dynamics'), default=['combined'])
    parser.add_argument('--steps', nargs='+', type=int, default=[2,12])
    parser.add_argument('--orders', nargs='+', choices=('standard','reverse','noise_first','dynamics_first'),
                        default=['standard'])
    parser.add_argument('--screen', type=int, default=0, help='0 uses full search, positive opts into --gate-screen-rounds.')
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out', type=Path, default=Path('benchmarks/lag-search/study'))
    parser.add_argument('--mocap-dir', type=Path, default=Path('.bnomad/mocap6'))
    parser.add_argument('--worm-dir', type=Path, default=Path('.bnomad/celegans/data'))
    args = parser.parse_args()
    if min(args.steps) < 0 or args.screen < 0 or min(args.workers, args.iterations) < 1:
        parser.error('Require nonnegative steps and screening rounds, positive workers and iterations')
    args.out.mkdir(exist_ok=True, parents=True)
    plan = list(dict.fromkeys(jobs(args)))
    if not plan:
        parser.error('No valid jobs. Use combined for family priorities and worms for the fixed 60 s arms.')
    plan.sort(key=lambda j: (j.order != 'standard', j.search!='combined', j.steps != 12,
                             args.variants.index(j.variant),j.record))
    print(len(plan), 'fits', flush=True)
    failures = []
    with ProcessPoolExecutor(args.workers) as pool:
        pending = {pool.submit(run_job, j): j for j in plan}
        for task in as_completed(pending):
            try:
                status, path = task.result()
                print(status, path, flush=True)
            except Exception as error:
                failures.append((pending[task], str(error)))
                print('FAILED', pending[task], repr(error), flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} failed jobs: {failures[0]}')


if __name__ == '__main__':
    main()
