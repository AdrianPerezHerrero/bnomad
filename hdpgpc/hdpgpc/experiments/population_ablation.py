"""Compare matched final run proposals and optional interleaved population fits."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import csv
from itertools import product
from time import perf_counter

import numpy as np
import torch

from ..inference._run_search import search
from ..population import _validate
from . import population as pop


ARMS = ('refine', 'runs', 'cuts', 'cut_regroup', 'gate_cuts', 'gate_cut_regroup', 'runs_cuts', 'gate_runs_cuts')


def parser():
    cli = pop.parser(ablation=True)
    cli.description = __doc__
    cli.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS),
                     help='Final refits branching independently from one baseline')
    cli.add_argument('--during', nargs='+', choices=ARMS, default=[],
                     help='Also train separate models with these moves after every post-warmup pass')
    cli.add_argument('--seeds', type=int, nargs='+', help='Synthetic seeds, defaults to --seed')
    cli.add_argument('--scenarios', choices=pop.SCENARIOS, nargs='+', default=['all'])
    cli.add_argument('--orders', nargs='+', help='MoCap6 orders, e.g. 012345 345012 524130')
    cli.add_argument('--dynamics-modes', nargs='+', choices=('full', 'offset', 'none'),
                     help='Compare multiple population layers instead of --local-dynamics alone')
    cli.add_argument('--workers', type=int, default=1)
    cli.add_argument('--plots', action='store_true', help='Write offline interactive exercise and signal comparisons')
    cli.set_defaults(verbose='silent', persistence_gate='recurrent', gate_screen_rounds=2,
                     hdp_preset='more', noise_base='d0', sigma_prior=1., gamma_prior=1.,
                     d0_sigma_prior=1., d0_gamma_prior=1., baseline_scale=0.)
    return cli


def _arm(args, name, schedule):
    opts = copy(args)
    opts.run_search = name.removeprefix('gate_')
    opts.run_screen = 'gate' if name.startswith('gate_') else 'global'
    opts.run_schedule = schedule
    return opts


def _case(args):
    torch.set_num_threads(1)
    records, patients, truth = pop.dataset(args)
    rows, labels = [], {}
    case = args.output_dir.name

    def record(model, opts, arm, start):
        elapsed = perf_counter() - start
        opts = copy(opts)
        opts.output_dir = args.output_dir / arm
        metrics = pop.save(opts, model, patients, truth)
        info = model.split_merge_convergence_
        trace = model.population_['run_history']
        labels[arm] = model.labels_
        rows.append(dict(case=case, arm=arm, **metrics, seconds=elapsed,
                         stop=info['reason'], coupled=info.get('gate', {}).get('coupled_converged'),
                         attempts=len(trace), accepted=sum(e['accepted'] for e in trace),
                         accepted_moves=sum(e['accepted'] and e['kind'] != 'refine' for e in trace)))
        print(f"{case:26s} {arm:24s}  ARI {metrics['ari']:.4f}  error {metrics['frame_error']:.4f}  "
              f"F1 {metrics['boundary_f1']:.4f}  {elapsed:.1f}s", flush=True)

    start = perf_counter()
    base = pop.fit(args, records, patients)
    record(base, args, 'baseline', start)
    for name in args.arms:
        start = perf_counter()
        opts = _arm(args, name, 'final')
        options = pop.population_options(opts)
        _validate(base.config, options)
        branch = copy(base)
        branch._backend = search(base._backend, options)
        record(branch, opts, name, start)
    for name in args.during:
        start = perf_counter()
        opts = _arm(args, name, 'each')
        record(pop.fit(opts, records, patients), opts, 'each_' + name, start)
    _csv(args.output_dir / 'comparison.csv', rows)
    if args.plots:
        from ._population_view import write_view
        write_view(args.output_dir, records, truth, labels, args.mocap_dir, args.order)
    return rows


def _csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def jobs(args):
    modes = args.dynamics_modes or [args.local_dynamics]
    if args.mocap_dir:
        if args.seeds or args.scenarios != ['all']:
            raise ValueError('Use --orders for MoCap6. --seeds and --scenarios are synthetic controls.')
        if args.orders and any(sorted(o) != list('012345') for o in args.orders):
            raise ValueError('MoCap6 orders must be permutations of 012345')
        cases = [(args.seed, 'mocap', order) for order in args.orders or ['012345']]
    else:
        if args.orders:
            raise ValueError('--orders requires --mocap-dir')
        cases = list(product(args.seeds or [args.seed], args.scenarios, [None]))
    for mode, (seed, scenario, order) in product(modes, cases):
        opts = copy(args)
        opts.local_dynamics, opts.seed, opts.scenario, opts.order = mode, seed, scenario, order
        tag = f'mocap-{order}' if order else f'{scenario}-s{seed}'
        opts.output_dir = args.output_dir / f'{tag}-{mode}'
        yield opts


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.workers < 1 or not args.hard_assignments:
        cli.error('Choose a positive worker count and hard assignments')
    if any(n.startswith('gate_') for n in args.arms + args.during) and args.persistence_gate != 'recurrent':
        cli.error('Gate screens require --persistence-gate recurrent')
    for arm in args.arms + args.during:
        pop.population_options(_arm(args, arm, 'final'))
    cases = list(jobs(args))
    if (len({c.output_dir for c in cases}) != len(cases) or len(set(args.arms)) != len(args.arms)
            or len(set(args.during)) != len(args.during)):
        cli.error('Duplicate cases or arms')
    if args.workers == 1:
        results = list(map(_case, cases))
    else:
        with ProcessPoolExecutor(min(args.workers, len(cases))) as pool:
            results = list(pool.map(_case, cases))
    rows = [r for result in results for r in result]
    _csv(args.output_dir / 'comparison.csv', rows)
    means = []
    for arm in dict.fromkeys(r['arm'] for r in rows):
        group = [r for r in rows if r['arm'] == arm]
        means.append(dict(arm=arm, cases=len(group),
                          coupled_converged=sum(r['coupled'] is True for r in group), **{
            k: np.mean([r[k] for r in group]) for k in group[0]
            if k not in ('arm', 'case', 'coupled', 'stop', 'precision')}))
    _csv(args.output_dir / 'means.csv', means)
    if args.plots:
        from ._population_view import index
        index(args.output_dir, rows)


if __name__ == '__main__':
    main()
