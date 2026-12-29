"""Cross-domain BNomad pilots. Run from the repository root, see README.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SYNTH = ROOT / 'tools/synthetic_koopman'
sys.path.insert(0, str(SYNTH))
import run  # Sets single-threaded BLAS and imports this checkout.
import numpy as np
import records

DOMAINS = ('engine', 'bike', 'flow', 'camera')
ARMS = [('affine', 'constant'), ('affine', 'recurrent'), ('linear-code', 'recurrent'),
        ('deep', 'recurrent'), ('adaptive', 'constant'), ('adaptive', 'recurrent')]
CLUSTER_VARIANTS = ('iid', 'iid-shared', 'hmm', 'hmm-shared', 'iid-permuted')
SEEDS = dict(engine=1, bike=4, flow=12, camera=8)


def variants(domain):
    if domain == 'bike':
        for arm in ('affine', 'adaptive', 'linear-code'):
            for variant in CLUSTER_VARIANTS:
                yield arm, 'none', variant
    for arm, gate in ARMS:
        yield arm, gate, 'main'
        if gate == 'recurrent' and arm in ('affine', 'adaptive'):
            if domain == 'bike':
                yield arm, gate, 'permuted'
            if domain == 'engine':
                yield arm, gate, 'compressed'
                if arm == 'affine':
                    yield arm, gate, 'raw'


def cases(domain, args):
    if domain == 'bike':
        data = records.bikes(records.source(args.cache, 'bike.zip', args.download))
        for seed in args.seeds:
            yield 'days', seed, data
    elif domain == 'engine':
        path = records.source(args.cache, 'N-CMAPSS_DS02-006.h5', args.download)
        for name, data in records.engines(path):
            yield name, args.seeds[0], data
    else:
        for seed in args.seeds:
            if domain == 'flow':
                for i, name in enumerate(('uniform', 'variable')):
                    yield name, seed, records.flow(seed, i)
            elif domain == 'camera':
                for amount in (0., .6, 1.2):
                    yield f'curve-{amount:.1f}', seed, records.camera(seed, amount)


def fit(folder, domain, name, seed, arm, gate, variant, settings, code):
    with np.load(folder / 'data.npz') as data:
        x = data[variant if variant in ('raw', 'compressed') else 'y']
    order = np.arange(len(x))
    if variant.endswith('permuted'):
        order = np.random.default_rng(seed).permutation(order)
    y = x[order]
    if gate == 'none':
        clock = 'shared-clock' if variant.endswith('shared') else 'cluster-clock'
        job = run.Job(name, arm, gate, clock=clock, search='combined')
    else:
        job = run.Job(name, arm, gate)
    recipe = dict(domain=domain, **asdict(job), variant=variant, seed=seed, settings=settings,
                  package=code, input_sha256=hashlib.sha256(y.tobytes()).hexdigest())
    dest = folder / f'{arm}_{gate}_{variant}.json'
    if dest.exists() and dest.with_suffix('.npz').exists():
        if json.loads(dest.read_text())['recipe'] == recipe:
            return 'cached'
    tic = time.monotonic()
    model, cfg = run.fit(y, job, seed, argparse.Namespace(**settings),
                         hmm_switch=not variant.startswith('iid'))
    arrays, details = run.snapshot(model, y)
    result = dict(recipe=recipe, seconds=time.monotonic()-tic, config=cfg, **details)
    value = json.dumps(result, indent=2, allow_nan=False)
    np.savez_compressed(dest.with_suffix('.npz'), order=order, **arrays)
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(value)
    tmp.replace(dest)
    return 'fitted'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domains', nargs='+', choices=DOMAINS, default=DOMAINS)
    parser.add_argument('--seeds', type=int, nargs='+',
                        help='Override defaults (engine 40, bike 40–43, camera 40–47, flow 40–51). '
                             'Only the first seed is used for engines.')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--cache', type=Path, default=ROOT/'.bnomad/domain-pilots')
    parser.add_argument('--download', action='store_true', help='Fetch missing archives (~2.45 GB with engine)')
    parser.add_argument('--output', type=Path, default=ROOT/'benchmarks/domain-pilots')
    parser.add_argument('--sigma-prior', type=float, default=.1)
    parser.add_argument('--gamma-prior', type=float, default=.1)
    parser.add_argument('--hdp-preset', default='max')
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--features', type=int, default=16)
    parser.add_argument('--score-only', action='store_true', help='Rescore the selected output without raw data')
    parser.add_argument('--fit-only', action='store_true')
    args = parser.parse_args()
    if args.score_only and args.fit_only:
        parser.error('Choose only one of --score-only and --fit-only')
    if args.seeds and (len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0):
        parser.error('Seeds must be unique and nonnegative')

    def selected(domain):
        return args.seeds or list(range(40, 40+SEEDS[domain]))

    if not args.score_only:
        code = run.code_digest() + '-' + hashlib.sha256((SYNTH / 'run.py').read_bytes()).hexdigest()
        todo = []
        for domain in dict.fromkeys(args.domains):
            settings = dict(components=2 if domain == 'flow' else 3, hdp_preset=args.hdp_preset,
                            sigma=args.sigma_prior, gamma=args.gamma_prior, iterations=args.iterations,
                            explore=2, refine=1, hard=True, features=args.features, mass=2., slab=.3)
            options = argparse.Namespace(**vars(args))
            options.seeds = selected(domain)
            for name, seed, data in cases(domain, options):
                folder = args.output / domain / f'{name}_{seed}'
                folder.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(folder/'data.npz', **data)
                for arm, gate, variant in variants(domain):
                    todo.append((folder, domain, name, seed, arm, gate, variant, settings, code))
        print(f'{len(todo)} fits in {args.output}', flush=True)
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = {pool.submit(fit, *job): job for job in todo}
            for i, future in enumerate(as_completed(jobs), start=1):
                job = jobs[future]
                print(i, future.result(), *job[1:7], flush=True)
    if not args.fit_only:
        import evaluate
        for domain in dict.fromkeys(args.domains):
            evaluate.summarize(args.output / domain, selected(domain), set(variants(domain)))


if __name__ == '__main__':
    main()
