"""Paired synthetic fits using the package in this checkout. See README.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.setdefault('MPLBACKEND', 'Agg')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'hdpgpc'))

import numpy as np
import torch
from hdpgpc import HDPGPC
from hdpgpc.diagnostics._image_trajectories import model_latent_trajectories
from hdpgpc.experiments import adaptive_koopman as experiment
from hdpgpc.experiments._runs import code_digest
from hdpgpc.hdp._recurrence import PersistenceGates
import signals


@dataclass(frozen=True)
class Job:
    name: str
    arm: str = 'adaptive'
    gate: str = 'recurrent'
    clock: str = 'shared-clock'
    intercept: bool = True
    feedback: bool = True
    search: str = 'dynamics'


CORE = ('linear', 'yoked', 'twist', 'yoked_twist')
EMISSIONS = ('affine', 'frozen', 'deep', 'linear-code', 'adaptive')
SEARCH = ('adaptive-cold', 'adaptive-tempered')
GROUPS = ('core', 'nonlinear', 'mechanisms', 'stress', 'refinement', 'paired')


def design(group):
    if group == 'refinement':
        for name in ('linear', 'yoked'):
            for arm in ('affine', 'adaptive'):
                yield Job(name, arm, 'constant')
    if group == 'paired':
        for name in ('linear', 'twist'):
            for arm in ('affine', 'deep', 'linear-code', 'adaptive'):
                yield Job(name, arm)
    if group == 'core':  # S3. Cross both changes on exactly the same switches.
        for name in CORE:
            for arm in EMISSIONS:
                for gate in ('recurrent', 'constant'):
                    yield Job(name, arm, gate)
            for arm in SEARCH:
                yield Job(name, arm)
            yield Job(name, gate='none')
    if group == 'nonlinear':
        for name in ('cubic', 'log', 'one_twist', 'flow_cubic', 'flow_log'):
            for arm in ('affine', 'deep', 'linear-code', 'adaptive', *SEARCH):
                yield Job(name, arm)
    if group == 'mechanisms':
        for name in ('linear', 'yoked', 'noisy', 'yoked_noisy'):  # S4
            yield Job(name)
            yield Job(name, feedback=False)
        for name in ('constant', 'restart', 'resume'):  # S5
            for clock in ('shared-clock', 'cluster-clock-jump', 'cluster-clock'):
                yield Job(name, gate='constant', clock=clock)
        for name in ('drift', 'identical'):  # S6
            for intercept in (True, False):
                yield Job(name, gate='constant', intercept=intercept)
        for name in ('one', 'constant', 'four', 'identical4'):  # S7
            for arm in ('affine', 'adaptive'):
                yield Job(name, arm, 'constant')
        for name in ('constant3', 'destination'):  # S9
            for gate in ('constant', 'recurrent'):
                yield Job(name, gate=gate)
    if group == 'stress':
        for name in ('constant', 'constant_twist', 'brief3', 'brief3_twist', 'brief'):  # S1, S2, S8
            for arm in ('affine', 'linear-code', 'adaptive', *SEARCH):
                yield Job(name, arm)
            yield Job(name, gate='constant')
            if name.startswith('brief'):
                yield Job(name, search='combined')
        for name in ('gradual0', 'gradual10', 'gradual20'):  # S10
            for arm in ('affine', 'adaptive', 'adaptive-tempered'):
                yield Job(name, arm)


def recording(name, seed, frames):
    if name in signals.NAMES:
        return signals.data_for(name, seed, frames)
    args = {
        'constant_twist': dict(case='constant', strength=1.25),
        'yoked_twist': dict(case='yoked', strength=1.25),
        'noisy': dict(case='gated', driver_sd=2.),
        'yoked_noisy': dict(case='yoked', driver_sd=2.),
        'one': dict(case='constant', k=1),
        'four': dict(case='constant', k=4),
        'identical4': dict(case='identical', k=4),
        'brief3': dict(case='brief'), 'brief3_twist': dict(case='brief', strength=1.25),
        'constant3': dict(case='constant', k=3),
    }.get(name, dict(case=name))
    if name.startswith('gradual'):
        args = dict(case='gradual', ramp=int(name[7:]))
    return signals.generate(seed, frames=frames, **args)


def fit(y, job, seed, options, *, model_args=(), hmm_switch=True):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(seed)
    np.random.seed(seed)
    opts = experiment.build_parser().parse_args([
        '--components', str(getattr(options, 'components', 3)),
        '--hdp-preset', getattr(options, 'hdp_preset', 'max'), '--noise-base', 'd0',
        '--sigma-prior', str(options.sigma), '--gamma-prior', str(options.gamma),
        '--iterations', str(options.iterations), '--exploration-steps', str(options.explore),
        '--split-merge-refine-steps', str(options.refine),
        '--hard-assignments' if options.hard else '--no-hard-assignments',
        '--features', str(options.features), '--mass', str(options.mass),
        '--slab', str(options.slab), '--candidate-search', job.search,
        '--persistence-gate', job.gate, '--dynamics-clock', job.clock,
        '--constant-input' if job.intercept else '--no-constant-input', *model_args])
    opts.seed = seed
    opts.hmm_switch = hmm_switch
    arm = 'deep' if job.arm == 'frozen' else job.arm
    if job.arm == 'frozen':
        opts.deep_steps = 0
    opts = experiment.record_arguments(opts, 'synthetic', arm, len(y))
    cfg = experiment.configuration(y, opts)
    schedule = {'adaptive-tempered': tuple(opts.temperatures),
                'adaptive-cold': (1.,) * len(opts.temperatures)}.get(arm, ())
    # S4 removes only the backward contribution, including in warm starts.
    ctx = nullcontext() if job.feedback else patch.object(
        PersistenceGates, 'path_potential', lambda self, pair, redraws: None)
    with ctx:
        model = HDPGPC(cfg).fit(y, temperatures=schedule)
    return model, cfg.to_dict()


def snapshot(model, y):
    labels = np.asarray(model.labels_, dtype=int)
    backend = model._backend
    obs = model.observation_parameters_
    if 'codes' in obs:
        codes = obs['codes']
        recon = backend.deep_koopman.net.reconstruct(codes)
    else:
        codes = (y - obs['offset']) @ obs['encoder']
        recon = codes @ obs['C'].T + obs['offset']
    path = model.shared_path_
    if path is None:
        latent = np.full_like(codes, np.nan, dtype=float)
        for k, trajectory in model_latent_trajectories(model).items():
            ix = trajectory['indices']
            own = labels[ix] == k
            latent[ix[own]] = trajectory['means'][own]
    else:
        latent = path['mean']
    arrays = dict(labels=labels, latent=latent, codes=codes, recon=recon,
                  theta=np.asarray(backend.transTheta), sigma=obs['Sigma'])
    gates = model.persistence_gates_
    if gates is not None:
        arrays.update(redraw=gates['redraw_probability'], weights=gates['weights'])
    if 'beta_bernoulli' in obs:
        arrays['inclusion'] = obs['network']['posterior.prob']
    for key, a in arrays.items():
        if not np.isfinite(a).all():
            raise ValueError(f'Nonfinite {key}')
    info = dict(convergence=model.split_merge_convergence_, score=float(backend._split_merge_score),
                history=obs.get('history', []), tempering=model.tempering_history_,
                **obs.get('beta_bernoulli', {}))
    return arrays, info


def execute(job, seed, options, folder):
    name = f'{job.name}-{job.arm}-{job.gate}-{job.clock}'
    suffix = ('-noinput' if not job.intercept else '') + ('-nofb' if not job.feedback else '')
    path = folder / f'{name}{suffix}-{job.search}-s{seed}.json'
    if path.exists() and path.with_suffix('.npz').exists():
        return path.stem
    start = time.monotonic()
    y = recording(job.name, seed, options.frames)['y']
    model, config = fit(y, job, seed, options)
    arrays, details = snapshot(model, y)
    result = dict(**asdict(job), seed=seed, seconds=time.monotonic()-start, config=config, **details)
    value = json.dumps(result, indent=2, allow_nan=False)
    np.savez_compressed(path.with_suffix('.npz'), **arrays)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(value)
    tmp.replace(path)
    return path.stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups', nargs='+', choices=GROUPS, default=list(GROUPS[:4]))
    parser.add_argument('--seeds', type=int, nargs='+', default=[20, 21, 22, 23])
    parser.add_argument('--frames', type=int, default=600)
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--explore', type=int, default=2)
    parser.add_argument('--refine', type=int, default=1)
    parser.add_argument('--hard', action='store_true',
                        help='Use the original hard assignments and omit incompatible temperature schedules.')
    parser.add_argument('--sigma', type=float, default=.1)
    parser.add_argument('--gamma', type=float, default=.1)
    parser.add_argument('--features', type=int, default=16)
    parser.add_argument('--mass', type=float, default=2.)
    parser.add_argument('--slab', type=float, default=.3)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path, default=ROOT / 'benchmarks/merged-synthetic')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    jobs = list(dict.fromkeys((job, s) for g in args.groups for job in design(g)
                              if not (args.hard and job.arm in SEARCH) for s in args.seeds))
    print(len(jobs), 'fits', flush=True)
    if args.dry_run:
        return
    settings = {k: v for k, v in vars(args).items()
                if k not in ('groups', 'seeds', 'workers', 'output', 'dry_run')}
    settings['package'] = code_digest()
    settings['runner'] = hashlib.sha256(Path(__file__).read_bytes()+Path(signals.__file__).read_bytes()).hexdigest()
    spec = json.dumps(settings, sort_keys=True, indent=2)
    folder = args.output / hashlib.sha256(spec.encode()).hexdigest()[:12]
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'settings.json').write_text(spec)
    print(folder, flush=True)
    failures = 0
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(execute, j, s, args, folder): (j, s) for j, s in jobs}
        for n, f in enumerate(as_completed(futures), 1):
            try:
                print(f'[{n}/{len(jobs)}]', f.result(), flush=True)
            except Exception:
                failures += 1
                print('Failed', futures[f], file=sys.stderr, flush=True)
                traceback.print_exc()
    if failures:
        raise SystemExit(f'{failures} fits failed')


if __name__ == '__main__':
    main()
