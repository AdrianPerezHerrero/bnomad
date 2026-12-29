"""Fit paired Koopman ablations with one flattened moving window per model step."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
from itertools import product
import json
from pathlib import Path
import time
import traceback

import run  # Sets the thread limits and selects this checkout before importing the model.
import score
import numpy as np
import pandas as pd

CASES = sorted({j.name for group in run.GROUPS for j in run.design(group)})
ARMS = (*run.EMISSIONS, *run.SEARCH)


def offset(width, alignment):
    return width-1 if alignment == 'trailing' else width//2


def anchor_frames(frames, widest, alignment, stride):
    """Use exactly the same valid target frames for every width, including width one."""
    first = offset(widest, alignment)
    return np.arange(first, frames-widest+first+1, stride)


def windows(y, anchors, width, alignment):
    """Each contiguous row is [all channels at t0, all channels at t0+1, ...]."""
    starts = anchors - offset(width, alignment)
    if starts.min() < 0 or starts.max()+width > len(y):
        raise ValueError('A window extends beyond the recording')
    view = np.lib.stride_tricks.sliding_window_view(y, width, axis=0)
    return np.ascontiguousarray(view[starts].transpose(0, 2, 1)).reshape(len(starts), -1)


def evaluate(data, arrays, width, args, case_name):
    anchors = arrays['anchors']
    labels = arrays['labels']
    z = data['z'] if data['case'] != 'identical' else np.zeros_like(data['z'])
    # When striding, a switch is timestamped at the first new label. Keep every
    # true boundary in the covered interval, including short bouts between samples.
    lo, hi = anchors[0], anchors[-1]
    truth = z[lo:hi+1]
    held = np.repeat(labels, args.stride)[:len(truth)]
    row = score.segmentation(truth, held, sample_indices=anchors-lo)
    if args.stride == 1:
        row.update(score.gate_score(arrays, dict(case=data['case'],
                        generating_h=data['generating_h'][lo:hi]), truth))
    if case_name.startswith('brief'):
        row.update(score.brief_score(truth, held))
    if data['case'] == 'gradual':
        t, p = score.edges(truth), score.edges(held)
        half = data['ramp']/2
        if len(t)+len(p):
            row['ramp_f1'] = 2*score.boundary_matches(t+half, p, half+1)/(len(t)+len(p))

    # Leave a gap between the alignment training and evaluation blocks so
    # their input windows never share a raw observation, even at the widest width.
    gap = (max(args.windows)-1)//args.stride
    changes = score.edges(truth) if args.stride == 1 else np.array([], dtype=int)
    for key in ('latent', 'codes'):
        metrics = score.aligned_mse(arrays[key], data['x'][anchors], changes, gap=gap)
        if key == 'latent':
            row.update(metrics)
        else:
            row['code_mse'] = metrics['state_mse']

    pos = offset(width, args.alignment)
    y = data['y'][anchors]
    anchor_recon = arrays['recon'].reshape(len(anchors), width, -1)[:, pos]
    switches = np.r_[0, np.cumsum(np.diff(z) != 0)]
    starts = anchors-pos
    row.update(samples=len(anchors), first_frame=lo, last_frame=hi, input_dim=width*y.shape[1],
               mixed_fraction=np.mean(switches[starts+width-1] != switches[starts]),
               anchor_r2=1-np.sum((y-anchor_recon)**2)/np.sum((y-y.mean(0))**2),
               clean_mse=np.mean((data['clean'][anchors]-anchor_recon)**2))
    return row


def execute(job, seed, width, args, folder):
    name = f'w{width}-{job.name}-{job.arm}-{job.gate}-{job.clock}'
    suffix = ('-noinput' if not job.intercept else '') + ('-nofb' if not job.feedback else '')
    path = folder / f'{name}{suffix}-{job.search}-s{seed}.json'
    archive = path.with_suffix('.npz')
    data = score.record(job.name, seed, args.frames)
    anchors = anchor_frames(args.frames, max(args.windows), args.alignment, args.stride)
    if path.exists() and archive.exists():
        meta = json.loads(path.read_text())
        with np.load(archive) as saved:
            arrays = dict(saved)
        np.testing.assert_array_equal(arrays['anchors'], anchors)
    else:
        start = time.monotonic()
        y = windows(data['y'], anchors, width, args.alignment)
        flags = ['--temperatures', *map(str, args.temperatures)]
        if job.gate == 'recurrent':
            flags.extend(['--gate-weight-scale', str(args.gate_weight_scale)])
        if args.max_clusters is not None:
            flags.extend(['--max-clusters', str(args.max_clusters)])
        if job.arm != 'affine':
            flags.extend(['--deep-steps', str(args.deep_steps), '--deep-rounds', str(args.deep_rounds),
                          '--deep-samples', str(args.deep_samples)])
        if job.arm in ('deep', 'frozen'):
            flags.extend(['--deep-epochs', str(args.deep_epochs)])
        model, config = run.fit(y, job, seed, args, model_args=flags)
        arrays, details = run.snapshot(model, y)
        arrays['anchors'] = anchors
        meta = dict(**asdict(job), seed=seed, width=width, alignment=args.alignment,
                    stride=args.stride, seconds=time.monotonic()-start, config=config, **details)
        np.savez_compressed(archive, **arrays)
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(meta, indent=2, allow_nan=False))
        tmp.replace(path)
    row = score.diagnostics(meta)
    row.update(width=width, stride=args.stride, alignment=args.alignment, run_id=path.stem)
    row.update(evaluate(data, arrays, width, args, job.name))
    return row


def jobs(args):
    if args.groups:
        for group in args.groups:
            for j in run.design(group):
                if ((not args.arms or j.arm in args.arms) and (not args.gates or j.gate in args.gates)
                        and not (args.hard and j.arm in run.SEARCH)):
                    yield j
    else:
        for name, arm, gate in product(args.cases or ['linear', 'twist'],
                                       args.arms or ['affine', 'linear-code', 'adaptive'],
                                       args.gates or ['recurrent']):
            yield run.Job(name, arm, gate)


def summarize(rows, folder):
    raw = pd.DataFrame(rows).sort_values([*score.KEY, 'seed', 'width'])
    raw[['inner', 'coupled']] = raw[['inner', 'coupled']].astype(float)
    raw.to_csv(folder/'scores.csv', index=False)
    grouped = raw.groupby([*score.KEY, 'width'])
    means = grouped.mean(numeric_only=True).drop(columns=['seed', 'score'])
    means.insert(0, 'fits', grouped.size())
    means.to_csv(folder/'means.csv')
    if 1 in raw.width.values and raw.width.nunique() > 1:
        keys = [*score.KEY, 'seed']
        cols = ['ari', 'f1_3', 'shift_f1', 'switches', 'k', 'homogeneity', 'completeness',
                'active_features', 'anchor_r2', 'clean_mse', 'state_mse']
        control = raw.loc[raw.width == 1, keys+cols]
        pairs = raw[raw.width != 1].merge(control, on=keys, suffixes=('', '_base'), validate='many_to_one')
        for col in cols:
            pairs['delta_'+col] = pairs[col]-pairs[col+'_base']
        pairs[keys+['width']+['delta_'+col for col in cols]].to_csv(folder/'paired_deltas.csv', index=False)
    print(means[['ari', 'f1_3', 'switches', 'active_features', 'anchor_r2', 'coupled']].round(3).to_string())


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    tasks = parser.add_mutually_exclusive_group()
    tasks.add_argument('--cases', nargs='+', choices=CASES, help='Cross cases, arms and gates. Default linear twist.')
    tasks.add_argument('--groups', nargs='+', choices=run.GROUPS, help='Reuse the original design. Arms and gates filter it.')
    parser.add_argument('--arms', nargs='+', choices=ARMS)
    parser.add_argument('--gates', nargs='+', choices=['none', 'constant', 'recurrent'])
    parser.add_argument('--windows', nargs='+', type=int, default=[1, 5, 11], help='Widths in original frames.')
    parser.add_argument('--alignment', choices=['trailing', 'centered'], default='trailing')
    parser.add_argument('--stride', type=int, default=1, help='Frames between adjacent window anchors.')
    parser.add_argument('--frames', type=int, default=600)
    parser.add_argument('--seeds', type=int, nargs='+', default=[20, 21])
    parser.add_argument('--components', type=int, default=3)
    parser.add_argument('--max-clusters', type=int)
    parser.add_argument('--deep-epochs', type=int, default=100)
    parser.add_argument('--deep-steps', type=int, default=5)
    parser.add_argument('--deep-rounds', type=int, default=10)
    parser.add_argument('--deep-samples', type=int, default=2)
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--exploration-steps', '--explore', dest='explore', type=int, default=2)
    parser.add_argument('--split-merge-refine-steps', '--refine', dest='refine', type=int, default=1)
    parser.add_argument('--hard', action='store_true', help='Use hard assignments. Group runs omit temperature arms.')
    parser.add_argument('--hdp-preset', choices=['less', 'balanced', 'more', 'max'], default='max')
    parser.add_argument('--sigma-prior', '--sigma', dest='sigma', type=float, default=.1)
    parser.add_argument('--gamma-prior', '--gamma', dest='gamma', type=float, default=.1)
    parser.add_argument('--gate-weight-scale', type=float, default=1.)
    parser.add_argument('--features', type=int, default=16)
    parser.add_argument('--mass', type=float, default=2.)
    parser.add_argument('--slab', type=float, default=.3)
    parser.add_argument('--temperatures', type=float, nargs='+', default=[3., 1.8, 1.25, 1.])
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output-dir', type=Path, default=run.ROOT/'benchmarks/windowed-synthetic')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    args.windows = sorted(set(args.windows))
    args.seeds = list(dict.fromkeys(args.seeds))
    if min(args.windows) < 1 or max(args.windows) > args.frames or args.stride < 1:
        parser.error('Choose positive widths no larger than --frames and a positive stride')
    if args.alignment == 'centered' and any(w%2 == 0 for w in args.windows):
        parser.error('Centered windows require odd widths')
    if args.hard and set(args.arms or ()).intersection(run.SEARCH):
        parser.error('Use soft assignments for adaptive-cold and adaptive-tempered')
    if not 0 <= min(args.seeds) <= max(args.seeds) < 2**32:
        parser.error('Seeds must be in [0, 2**32)')
    if min(args.workers, args.features, args.components, args.iterations, args.explore, args.refine) < 1:
        parser.error('Use positive worker, feature, component and iteration counts')
    if args.max_clusters is not None and args.max_clusters < 1:
        parser.error('Use a positive cluster cap')
    if min(args.deep_epochs, args.deep_steps) < 0 or min(args.deep_rounds, args.deep_samples) < 1:
        parser.error('Use nonnegative epochs and steps and positive rounds and samples')
    if not all(np.isfinite(v) and v > 0 for v in [args.sigma, args.gamma, args.mass, args.slab, args.gate_weight_scale]):
        parser.error('Noise and feature priors and gate scale must be finite and positive')
    ts = args.temperatures
    if not np.isfinite(ts).all() or ts[0] <= 1 or ts[-1] != 1 or any(a < b for a,b in zip(ts, ts[1:])):
        parser.error('Temperatures must decrease from above one to one')
    n = len(anchor_frames(args.frames, max(args.windows), args.alignment, args.stride))
    if args.components >= min(n, min(args.windows)*24) or n//2-(max(args.windows)-1)//args.stride <= args.components:
        parser.error('Too few samples or channels for the selected components and disjoint alignment blocks')
    if not any(jobs(args)):
        parser.error('No requested fits in these groups')
    return args


def main():
    args = parse()
    plan = list(product(dict.fromkeys(jobs(args)), args.seeds, args.windows))
    frames = anchor_frames(args.frames, max(args.windows), args.alignment, args.stride)
    print(f'{len(plan)} fits, {len(frames)} common anchors, frames {frames[0]} to {frames[-1]}', flush=True)
    if args.dry_run:
        return
    settings = {k:v for k,v in vars(args).items() if k not in ('workers', 'output_dir', 'dry_run')}
    settings['package'] = run.code_digest()
    settings['runner'] = hashlib.sha256(b''.join(Path(p).read_bytes() for p in
        (__file__, run.__file__, run.signals.__file__, score.__file__))).hexdigest()
    spec = json.dumps(settings, indent=2, sort_keys=True)
    folder = args.output_dir/hashlib.sha256(spec.encode()).hexdigest()[:12]
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'settings.json').write_text(spec)
    print(folder, flush=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        pending = {pool.submit(execute, *j, args, folder):j for j in plan}
        for i, f in enumerate(as_completed(pending), 1):
            try:
                row = f.result()
                rows.append(row)
                print(f"[{i}/{len(plan)}] {row['run_id']} ARI={row['ari']:.3f} F1={row['f1_3']:.3f}", flush=True)
            except Exception:
                print('Failed', pending[f], flush=True)
                traceback.print_exc()
    if len(rows) < len(plan):
        raise SystemExit(f'{len(plan)-len(rows)} fits failed. Repeat the command to reuse completed fits.')
    summarize(rows, folder)


if __name__ == '__main__':
    main()
