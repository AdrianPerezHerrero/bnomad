"""Matched controls and a predictive subspace pilot. See README.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/synthetic_koopman'))
import run
import signals
from score import segmentation
import numpy as np
import pandas as pd
import torch

from hdpgpc import HDPGPC
from hdpgpc.experiments import adaptive_koopman as experiment, _affine, _koopman
from hdpgpc.experiments.celegans.metrics import boundaries
from hdpgpc.experiments._runs import code_digest
from sklearn.metrics import adjusted_rand_score

CLOCKS = ('shared-clock', 'cluster-clock-jump', 'cluster-clock')
MOCAP = tuple(r for r in experiment.RECORDS if not r.startswith('worm'))
MODES = ('native', 'pca-fixed', 'one-fixed', 'multi-fixed', 'multi-warm')
PROJECT = ('pca-code', 'one-code', 'multi-code')
GROUPS = ('clocks', 'mocap', 'predict', 'motion', 'cluster', 'interleaved', 'coordinates', 'drift', 'spectral')
CODE_MODES = PROJECT + ('contrast-code','spectral-code')


def design(group, seeds):
    if group == 'spectral':
        for case in MOCAP:
            yield case, 0, CLOCKS[0], 'recurrent', 'spectral-code'
        for seed in seeds:
            for case in ('clean', 'white', 'slow'):
                yield case, seed, CLOCKS[0], 'recurrent', 'spectral-code'
    if group == 'drift':
        for seed in seeds:
            for case in ('clean', 'white', 'slow'):
                for mode in ('one-code','contrast-code'):
                    yield case, seed+10, CLOCKS[0], 'recurrent', mode
    if group == 'coordinates':
        for case in MOCAP:
            for mode in PROJECT:
                yield case, 0, CLOCKS[0], 'recurrent', mode
        for seed in seeds:
            for case in ('clean', 'white', 'slow'):
                for mode in PROJECT:
                    yield case, seed, CLOCKS[0], 'recurrent', mode
    if group == 'cluster':
        for case in MOCAP:
            for gate in ('none', 'constant', 'recurrent'):
                for mode in ('native','linear-code','adaptive','deep'):
                    yield case, 0, 'cluster-clock', gate, mode
    if group == 'interleaved':
        for seed in seeds:
            for case in ('one-stream', 'two-streams'):
                for clock in CLOCKS:
                    for gate in ('none', 'iid'):
                        yield case, seed, clock, gate, 'native'
    if group == 'clocks':
        for seed in seeds:
            for case in ('constant', 'restart', 'resume'):
                for clock in CLOCKS:
                    yield case, seed, clock, 'none', 'native'
    if group == 'mocap':
        for case in MOCAP:
            for clock in CLOCKS:
                yield case, 0, clock, 'none', 'native'
            yield case, 0, CLOCKS[0], 'constant', 'native'
            for mode in ('native','linear-code','adaptive','deep'):
                yield case, 0, CLOCKS[0], 'recurrent', mode
    if group == 'predict':
        for seed in seeds:
            for case in ('clean', 'white', 'slow'):
                for mode in MODES:
                    yield case, seed, CLOCKS[0], 'recurrent', mode
    if group == 'motion':
        for case in MOCAP:
            for mode in MODES:
                yield case, 0, CLOCKS[0], 'recurrent', mode


def configuration(y, components, seed, clock, gate, mode, search='dynamics'):
    args = experiment.build_parser().parse_args([
        '--components', str(components), '--sigma-prior', '0.1', '--gamma-prior', '0.1',
        '--hdp-preset', 'max', '--noise-base', 'd0', '--constant-input', '--hard-assignments',
        '--exploration-steps', '2', '--candidate-search', search,
        '--split-merge-refine-steps', '1', '--dynamics-clock', clock,
        '--persistence-gate', 'none' if gate == 'iid' else gate])
    args.hmm_switch = gate != 'iid'
    args.seed = seed
    arm = 'affine' if mode in MODES + CODE_MODES else mode
    args = experiment.record_arguments(args, 'synthetic', arm, len(y))
    if mode not in MODES + CODE_MODES or mode == 'native':
        return experiment.configuration(y, args), {}, None
    import energy
    grid = np.arange(y.shape[1])[:, None]
    init = _koopman.initialize(y[..., None], grid, args, components)
    info = {}
    if not mode.startswith('pca-'):
        horizons = (1, 3, 6) if mode.startswith('multi-') else (1,)
        init, info = energy.initialize(y, init, horizons, penalize_drift=mode=='contrast-code',
                                       spectral_only=mode=='spectral-code')
    projection = None
    if mode in CODE_MODES:
        # A conditional model of the selected coordinates. D0 is recomputed there.
        projection = (init.offset, np.linalg.pinv(init.basis).T[:, :components])
        init = replace(init, C=np.eye(components), basis=np.eye(components),
                       Sigma=np.eye(components), offset=np.zeros(components),
                       observation_grid=np.arange(components)[:, None])
    cfg = _koopman.configure(_affine.make_config(args, init, dynamic=True), init, args)
    obs = replace(cfg.observation, koopman_freeze_rotation=mode != 'multi-warm')
    return replace(cfg, observation=obs), info, projection


def execute(spec, opts, version):
    case, seed, clock, gate, mode = spec
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(seed)
    np.random.seed(seed)
    folder = opts.output/'fits'
    folder.mkdir(exist_ok=True, parents=True)
    file = folder/('_'.join(map(str, spec))+'.json')
    start = time.monotonic()
    if case in MOCAP:
        y, truth, seconds = experiment.load_record(case, opts)
        components = 5
    elif case in ('constant','restart','resume'):
        data = signals.generate(seed, case=case, frames=600, features=12)
        y, truth = data['y'], data['z']
        components = 3
    elif case in ('one-stream', 'two-streams'):
        from streams import interleaved
        y, truth = interleaved(seed, case == 'two-streams')
        components = 3
    else:
        import energy
        y, truth, x, test_y, test_x = energy.paired(case, seed)
        components = 3
    digest = hashlib.sha256(y.tobytes()+truth.tobytes()).hexdigest()
    if not opts.refit and file.exists() and file.with_suffix('.npz').exists():
        old = json.loads(file.read_text())
        if old['version'] == version and old['input'] == digest:
            return old['result']
    mixed = case in ('one-stream', 'two-streams')
    cfg, info, projection = configuration(y, components, seed, clock, gate, mode,
                                          'combined' if mixed else 'dynamics')
    inputs = y if projection is None else (y-projection[0]) @ projection[1]
    model = HDPGPC(cfg).fit(inputs)
    z = np.asarray(model.labels_, dtype=int)
    if case in MOCAP:
        scores = boundaries(truth, z, seconds)
        metrics = dict(k=len(np.unique(z)), ari=adjusted_rand_score(truth,z),
                       switches=scores['switches'], f1=scores['f1_1s'])
    else:
        scores = segmentation(truth,z)
        metrics = dict(k=scores['k'], ari=scores['ari'], switches=scores['switches'],
                       f1=scores['f1_0' if mixed else 'f1_3'])
        if mixed:
            from sklearn.cluster import KMeans
            static = KMeans(n_clusters=2, random_state=seed, n_init=20).fit_predict(y)
            metrics['static_ari'] = adjusted_rand_score(truth, static)
    saved = dict(labels=z, truth=truth)
    if mode in MODES + CODE_MODES:
        obs = model.observation_parameters_
        saved.update(encoder=obs['encoder'], offset=obs['offset'], decoder=obs['C'])
        encoder = obs['encoder']
        if projection is not None:
            saved.update(center=projection[0], projection=projection[1])
            encoder = projection[1] @ encoder
        if case in ('clean','white','slow'):
            metrics.update(energy.probe(y, x, test_y, test_x, encoder))
    row = dict(case=case, seed=seed, clock=clock, gate=gate, mode=mode, **metrics, **info,
               stop=model.split_merge_convergence_['reason'], seconds=time.monotonic()-start)
    payload = json.dumps(dict(input=digest, version=version, result=row, config=cfg.to_dict(),
                              convergence=model.split_merge_convergence_), allow_nan=False)
    np.savez_compressed(file.with_suffix('.npz'), **saved)
    tmp = file.with_suffix('.tmp')
    tmp.write_text(payload)
    tmp.replace(file)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups', nargs='+', choices=GROUPS, default=['clocks','predict'])
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(60,66)))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--refit', action='store_true', help='Ignore cached fits after editing the pilot')
    parser.add_argument('--output', type=Path, default=ROOT/'benchmarks/predictive-koopman')
    parser.add_argument('--mocap-dir', type=Path, default=ROOT/'.bnomad/mocap6')
    opts = parser.parse_args()
    if len(set(opts.seeds)) != len(opts.seeds) or min(opts.seeds) < 0:
        parser.error('Choose unique nonnegative seeds')
    if 'drift' in opts.groups and any(s+10 in opts.seeds for s in opts.seeds):
        parser.error('The drift check adds 10 to each seed. Use disjoint seed sets.')
    if set(opts.groups).intersection(('mocap','motion','cluster','coordinates','spectral')):
        if not all((opts.mocap_dir/f).is_file() for f in ('dataset.npz','metadata_per_seq.csv')):
            parser.error('Pass --mocap-dir pointing to the bnpy datasets/mocap6 folder')
    version = code_digest()
    groups = {g:list(design(g, opts.seeds)) for g in opts.groups}
    jobs = list(dict.fromkeys(s for specs in groups.values() for s in specs))
    rows = {}
    print(f'{len(jobs)} fits', flush=True)
    with ProcessPoolExecutor(opts.workers) as pool:
        futures = {pool.submit(execute, job, opts, version):job for job in jobs}
        for i, f in enumerate(as_completed(futures)):
            spec = futures[f]
            rows[spec] = f.result()
            print(i+1, *spec, flush=True)
    for group, specs in groups.items():
        df = pd.DataFrame([rows[s] for s in specs])
        df.to_csv(opts.output/(group+'.csv'), index=False)
        keys = ['clock','gate','mode']
        if group not in ('motion','mocap','cluster'):
            keys.insert(0,'case')
        df.groupby(keys).mean(numeric_only=True).drop(columns=['seed']).to_csv(
            opts.output/(group+'-means.csv'))


if __name__ == '__main__':
    main()
