"""Evaluate the drift-separated affine emission on paired records."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

import study
import energy
import numpy as np
import pandas as pd
import signals
import torch

from hdpgpc import HDPGPC
from sklearn.metrics import adjusted_rand_score
from review import axis_r2


def record(case, seed):
    if case == 'slow-driver':
        # A genuinely slow switching cue. Its removal can hurt the gate.
        with patch.object(signals, 'DRIVER', .995):
            return energy.paired('white', seed)
    return energy.paired(case, seed)


def fit(job, args):
    case, seed, mode = job
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(seed)
    np.random.seed(seed)
    motion = case in study.MOCAP
    dim = 5 if motion else 3
    if motion:
        y, z, seconds = study.experiment.load_record(case, args)
    else:
        y, z, x, test_y, test_x = record(case, seed)
    base = 'drift' if mode == 'split' else mode
    cfg, _, projection = study.configuration(y, dim, seed, 'shared-clock', 'recurrent', base)
    inputs = y if projection is None else (y-projection[0]) @ projection[1]
    model = HDPGPC(cfg).fit(inputs)
    obs, path, background = model.observation_parameters_, model.shared_path_, model.drift_path_
    labels = np.asarray(model.labels_, dtype=int)
    f1 = (study.boundaries(z,labels,seconds)['f1_1s'] if motion
          else study.segmentation(z,labels)['f1_3'])
    row = dict(case=case, seed=seed, mode=mode, ari=adjusted_rand_score(z,labels), f1=f1,
               k=len(np.unique(labels)), switches=np.count_nonzero(np.diff(labels)),
               stop=model.split_merge_convergence_['reason'])
    encoder = obs['encoder'] if projection is None else projection[1] @ obs['encoder']
    saved = dict(labels=labels, truth=z, encoder=encoder, path=path['mean'])
    if background is not None:
        saved.update(contribution=background['contribution'], lag=obs['lag'],
                     signal=path['mean'] @ obs['C'].T, offset=obs['offset'],
                     variance=background['variance'], drift=background['mean'])
        if case == 'slow':
            raw = y - energy.paired('clean',seed)[0]
            target = raw - raw.mean(0)
            row['drift_r2'] = 1 - np.sum((target-background['contribution'])**2)/np.sum(target**2)
            saved.update(target=target)
    if not motion:
        row.update(energy.probe(y,x,test_y,test_x,encoder))
        center = y.mean(0)
        train, test = (y-center)@encoder, (test_y-center)@encoder
        row['axis_r2'] = axis_r2(train,x[:,2],test,test_x[:,2])
        # Label-free choice of axis by the magnitude of the fitted gate slopes.
        # Simulator truth is used only to set the single-coordinate scale and score.
        weights = model.persistence_gates_['weights']
        index = np.linalg.norm(weights, axis=0).argmax()
        row['gate_axis_r2'] = axis_r2(train[:, [index]],x[:,2],test[:, [index]],test_x[:,2])
        saved.update(x=x, gate_weights=weights)
    np.savez_compressed(args.output / f'{case}_{seed}_{mode}.npz', **saved)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(80,86)))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--mocap-dir', type=Path, help='Also include all six MoCap recordings')
    parser.add_argument('--output', type=Path, default=study.ROOT/'benchmarks/koopman-drift')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    jobs = [(case,seed) for seed in dict.fromkeys(args.seeds) for case in ('clean','white','slow','slow-driver')]
    if args.mocap_dir:
        jobs.extend((case,0) for case in study.MOCAP)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(fit,(case,seed,arm),args) for case,seed in jobs
                   for arm in ('native','spectral-code','split')]
        for i, future in enumerate(as_completed(futures)):
            row = future.result()
            rows.append(row)
            print(i+1, row['case'], row['seed'], row['mode'], flush=True)
    df = pd.DataFrame(rows).sort_values(['case','seed','mode'])
    df.to_csv(args.output/'scores.csv', index=False)
    df.loc[df.case.isin(study.MOCAP),'case'] = 'mocap'
    print(df.groupby(['case','mode']).mean(numeric_only=True).drop(columns='seed').round(3).to_string())


if __name__ == '__main__':
    main()
