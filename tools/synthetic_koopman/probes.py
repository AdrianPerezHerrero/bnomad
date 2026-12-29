"""Diagnostic controls for the emission prior and the information in the synthetic inputs."""
import argparse
import json
from pathlib import Path

import run
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score

from hdpgpc.emissions._deep_koopman import DeepKoopman, deep_koopman_observation
from score import segmentation, record


def measurements(data, basis, curved):
    """Reuse the training sensor on an independent test sequence."""
    noise = data['y'] - data['clean']
    clean = data['clean'] @ np.linalg.pinv(data['basis'].T) @ basis.T
    if curved:
        # Two directions outside the span of the three original sensor columns.
        extra = np.linalg.qr(basis, mode='complete')[0][:, 3:5]
        a, b, d = data['code'].T
        features = np.c_[a*b, np.cos(1.5*d)-np.exp(-1.5**2/2)]
        clean += .6*np.sqrt(len(basis)/3)*features @ extra.T
    return clean + noise, clean


def residual_probe(name, seed, n):
    curved = name == 'curved'
    original = 'linear' if curved else name
    train, test = [record(original, i, n) for i in (seed, seed+10000)]
    basis = train['basis']
    y, signal = measurements(train, basis, curved)
    x, clean = measurements(test, basis, curved)
    for count in (0, 16):
        options = deep_koopman_observation(np.arange(y.shape[1]), components=3, beta_features=count,
                                          max_samples=n, random_state=seed).options
        block = DeepKoopman(y[:, :, None], 3, options)
        with torch.no_grad():
            code, _ = block.net.encode(torch.as_tensor(x))
            estimate = block.net.reconstruct(code)
        yield dict(name=name, seed=seed, dictionary=count, signal_rank=np.linalg.matrix_rank(signal),
                   clean_mse=((estimate-clean)**2).mean(), sensor_mse=((estimate-x)**2).mean(),
                   **block.net.summary())


def joint_curved(folder, settings, seeds):
    """Recheck the extra sensor after segmentation and training, using the hard protocol."""
    if not settings.get('hard') or settings['package'] != run.code_digest():
        raise ValueError('Run the hard protocol on the same checkout first')
    options = argparse.Namespace(**settings)
    rows = []
    out = folder/'curved'
    out.mkdir(exist_ok=True)
    for seed in seeds:
        train, test = [record('linear', i, options.frames) for i in (seed, seed+10000)]
        y, _ = measurements(train, train['basis'], True)
        x, target = measurements(test, train['basis'], True)
        for arm in ('linear-code', 'adaptive'):
            name = out/f'{arm}-{seed}'
            model, config = run.fit(y, run.Job('curved', arm), seed, options)
            arrays, info = run.snapshot(model, y)
            net = model._backend.deep_koopman.net
            with torch.no_grad():
                code, _ = net.encode(torch.as_tensor(x))
                estimate = net.reconstruct(code)
            np.savez_compressed(name.with_suffix('.npz'), **arrays, test_reconstruction=estimate)
            name.with_suffix('.json').write_text(json.dumps(dict(config=config, **info), allow_nan=False))
            rows.append(dict(seed=seed, arm=arm, active=info['active_features'],
                             encoder=info['encoder_features'], clean_mse=((estimate-target)**2).mean(),
                             stop=info['convergence']['reason'],
                             coupled=info['convergence']['gate']['coupled_converged'],
                             **segmentation(train['z'], arrays['labels'])))
            print(seed, arm, rows[-1]['active'], rows[-1]['clean_mse'], flush=True)
    pd.DataFrame(rows).to_csv(out/'scores.csv', index=False)


def checks(name, seed, n):
    data = record(name, seed, n)
    y, truth = data['y'], data['z']
    if data['case'] == 'identical':
        truth = np.zeros_like(truth)
    k = len(np.unique(truth))
    code = np.linalg.svd(y-y.mean(0), full_matrices=False)[0][:, :3]
    lag = (code[:-1, :, None]*code[1:, None, :]).reshape(n-1, 9)
    # A centered 11-edge pooled lag product, with known K for both baselines.
    cumulative = np.cumsum(np.vstack([np.zeros((1, 9)), lag]), axis=0)
    lower, upper = np.maximum(0, np.arange(n)-5), np.minimum(n-1, np.arange(n)+6)
    window = (cumulative[upper]-cumulative[lower])/(upper-lower)[:, None]
    row = dict(name=name, seed=seed)
    for tag, matrix in [('static', y), ('lag', window)]:
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(matrix)
        result = segmentation(truth, labels)
        row.update({tag+'_'+key: result[key] for key in ('ari', 'f1_3', 'switches')})
    moved = np.diff(data['z']) != 0
    if name in ('linear', 'yoked', 'noisy', 'yoked_noisy'):
        driver = (y@np.linalg.pinv(data['basis'].T))[:-1, 2]
        row['known_projection_ap'] = average_precision_score(moved, driver)
        row['prevalence'] = moved.mean()
    if name in ('constant3', 'destination'):
        # Expected advantage of knowing the driver for the next of two destinations.
        p = expit(4*data['trigger'][:-1][moved]) if name == 'destination' else np.full(moved.sum(), .5)
        row['destination_information'] = np.mean(p*np.log(2*p)+(1-p)*np.log(2*(1-p)))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=[20, 21, 22, 23])
    parser.add_argument('--joint-curved', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    settings = json.loads((args.folder/'settings.json').read_text())
    if args.joint_curved:
        return joint_curved(args.folder, settings, args.seeds)
    n = settings['frames']
    names = sorted({job.name for group in run.GROUPS for job in run.design(group)})
    control = pd.DataFrame(checks(name, seed, n) for seed in args.seeds for name in names)
    control.to_csv(args.folder/'baselines.csv', index=False)
    probes = pd.DataFrame(row for name in ('linear', 'cubic', 'log', 'twist', 'curved')
                          for seed in args.seeds for row in residual_probe(name, seed, n))
    probes.to_csv(args.folder/'calibration.csv', index=False)
    print(probes.groupby(['name', 'dictionary'])[['signal_rank','active_features','clean_mse']].mean())


if __name__ == '__main__':
    main()
