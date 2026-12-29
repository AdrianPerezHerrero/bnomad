"""Score saved fits retrospectively using the simulated truth. No truth is used in fit()."""
from functools import lru_cache
import argparse
import json
from pathlib import Path

import run
import numpy as np
import pandas as pd
from sklearn.metrics import (adjusted_rand_score, average_precision_score,
                             homogeneity_completeness_v_measure)
from hdpgpc.experiments._calms21_metrics import boundary_matches

KEY = ['name', 'arm', 'gate', 'clock', 'intercept', 'feedback', 'search']
record = lru_cache(maxsize=256)(run.recording)


def edges(z):
    return np.flatnonzero(np.diff(z)) + 1


def segmentation(truth, labels, *, sample_indices=slice(None)):
    """Score boundaries in original frames and partitions at the sampled frames."""
    true, pred = edges(truth), edges(labels)
    n = len(true) + len(pred)
    observed, predicted = truth[sample_indices], labels[sample_indices]
    h, c, _ = homogeneity_completeness_v_measure(observed, predicted)
    k = len(np.unique(labels))
    row = dict(k=k, true_k=len(np.unique(truth)), switches=len(pred), true_switches=len(true),
               ari=adjusted_rand_score(observed, predicted), homogeneity=h, completeness=c)
    for tol in (0, 1, 3):
        hits = boundary_matches(true, pred, tol)
        row[f'f1_{tol}'] = 2*hits/n if n else np.nan
    row.update(precision=hits/len(pred) if len(pred) else np.nan,
               recall=hits/len(true) if len(true) else np.nan, extra=len(pred)-hits)
    if len(true):
        # Shift the entire set of predicted edges on a circle, keeping their count.
        shifts = np.unique(np.linspace(8, len(labels)-9, 64, dtype=int))
        row['shift_f1'] = np.mean([2*boundary_matches(true, np.sort(
            (pred-1+shift) % (len(labels)-1) + 1), 3)/n for shift in shifts])
    return row


def bouts(z):
    borders = np.r_[0, edges(z), len(z)]
    return [(u, v) for u, v in zip(borders, borders[1:]) if 0 < u and v < len(z)]


def brief_score(truth, labels):
    # Score a recovered brief state only when BOTH edges belong to the same bout.
    short = [(u, v) for u, v in bouts(truth) if v-u <= 10]
    guesses = bouts(labels)
    hits = 0
    durations = []
    used = []
    for u, v in short:
        for i, (start, end) in enumerate(guesses):
            if abs(u-start) <= 2 and abs(v-end) <= 2:
                if truth[u-1] == truth[v] and labels[start-1] != labels[end]:
                    continue
                hits += 1
                durations.append(abs((v-u)-(end-start)))
                used.append(labels[start])
                guesses.pop(i)
                break
    if not short:
        return {}
    onsets = np.array([a for a, _ in short])
    return dict(brief_total=len(short), brief_hits=hits, brief_recall=hits/len(short),
                brief_onsets=boundary_matches(onsets, edges(labels), 1)/len(short),
                brief_reuse=np.bincount(used).max()/len(short) if used else 0.,
                duration_mae=np.mean(durations) if hits else np.nan)


def aligned_mse(source, target, transitions, *, gap=0):
    # Fit the linear alignment on the first half, evaluate on the second half.
    inputs = np.c_[source, np.ones(len(source))]
    n = len(inputs)//2
    coef = np.linalg.lstsq(inputs[:n-gap], target[:n-gap], rcond=None)[0]
    errors = (inputs@coef-target)**2
    result = dict(state_mse=errors[n:].mean(), driver_mse=errors[n:, 2].mean())
    exits = transitions[transitions > n] - 1
    if len(exits):
        result['exit_mse'] = errors[exits, 2].mean()
    entry = transitions[transitions >= n]
    if len(entry):
        ix = np.unique(entry[:, None]+np.arange(3))
        result['entry_mse'] = errors[ix[ix < len(inputs)]].mean()
    return result


def gate_score(d, data, truth):
    if 'redraw' not in d or not len(edges(truth)):
        return {}
    # Smoothed, plug-in exit score conditional on an allocated destination.
    # Includes the posterior row probability of redrawing the source itself.
    h = d['redraw']
    k = h.shape[1]
    theta = d['theta'][:k, :k]
    leave = 1 - np.diag(theta)/theta.sum(1)
    source = d['labels'][:-1]
    probability = h[np.arange(len(source)), source]*leave[source]
    event = np.diff(truth) != 0
    result = dict(exit_ap=average_precision_score(event, probability),
                  exit_brier=np.mean((event-probability)**2), prevalence=event.mean())
    if data['case'] in ('gated', 'yoked') and probability.std() > 1e-10:
        result['hazard_corr'] = np.corrcoef(probability, data['generating_h'])[0, 1]
    return result


def diagnostics(j):
    conv = j['convergence']
    gate = conv.get('gate', {})
    row = {k: j[k] for k in KEY + ['seed', 'score', 'seconds']}
    for k in ('active_features', 'encoder_features', 'expected_features', 'active_links', 'feature_kl'):
        row[k] = j.get(k, np.nan)
    row.update(iterations=conv['iteration'], stop=conv['reason'], stable=int(conv['reason'].startswith('stable')),
               capped=int(conv['reason']=='iteration_limit'), coupled=gate.get('coupled_converged', np.nan),
               inner=gate.get('converged', np.nan), residual=gate.get('assignment_residual', np.nan),
               updates=sum(x['accepted'] for x in j['history']), attempts=len(j['tempering']),
               accepted=sum(x['accepted'] for x in j['tempering']))
    return row


def score(path, frames):
    j = json.loads(path.read_text())
    data = record(j['name'], j['seed'], frames)
    y = data['y']
    truth = data['z'] if data['case'] != 'identical' else np.zeros(frames, dtype=int)
    row = diagnostics(j)
    with np.load(path.with_suffix('.npz')) as d:
        labels = d['labels']
        assert len(labels) == len(y) and d['latent'].shape == data['x'].shape
        row.update(segmentation(truth, labels), **aligned_mse(d['latent'], data['x'], edges(truth)))
        row.update(gate_score(d, data, truth))
        row['code_mse'] = aligned_mse(d['codes'], data['x'], edges(truth))['state_mse']
        row['r2'] = 1 - np.sum((y-d['recon'])**2)/np.sum((y-y.mean(0))**2)
        row['clean_mse'] = np.mean((d['recon']-data['clean'])**2)
        if 'inclusion' in d:
            assert (d['inclusion'] > .5).any(1).sum() == j['active_features']
        if j['name'].startswith('brief'):
            row.update(brief_score(truth, labels))
        if data['case'] == 'gradual':
            t, p = edges(truth), edges(labels)
            half = data['ramp']/2
            row['ramp_f1'] = 2*boundary_matches(t+half, p, half+1)/(len(t)+len(p))
            if len(p):
                row['ramp_distance'] = np.maximum(0, abs(p[:, None]-t-half).min(1)-half).mean()
            row['extra_in_ramp'] = sum(max(0, ((p >= a) & (p <= a+data['ramp'])).sum()-1)
                                       for a in t)/max(len(t), 1)
    row['run_id'] = path.stem
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    settings = json.loads((args.folder/'settings.json').read_text())
    rows = [score(p, settings['frames']) for p in sorted(args.folder.glob('*-s[0-9]*.json'))]
    if not rows:
        parser.error('No completed fits in the given folder')
    raw = pd.DataFrame(rows)
    for key in ('inner', 'coupled'):
        raw[key] = raw[key].astype(float)
    assert not raw.duplicated(KEY+['seed']).any()
    raw.to_csv(args.folder/'scores.csv', index=False)
    grouped = raw.groupby(KEY)
    means = grouped.mean(numeric_only=True).drop(columns=['seed'])
    means.insert(0, 'fits', grouped.size())
    means.to_csv(args.folder/'means.csv')
    print(len(raw), 'fits,', len(means), 'settings')
    print(raw.stop.value_counts())


if __name__ == '__main__':
    main()
