"""Calibrate a domain lag from the stability of the slow subspace, without labels."""
import numpy as np
import pandas as pd

from hdpgpc.emissions import estimate_koopman_observation


def grid(worm):
    return np.arange(30., 95., 5.) if worm else np.arange(1., 6.01, .5)


def background(x, lag, components=5, threshold=.5):
    """Orthonormal basis of the slow time series, invariant to signs and rotation."""
    options = estimate_koopman_observation(
        x, np.arange(x.shape[1])[:, None], components=components, max_samples=len(x),
        separate_drift=True, drift_lag=lag, drift_threshold=threshold).drift
    columns = np.flatnonzero(options['variance'] > 0) + components
    encoder = np.linalg.pinv(options['decoder']).T[:, columns]
    series = (x - x.mean(0)) @ encoder
    return np.linalg.qr(series, mode='reduced')[0]


def overlap(a, b):
    """Squared projection overlap, penalizing dimensions without a counterpart."""
    if min(a.shape[1], b.shape[1]) == 0:
        return 0.
    return float(np.square(a.T @ b).sum() / max(a.shape[1], b.shape[1]))


def select(training, durations, *, components=5):
    """Maximize worst neighboring-lag overlap across the tuning records.

    Use a second recording only as a separate stability check. Each recording
    defines its own coordinates. No behavioral annotations enter selection.
    """
    durations = np.asarray(durations, dtype=float)
    if len(durations) < 3 or not training:
        raise ValueError('Need training data and at least three durations')
    rows = []
    for record, (values, time) in training.items():
        step = np.median(np.diff(time))
        if not np.isfinite(step) or step <= 0 or len(time) != len(values):
            raise ValueError('Expected aligned observations and increasing sample times')
        lags = np.rint(durations / step).astype(int)
        if np.any(np.diff(lags) <= 0):
            raise ValueError('Use distinct increasing lags')
        bases = [background(values, int(lag), components) for lag in lags]
        for j in range(1, len(lags)-1):
            q = bases[j]
            rows.append(dict(record=record, seconds=durations[j], samples=lags[j],
                             axes=q.shape[1], left=overlap(q, bases[j-1]),
                             right=overlap(q, bases[j+1])))
    table = pd.DataFrame(rows)
    table['stability'] = table[['left','right']].min(axis=1)
    worst = table.groupby('seconds').stability.min()
    if not (worst.max() > 0):
        raise ValueError('No stable nonempty lag neighborhood across training records')
    return float(worst.idxmax()), table
