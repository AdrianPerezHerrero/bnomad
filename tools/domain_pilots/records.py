"""Observations and separate reference variables for the three pilots."""
import hashlib
import subprocess
import zipfile

import numpy as np
import pandas as pd

import signals

FILES = {
    'bike.zip': ('https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip',
                 'b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401'),
    'N-CMAPSS_DS02-006.h5': (
        'https://huggingface.co/datasets/NovaBenya/N-CMAPSS_DS02-006.h5/resolve/main/N-CMAPSS_DS02-006.h5',
        '47971a68b239ecb756833218a95d68ded6eb7e63ee84e86671c8b188de1ca765'),
}


def source(cache, name, download):
    path = cache / name
    url, expected = FILES[name]
    if not path.exists():
        if not download:
            raise FileNotFoundError(f'Provide {path} or pass --download')
        cache.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix('.partial')
        subprocess.run(['curl', '-fsSL', '--retry', '2', url, '-o', str(tmp)], check=True)
    else:
        tmp = path
    digest = hashlib.sha256()
    with tmp.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f'Unexpected SHA-256 for {tmp}')
    if path != tmp:
        tmp.replace(path)
    return path


def bikes(path):
    with zipfile.ZipFile(path) as archive:
        hr = pd.read_csv(archive.open('hour.csv'))
        day = pd.read_csv(archive.open('day.csv')).set_index('dteday').sort_index()
    y = hr.pivot(index='dteday', columns='hr', values='cnt').reindex(day.index)
    np.testing.assert_array_equal(y.sum(axis=1), day.cnt)
    # Omit severely incomplete days. The rest of the missing bins have zero reported count.
    keep = y.count(axis=1) >= 22
    profiles = 24 * y[keep].fillna(0).to_numpy() / day.cnt[keep].to_numpy()[:, None]
    info = day[keep]
    train = info.yr.to_numpy() == 0
    weather = hr.pivot(index='dteday', columns='hr', values='weathersit').loc[info.index]
    pm = weather.loc[:, 16:19]
    if pm.isna().any().any():
        raise ValueError('Missing evening weather')
    return dict(y=profiles[train], test=profiles[~train], dates=info.index.to_numpy(str),
                working=info.workingday.to_numpy(), casual=(info.casual/info.cnt).to_numpy(),
                wet=pm.ge(3).any(axis=1).to_numpy())


def flow(seed, nonlinear, n=600):
    """One smooth law. Phase-dependent speed is continuous even at x1=0."""
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.normal(size=(12, 2)))[0] * np.sqrt(6)

    def simulate():
        x = rng.normal(size=(n + 101, 2))
        for i in range(len(x) - 1):
            a, b = x[i]
            w = .28 + nonlinear * .23 * np.tanh(4 * a)
            c, s = np.cos(w), np.sin(w)
            x[i+1] = .985 * np.array([a*c-b*s, a*s+b*c]) + np.sqrt(1-.985**2)*x[i+1]
        return x[100:]

    train, test = simulate(), simulate()
    y = train[:-1] @ basis.T + .08 * rng.normal(size=(n, 12))
    test_y = test @ basis.T + .08 * rng.normal(size=(n+1, 12))
    return dict(y=y, train=train, test=test, test_y=test_y)


def camera(seed, amplitude, n=600):
    """Same gated process and random mixing for each curvature, with extra sensor channels."""
    base = signals.generate(seed, frames=n)
    rng = np.random.default_rng(seed + 50000)
    q = np.linalg.qr(rng.normal(size=(24, 7)))[0]
    a, b, d = base['code'].T
    extra = np.c_[np.sin(2*a), np.cos(a+b), np.tanh(2*b*d), np.cos(2*d)]
    # Fixed scale across curvature levels preserves the linear channels' SNR.
    clean = np.c_[base['code'], amplitude*extra] @ q.T * np.sqrt(8)
    return dict(y=clean + .2*rng.normal(size=clean.shape), z=base['z'], clean=clean)
def engines(path):
    """Learn a common operating-condition correction on early development flights."""
    import h5py
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    def flights(f, split):
        a = f['A_'+split][:]
        cuts = np.flatnonzero(np.any(np.diff(a[:, :2], axis=0), axis=1)) + 1
        for start, stop in zip(np.r_[0, cuts], np.r_[cuts, len(a)]):
            unit, cycle, _, hs = a[start].astype(int)
            if np.any(a[start:stop, 3] != hs):
                raise ValueError(f'Health flag changes during flight {unit}/{cycle}')
            yield unit, cycle, hs, slice(start, stop, 10)

    with h5py.File(path) as f:
        assert list(f['A_var'][:]) == [b'unit', b'cycle', b'Fc', b'hs']
        dev = list(flights(f, 'dev'))
        early = [ix for _, t, _, ix in dev if t <= 8]
        w = np.vstack([f['W_dev'][ix] for ix in early])
        x = np.vstack([f['X_s_dev'][ix] for ix in early])
        regression = make_pipeline(StandardScaler(), PolynomialFeatures(4, include_bias=False),
                                   Ridge(alpha=.01)).fit(w, x)
        records = {}
        for split, groups in [('dev', dev), ('test', flights(f, 'test'))]:
            for u, t, hs, ix in groups:
                w, x = f['W_'+split][ix], f['X_s_'+split][ix]
                residual = np.median(x-regression.predict(w), axis=0)
                # Simulator parameters at flight start are retained only for diagnostics.
                theta = f['T_'+split][ix.start]
                records.setdefault((split, u), []).append((t, hs, residual, x.mean(axis=0), theta))
    # Estimate sensor scales from within-engine variability in early dev flights only.
    def scale(j):
        early = [np.stack([r[j] for r in rows[:8]]) for (s, _), rows in records.items() if s == 'dev']
        return np.vstack([x - x.mean(0) for x in early]).std(0).clip(min=1e-10)

    std, raw_std = scale(2), scale(3)
    for (split, u), rows in records.items():
        t, hs, residual, raw, theta = map(np.array, zip(*rows))
        np.testing.assert_array_equal(t, np.arange(1, len(t)+1))
        if not (hs[0] == 1 and hs[-1] == 0 and np.all(np.diff(hs) <= 0)):
            raise ValueError('Expected a single health transition')
        def center(x, sd, compress=False):
            a = (x - x[:8].mean(0)) / sd
            if compress:
                a = np.arcsinh(a)
            return a / np.linalg.norm(a.std(axis=0)) * np.sqrt(a.shape[1])
        wear = np.linalg.norm(theta-theta[0], axis=1)
        yield f'{split}-{u:02}', dict(y=center(residual, std), raw=center(raw, raw_std),
                                      compressed=center(residual, std, True), wear=wear/wear[-1],
                                      cycle=t, hs=hs, split=split, unit=u)
