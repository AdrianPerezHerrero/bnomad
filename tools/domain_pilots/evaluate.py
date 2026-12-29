"""Evaluate already-fitted partitions. References are first consulted here."""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import adjusted_rand_score, homogeneity_completeness_v_measure
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier

from score import segmentation


def edges(z):
    return np.flatnonzero(np.diff(z)) + 1


def first_exit(z, baseline=8, length=3):
    """First run of length or more outside the modal calibration state. Zero-based."""
    initial = np.bincount(z[:baseline]).argmax()
    for i in range(baseline, len(z)-length+1):
        if z[i] != initial and np.all(z[i:i+length] == z[i]):
            return i
    return None


def one_break(x, kind):
    """A fixed budget of one break. Index is the first point of the second segment."""
    t = np.arange(len(x))
    def error(i):
        if kind == 'step':
            design = np.c_[np.ones(len(t)), t >= i]
        elif kind == 'hinge':
            design = np.c_[np.ones(len(t)), t, np.maximum(0, t-i)]
        else:
            raise ValueError(kind)
        residual = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
        return (residual**2).sum()
    return min(range(8, len(t)-4), key=error)


def cusum(x):
    """One-sided CUSUM on distance from early center, returning excursion start."""
    r = np.linalg.norm(x-x[:8].mean(0), axis=1)
    z = (r - r[:8].mean()) / max(r[:8].std(ddof=1), 1e-10)
    total, start = 0., 8
    for i in range(8, len(z)):
        total += z[i] - .5
        if total <= 0:
            total, start = 0., i+1
        if total >= 8.:
            return start
    return None


def onset(data, i):
    truth = int(np.flatnonzero(data['hs'] == 0)[0])
    delay = i - truth if i is not None else np.nan
    cycle = data['cycle']
    return dict(unit=int(data['unit']), split=str(data['split']), n=len(cycle), truth=cycle[truth],
                estimate=cycle[i] if i is not None else np.nan, delay=delay, mae=abs(delay),
                coverage=int(i is not None), within5=int(abs(delay) <= 5),
                wear_truth=data['wear'][truth], wear_est=data['wear'][i] if i is not None else np.nan)


def kmeans(x, k, seed):
    return KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(x)


def transfer(x, z, test):
    # The same readout for every partition. No test points train the router.
    return KNeighborsClassifier(n_neighbors=7).fit(x, z).predict(test)


def imbalance(x):
    return x[:, 7:10].mean(1) - x[:, 16:20].mean(1)


def wet_metrics(data, selected):
    """Post hoc diagnostic on workdays only. Weather was never used to define groups."""
    n = len(data['y'])
    work = data['working'][n:].astype(bool)
    wet = data['wet'][n:]
    group = selected & work
    hits = (group & wet).sum()
    return dict(pm_selected=group.sum(), pm_hits=hits, pm_total=(wet & work).sum(),
                pm_precision=hits/group.sum() if group.any() else np.nan,
                pm_recall=hits/(wet & work).sum(), pm_base=wet[work].mean())


def calendar(data, z):
    n = len(z)
    work, target = np.split(data['working'], [n])
    out = transfer(data['y'], z, data['test'])
    hom, comp, _ = homogeneity_completeness_v_measure(work, z)
    mean = np.mean
    share = data['casual'][n:]
    between = sum((out == i).sum() * (mean(share[out == i]) - mean(share))**2 for i in np.unique(out))
    high = max(np.unique(z), key=lambda i: imbalance(data['y'][z == i]).mean())
    return dict(k=len(np.unique(z)), switches=len(edges(z)), train_ari=adjusted_rand_score(work, z),
                homogeneity=hom, completeness=comp, test_ari=adjusted_rand_score(target, out),
                test_k=len(np.unique(out)), casual_eta2=between/np.sum((share - mean(share))**2),
                **wet_metrics(data, out == high))


def field_error(train, test, z):
    """Assess candidate regions with an identical local dynamics probe on true coordinates."""
    # A cluster describes an incoming transition. Route using ONLY the source at test time.
    train = train[:len(z)]
    x, y = train[:-1], train[1:]
    u, v = test[:-1], test[1:]
    labels = z[1:]
    test_labels = transfer(x, labels, u)
    d, e = np.c_[x, np.ones(len(x))], np.c_[u, np.ones(len(u))]
    beta = np.linalg.lstsq(d, y, rcond=None)[0]
    global_pred = e @ beta
    pred = global_pred.copy()
    for label in np.unique(test_labels):
        keep = labels == label
        dx = d[keep]
        delta = np.linalg.solve(dx.T@dx + np.eye(3), dx.T@(y[keep]-dx@beta))
        mask = test_labels == label
        pred[mask] += e[mask] @ delta
    mse = np.mean((pred - v)**2)
    single = np.mean((global_pred - v)**2)
    return dict(mse=mse, global_mse=single, gain_pct=100*(1-mse/single))


def flow_metrics(data, z, seed):
    x, test = data['train'], data['test']
    k = len(np.unique(z))
    static = kmeans(x[:-2], len(np.unique(z[1:])), seed)
    static_score = field_error(x, test, np.r_[static[0], static])
    # A stronger partition control also sees increments in training, like the smoother.
    phase = np.c_[x[:-2], x[1:-1]-x[:-2]]
    velocity = kmeans(phase / phase.std(0), len(np.unique(z[1:])), seed)
    velocity_score = field_error(x, test, np.r_[velocity[0], velocity])
    shuffled = np.random.default_rng(seed).permutation(z[1:])
    random_score = field_error(x, test, np.r_[z[0], shuffled])
    # A continuous alternative with no discrete states. Learn the global affine residual.
    d, e = np.c_[x[:-2], np.ones(len(x)-2)], np.c_[test[:-1], np.ones(len(test)-1)]
    beta = np.linalg.lstsq(d, x[1:-1], rcond=None)[0]
    rbf = KernelRidge(kernel='rbf', gamma=.5, alpha=1).fit(x[:-2], x[1:-1]-d@beta)
    residual = test[1:] - e@beta
    rbf_gain = 100*(1-np.mean((residual-rbf.predict(test[:-1]))**2)/np.mean(residual**2))
    # Repeat the probe in observed coordinates. Both routes use the same train-only PCA.
    center = data['y'].mean(0)
    pcs = np.linalg.svd(data['y']-center, full_matrices=False)[2][:2].T
    train_y, test_y = (data['y']-center) @ pcs, (data['test_y']-center) @ pcs
    measured = field_error(train_y, test_y, z)
    control = kmeans(train_y[:-1], len(np.unique(z[1:])), seed)
    static_y = field_error(train_y, test_y, np.r_[control[0], control])
    return dict(k=k, switches=len(edges(z)), **field_error(x, test, z),
                kmeans_gain_pct=static_score['gain_pct'], velocity_gain_pct=velocity_score['gain_pct'],
                shuffled_gain_pct=random_score['gain_pct'], rbf_gain_pct=rbf_gain,
                measured_gain_pct=measured['gain_pct'], measured_kmeans_pct=static_y['gain_pct'])


def read_fits(folder, data, expected):
    for arm, gate, variant in sorted(expected):
        path = folder / f'{arm}_{gate}_{variant}.json'
        info = json.loads(path.read_text())
        recipe = info['recipe']
        method = recipe['arm']+'-'+recipe['gate']
        if recipe['variant'] != 'main':
            method += '-' + recipe['variant']
        with np.load(path.with_suffix('.npz')) as fit:
            x = data[variant if variant in ('raw', 'compressed') else 'y']
            if hashlib.sha256(x[fit['order']].tobytes()).hexdigest() != recipe['input_sha256']:
                raise ValueError(f'Input mismatch for {path}. Refit the selected seeds.')
            order = np.argsort(fit['order'])
            yield dict(method=method, active=info.get('active_features', np.nan),
                       stop=info['convergence']['reason'], seconds=info['seconds'],
                       settings=json.dumps(recipe['settings'], sort_keys=True),
                       source=recipe['package']), fit['labels'][order], fit['recon'][order]


def results(domain, folder, data, seed, expected):
    if domain == 'engine':
        for variant in ['y', 'compressed', 'raw']:
            x = data[variant]
            for kind in ['step', 'hinge', 'cusum']:
                i = cusum(x) if kind == 'cusum' else one_break(x, kind)
                yield dict(method=kind if variant == 'y' else kind+'-'+variant, **onset(data, i))
    if domain == 'bike':
        for k in (2, 3, 4):
            z = kmeans(data['y'], k, seed)
            yield dict(method=f'kmeans-{k}', **calendar(data, z))
            z = GaussianMixture(k, covariance_type='diag', n_init=10, random_state=seed).fit_predict(data['y'])
            yield dict(method=f'gmm-{k}', **calendar(data, z))
        threshold = np.quantile(imbalance(data['y']), .95)
        yield dict(method='gap-top5', **wet_metrics(data, imbalance(data['test']) >= threshold))
    for row, z, recon in read_fits(folder, data, expected):
        assert len(z) == len(data['y'])
        if domain == 'engine':
            row.update(k=len(np.unique(z)), switches=len(edges(z)), **onset(data, first_exit(z)))
        elif domain == 'bike':
            row.update(calendar(data, z))
            row['matched_ari'] = calendar(data, kmeans(data['y'], row['k'], seed))['test_ari']
        elif domain == 'flow':
            row.update(flow_metrics(data, z, seed))
        elif domain == 'camera':
            mse = np.mean((recon-data['clean'])**2)
            row.update(**segmentation(data['z'], z), clean_mse=mse,
                       clean_nmse=mse/data['clean'].var(axis=0).mean())
        yield row


def summarize(path, seeds, variants):
    domain = path.name
    rows = []
    for folder in sorted(path.glob('*_*')):
        if not folder.is_dir():
            continue
        name, seed = folder.name.rsplit('_', 1)
        if int(seed) not in (seeds[:1] if domain == 'engine' else seeds):
            continue
        with np.load(folder/'data.npz') as data:
            for row in results(domain, folder, data, int(seed), variants):
                rows.append(dict(case=name, seed=int(seed), **row))
    df = pd.DataFrame(rows)
    expected = dict(engine=9, bike=1, flow=2, camera=3)[domain]
    if domain != 'engine':
        expected *= len(seeds)
    if len(df) == 0 or len(df[['case','seed']].drop_duplicates()) != expected:
        raise ValueError(f'Missing expected recordings in {path} for seeds {seeds}')
    if df.settings.nunique() != 1 or df.source.nunique() != 1:
        raise ValueError(f'Mixed recipes in {path}. Refit the selected seeds with the same settings.')
    df.drop(columns=['settings', 'source']).to_csv(path/'scores.csv', index=False)
    group = ['method'] if domain == 'bike' else ['split' if domain == 'engine' else 'case', 'method']
    summary = df.groupby(group).mean(numeric_only=True).drop(columns=['unit', 'seed'], errors='ignore')
    summary.to_csv(path/'summary.csv')
    print(domain, len(df), 'rows in', path/'scores.csv')
