"""Reconcile the step ablation and lag study. Count each record once per method."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hdpgpc.experiments import adaptive_koopman as experiment
if __package__:
    from .lag_report import metrics, cohort
    from .lag_search import crop, WORMS, MOCAP
else:
    from lag_report import metrics, cohort
    from lag_search import crop, WORMS, MOCAP


ARM = ['variant', 'search', 'steps', 'order', 'screen', 'iterations', 'mode']
KEY = ['record','version',*ARM]


def label_transfer(reference, t, labels, *, coarse=False):
    """Five chronological folds for naming fitted clusters, with a five-second buffer."""
    valid = reference != 'nostate'
    names = reference.copy()
    if coarse:
        groups = dict(fwd='fwd', slow='fwd', rev1='rev', rev2='rev', revsus='rev', dt='turn', vt='turn')
        names = np.array([groups.get(x,'fwd') for x in reference])
    names = np.where(valid,names,'fwd')
    classes, truth = np.unique(names, return_inverse=True)
    states, pred = np.unique(labels, return_inverse=True)
    output = np.empty_like(truth)
    for fold in np.array_split(np.arange(len(t)),5):
        train = valid & ((t < t[fold[0]]-5.) | (t > t[fold[-1]]+5.))
        counts = np.zeros((len(states),len(classes)),dtype=int)
        np.add.at(counts,(pred[train],truth[train]),1)
        mapping = counts.argmax(axis=1)
        mapping[counts.sum(axis=1)==0] = counts.sum(axis=0).argmax()
        output[fold] = mapping[pred[fold]]
    correct = output == truth
    return np.mean([correct[valid & (truth==k)].mean() for k in np.unique(truth[valid])])


def read_fit(file, data):
    job = json.loads(file.read_text())
    folder = file.parent
    result = json.loads((folder/'result.json').read_text())
    job.setdefault('version','full')
    job.setdefault('mode','plain')
    rec = job['record']
    y,t = crop(data[rec], job['version'])
    with np.load(folder/'fit.npz') as arrays:
        labels = arrays['labels']
    scored = metrics(y,t,labels)
    np.testing.assert_allclose([result[k] for k in scored],list(scored.values()),atol=1e-10)
    if rec in WORMS:
        scored.update(held7=label_transfer(y,t,labels), held3=label_transfer(y,t,labels,coarse=True))
    if rec != result['record'] or job['steps'] != result['explore'] or job['search'] != result['candidate_search']:
        raise ValueError(f'Inconsistent run metadata in {folder}')
    conv = result['convergence']
    gate = conv['gate']
    row = {k:job[k] for k in KEY}
    moves = json.loads((folder/'proposals.json').read_text())
    splits = [m['candidate_family'] for m in moves if m['kind']=='split' and m['accepted']]
    row.update(first_split=splits[0] if splits else None,
               **{f'splits_{family}':splits.count(family) for family in ('score_guided','noise_aware','dynamics')})
    row.update(domain='worm' if rec in WORMS else 'mocap', cohort=cohort(rec),
               clock=result['dynamics_clock'], sigma=result['sigma'], gamma=result['gamma'],
               homogeneity=result['homogeneity'], completeness=result['completeness'],
               states=result['states'], score=result['score'], stop=conv['reason'],
               coupled=gate.get('coupled_converged'), factors=gate['converged'],
               extra=gate.get('extra_rounds'), residual=gate.get('assignment_residual'),
               source='step' if file.name=='done.json' else 'lag', path=str(folder), **scored)
    return row, labels


def reconcile(args, data):
    files = sorted((args.ablation/'fits').rglob('done.json'))
    all_rows = {}
    predictions = {}
    overlaps = []
    for file in files + sorted((args.root/'study').rglob('job.json')) + sorted((args.root/'crops').rglob('job.json')):
        row,labels = read_fit(file, data)
        key = tuple(row[k] for k in KEY)
        if key in all_rows:
            prev = all_rows[key]
            if prev['source'] == row['source']:
                raise ValueError(f'Duplicate fit in one study: {key}')
            np.testing.assert_array_equal(labels,predictions[key])
            np.testing.assert_allclose(row['score'],prev['score'],rtol=1e-9)
            overlaps.append(dict(zip(KEY,key)))
        else:
            all_rows[key] = row
            predictions[key] = labels
    frame = pd.DataFrame(all_rows.values())
    if files:
        reported = pd.read_csv(args.ablation/'scores.csv').set_index(KEY).sort_index()
        scored = frame[frame.source=='step'].set_index(KEY).sort_index()
        pd.testing.assert_index_equal(reported.index,scored.index)
        np.testing.assert_allclose(reported[['ari','f1']],scored[['ari','f1_1s']],atol=1e-10)
        if 'held7' in scored:
            np.testing.assert_allclose(reported[['held7','held3']],scored[['held7','held3']],atol=1e-10)
    print(f'{len(files)} step fits, {len(overlaps)} identical overlaps, {len(frame)} distinct fits')
    return frame, pd.DataFrame(overlaps)


def record_means(frame):
    """Keep only complete triplets, so a partially written job cannot change a mean."""
    keys = ['domain','cohort','record',*ARM]
    grouped = frame.groupby(keys)
    means = grouped[['ari','f1_1s','switches','reference_switches','states',
                     'homogeneity','completeness','score']].mean()
    means['versions'] = grouped.version.nunique()
    means['converged'] = grouped.coupled.sum(min_count=1)
    return means.loc[means.versions==3].reset_index()


def paired(means):
    """Record-level changes, averaged across the three overlapping views first."""
    rows = []
    cases = means.set_index(['domain','record',*ARM]).to_dict('index')
    for key, a in cases.items():
        spec = dict(zip(['domain','record',*ARM], key))
        comparisons = {}
        if spec['variant'] == 'lag-gate':
            comparisons['background_gate'] = ('variant','lag')
        if spec['variant'] == 'lag':
            comparisons['slow_axes'] = ('variant','control')
            comparisons['vs_affine'] = ('variant','affine')
        if spec['search'] == 'combined':
            comparisons['combined'] = ('search','dynamics')
        if spec['order'] != 'standard':
            comparisons['priority'] = ('order','standard')
        if spec['steps'] > 2:
            comparisons['vs_two'] = ('steps',2)
        if spec['steps'] == 24:
            comparisons['vs_twelve'] = ('steps',12)
        if spec['mode'] != 'plain':
            comparisons['vs_plain'] = ('mode','plain')
        if spec['screen']:
            comparisons['vs_standard_scoring'] = ('screen',0)
        for contrast, (column, value) in comparisons.items():
            other = dict(spec, **{column:value})
            b = cases.get(tuple(other.values()))
            if b is None:
                continue
            delta = {f'd_{k}':a[k]-b[k] for k in ['ari','f1_1s','switches','states']}
            rows.append(dict(**spec, contrast=contrast, comparator=value, **delta))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path, default=Path('benchmarks/lag-search'))
    parser.add_argument('--ablation',type=Path, default=Path('benchmarks/step_ablation'))
    parser.add_argument('--mocap-dir',type=Path, default=Path('.bnomad/mocap6'))
    parser.add_argument('--worm-dir',type=Path, default=Path('.bnomad/celegans/data'))
    args = parser.parse_args()
    data = {r:experiment.load_record(r,args)[1:] for r in WORMS+MOCAP}
    frame, overlaps = reconcile(args,data)
    out = args.root/'audit'
    out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/'robust_fits.csv',index=False)
    overlaps.to_csv(out/'overlaps.csv',index=False)
    means = record_means(frame)
    means.to_csv(out/'robust_records.csv',index=False)
    if means.empty:
        return
    paired(means).to_csv(out/'robust_contrasts.csv',index=False)
    summary = means.groupby(['domain',*ARM]).agg(
        n=('record','size'),ari=('ari','mean'),f1=('f1_1s','mean'),switches=('switches','mean'),
        reference=('reference_switches','mean'),states=('states','mean'),
        homogeneity=('homogeneity','mean'),completeness=('completeness','mean'),
        coupled=('converged',lambda v:v.sum(min_count=1)))
    summary.to_csv(out/'robust_means.csv')
    print(f'Wrote {len(summary)} settings to {out}')


if __name__ == '__main__':
    main()
