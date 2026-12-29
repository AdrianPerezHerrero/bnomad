"""Rescore saved fits, verify repeated seeds, and replay structural choices."""
from pathlib import Path
import argparse
import json
from itertools import groupby

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from hdpgpc.experiments import adaptive_koopman as experiment
from hdpgpc.experiments.celegans.metrics import boundaries
from hdpgpc.inference._offline import _reallocation_improves


def replay(history):
    """Repeat the actual incumbent comparison with a reversed, already scored batch."""
    changes = ties = batches = 0
    accepted = []
    for _, moves in groupby(history, key=lambda x: x['iteration']):
        batch = list(moves)
        eligible = [r for r in batch if 'proposal_score' in r and 'reason' not in r and 'error' not in r]
        if not eligible:
            assert not any(m['accepted'] for m in batch)
            continue
        def choose(rows):
            score = eligible[0]['baseline_score']
            winner = None
            for row in rows:
                if _reallocation_improves(score, row['proposal_score']):
                    winner, score = row, row['proposal_score']
            return winner
        best = choose(eligible)
        assert [r for r in batch if r['accepted']] == ([] if best is None else [best])
        alt = choose(reversed(eligible))
        batches += len(eligible) >= 2
        changes += best is not alt
        if best is not None:
            accepted.append(best.get('candidate_family','unknown'))
            ties += any(m is not best and not _reallocation_improves(
                m['proposal_score'], best['proposal_score']) for m in eligible)
    return dict(moves=len(history), comparable_batches=batches, reversed_winner_changes=changes,
                close_winners=ties, accepted=len(accepted), first=accepted[0] if accepted else None,
                **{f'accepted_{fam}': accepted.count(fam) for fam in ('score_guided','noise_aware','dynamics')})


def metrics(y, time, labels):
    valid = y!='nostate'
    assert len(labels)==len(y)
    return dict(ari=adjusted_rand_score(y[valid], labels[valid]), **boundaries(y, labels, time))


def cohort(record):
    return 'calibration' if record in ('worm1','worm2','13_29','13_30') else 'remaining'


def order_diagnostics(trial, standard):
    """Compare actual refits, including rejected candidates and their scores."""
    def batches(folder):
        trace = json.loads((Path(folder)/'proposals.json').read_text())
        return [list(rows) for _, rows in groupby(trace, key=lambda x: x['iteration'])]

    def identifiers(rows):
        return [(r['kind'],tuple(r['clusters']),r.get('seed'),r.get('candidate_family')) for r in rows]

    a, b = batches(trial), batches(standard)
    i = next((j + 1 for j, (u, v) in enumerate(zip(a, b))
              if sorted(identifiers(u), key=str) != sorted(identifiers(v), key=str)), None)
    if i is None and len(a) != len(b):
        i = min(len(a),len(b)) + 1
    return dict(exact_reversal=a == [batch[::-1] for batch in b],
                first_different_pool=i, batches=len(a),
                same_accepted_trace=identifiers([r for batch in a for r in batch if r['accepted']])
                  == identifiers([r for batch in b for r in batch if r['accepted']]))


def peer_audit(peer, out, data):
    baselines = {}
    repeats = []
    for name in ['affine-5','long-60s','no-background']:
        folder = peer/'real_combined/worms' if name=='affine-5' else peer/'worms_long'/name
        for path in folder.glob('*/fit.npz'):
            raw = json.loads((path.parent/'result.json').read_text())
            if name=='affine-5' and raw['arm']!='affine':
                continue
            with np.load(path) as fit:
                baselines[name,raw['record']] = fit['labels'], fit['codes']
    if baselines:
        rows = []
        for (variant, rec), (labels, _) in baselines.items():
            rows.append(dict(record=rec, variant=variant, **metrics(*data[rec], labels)))
        pd.DataFrame(rows).sort_values(['variant','record']).to_csv(out/'reference0.csv', index=False)
    for group in ('worms_seeds','worms_crops'):
        for path in (peer/group).rglob('fit.npz'):
            if not (path.parent/'result.json').is_file():
                continue
            raw=json.loads((path.parent/'result.json').read_text())
            rec, variant = raw['record'], path.parents[1].name
            crop = path.parents[2].name if group=='worms_crops' else 'full'
            y,t = data[rec]
            n=len(y)//10
            sl={'full':slice(None),'no-start':slice(n,None),'no-end':slice(None,-n)}[crop]
            with np.load(path) as fit:
                scored=metrics(y[sl],t[sl],fit['labels'])
                np.testing.assert_allclose([raw['ari'],raw['f1_1s']],[scored['ari'],scored['f1_1s']])
                orig, codes = baselines[variant,rec]
                repeats.append(dict(record=rec, variant=variant, sample=crop, seed=raw['seed'],
                    same_labels=np.array_equal(orig[sl],fit['labels']),
                    same_codes=np.array_equal(codes[sl],fit['codes']),
                    partition_ari=adjusted_rand_score(orig[sl],fit['labels']),
                    coupled=raw['convergence']['gate']['coupled_converged'], **scored))
    if repeats:
        r=pd.DataFrame(repeats).sort_values(['sample','variant','record','seed'])
        r.to_csv(out/'repeats.csv',index=False)
        print(r.groupby(['sample','variant']).agg(n=('ari','size'),identical=('same_labels','sum'),
               ari=('ari','mean'), f1=('f1_1s','mean')).round(4))
    records=[]
    for path in sorted(peer.glob('search_real_*/*.json')):
        if not path.with_suffix('.npy').is_file():
            continue
        d=json.loads(path.read_text())
        rec=d['rec']
        y,t=data[rec]
        scored=metrics(y,t,np.load(path.with_suffix('.npy')))
        np.testing.assert_allclose(scored['ari'],d['ari'])
        group=path.parent.name.removeprefix('search_real_')
        records.append(dict(record=rec, domain='worm' if rec.startswith('worm') else 'mocap',
                            variant=d['search'] if group=='base' else group, **scored, **replay(d['hist'])))
    if records:
        frame=pd.DataFrame(records)
        frame.to_csv(out/'search6.csv',index=False)
        print(frame.groupby(['domain','variant']).agg(records=('record','size'),ari=('ari','mean'),
            f1=('f1_1s','mean'),batches=('comparable_batches','sum'),flips=('reversed_winner_changes','sum'),
            score=('accepted_score_guided','sum'),noise=('accepted_noise_aware','sum'),
            dynamics=('accepted_dynamics','sum')).round(4).to_string())


def contrasts(frame, predictions):
    """Only estimate effects between completed fits of the same record.

    All comparisons use left minus right. Keep computational budgets separate.
    """
    columns = ['record','domain','screen','iterations','variant','search','steps','order']
    cases = frame.set_index(columns, verify_integrity=True).to_dict('index')
    comparisons = []
    for key, left in cases.items():
        spec = dict(zip(columns, key))
        controls = {}
        variant = spec['variant']
        if variant.endswith('-gate'):
            controls['background_gate'] = ('variant', variant.removesuffix('-gate'))
        if variant == 'lag':
            controls['remove_slow_axes'] = ('variant', 'control')
        if variant in ('lag', 'lag-gate'):
            controls['lag_vs_one_step'] = ('variant', variant.replace('lag','original'))
            controls['lag_vs_60s'] = ('variant', variant.replace('lag','fixed'))
        if variant != 'affine':
            controls['vs_affine'] = ('variant', 'affine')
        if spec['steps'] == 12:
            controls['budget'] = ('steps', 2)
        if spec['search'] == 'combined':
            controls['search'] = ('search', 'dynamics')
        if spec['order'] != 'standard':
            controls['order'] = ('order', 'standard')
        for effect, (dim, other) in controls.items():
            right = cases.get(tuple(other if col == dim else spec[col] for col in columns))
            if right is None:
                continue
            a, b = predictions[left['path']], predictions[right['path']]
            schedule = order_diagnostics(left['path'], right['path']) if effect == 'order' else {}
            comparisons.append(dict(**spec, cohort=cohort(spec['record']), effect=effect, comparator=other,
                    both_coupled=left['coupled'] and right['coupled'],
                    same_labels=np.array_equal(a,b), partition_ari=adjusted_rand_score(a,b),
                    **schedule,
                    **{f'd_{k}':left[k]-right[k] for k in ('ari','f1_1s','switches','states')}))
    return pd.DataFrame(comparisons)


def results(root, out, data):
    rows=[]
    predictions={}
    for tree in ['study','reference']:
        marker = 'job.json' if tree == 'study' else 'result.json'
        for file in sorted((root/tree).rglob(marker)):
            folder=file.parent
            path=folder/'fit.npz'
            d=json.loads((folder/'result.json').read_text())
            job=json.loads((folder/'job.json').read_text()) if tree=='study' else {}
            record=d['record']
            with np.load(path) as fit:
                labels = predictions[str(folder)] = fit['labels']
                scored=metrics(*data[record],labels)
                np.testing.assert_allclose([d[k] for k in scored],list(scored.values()))
            g=d['convergence']['gate']
            hist=json.loads((folder/'proposals.json').read_text())
            variant=job.get('variant', 'fixed-gate' if d['arm']=='drift-gate' else 'fixed')
            rows.append(dict(record=record,domain='worm' if record.startswith('worm') else 'mocap',
                        cohort=cohort(record),
                        variant=variant,lag=d.get('drift_lag'),axes=d.get('drift_axes'),
                        search=d['candidate_search'],steps=d['explore'],order=d['proposal_order'],
                        screen=d.get('gate_screen_rounds') or 0,iterations=d['iterations'],
                        outer=d['convergence']['iteration'],stop=d['convergence']['reason'],
                        before=g['search_converged'],coupled=g['coupled_converged'],
                        factors=g['converged'],path_stable=g['path_stable'],weights=g['weights_stable'],
                        final_stop=g.get('final_stop'),
                        redraw=g['redraw_residual'], change=g['redraw_change'],
                        logit_rms=d.get('drift_logit_rms'),homogeneity=d['homogeneity'],
                        completeness=d['completeness'],
                        gate_iterations=g['iterations'],residual=g['assignment_residual'],
                        extra=g['extra_rounds'],reassignments=g['final_reassignments'],
                        score_change=g['final_score_change'],states=d['states'],seconds=d['seconds'],
                        score=d['score'],path=str(folder),**scored,**replay(hist)))
    if rows:
        frame=pd.DataFrame(rows)
        frame.to_csv(out/'fits.csv',index=False)
        pairs = contrasts(frame, predictions)
        if not pairs.empty:
            pairs.to_csv(out/'contrasts.csv', index=False)
        keys=['domain','screen','iterations','variant','search','steps','order']
        measures=dict(n=('ari','size'),ari=('ari','mean'),f1=('f1_1s','mean'),
                  switches=('switches','mean'),reference=('reference_switches','mean'),
                  gate_before=('before','sum'),factors=('factors','sum'),coupled=('coupled','sum'),
                  outer_stable=('stop',lambda v:(v=='stable_assignments_and_small_score_change').sum()),
                  batches=('comparable_batches','sum'),flips=('reversed_winner_changes','sum'))
        table=frame.groupby(keys).agg(**measures)
        table.to_csv(out/'means.csv')
        frame.groupby(['cohort',*keys]).agg(**measures).to_csv(out/'cohorts.csv')
        print(table.round(4).to_string())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('benchmarks/lag-search'))
    parser.add_argument('--peer',type=Path,help='Folder containing worms_long, worms_seeds and search_real_base')
    parser.add_argument('--mocap-dir',type=Path,default=Path('.bnomad/mocap6'))
    parser.add_argument('--worm-dir',type=Path,default=Path('.bnomad/celegans/data'))
    args=parser.parse_args()
    out=args.root/'audit'
    out.mkdir(parents=True,exist_ok=True)
    data={r:experiment.load_record(r,args)[1:] for r in experiment.RECORDS+('worm3','worm4','worm5')}
    if args.peer:
        peer_audit(args.peer,out,data)
    results(args.root,out,data)


if __name__=='__main__':
    main()
