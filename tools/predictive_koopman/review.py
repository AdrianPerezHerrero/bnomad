"""Check paired results, measure coordinate ambiguity, and plot the energy comparisons."""
import argparse
from pathlib import Path

import study
import energy
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def axis_r2(train, x, test, test_x):
    """Select the strongest individual coordinate using training truth only."""
    index = np.abs(train.T@(x-x.mean())).argmax()
    features = np.c_[train[:,index],np.ones(len(train))]
    a,b = np.linalg.lstsq(features, x, rcond=None)[0]
    return 1-np.sum((test[:,index]*a+b-test_x)**2)/np.sum((test_x-test_x.mean())**2)


def coordinates(folder, row):
    spec = (row.case, row.seed, row.clock, row.gate, row.mode)
    with np.load(folder/('_'.join(map(str,spec))+'.npz')) as fit:
        encoder = fit['encoder']
        if 'projection' in fit:
            encoder = fit['projection'] @ encoder
        truth = fit['truth']
    y, z, x, ty, tx = energy.paired(row.case, row.seed)
    np.testing.assert_array_equal(z,truth)
    train = (y-y.mean(0))@encoder
    test = (ty-y.mean(0))@encoder
    np.testing.assert_allclose(np.cov(train.T), np.eye(3), atol=1e-6)
    # Symmetric lag eigenvectors provide a deterministic orientation up to signs
    # and tied eigenspaces without any simulator labels.
    lag = train[:-1].T @ train[1:] / (len(train)-1)
    rot = np.linalg.eigh((lag+lag.T)/2)[1]
    result = energy.probe(y,x,ty,tx,encoder)
    np.testing.assert_allclose(result['driver_r2'],row.driver_r2,atol=1e-6)
    return dict(case=row.case, seed=row.seed, mode=row.mode, full=row.driver_r2,
                original=axis_r2(train, x[:,2], test, tx[:,2]),
                oriented=axis_r2(train@rot, x[:,2], test@rot, tx[:,2]))


def draw(main, drift, output):
    plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False, 'font.size':10,
                         'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlepad':11,
                         'text.color':'#193042','axes.labelcolor':'#193042','legend.frameon':False})
    fig, (a,b) = plt.subplots(1,2,figsize=(11,4.6),gridspec_kw={'width_ratios':[1.8,1]})
    names = [('native','Native affine','#526480'), ('pca-code','PCA codes','#b6c4cf'),
             ('one-fixed','Predictive loading','#c47224'), ('one-code','Predictive codes','#00786b')]
    for j,(mode,display,color) in enumerate(names):
        grouped = main[main['mode']==mode].groupby('case').ari
        order = ['clean','white','slow']
        a.bar(np.arange(3)+(j-1.5)*.19, grouped.mean()[order], width=.17, color=color,
              label=display, yerr=grouped.sem()[order], capsize=2, error_kw=dict(lw=.8))
    a.set_xticks(range(3),['Clean sensor','White distractors','Slow distractors'])
    a.set(title='A   Regime recovery across sensor conditions', ylabel='Adjusted Rand index')
    a.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.11),fontsize=9)
    slow = drift[drift.case=='slow'].pivot(index='seed',columns='mode',values='ari')
    for i,(_,row) in enumerate(slow.iterrows()):
        b.plot([0,1],row[['one-code','contrast-code']],color='#3974a8',lw=1,marker='o',ms=4,alpha=.7)
    b.set_xticks([0,1],['Prediction','Prediction + long-lag\npenalty'])
    b.set(title='B   Slow distractors on fresh seeds',xlim=(-.28,1.3))
    for ax in (a,b):
        ax.axhline(0,color='#98a8b7',lw=.8)
        ax.set_ylim(-.12,1.08)
        ax.grid(axis='y',color='#d9e3eb',lw=.5)
        ax.set_axisbelow(True)
    fig.subplots_adjust(bottom=.24,wspace=.22,left=.08,right=.985)
    fig.savefig(output/'predictive.png',dpi=155,bbox_inches='tight')
    plt.close(fig)


def review(path):
    tables = [pd.read_csv(path/f'{g}.csv') for g in study.GROUPS]
    keys = ['case','seed','mode','clock','gate']
    all_rows = pd.concat(tables,ignore_index=True)
    assert (all_rows.groupby(keys)[['ari','f1','k']].nunique()<=1).all().all()
    all_rows = all_rows.drop_duplicates(keys)
    all_rows.to_csv(path/'all.csv',index=False)
    print('Distinct fits',len(all_rows),all_rows.stop.value_counts().to_dict())
    synth = all_rows[all_rows.case.isin(['clean','white','slow'])]
    axes = pd.DataFrame([coordinates(path/'fits', r) for r in synth.itertuples()])
    axes.to_csv(path/'axes.csv',index=False)
    drift = pd.read_csv(path/'drift.csv')
    main = pd.concat([pd.read_csv(path/f'{g}.csv') for g in ('predict','coordinates','spectral')])
    main = main[main.case.isin(['clean','white','slow'])]
    if main.seed.isin(drift.seed).any():
        raise ValueError('Please keep the initial seeds and drift follow-up seeds disjoint')
    main.groupby(['case','mode']).mean(numeric_only=True).to_csv(path/'energy-means.csv')
    draw(main,drift,path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=study.ROOT/'benchmarks/predictive-koopman')
    review(parser.parse_args().output)
