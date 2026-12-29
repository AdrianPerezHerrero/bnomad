"""Audit lag orientations and visualize the saved drift fits."""
import argparse
from pathlib import Path

import drift
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from hdpgpc.emissions import estimate_koopman_observation
from hdpgpc.emissions._koopman_drift import DriftPath, orient
from review import axis_r2


def background_probe(y, x, test_y, test_x, saved, *, traces=False):
    """Test whether the smoothed background retained the known switching cue."""
    init = estimate_koopman_observation(y, np.arange(y.shape[1]), components=3,
                                        max_samples=len(y), separate_drift=True)
    train = DriftPath(y, init.drift)
    np.testing.assert_allclose(train.mean, saved, atol=1e-8)
    test = DriftPath(test_y, init.drift)

    def readout(a, b):
        coef = np.linalg.lstsq(np.c_[a, np.ones(len(a))], x[:, 2], rcond=None)[0]
        prediction = np.c_[b, np.ones(len(b))] @ coef
        if traces:
            return prediction
        error = prediction - test_x[:, 2]
        return 1 - error @ error / np.sum((test_x[:, 2] - test_x[:, 2].mean())**2)

    if traces:
        return readout(train.signal, test.signal), readout(train.mean, test.mean)
    return dict(background=readout(train.mean, test.mean),
                combined=readout(np.c_[train.signal, train.mean], np.c_[test.signal, test.mean]))


def audit(folder, df):
    rows = []
    for row in df.itertuples():
        if row.case in drift.study.MOCAP:
            continue
        y, z, x, test_y, test_x = drift.record(row.case,row.seed)
        with np.load(folder/f'{row.case}_{row.seed}_{row.mode}.npz') as fit:
            np.testing.assert_array_equal(z,fit['truth'])
            encoder, gates = fit['encoder'], fit['gate_weights']
            extra = (background_probe(y, x, test_y, test_x, fit['drift'])
                     if row.mode == 'split' else {})
        train = (y-y.mean(0))@encoder
        test = (test_y-y.mean(0))@encoder
        # The decoder sets signs only. This probe is invariant to sign.
        _, rotation = orient(train, np.eye(train.shape[1]))
        axes = train@rotation
        chosen = np.linalg.norm(gates@rotation,axis=0).argmax()
        gated = axis_r2(axes[:,[chosen]],x[:,2],(test@rotation)[:,[chosen]],test_x[:,2])
        best = axis_r2(axes,x[:,2],test@rotation,test_x[:,2])
        rows.append(dict(case=row.case,seed=row.seed,mode=row.mode,
                         original_gate=row.gate_axis_r2,oriented_gate=gated,
                         original_best=row.axis_r2,oriented_best=best,full=row.driver_r2,
                         **extra))
    table = pd.DataFrame(rows)
    table.to_csv(folder/'axes.csv',index=False)
    print(table.groupby(['case','mode']).mean(numeric_only=True).drop(columns='seed').round(3).to_string())


def figure(folder, df):
    navy, blue, teal, amber = '#18354b', '#396294', '#057d70', '#bf692a'
    plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False, 'font.size':10,
                         'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlepad':9,
                         'text.color':navy,'axes.labelcolor':navy,'legend.frameon':False})
    seed = int(df.loc[df.case=='slow','seed'].min())
    y = drift.record('slow',seed)[0]
    with np.load(folder/f'slow_{seed}_split.npz') as data:
        target = data['target']
        j = target.var(0).argmax()
        observed = y[:,j]-y[:,j].mean()
        signal = data['signal'][:,j]
        trend = data['contribution'][:,j]
        truth = target[:,j]
    fig,axes = plt.subplots(4,1,figsize=(10,10.2),gridspec_kw={'height_ratios':[1,1,1,1.42]})
    a,b,c,bar = axes
    a.plot(observed,color='#aebdcc',label='Measured sensor',lw=1)
    a.plot(truth,color=navy,lw=1.6,label='True drift')
    a.plot(trend,color=amber,lw=1.3,label='Estimated drift')
    a.set(title=f'A   Separating the background · seed {seed}, sensor {j+1}',ylabel='Centered value')
    b.plot(observed-truth,color=navy,label='Measured minus true drift',lw=1)
    b.plot(signal-signal.mean(),color=teal,label='Smoothed signal',lw=1.4)
    b.set(title='B   Contribution of the switching state', ylabel='Centered value')
    slow_y, _, x, test_y, test_x = drift.record('slow-driver', seed)
    with np.load(folder/f'slow-driver_{seed}_split.npz') as data:
        cue, leak = background_probe(slow_y, x, test_y, test_x, data['drift'], traces=True)
    c.plot(test_x[:, 2], color=navy, lw=1.6, label='True driver')
    c.plot(cue, color=teal, lw=1.1, label='From signal')
    c.plot(leak, color=amber, lw=1.1, label='From background')
    c.set(title='C   Slow driver control on an independent trajectory', xlabel='Sample', ylabel='Switching cue')
    for ax in (a,b,c):
        ax.set_xlim(0,len(y)-1)
        ax.legend(loc='upper right',ncol=3,fontsize=9)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + .18*(hi-lo))
    for ax in (a,b):
        ax.tick_params(labelbottom=False)
    df = df.copy()
    df.loc[df.case.isin(drift.study.MOCAP),'case'] = 'mocap'
    conditions = ['clean','white','slow','slow-driver','mocap']
    if 'mocap' not in df.case.values:
        conditions.pop()
    for i,(mode,label,color) in enumerate([('native','Native affine',blue),
                                           ('spectral-code','Lag spectrum',amber),('split','Split emission',teal)]):
        grouped = df[df['mode']==mode].groupby('case').ari
        bar.bar(np.arange(len(conditions))+(i-1)*.23,grouped.mean()[conditions],.21,color=color,
              label=label,yerr=grouped.sem()[conditions].fillna(0),capsize=2,error_kw=dict(lw=.8))
    bar.set_xticks(np.arange(len(conditions)),['Clean','White noise','Slow drift','Slow driver','MoCap'][:len(conditions)])
    bar.set(title='D   Regime recovery across records',ylabel='Adjusted Rand index')
    bar.axhline(0,color=navy,lw=.6)
    bar.legend(loc='upper center',ncol=3,bbox_to_anchor=(.5,-.11))
    fig.tight_layout(h_pad=1.5)
    fig.savefig(folder/'separation.png',dpi=150,bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=drift.study.ROOT/'benchmarks/koopman-drift')
    args = parser.parse_args()
    table = pd.read_csv(args.output/'scores.csv')
    audit(args.output,table)
    figure(args.output,table)
