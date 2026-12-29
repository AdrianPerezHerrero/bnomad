"""Plot the persisted evaluations. No model fits or raw archives are needed."""
import argparse
from pathlib import Path

import pilot  # initialize the local package and the headless plotting backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from evaluate import imbalance, transfer

BLUE, RED, TEAL, GOLD, DARK = '#3864a0', '#b53839', '#08776d', '#cd7732', '#1d3142'
PALETTE = [BLUE, TEAL, GOLD, RED, '#915ab4']
plt.rcParams.update({'axes.spines.right': False, 'axes.spines.top': False,
                     'axes.edgecolor': '#a0afb9', 'axes.labelcolor': DARK, 'text.color': DARK,
                     'xtick.color': DARK, 'ytick.color': DARK, 'font.size': 10, 'legend.frameon': False,
                     'axes.titlelocation': 'left', 'axes.titleweight': 'bold', 'axes.titlepad': 10})


def save(fig, path):
    fig.savefig(path / 'figure.png', dpi=170, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def engine(path, df):
    seed = int(df.seed.min())
    test = df[df.split == 'test']
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.65), sharey=True)
    colors = [TEAL, BLUE, GOLD, RED]
    methods = ['truth', 'cusum', 'hinge', 'affine-recurrent']
    for ax, (unit, group) in zip(axes, test.groupby('unit')):
        group = group.set_index('method')
        with np.load(path / f'test-{unit:02}_{seed}' / 'data.npz') as data:
            t = data['cycle']
            ax.fill_between(t, data['wear']*100, color='#deebef')
            ax.plot(t, data['wear']*100, lw=1.6, color=DARK)
            for i, method in enumerate(methods):
                cycle = group.truth.iloc[0] if not i else group.loc[method, 'estimate']
                if np.isfinite(cycle):
                    ax.axvline(cycle, color=colors[i], lw=1.8, ls='--' if not i else '-')
                    ax.text(cycle, 104-9*(i % 2), f'{cycle:.0f}', color=colors[i],
                            weight='bold', ha='center', fontsize=9, backgroundcolor='white')
        ax.set(title=f'Engine {unit}', xlabel='Flight', ylim=(0, 115), yticks=[0,25,50,75,100])
    axes[0].set_ylabel('Change in simulator parameters\n(% of final distance)')
    labels = ['Simulated onset', 'CUSUM excursion start', 'Slope break', 'Recurrent affine exit']
    fig.legend([Line2D([0],[0], color=c, ls='--' if not i else '-') for i,c in enumerate(colors)],
               labels, loc='lower center', ncol=4)
    fig.subplots_adjust(bottom=.27, wspace=.16)
    save(fig, path)


def bike(path, df):
    seed = int(df.seed.min())
    folder = path / f'days_{seed}'
    with np.load(folder / 'adaptive_none_iid.npz') as fit, np.load(folder/'data.npz') as data:
        z = fit['labels']
        train, test = data['y'], data['test']
        out = transfer(train, z, test)
        wet = data['wet'][len(z):]
        dates = data['dates'][len(z):]
        working = data['working'][len(z):].astype(bool)
    # Give clusters a stable display order using their means in the training data.
    ids = sorted(np.unique(z), key=lambda i: imbalance(train[z == i]).mean())
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4))
    colors = [TEAL, BLUE, GOLD] if len(ids) == 3 else PALETTE
    for j, i in enumerate(ids):
        mask = out == i
        c = colors[j % len(colors)]
        a.plot(range(24), train[z == i].mean(0) * 100/24, lw=2.3, label=f'Group {j+1}', color=c)
        b.scatter(test[mask, 7:10].sum(1)*100/24, test[mask, 16:20].sum(1)*100/24,
                  c=c, s=22, alpha=.72, lw=0)
    b.scatter(test[wet & working, 7:10].sum(1)*100/24, test[wet & working, 16:20].sum(1)*100/24,
              facecolors='none', edgecolors=DARK, linewidth=.9, s=54, label='Wet evening on a workday')
    a.set(title='2011 · Learned daily profiles', xlabel='Hour of day', ylabel='Share of daily rentals (%)',
          xticks=[0,4,8,12,16,20,23])
    b.set(title='2012 · Transferred groups', xlabel='Morning share, 07–09 (%)',
          ylabel='Evening share, 16–19 (%)')
    a.legend(loc='upper left', fontsize=9)
    b.legend(loc='upper right', fontsize=9)
    fig.tight_layout(w_pad=2.5)
    save(fig, path)
    rank = {i:j+1 for j,i in enumerate(ids)}
    pd.DataFrame(dict(date=dates, group=[rank[i] for i in out], working=working, wet_pm=wet,
                      morning=test[:,7:10].sum(1)/24, evening=test[:,16:20].sum(1)/24)
                 ).to_csv(path/'transferred_days.csv', index=False)


def flow(path, df):
    seed = int(df.seed.min())
    folder = path / f'variable_{seed}'
    with np.load(folder/'affine_recurrent_main.npz') as fit, np.load(folder/'data.npz') as data:
        z, x = fit['labels'][1:], data['train'][:-2]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11,4.2), gridspec_kw={'width_ratios':[1,1.3]})
    for j, i in enumerate(np.unique(z)):
        p = x[z==i]
        a.scatter(*p.T, s=12, alpha=.68, color=PALETTE[j%len(PALETTE)], lw=0, label=f'State {j+1}')
    a.axvline(0, color=DARK, ls=':', lw=1.2)
    a.set(title=f'One smooth law · seed {seed}', xlabel='Source coordinate 1', ylabel='Source coordinate 2')
    a.legend(fontsize=9, loc='lower right')
    data = df[df.method == 'affine-recurrent']
    stats = [('shuffled_gain_pct', 'Shuffled'), ('kmeans_gain_pct', 'Position'),
             ('velocity_gain_pct', 'Position + Δ'), ('gain_pct', 'BNomad')]
    b.axhline(0, color='#a0afb9', lw=1)
    for case, dx, col, label in [('uniform', -.13, BLUE, 'Constant speed'),
                                ('variable', .13, TEAL, 'Varying speed')]:
        for j, (metric, _) in enumerate(stats):
            vals = data.loc[data['case']==case,metric]
            b.scatter(np.linspace(-.064,.064,len(vals))+j+dx, vals, c=col, s=19, alpha=.58,
                      linewidth=0, label=label if not j else None)
            b.hlines(vals.mean(), j+dx-.1, j+dx+.1, lw=3, color=col)
    b.set(title='Prediction on independent paths', xticks=range(4),
          xticklabels=[s[1] for s in stats], ylabel='MSE reduction vs. global affine (%)')
    b.legend(fontsize=9)
    fig.tight_layout(w_pad=2.3)
    save(fig, path)


def camera(path, df):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7))
    styles = [('affine-recurrent', 'Affine Koopman', BLUE), ('linear-code-recurrent', 'Linear code', GOLD),
              ('deep-recurrent', 'Deep', RED), ('adaptive-recurrent', 'Adaptive', TEAL)]
    for method, name, color in styles:
        group = df[df.method==method].groupby('case')
        for ax, (metric, ylabel) in zip(axes, [('ari','Regime ARI'), ('f1_3', 'Boundary F1 (±3)'),
                                             ('clean_nmse','Clean signal NMSE')]):
            a = group[metric].mean()
            ax.errorbar(a.index.str.split('-').str[-1], a, yerr=group[metric].sem().fillna(0),
                        color=color, lw=1.8, capsize=3, marker='o', ms=4, label=name)
            ax.set(title=ylabel, xlabel='Sensor curvature amplitude')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=4)
    fig.subplots_adjust(bottom=.27, wspace=.32)
    save(fig, path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=pilot.ROOT/'benchmarks/domain-pilots')
    parser.add_argument('--domains', nargs='+', choices=pilot.DOMAINS, default=pilot.DOMAINS)
    args = parser.parse_args()
    for draw in (engine, bike, flow, camera):
        path = args.output / draw.__name__
        if draw.__name__ in args.domains:
            draw(path, pd.read_csv(path/'scores.csv'))
