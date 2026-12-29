"""Render a compact summary after running compare.py."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, GRAY, BLUE, GREEN, RUST = '#182941', '#657187', '#305ca4', '#017668', '#b24621'
NAMES = ['Linear', 'Cubic', 'Signed log', 'Twist']
CASES = ['linear', 'cubic', 'log', 'twist']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('soft', type=Path)
    args = parser.parse_args()
    means = pd.read_csv(args.report/'means.csv')
    primary = means.query("feedback and intercept and search == 'dynamics' and clock == 'shared-clock'")
    m = primary.set_index(['protocol', 'arm', 'gate', 'name'])
    c = pd.read_csv(args.soft/'calibration.csv')
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 13, 'text.color': INK,
                         'axes.labelcolor': GRAY, 'xtick.color': INK, 'ytick.color': GRAY,
                         'axes.edgecolor': '#D7DEE5', 'axes.spines.right': False,
                         'axes.spines.top': False, 'axes.spines.left': False})
    fig, grid = plt.subplots(2, 2, figsize=(12.5, 8.3))
    fig.subplots_adjust(left=.075, right=.97, top=.825, bottom=.125, hspace=.65, wspace=.23)
    fig.text(.055, .947, 'BNomad   /   Synthetic ablations', weight='bold', size=19)
    fig.text(.055, .908, '600 frames per recording    •    Four paired simulation seeds    •    Boundary matches within three frames',
             color=GRAY, size=11)
    for ax in grid.flat:
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e5ebf0', linewidth=.8)
    a, b, d, e = grid.flat

    def panel(ax, title, labels, series, limit, ylabel):
        x = np.arange(len(labels))
        w = .72/len(series)
        for i, (name, points, color) in enumerate(series):
            offsets = x+w*(i-(len(series)-1)/2)
            ax.bar(offsets, points, width=w*.92, color=color, label=name)
            if len(series) < 3:
                for pos, value in zip(offsets, points):
                    ax.text(pos, value+.023, f'{value:.2f}', color=color, ha='center', size=9)
        ax.set_xticks(x, labels)
        ax.set_ylim(*limit)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc='left', weight='bold', pad=30)
        ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False, ncol=4, fontsize=9,
                  handlelength=1, columnspacing=1.2, borderaxespad=0)

    def series(arm, gate, cases, key='f1_3', protocol='soft'):
        return [m.loc[(protocol, arm, gate, name), key] for name in cases]

    pair = ['linear', 'yoked']
    panel(a, 'A    Exit timing with affine Koopman', ['Visible driver', 'Hidden driver'],
          [('Refined constant', series('affine', 'constant', pair, protocol='refined'), GRAY),
           ('Recurrent', series('affine', 'recurrent', pair), GREEN)], (0, 1.1), 'Boundary F1')
    panel(b, 'B    Search with the adaptive emission', ['Linear', 'Hidden', 'Twist', 'Twist + hidden'],
          [('Extra steps at T = 1', series('adaptive-cold', 'recurrent', run_cases), GRAY),
           ('Tempered', series('adaptive-tempered', 'recurrent', run_cases), BLUE)], (0, 1.1), 'Boundary F1')
    panel(d, 'C    Regime recovery under hard assignments', NAMES,
          [(label, series(arm, 'recurrent', CASES, 'ari', 'hard'), col) for arm, label, col in
           [('affine', 'Native affine', GRAY), ('deep', 'MLP', RUST),
            ('linear-code', 'Zero features', BLUE), ('adaptive', 'Adaptive', GREEN)]],
          (-.04, 1.04), 'Adjusted Rand index')
    pos = np.arange(5)
    counts = c[c.dictionary == 16].groupby('name').active_features
    for i, name in enumerate(CASES+['curved']):
        vals = counts.get_group(name).to_numpy()
        e.scatter(i+np.linspace(-.19, .19, len(vals)), vals, color=BLUE, alpha=.55, s=12, zorder=3)
        e.hlines(vals.mean(), i-.28, i+.28, colors=INK, linewidth=2)
    e.set_xticks(pos, NAMES + ['Curved sensor'])
    e.set_ylabel('Active features out of 16')
    e.set_title('D    Decoder at initialization', loc='left', weight='bold', pad=30)
    e.set_ylim(-.6, 11)
    e.text(0, 1.04, 'Each dot is one of 20 seeds. The line shows the mean.', transform=e.transAxes,
           size=9, color=GRAY)
    fig.text(.055, .034, 'A and B use soft assignments. C uses the original hard protocol. D isolates the decoder before fitting the switching model.',
             size=10, color=GRAY)
    fig.savefig(args.report/'ablations.png', dpi=170)
    plt.close(fig)


run_cases = ('linear', 'yoked', 'twist', 'yoked_twist')
if __name__ == '__main__':
    main()
