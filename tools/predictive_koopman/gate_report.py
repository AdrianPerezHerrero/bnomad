"""Audit pooled tuning, held-out selection, and drift contributions from gate_grid.py."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import adjusted_rand_score

from gate_grid import ARMS, KEYS, RECORDS, ROOT, select

NAMES = {'affine': 'Affine', 'drift': 'Split', 'drift-gate': 'Split + background gate'}


def audit_gate(folder):
    """Compare fitted plug-in redraw probabilities with the drift term set to zero."""
    with (np.load(folder / 'fit.npz') as data, np.load(folder / 'shared_path.npz') as signal,
          np.load(folder / 'persistence_gates.npz') as gate):
        labels = data['labels'][:-1]
        rows = np.arange(len(labels))
        drift = data['drift'][:-1, gate['drift_indices']] @ gate['drift_weights'].T
        base = signal['mean'][:-1] @ gate['weights'].T + gate['bias']
        np.testing.assert_allclose(drift, data['drift_logit'], atol=1e-10)
        np.testing.assert_allclose(expit(base + drift), gate['redraw_probability'], atol=1e-10)
        change = np.abs(expit(base + drift) - expit(base))[rows, labels]
        cov = data['joint_covariance']
        d = signal['mean'].shape[1]
        np.testing.assert_allclose(cov[:, :d, :d], signal['covariance'], atol=1e-10)
        return dict(effect_pp=100 * change.mean(), max_effect_pp=100 * change.max(),
                    logit_rms=np.sqrt(np.mean(drift[rows, labels]**2)))


def paired(df):
    rows = []
    for key, block in df[df.arm != 'affine'].groupby(['domain', 'record'] + KEYS[2:]):
        if sorted(block.arm) != ['drift', 'drift-gate']:
            raise ValueError(f'Unmatched pair {key}')
        old, new = block.sort_values('arm').itertuples()
        with (np.load(Path(old.path) / 'fit.npz') as a, np.load(Path(new.path) / 'fit.npz') as b):
            agreement = adjusted_rand_score(a['labels'], b['labels'])
            np.testing.assert_allclose(a['lag'], b['lag'], atol=1e-10)
        rows.append(dict(domain=new.domain, record=new.record, hdp_preset=new.hdp_preset,
                         sigma=new.sigma, gamma=new.gamma, ari_delta=new.ari-old.ari,
                         f1_delta=new.f1_1s-old.f1_1s, partition_ari=agreement,
                         **audit_gate(Path(new.path))))
    return pd.DataFrame(rows)


def plot(df, folder):
    navy, gray = '#1f3549', '#637584'
    colors = ['#33649a', '#ad5a21', '#037569']
    fig, panels = plt.subplots(2, 2, figsize=(10, 6.4), sharey='row')
    for i, (domain, name) in enumerate([('mocap6', 'MoCap6'), ('celegans', 'C. elegans')]):
        records = RECORDS[domain][2:]
        table = df[df.domain == domain].set_index(['record', 'arm'])
        for j, (metric, label) in enumerate([('ari', 'Adjusted Rand index'), ('f1_1s', 'Boundary F1 within 1 s')]):
            ax = panels[i, j]
            rows = np.arange(len(records))
            for k, arm in enumerate(ARMS):
                values = np.array([table.loc[(r, arm), metric] for r in records])
                ax.scatter(values, rows + .19*(k-1), s=46, color=colors[k], label=NAMES[arm], zorder=3)
            ax.set_yticks(rows, records)
            ax.set_ylim(len(records)-.45, -.55)
            ax.set_xlim((-.07, .97) if not i else (-.07, .47))
            ax.axvline(0, color=gray, lw=.7)
            ax.set_title(f'{name}   ·   {label}', loc='left', fontsize=11, color=navy, fontweight='bold', pad=12)
            ax.grid(axis='x', color='#e5ebee')
            ax.spines[['left', 'top', 'right']].set_visible(False)
            ax.tick_params(length=0, pad=5, colors=gray)
    handles, labels = panels[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc='lower center', ncol=3)
    fig.suptitle('Held-out records after separate tuning on two records per domain',
                 fontsize=14, fontweight='bold', color=navy)
    fig.tight_layout(rect=(0, .06, 1, .97), h_pad=2.2, w_pad=3)
    fig.savefig(folder/'held_out.png', dpi=160, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'benchmarks/drift-gate')
    folder = parser.parse_args().output
    tuning, test, matched = [pd.read_csv(folder / f'{name}.csv') for name in ('tuning', 'held_out', 'matched')]
    ranked, winners = select(tuning)
    configs = ranked[KEYS[2:]].drop_duplicates()
    if len(ranked) != len(configs)*len(ARMS)*len(RECORDS):
        raise ValueError('Incomplete grid')
    for row in winners.itertuples():
        cases = test[(test.domain == row.domain) & (test.arm == row.arm)]
        if (sorted(cases.record) != sorted(RECORDS[row.domain][2:])
                or any(not (cases[key] == getattr(row, key)).all() for key in KEYS[2:])):
            raise ValueError(f'Wrong held-out settings for {row.domain} {row.arm}')
        if row.arm == 'drift':
            cases = matched[matched.domain == row.domain]
            if (sorted(cases.record) != sorted(RECORDS[row.domain][2:]*2)
                    or any(not (cases[key] == getattr(row, key)).all() for key in KEYS[2:])):
                raise ValueError(f'Wrong matched controls for {row.domain}')
    print('Tuning winners')
    print(winners.round(4).to_string(index=False))
    for label, frame in [('tuning', tuning), ('held_out', matched)]:
        results = paired(frame)
        results.to_csv(folder / f'gate_effect_{label}.csv', index=False)
        print(label, 'at matched hyperparameters')
        print(results.groupby('domain').mean(numeric_only=True).round(5).to_string())
    for _, row in test[test.arm == 'drift-gate'].iterrows():
        audit_gate(Path(row.path))
    plot(test, folder)
    print('Held-out results')
    print(test[['domain', 'record', 'arm', 'ari', 'f1_1s', 'switches', 'reference_switches', 'stop', 'coupled']]
          .sort_values(['domain', 'record', 'arm']).round(4).to_string(index=False))


if __name__ == '__main__':
    main()
