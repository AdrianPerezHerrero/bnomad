"""Offline inspection of activity subdivisions, using only saved predictions and observations."""
import csv
from html import escape
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.cluster import contingency_matrix

from ._calms21_metrics import cuts


def _palette(reference, trial):
    """Match colors across a pair of fits by population overlap. Keep the actual IDs."""
    matrix = contingency_matrix(reference, trial)
    i, j = linear_sum_assignment(matrix, maximize=True)
    ref, cand = np.unique(reference), np.unique(trial)
    colors = {int(cand[b]): int(ref[a]) for a, b in zip(i, j) if matrix[a, b]}
    spare = int(ref.max()) + 1
    for k in cand:
        if k not in colors:
            colors[int(k)] = spare
            spare += 1
    return colors


def _metadata(directory, order, count, channels, truth):
    if directory is None:
        return ([f'Record {i+1}' for i in range(count)], [f'Sensor {i+1}' for i in range(channels)],
                {int(k): f'Regime {k}' for k in np.unique(truth)})
    with (directory / 'metadata_per_seq.csv').open() as stream:
        meta = sorted(csv.DictReader(stream), key=lambda row: int(row['seq_id']))
    with np.load(directory / 'dataset.npz') as data:
        names = data['column_names'].astype(str).ravel().tolist()
        exercises = dict(enumerate(data['true_state_names'].astype(str).ravel().tolist(), 1))
    return [meta[int(i)]['file_name'] for i in order], names, exercises


def write_view(directory, records, truth, labels, mocap_dir, order):
    """One local HTML file per case plus sortable segment counts for each fit."""
    ids, channels, actions = _metadata(mocap_dir, order, len(records), records[0].shape[1], truth)
    if any(len(z) != len(truth) for z in labels.values()) or sum(map(len, records)) != len(truth):
        raise ValueError('Observation and label lengths differ')
    colors = {a: {b: _palette(y, z) for b, z in labels.items()} for a, y in labels.items()}
    blocks, bouts, start = [], [], 0
    for name, x in zip(ids, records):
        section = slice(start, start + len(x))
        z = {k: v[section].tolist() for k, v in labels.items()}
        y = truth[section]
        sensors = (x - x.mean(0)) / np.maximum(x.std(0), 1e-8)
        speed = np.r_[0., np.linalg.norm(np.diff(sensors, axis=0), axis=1)]
        blocks.append(dict(name=name, z=z, y=y.tolist(), traces=sensors.T.round(4).tolist(),
                           speed=speed.round(4).tolist()))
        edges = np.r_[0, cuts(y), len(x)]
        for lo, hi in zip(edges, edges[1:]):
            counts = {k: 1 + len(cuts(v[section][lo:hi])) for k, v in labels.items()}
            bouts.append(dict(record=name, exercise=actions[int(y[lo])], start=int(lo), stop=int(hi), **counts))
        start += len(x)
    with (directory / 'exercises.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=bouts[0].keys())
        writer.writeheader()
        writer.writerows(bouts)
    data = dict(records=blocks, arms=list(labels), channels=channels, actions=actions,
                colors=colors, bouts=bouts, fps=10 if mocap_dir else None, case=directory.name)
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    payload = json.dumps(data, allow_nan=False).replace('<', r'\u003c')
    (directory / 'inspect.html').write_text(template.replace('/*DATA*/', payload), encoding='utf8')


def index(directory, rows):
    items = []
    for r in rows:
        case, arm = escape(r['case']), escape(r['arm'])
        items.append(f'<tr><td><a href="{case}/inspect.html?arm={arm}">{case}</a></td><td>{arm}</td>'
                     f'<td>{r["mean_record_ari"]:.3f}</td><td>{r["ari"]:.3f}</td>'
                     f'<td>{r["boundary_f1"]:.3f}</td><td>{r["switches"]}</td></tr>')
    page = """<!doctype html><meta charset="utf-8"><title>Population search</title>
    <style>body{font:16px system-ui;color:#183346;margin:4%}td,th{padding:7px 18px;text-align:right}
    td:nth-child(-n+2){text-align:left}tr:nth-child(even){background:#eff6f5}a{color:#076d68}</style>
    <h1>Population search</h1><p>Open a case to compare segmentations against the recorded signals.</p>
    <table><tr><th>Case</th><th>Search</th><th>Record ARI</th><th>Joint ARI</th><th>Boundary F1</th>
    <th>Switches</th></tr>""" + ''.join(items) + '</table>'
    (directory / 'index.html').write_text(page, encoding='utf8')
