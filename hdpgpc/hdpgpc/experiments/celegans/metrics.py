"""Retrospective Kato scores. Mask ambiguity before counting events or matching states."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, balanced_accuracy_score

from hdpgpc.experiments._calms21_metrics import boundary_matches, cuts


def boundaries(reference, labels, seconds):
    """Match once per event, within uninterrupted annotated intervals only."""
    valid = reference != 'nostate'
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    hits = {0.5: 0, 1: 0, 2: 0}
    actual = predicted = 0
    for lo, hi in edges:
        target = seconds[lo + cuts(reference[lo:hi])]
        found = seconds[lo + cuts(labels[lo:hi])]
        actual += len(target)
        predicted += len(found)
        for tolerance in hits:
            hits[tolerance] += boundary_matches(target, found, tolerance)
    total = predicted + actual
    return dict(reference_switches=actual, switches=predicted,
                **{f'f1_{t}s': 2 * n / total if total else np.nan for t, n in hits.items()})


def scores(reference, labels, seconds):
    reference, labels, seconds = map(np.asarray, (reference, labels, seconds))
    if (reference.ndim != 1 or labels.shape != reference.shape or seconds.shape != reference.shape
            or not np.isfinite(seconds).all() or not (np.diff(seconds) > 0).all()
            or not np.isfinite(labels).all() or not (reference != 'nostate').any()):
        raise ValueError('Expected aligned labels, increasing times and annotated frames')
    keep = reference != 'nostate'
    y = reference[keep]
    states, z = np.unique(labels[keep], return_inverse=True)
    names, classes = np.unique(y, return_inverse=True)
    table = np.zeros((len(names), len(states)), int)
    np.add.at(table, (classes, z), 1)
    assignment = linear_sum_assignment(-table)
    # Same descriptive, in-sample majority rule as the original comparison.
    coarse = np.stack([np.isin(y, names) for names in (
        ['fwd', 'slow'], ['rev1', 'rev2', 'revsus'], ['dt', 'vt'])])
    if not (coarse.sum(axis=0) == 1).all():
        raise ValueError('Unexpected Kato annotation')
    majority = np.stack([np.bincount(z[mask], minlength=len(states)) for mask in coarse]).argmax(0)
    turns = coarse[2]
    return dict(ari=adjusted_rand_score(y, z), ami=adjusted_mutual_info_score(y, z),
                matched=table[assignment].sum() / len(y), states=len(np.unique(labels)),
                turn_recall=(majority[z[turns]] == 2).mean() if turns.any() else np.nan,
                **boundaries(reference, labels, seconds))


def probe(reference, codes, seconds):
    """Five chronological folds, +/- 5 s buffer. The unsupervised representation sees all x."""
    valid = reference != 'nostate'
    predicted = np.empty_like(reference)
    for block in np.array_split(np.arange(len(reference)), 5):
        train = valid & ((seconds < seconds[block[0]] - 5) | (seconds > seconds[block[-1]] + 5))
        clf = RidgeClassifier(alpha=1., class_weight='balanced').fit(codes[train], reference[train])
        predicted[block] = clf.predict(codes[block])
    return balanced_accuracy_score(reference[valid], predicted[valid])
