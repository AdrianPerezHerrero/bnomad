"""Frame-aligned and MICE-style segmentation metrics for CalMS21."""
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def cuts(labels):
    return np.flatnonzero(labels[1:] != labels[:-1]) + 1


def majority(labels):
    values, counts = np.unique(labels, return_counts=True)
    return values[counts.argmax()]


def segment_labels(clusters, reference):
    """Map each contiguous state segment to its own majority reference behavior."""
    mapped = np.empty_like(reference)
    edges = np.r_[0, cuts(clusters), len(clusters)]
    for first, last in zip(edges[:-1], edges[1:]):
        mapped[first:last] = majority(reference[first:last])
    return mapped


def _partition_scores(reference, labels):
    return {'ari': adjusted_rand_score(reference, labels),
            'nmi': normalized_mutual_info_score(reference, labels)}


def boundary_matches(reference, predicted, tolerance):
    """Maximum number of one-to-one matches for ordered points."""
    matches = index = 0
    for cut in reference:
        while index < len(predicted) and predicted[index] < cut - tolerance:
            index += 1
        if index < len(predicted) and predicted[index] <= cut + tolerance:
            matches += 1
            index += 1
    return matches


def _boundary_scores(actual, predicted, tolerance):
    matched = boundary_matches(actual, predicted, tolerance)
    total = len(actual) + len(predicted)
    # Proximity scoring uses any reference boundary for precision and the
    # reciprocal rule for recall. Keep the one-to-one score alongside it.
    pred_hits = np.searchsorted(actual, predicted + tolerance, side='right') > np.searchsorted(
        actual, predicted - tolerance, side='left')
    ref_hits = np.searchsorted(predicted, actual + tolerance, side='right') > np.searchsorted(
        predicted, actual - tolerance, side='left')
    precision = float(pred_hits.mean()) if len(pred_hits) else 0.
    recall = float(ref_hits.mean()) if len(ref_hits) else 0.
    hit_rate = precision + recall
    return {'reference_boundaries': len(actual), 'predicted_boundaries': len(predicted),
            'one_to_one_matches': matched,
            'one_to_one_f1': 2 * matched / total if total else None,
            'proximity_f1': 2 * precision * recall / hit_rate if hit_rate else (0. if total else None)}


def native_scores(reference, labels, fps, *, frame_indices=None):
    actual, predicted = cuts(reference), cuts(labels)
    fitted_reference = reference
    if frame_indices is not None:
        fitted_reference = reference[frame_indices]
        predicted = frame_indices[predicted]
    return {**_partition_scores(fitted_reference, labels), 'boundaries': {
        f'{seconds:g}s': _boundary_scores(actual, predicted, seconds * fps) for seconds in (.25, .5)}}


def window_scores(reference, clusters, width, fps):
    """Pool native-frame predictions into non-overlapping windows, then map segments."""
    starts = np.arange(0, len(reference), width)
    lengths = np.diff(np.r_[starts, len(reference)])
    pooled = np.array([majority(clusters[start:start + width]) for start in starts])
    pooled_reference = np.array([majority(reference[start:start + width]) for start in starts])
    mapped = segment_labels(np.repeat(pooled, lengths), reference)
    actual = cuts(pooled_reference)
    return {'frames_per_window': width, 'windows': len(starts), 'tolerance_seconds': 2 * width / fps,
            'after_mapping': _partition_scores(reference, mapped),
            'before_mapping_boundaries': _boundary_scores(actual, cuts(pooled), 2),
            'after_mapping_boundaries': _boundary_scores(actual, cuts(mapped[starts]), 2)}
