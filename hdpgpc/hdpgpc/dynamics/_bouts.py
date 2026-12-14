"""Independent latent starts for contiguous runs of retained observations.

Under cluster-clock-jump a cluster's latent chain restarts from its prior
whenever a retained observation does not follow the previous one; no transition
links two bouts, in batch or sequential updates and in online scoring.
"""


def enabled(emission):
    return getattr(emission, 'dynamics_clock', None) == 'cluster-clock-jump'


def starts_bout(indices, position):
    return position == 0 or indices[position] != indices[position - 1] + 1


def resets(emission, index):
    """Whether retaining an observation at `index` would start a new bout."""
    return (enabled(emission) and index is not None
            and (not emission.indexes or index != emission.indexes[-1] + 1))


def latest_starts_bout(emission):
    """Whether the most recently retained observation started a bout."""
    return (enabled(emission) and bool(emission.indexes)
            and starts_bout(emission.indexes, len(emission.indexes) - 1))
