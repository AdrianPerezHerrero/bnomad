"""Independent latent starts for contiguous runs of retained observations."""


def enabled(emission):
    return getattr(emission, 'dynamics_clock', None) == 'cluster-clock-jump'


def starts_bout(indices, position):
    return position == 0 or indices[position] != indices[position - 1] + 1
