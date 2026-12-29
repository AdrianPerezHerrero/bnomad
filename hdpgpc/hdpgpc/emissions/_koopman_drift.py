"""An orthogonal split in whitened coordinates, with a shared Gaussian drift."""
from numbers import Real

import numpy as np

from ._pca import _calibration_svd
from ._temporal import calibration_pairs


def orient(codes, decoder, pairs=None):
    """Lag axes of centered, whitened codes. Sign by the dominant sensor loading."""
    if pairs is None:
        before, after = codes[:-1], codes[1:]
    else:
        before, after = codes[pairs[:, 0]], codes[pairs[:, 1]]
    # Cauchy-Schwarz bounds the eigenvalues by one under endpoint whitening.
    cross = before.T @ after / len(before)
    lag, rotation = np.linalg.eigh((cross + cross.T) * .5)
    lag, rotation = lag[::-1].copy(), rotation[:, ::-1].copy()
    loadings = decoder @ rotation
    dominant = np.abs(loadings).argmax(axis=0)
    rotation *= np.sign(loadings[dominant, np.arange(len(lag))])
    return lag, rotation


def _slow_split(coordinates, basis, long_pairs, adjacent, dim, threshold):
    """Order whitened axes as signal, slow background and leftover noise.

    The background keeps the directions still correlated above threshold across
    the long lag, slowest first. The signal takes the leading sensor-space
    principal directions of what one symmetrized step predicts in the remainder:
    PCA of the remainder when every direction persists, without white channels.
    """
    slow, rotation = orient(coordinates(long_pairs), basis, np.arange(2*len(long_pairs)).reshape(-1, 2))
    count = min(int(np.count_nonzero(slow > threshold)), len(slow) - dim)
    codes = coordinates(adjacent)
    before, after = codes[::2], codes[1::2]
    cross = before.T @ after / len(before)
    cross = (cross + cross.T) * .5
    rest = rotation[:, count:]
    predictable = rest.T @ cross @ rest
    principal = np.linalg.svd(predictable @ (basis @ rest).T)[0]
    signal = rest @ principal[:, :dim]
    # Same convention as the other rule: descending lag-one order and dominant positive loading.
    signal = signal @ orient(codes @ signal, basis @ signal, np.arange(len(codes)).reshape(-1, 2))[1]
    axes = np.column_stack((signal, rotation[:, :count], rest @ principal[:, dim:]))

    def correlation(rows):
        first, second = rows[::2] @ axes, rows[1::2] @ axes
        return 2 * (first*second).sum(0) / (first**2 + second**2).sum(0)

    return axes, count, correlation(codes), correlation(coordinates(long_pairs))


def calibrate(values, grid, dim, max_samples, rank, sampling, random_state, floor, timescale,
              drift_lag=None, threshold=.5):
    """Fit on real lagged pairs. The complement is never assigned regime labels.

    Without drift_lag, signal axes are ranked by their one-step predictability.
    With drift_lag, only directions that persist across that many samples leave
    the signal, so the choice no longer depends on the sampling interval.
    """
    if timescale is not None and (isinstance(timescale, bool) or not isinstance(timescale, Real)
                                  or not np.isfinite(timescale) or timescale <= 0):
        raise ValueError('drift_timescale must be finite and positive')

    def lagged(lag):
        return calibration_pairs(len(values), max_samples=max_samples, sampling=sampling,
                                 random_state=random_state, lag=lag)[:2]

    if drift_lag is not None:
        if type(drift_lag) is not int or drift_lag < 2:
            raise ValueError('drift_lag must be an integer of at least two samples')
        if (isinstance(threshold, bool) or not isinstance(threshold, Real)
                or not np.isfinite(threshold) or not 0 < threshold <= 1):
            raise ValueError('drift_threshold must lie in (0, 1]')
        if 2*drift_lag >= min(max_samples, len(values)):
            raise ValueError('drift_lag must be shorter than half the calibration record')
    indices, pairs = lagged(1 if drift_lag is None else drift_lag)
    # Use both endpoints with multiplicity so that W.T W / (2 * pairs) = I.
    endpoints = values[pairs.reshape(-1)]
    rank = min(rank, len(indices)-1)
    if rank <= dim:
        raise ValueError('Drift separation needs at least one extra calibration direction')
    grid, _, mean, centered, singular, directions = _calibration_svd(
        endpoints, grid, rank, len(endpoints), 0, 'prefix', floor, full_rank=True)
    rank = min(rank, int(np.count_nonzero(singular > singular[0]*1e-8)))
    if rank <= dim:
        raise ValueError('Drift separation needs calibration rank greater than components')
    scale = singular[:rank] / np.sqrt(len(centered))
    basis = directions[:, :rank] * scale
    whiten = directions[:, :rank] / scale
    discarded = singular[rank:] @ singular[rank:] / (len(centered)*max(1, len(grid)-rank))
    if drift_lag is not None:
        rotation, count, lag, slow = _slow_split(lambda rows: (values[rows.reshape(-1)] - mean) @ whiten,
                                                basis, pairs, lagged(1)[1], dim, threshold)
        decoder, background = basis @ rotation, slice(dim, dim + count)
        # One AR coefficient matched to the mean decay between lag one and drift_lag.
        ratio = (np.clip(slow[background].mean() / lag[background].mean(), 1e-6, 1-1e-6) if count
                 else np.exp(-1.))
        rho = np.exp(np.log(ratio) / (drift_lag-1) if timescale is None else -1 / float(timescale))
        if not np.finfo(float).tiny <= rho < 1:
            raise ValueError('drift_timescale is outside the numerical range')
        # Leftover axes are neither signal nor drift: pure measurement noise.
        variance = np.zeros(rank - dim)
        variance[:count] = np.clip(lag[background], 0., rho * (1.-1e-6)) / rho
        return _initialization(dim, indices, dict(
            grid=grid.copy(), center=mean, decoder=decoder, lag=lag, persistence=float(rho),
            variance=variance, residual=float(max(floor, discarded)),
            drift_lag=drift_lag, long_lag=slow))
    white = centered @ whiten
    lag, rotation = orient(white, basis, np.arange(len(white)).reshape(-1, 2))

    # Squared scalar predictability times half the mean squared increment.
    # Preserve descending lag order WITHIN each of the selected subspaces.
    scores = lag**2 * (1-lag)
    signal = np.sort(np.argsort(-scores, kind='stable')[:dim])
    other = np.delete(np.arange(rank), signal)
    order = np.r_[signal, other]
    decoder = basis @ rotation[:, order]
    # Match the lag-one moment of drift + independent noise at unit total variance.
    tau = np.sqrt(len(indices)) if timescale is None else float(timescale)
    rho = np.exp(-1 / tau)
    if not np.finfo(float).tiny <= rho < 1:
        raise ValueError('drift_timescale is outside the numerical range')
    variance = np.clip(lag[other], 0., rho * (1.-1e-6)) / rho
    options = dict(grid=grid.copy(), center=mean, decoder=decoder, lag=lag[order],
                   persistence=float(rho), variance=variance, residual=float(max(floor, discarded)))
    return _initialization(dim, indices, options)


def _initialization(dim, indices, options):
    from ._koopman import KoopmanInitialization
    # Identity loading in the signal coordinates. Sigma is a prior for those
    # coordinates only. Under D0 the normal batch calibration replaces it.
    identity = np.eye(dim)
    return KoopmanInitialization(identity, identity.copy(), np.arange(dim)[:, None], np.zeros(dim),
                                 identity.copy(), identity.copy(), tuple(map(int, indices)), options)


def validate(options, dim):
    keys = {'grid', 'center', 'decoder', 'lag', 'persistence', 'variance', 'residual'}
    optional = ({'gate_scale', 'gate_components'}, {'drift_lag', 'long_lag'})
    if (not isinstance(options, dict) or not keys <= set(options)
            or any(set(options) & group not in (set(), group) for group in optional)
            or set(options) - keys.union(*optional)):
        raise ValueError('Invalid Koopman drift calibration fields')
    for key in ('grid','center','decoder','lag','variance'):
        a = options[key]
        if not isinstance(a, np.ndarray) or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
            raise ValueError(f'Invalid Koopman drift {key}')
    basis = options['decoder']
    if basis.ndim != 2:
        raise ValueError('Invalid Koopman drift decoder')
    p, r = basis.shape
    v = options['variance']
    if (not dim < r <= p or np.linalg.matrix_rank(basis) != r or options['grid'].shape != (p,1)
            or options['center'].shape != (p,) or options['lag'].shape != (r,)
            or v.shape != (r-dim,) or np.any(v < 0) or np.any(v >= 1)):
        raise ValueError('Invalid Koopman drift dimensions or variance')
    if 'drift_lag' in options:
        slow = options['long_lag']
        if (type(options['drift_lag']) is not int or options['drift_lag'] < 2
                or not isinstance(slow, np.ndarray) or slow.shape != (r,) or not np.isfinite(slow).all()):
            raise ValueError('Invalid Koopman drift long lag')
    for key in ('persistence', 'residual'):
        x = options[key]
        if (isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) or x <= 0
                or (key == 'persistence' and x >= 1)):
            raise ValueError(f'Invalid Koopman drift {key}')
    if 'gate_scale' in options:
        scale, count = options['gate_scale'], options['gate_components']
        if (isinstance(scale, bool) or not isinstance(scale, Real) or not np.isfinite(scale)
                or scale <= 0 or type(count) is not int or count < 1):
            raise ValueError('A drift gate requires positive scale and a positive integer component cap')
        if not np.any(v > 1e-8):
            raise ValueError('No nondegenerate background processes for the drift gate')


def smooth(values, rho, variance):
    """Exact independent AR(1) filters and backward smoothers in the complement."""
    noise = 1 - variance
    process = (1-rho**2)*variance
    means = np.empty_like(values, dtype=float)
    variances = np.empty_like(means)
    m, p = np.zeros_like(variance), variance
    loglik = 0.
    for t, y in enumerate(values):
        innovation = y - m
        total = p + noise
        loglik -= .5 * np.sum(np.log(2*np.pi*total) + innovation**2 / total)
        means[t] = m + (p / total)*innovation
        variances[t] = p * noise / total
        m, p = rho * means[t], rho**2 * variances[t] + process
    for t in range(len(values)-2, -1, -1):
        prior = rho**2*variances[t] + process
        gain = np.divide(rho*variances[t], prior, out=np.zeros_like(prior), where=prior > 0)
        means[t] += gain * (means[t+1] - rho*means[t])
        variances[t] += gain**2 * (variances[t+1] - prior)
    return means, variances, float(loglik)


class DriftGate:
    """Fixed AR factors for the slowest nondegenerate background coordinates."""

    def __init__(self, values, options):
        self.scale = options['gate_scale']
        self.rho = options['persistence']
        # Calibration stores the complement in descending lag order.
        self.indices = np.flatnonzero(options['variance'] > 1e-8)[:options['gate_components']]
        self.y = values[:, self.indices]
        self.variance = options['variance'][self.indices]
        self.noise = 1 - self.variance
        self.process = (1 - self.rho**2) * self.variance
        self.log_marginal = smooth(self.y, self.rho, self.variance)[2]
        # Center the proposal scores on the ungated solution. Otherwise adding
        # well-measured coordinates would shift frame losses even for v_k = 0.
        precision = 1/self.noise + 1/self.process
        ahead = self.rho**2 / self.process
        reduced = 1/self.variance + 1/self.noise
        self.entropy = np.empty(len(values))
        for t in range(len(values)):
            if t < len(values) - 1:
                reduced = reduced + ahead
            self.entropy[t] = .5 * np.log(2*np.pi*np.e / reduced).sum()
            reduced = precision - (self.rho/self.process)**2 / reduced

    def extend(self, diagonal, coupling, information, ahead, ahead_information):
        """Append drift blocks before applying the full outgoing gate potential."""
        d, n = information.shape[1], len(self.indices)
        i = np.arange(d, d + n)

        def extend(a):
            return np.pad(a, [(0, 0)] + [(0, n)] * (a.ndim-1))

        diagonal, coupling, information, ahead, ahead_information = map(
            extend, (diagonal, coupling, information, ahead, ahead_information))
        diagonal[:, i, i] = 1 / self.noise
        information[:, i] = self.y / self.noise
        diagonal[0, i, i] += 1 / self.variance
        diagonal[1:, i, i] += 1 / self.process
        coupling[1:, i, i] = -self.rho / self.process
        ahead[:-1, i, i] = self.rho**2 / self.process
        return diagonal, coupling, information, ahead, ahead_information

    def conditional_log_density(self, means, covariance, lag):
        """E_q log p(r|background measurements), to pair with joint entropy."""
        n = len(self.indices)
        mean = means[:, -n:]
        var = covariance.diagonal(axis1=1, axis2=2)[:, -n:]
        cross = lag.diagonal(axis1=1, axis2=2)[1:, -n:]

        def expected(residual, uncertainty, noise):
            return -.5 * np.sum(np.log(2*np.pi*noise) + (residual**2 + uncertainty) / noise)

        return (expected(mean[0], var[0], self.variance)
                + expected(mean[1:] - self.rho * mean[:-1],
                           var[1:] + self.rho**2 * var[:-1] - 2*self.rho*cross, self.process)
                + expected(self.y - mean, var, self.noise) - self.log_marginal)


class DriftPath:
    """One background per record, optionally coupled to the signal by a gate."""

    def __init__(self, values, options):
        self.options = options
        decoder = options['decoder']
        self.dim = decoder.shape[1] - len(options['variance'])
        self.encoder = np.linalg.pinv(decoder).T
        coords = (values-options['center']) @ self.encoder
        self.signal = coords[:, :self.dim].copy()
        self.mean, self.variance, self.loglik = smooth(
            coords[:, self.dim:], options['persistence'], options['variance'])
        self.gate = DriftGate(coords[:, self.dim:], options) if 'gate_scale' in options else None

    def retain(self, path):
        """Publish only the selected proposal's joint posterior."""
        i = self.gate.indices
        self.mean[:, i] = path.joint_means[:, self.dim:]
        self.joint_covariance = path.joint_covariances
        self.variance[:, i] = self.joint_covariance.diagonal(axis1=1, axis2=2)[:, self.dim:]

    def noise(self, covariance):
        o = self.options
        decoder = o['decoder']
        signal, background = decoder[:, :self.dim], decoder[:, self.dim:]
        cov = signal @ covariance @ signal.T
        cov += (background * (1 - o['variance'])) @ background.T
        cov += o['residual'] * (np.eye(len(decoder)) - decoder @ self.encoder.T)
        return .5*(cov + cov.T)

    def moments(self, mean, covariance, index):
        """Conditional observation moments mapped back to the original sensor grid."""
        decoder = self.options['decoder']
        signal, background = decoder[:, :self.dim], decoder[:, self.dim:]
        raw = self.options['center'] + signal @ mean + background @ self.mean[index]
        cov = self.noise(covariance) + (background * self.variance[index]) @ background.T
        if self.gate is not None:
            # The two marginal terms already include the signal block and
            # the drift diagonal. Add the remaining joint covariance once.
            joint = self.joint_covariance[index].copy()
            joint[:self.dim, :self.dim] = 0.
            np.fill_diagonal(joint, 0.)
            selected = decoder[:, np.r_[np.arange(self.dim), self.dim + self.gate.indices]]
            cov += selected @ joint @ selected.T
        return raw, .5*(cov + cov.T)

    def parameters(self, params):
        """Expose a raw sensor map and retain explicitly named signal-space parameters."""
        basis = self.options['decoder']
        signal = basis[:, :self.dim]
        return dict(scope='shared', family='koopman', C=signal @ params['C'],
                    offset=self.options['center'] + signal @ params['offset'],
                    encoder=self.encoder[:, :self.dim] @ params['encoder'],
                    Sigma=self.noise(params['Sigma']), signal_parameters=params,
                    drift_decoder=basis[:, self.dim:].copy(), drift_encoder=self.encoder[:, self.dim:].copy(),
                    lag=self.options['lag'].copy(), **{k:params[k] for k in (
                        'updates','last_gain','last_iterations','last_gradient','rotation')},
                    **({} if 'drift_lag' not in self.options else dict(
                        drift_lag=self.options['drift_lag'], long_lag=self.options['long_lag'].copy())))
