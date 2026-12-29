"""An experimental whitened, tied linear future-prediction initializer."""
from dataclasses import replace

import numpy as np
import torch

import signals


def _frame(raw):
    q, r = torch.linalg.qr(raw, mode='reduced')
    return q * torch.where(r.diagonal() < 0, -1., 1.)


def energy(w, q, operator, horizons):
    """Average squared error per coordinate, with the same operator at every step."""
    z = w @ q
    return torch.stack([(z[:-h] @ torch.linalg.matrix_power(operator, h) - z[h:]).square().mean()
                        for h in horizons]).mean()


def learn(w, dim, horizons, steps=60, *, far=None, spectral_only=False):
    """Optimize tied context/target subspaces on the training sequence alone."""
    w = torch.as_tensor(w, dtype=torch.float64)
    if not horizons or min(horizons) < 1 or max(horizons) >= len(w) or not 1 <= dim <= w.shape[1]:
        raise ValueError('Check latent dimension and prediction horizons')
    # A lag-based start can see predictable directions outside the dominant PCA subspace.
    lag = [w[:-h].T @ w[h:] / (len(w)-h) for h in horizons]
    combined = sum(m @ m.T + m.T @ m for m in lag)
    if far is not None:
        if not max(horizons) < far < len(w):
            raise ValueError('The far lag must follow all prediction horizons')
        remote = w[:-far].T @ w[far:] / (len(w)-far)
        combined = combined - (remote @ remote.T + remote.T @ remote)
    starts = [torch.eye(w.shape[1], dtype=w.dtype)[:, :dim],
              torch.linalg.eigh(combined).eigenvectors[:, -dim:]]
    if spectral_only:
        q = starts[1]
        z = w @ q
        a = torch.linalg.lstsq(z[:-1], z[1:]).solution
        return q.numpy(), a.numpy(), dict(spectral_energy=float(energy(w, q, a, horizons)))
    best = None
    for start in starts:
        z = w @ start
        a = torch.linalg.lstsq(z[:-1], z[1:]).solution
        raw = start.clone().contiguous().requires_grad_()
        a = a.contiguous().detach().requires_grad_()
        opt = torch.optim.LBFGS([raw, a], max_iter=steps, line_search_fn='strong_wolfe',
                                tolerance_grad=1e-8, tolerance_change=1e-11)

        def loss():
            q = _frame(raw)
            value = energy(w, q, a, horizons)
            if far is not None:
                value = value + (q.T @ remote @ q).square().sum() / dim
            return value

        def closure():
            opt.zero_grad()
            value = loss()
            value.backward()
            return value

        before = float(loss().detach())
        if best is None:
            pca_loss = before
        opt.step(closure)
        after = float(loss().detach())
        if np.isfinite(after) and after <= before:
            candidate = (after, _frame(raw.detach()).numpy(), a.detach().numpy())
        else:
            candidate = (before, start.numpy(), torch.linalg.lstsq(z[:-1],z[1:]).solution.numpy())
        if best is None or candidate[0] < best[0]:
            best = candidate
    return best[1], best[2], dict(pca_energy=pca_loss, learned_energy=best[0])


def initialize(y, init, horizons, *, penalize_drift=False, spectral_only=False):
    """Reorient the entire calibration basis. Preserve the native dual encoder."""
    centered = y[np.asarray(init.indices)] - init.offset
    w = centered @ np.linalg.pinv(init.basis).T
    far = round(np.sqrt(len(w))) if penalize_drift else None
    q, _, info = learn(w, init.C.shape[1], horizons, far=far, spectral_only=spectral_only)
    complement = np.linalg.qr(q, mode='complete')[0][:, q.shape[1]:]
    basis = init.basis @ np.column_stack((q, complement))
    decoder = basis[:, :q.shape[1]].copy()
    residual = centered - (w @ q) @ decoder.T
    sigma = np.diag(residual.var(0, ddof=1).clip(min=1e-6))
    return replace(init, C=decoder, basis=basis, Sigma=sigma), info


def paired(case, seed, n=600):
    """Pair latent innovations, switch times, projection and sensor noise across cases."""
    if case not in ('clean', 'white', 'slow'):
        raise ValueError(case)
    sensor = np.linalg.qr(np.random.default_rng(seed+80000).normal(size=(12, 6)))[0]

    def draw(s):
        data = signals.generate(s, frames=n, features=12, case='gated')
        rng = np.random.default_rng(s+60000)
        nuisance = rng.normal(size=(n, 3))
        if case == 'slow':
            rho = .995
            for t in range(1, n):
                nuisance[t] = rho*nuisance[t-1] + np.sqrt(1-rho**2)*nuisance[t]
        if case == 'clean':
            nuisance.fill(0.)
        obs = np.c_[2*data['code'], 5*nuisance] @ sensor.T
        return obs+.2*rng.normal(size=obs.shape), data['z'], data['x']

    y, z, x = draw(seed)
    test_y, _, test_x = draw(seed+10000)
    return y, z, x, test_y, test_x


def probe(y, x, test_y, test_x, encoder):
    """Read out simulator coordinates and predict codes on an independent path."""
    train = (y-y.mean(0)) @ encoder
    test = (test_y-y.mean(0)) @ encoder
    inputs = np.c_[train, np.ones(len(train))]
    mapping = np.linalg.lstsq(inputs, x, rcond=None)[0]
    pred = np.c_[test, np.ones(len(test))] @ mapping
    r2 = 1 - ((pred-test_x)**2).sum(0) / ((test_x-test_x.mean(0))**2).sum(0)
    # Fit a fresh, common predictor for all arms, independent of the warm-start predictor.
    a = np.linalg.lstsq(train[:-1], train[1:], rcond=None)[0]
    nmse = [np.mean((test[:-h]@np.linalg.matrix_power(a,h)-test[h:])**2) /
            np.mean((test[h:]-test[h:].mean(0))**2) for h in (1,3,6)]
    return dict(rotation_r2=r2[:2].mean(), driver_r2=r2[2], code_nmse=np.mean(nmse))
