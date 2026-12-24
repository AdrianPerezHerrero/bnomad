"""Data-driven centres for the LDS noise priors: the ``'d0'`` base of ``NoisePriorConfig``.

The fit's own observations y are mapped to latent codes z = C⁺(y − offset) with the model's initial map C.
A diagonal Gaussian mixture, chosen by BIC on the standardized codes, groups rows that share a regime.
Within each group the one-step increments Δ_t = z_t − z_{t−1} give

    D0 = mean Δ_t Δ_tᵀ,   D1 = sym(mean Δ_t Δ_{t−1}ᵀ),

after dropping increments whose squared norm exceeds ``trim`` times the median (regime jumps that the
mixture missed). For a locally random-walk latent with code noise R these are D0 = Γ + 2R and D1 = −R, so

    Γ̂ = D0 + 2 D1   (floored to ``floor``·tr(D0)/d on its eigenvalues),
    Σ_base = C D0 Cᵀ + c (I − C C⁺),

where c is the mean out-of-span residual variance. Σ_base measures one step of in-span change as
observation noise. The prior centres become Σ = sigma·Σ_base and Γ = gamma·Γ̂. sigma and gamma are the
--sigma-prior and --gamma-prior multipliers, and their ratio sets how much of the observed change the
dynamics must explain.
"""

from dataclasses import replace
from time import perf_counter

import numpy as np


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def psd_floor(matrix, floor):
    """Symmetrize, and raise eigenvalues below ``floor``; returns the matrix and how many were raised."""
    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    raised = int(np.sum(values < floor))
    return (vectors * np.maximum(values, floor)) @ vectors.T, raised


def initial_map(config):
    """The model's initial observation map C (D x d) and the observation offset."""
    from ..config._models import resolved_lds_policies
    obs = config.observation
    C = resolved_lds_policies(config)['C'].value
    if C is None:
        backend = config.build_model(schedule=config.inference.schedule or 'offline')
        C = backend.gpmodels[0][0].C[-1]
    C = _array(C)
    offset = obs.fixed_offset if obs.fixed_offset is not None else obs.pca_mean
    offset = np.zeros(C.shape[0]) if offset is None else _array(offset).reshape(-1)
    return C, offset


def regime_labels(codes, max_components):
    """Diagonal Gaussian mixture on standardized codes; components chosen by BIC (at most n/20)."""
    from sklearn.mixture import GaussianMixture
    z = (codes - codes.mean(0)) / np.maximum(codes.std(0), 1e-12)
    kmax = max(1, min(int(max_components), len(z) // 20))
    best = None
    for k in range(1, kmax + 1):
        model = GaussianMixture(k, covariance_type='diag', n_init=2, random_state=0).fit(z)
        bic = float(model.bic(z))
        if best is None or bic < best[0]:
            best = (bic, k, model)
    return best[2].predict(z), best[1]


def increment_moments(codes, labels, trim):
    """D0, D1 and the number of increments kept, from within-regime consecutive differences."""
    diffs = [np.diff(codes[labels == j], axis=0) for j in np.unique(labels)]
    diffs = [d for d in diffs if len(d)]
    if not diffs:
        raise ValueError("The 'd0' noise prior needs at least two rows in one regime")
    limit = trim * np.median(np.concatenate([(d ** 2).sum(1) for d in diffs]))
    kept, products = [], []
    for d in diffs:
        ok = (d ** 2).sum(1) <= limit
        kept.append(d[ok])
        both = ok[1:] & ok[:-1]
        products.append(np.einsum('ti,tj->tij', d[1:][both], d[:-1][both]))
    kept, products = np.concatenate(kept), np.concatenate(products)
    if len(kept) < 2 or len(products) == 0:
        raise ValueError("The 'd0' noise prior needs consecutive increments inside a regime")
    D1 = products.mean(0)
    return kept.T @ kept / len(kept), 0.5 * (D1 + D1.T), len(kept)


def noise_bases(config, values):
    """Sigma_base and Gamma_hat from the observations a fit receives (rows x outputs x 1)."""
    from ..config._models import resolved_lds_policies
    prior = config.noise_prior
    values = _array(values)
    if values.ndim != 3 or values.shape[2] != 1:
        raise ValueError("The 'd0' noise prior supports one output")
    C, offset = initial_map(config)
    rows = values[:, :, 0]
    if config.observation.koopman_coupling is not None:
        # The nonlinear Koopman emission is affine in its map of the observations.
        from ..emissions._coupling import QuadraticCoupling
        rows = QuadraticCoupling.from_state_dict(config.observation.koopman_coupling).forward(rows)
    y = rows - offset
    if y.shape[1] != C.shape[0]:
        raise ValueError(f'Observation dimension {y.shape[1]} differs from the initial map {C.shape}')
    pinv = np.linalg.pinv(C)
    codes = y @ pinv.T
    labels, components = regime_labels(codes, prior.max_components)
    D0, D1, kept = increment_moments(codes, labels, prior.trim)
    D, d = C.shape
    Gamma, gamma_raised = psd_floor(D0 + 2 * D1, prior.floor * np.trace(D0) / d)
    Sigma = C @ D0 @ C.T
    out_of_span = 0.0
    if D > d:
        residual = y - codes @ C.T
        out_of_span = float((residual ** 2).sum() / (len(residual) * (D - d)))
        Sigma = Sigma + out_of_span * (np.eye(D) - C @ pinv)
    Sigma = 0.5 * (Sigma + Sigma.T)
    sigma_raised = 0
    if np.linalg.eigvalsh(Sigma).min() <= 1e-10 * np.trace(Sigma) / D:
        # Only a square map (e.g. waveforms around the identity) leaves C D0 Cᵀ singular.
        Sigma, sigma_raised = psd_floor(Sigma, prior.floor * np.trace(Sigma) / D)
    policies = resolved_lds_policies(config)
    if policies['Sigma'].mode.endswith('diagonal'):
        Sigma = np.diag(np.diag(Sigma))
    if policies['Gamma'].mode.endswith('diagonal'):
        Gamma = np.diag(np.diag(Gamma))
    info = dict(rows=len(codes), latent_dim=d, observation_dim=D, regimes=components, increments=kept,
                trace_D0=float(np.trace(D0)), trace_Gamma_hat=float(np.trace(Gamma)),
                trace_lag_one=float(np.trace(D1)), out_of_span_variance=out_of_span,
                gamma_eigenvalues_floored=gamma_raised, sigma_eigenvalues_floored=sigma_raised)
    return dict(Sigma=Sigma, Gamma=Gamma), info


def apply_noise_bases(config, bases):
    """Install sigma·Sigma_base and gamma·Gamma_hat (the config's multipliers) as given prior centres.

    The result has the default noise_prior ('given'): it is a concrete recipe, and recipes that differ only
    in their multipliers then differ only in their variance centres.
    """
    from ..config import NoisePolicyConfig, NoisePriorConfig
    prior = config.noise_prior
    obs, dyn = config.observation, config.dynamics
    if obs.C_policy is None and obs.Sigma_policy is None:
        raise ValueError("The 'd0' noise prior needs explicit observation policies (C_policy/Sigma_policy), "
                         'not the legacy observation.scope')
    Sigma, Gamma = prior.sigma * bases['Sigma'], prior.gamma * bases['Gamma']
    obs = replace(obs, Sigma_policy=replace(obs.Sigma_policy or NoisePolicyConfig(), value=Sigma))
    dyn = replace(dyn, ini_gamma=float(np.trace(Gamma) / len(Gamma)),
                  Gamma_policy=replace(dyn.Gamma_policy or NoisePolicyConfig(), value=Gamma))
    emission = replace(config.emission, ini_sigma=float(np.trace(Sigma) / len(Sigma)))
    resolved = replace(config, observation=obs, dynamics=dyn, emission=emission, noise_prior=NoisePriorConfig())
    resolved.validate(for_build=True)
    return resolved


def resolve_noise_prior(config, values):
    """The configuration a fit builds from, and what was resolved (None when the base is 'given')."""
    prior = config.noise_prior
    if prior.base == 'given':
        return config, None
    start = perf_counter()
    bases, info = noise_bases(config, values)
    resolved = apply_noise_bases(config, bases)
    info.update(base=prior.base, sigma=float(prior.sigma), gamma=float(prior.gamma),
                Sigma=prior.sigma * bases['Sigma'], Gamma=prior.gamma * bases['Gamma'],
                seconds=round(perf_counter() - start, 3))
    return resolved, info
