"""Expected sufficient statistics for Gaussian regression and LDS transitions."""

import torch

from ._affine import fit_linear_moments


def lag_covariance(A, noise, filtered, smoothed_next, *, chol=torch.linalg.cholesky):
    """RTS Cov(z[t+1], z[t] | y), with the destination on the left."""
    if not A.requires_grad and not bool(torch.count_nonzero(A)):
        return torch.zeros_like(filtered)
    predicted = A @ filtered @ A.T + noise
    gain = torch.cholesky_solve(A @ filtered.T, chol(predicted)).T
    return smoothed_next @ gain.T


def estimate_lds_parameters(backend, A_prior, Gamma_prior, C_prior, Sigma_prior,
                            y_samples, means, covars, model='dynamic', *, filtered_covars=None):
    """Fit one Gaussian M-step on an observation-indexed path without a prior row.

    Pass the filtered source covariances separately for an RTS-smoothed path.
    The original low-level interface supplied only a single covariance sequence,
    so that sequence serves both roles when no filtered history is supplied.
    """
    if model not in ('static', 'dynamic'):
        raise ValueError('Expected static or dynamic LDS model')
    n = len(means)
    if not n or n != len(y_samples) or n != len(covars):
        raise ValueError('Expected one latent mean and covariance per observation')
    filtered = covars if filtered_covars is None else filtered_covars
    if len(filtered) < n - 1:
        raise ValueError('Missing filtered covariance for a transition')
    x = torch.cat([m.reshape(-1, 1) for m in means], dim=1)
    y = torch.cat([v.reshape(-1, 1) for v in y_samples], dim=1)
    covariance = torch.stack(list(covars))
    A, Q, C = A_prior, Gamma_prior, C_prior
    if model == 'static':
        A = torch.eye(len(A), dtype=A.dtype, device=A.device)
        Q = torch.zeros_like(Q)
        C = torch.eye(*C.shape, dtype=C.dtype, device=C.device)
    elif n > 1:
        cross = sum((lag_covariance(A, Q, filtered[i], covars[i+1]) for i in range(n-1)),
                    torch.zeros_like(Q))
        A, Q = fit_linear_moments(A, Q, n-1, x[:, 1:], x[:, :-1],
                                  covariance[1:].sum(0), covariance[:-1].sum(0), cross)
    C, R = fit_linear_moments(C, Sigma_prior, n, y, x, torch.zeros_like(Sigma_prior),
                              covariance.sum(0), torch.zeros_like(C), fit_matrix=model != 'static')
    return A, Q, C, R
