"""Original GP-conditioned Kalman and two distinct smoothing recurrences."""

import numpy as np
import torch


def filter_posterior(backend, mean_prior, cov_prior, y_train, A, Gamma, C, Sigma, warped_mean=None, x_train=None,
              x_warped=None, embedding=True, h=1.0, b=None):
    """Compute posterior distribution using an observation as an input and returns
    the mean and the covariance centered into the set of basis points.
    Assuming we follow the system described by:
        f_t = A f_{t-1} + Gamma
        y_t = C f_t + Sigma

    Parameters
    ----------
    mean_prior : array-like of shape (s_samples) prior mean on basis vectors

    cov_prior : matrix-like of shape (sxs_samples) prior covariance matrix on basis vectors

    y_train : array-like of shape (n_samples) target values paired with x_basis.

    A: matrix-like of shape (sxs_samples) matrix associated with the linear transformation of the dynamical model.

    Gamma: matrix-like of shape (sxs_samples) matrix represents the noise of projection of the previous mean.

    C: matrix-like of shape (sxs_samples) matrix associated with the projection of the latent variable to the observations.

    Sigma: matrix-like of shape (sxs_samples) matrix associated with noise of the observations (alpha simpler case).

    Returns
    -------
    mean_post :  array-like of shape (s_samples) posterior mean on basis vectors

    cov_post : matrix-like of shape (sxs_samples) posterior covariance matrix on basis vectors
    """

    y = y_train
    x_basis_mean = torch.matmul(A, mean_prior)
    if b is not None:
        x_basis_mean = x_basis_mean + b.reshape(x_basis_mean.shape)
    x_basis_cov = cov_prior
    x_basis_ = backend.x_basis

    # A fixed affine decoder acts directly on the observation grid. The
    # latent coordinates are component indices, so GP interpolation between
    # those indices and waveform times has no mathematical meaning here.
    offset = getattr(backend, 'direct_observation_offset', None)
    if offset is not None:
        y = y.reshape(-1, 1)
        x_basis_mean = x_basis_mean.reshape(-1, 1)
        expected_grid = backend.direct_observation_grid
        if x_train is not None and not torch.equal(
                torch.as_tensor(x_train, dtype=expected_grid.dtype).reshape(-1, 1),
                expected_grid):
            raise ValueError('Fixed observation requires its configured waveform grid')
        if x_warped is not None and not torch.equal(
                torch.as_tensor(x_warped, dtype=expected_grid.dtype).reshape(-1, 1),
                expected_grid):
            raise ValueError('Fixed observation does not support warped grids')
        initial_cov = backend.direct_initial_covariance
        P_t = (cov_prior if torch.equal(cov_prior, initial_cov)
               else A @ cov_prior @ A.T + Gamma)
        fixed_model = getattr(backend, 'fixed_observation_model', None)
        if fixed_model is not None:
            conditioner = getattr(backend, '_affine_conditioner', None)
            if conditioner is not None and conditioner.matches(fixed_model, x_basis_mean, Sigma):
                return conditioner.condition(x_basis_mean, P_t, y, responsibility=h)
            return fixed_model.condition(x_basis_mean, P_t, y,
                                         responsibility=h, noise=Sigma)
        # Information form factors only the latent covariance. PCA calibration
        # supplies diagonal Sigma, so waveform length does not drive a cubic
        # solve at every beat.
        P_t = 0.5 * (P_t + P_t.T)
        prior_precision = torch.cholesky_inverse(torch.linalg.cholesky(P_t))
        if torch.equal(Sigma, torch.diag(torch.diag(Sigma))):
            inverse_variance = h / torch.diag(Sigma)
            weighted_C = inverse_variance[:, None] * C
            weighted_y = inverse_variance[:, None] * (y - offset)
        else:
            noise_chol = torch.linalg.cholesky(0.5 * (Sigma + Sigma.T))
            weighted_C = h * torch.cholesky_solve(C, noise_chol)
            weighted_y = h * torch.cholesky_solve(y - offset, noise_chol)
        precision = prior_precision + C.T @ weighted_C
        cov_post = torch.cholesky_inverse(torch.linalg.cholesky(
            0.5 * (precision + precision.T)))
        mean_post = cov_post @ (prior_precision @ x_basis_mean + C.T @ weighted_y)
        return mean_post, 0.5 * (cov_post + cov_post.T)
    if x_train is None:
        x_train = backend.cond_to_torch(np.atleast_2d(np.arange(0, y_train.shape[0], dtype=np.float64)).T)
    if x_warped is None:
        x_warped = x_train.detach()
    if backend.cuda and torch.cuda.is_available():
        x_basis_cov = x_basis_cov.cuda()
        x_basis_mean = x_basis_mean.cuda()
        y = y.cuda()
        x_train = x_train.cpu()
        x_warped = x_warped.cpu()
        x_basis_ = x_basis_.cpu()

    l = x_basis_mean.shape[0]
    id = torch.eye(l)
    if torch.cuda.is_available() and backend.cuda:
        id = id.cuda()
    jitter = 1e-4 * id
    K_X_X = backend.cond_to_torch(backend.kernel(x_basis_, x_basis_))
    # K_X_X = backend.cond_to_torch(backend.kernel(backend.x_basis))
    K_Xs_X = backend.cond_to_torch(backend.kernel(x_warped, x_basis_))
    if backend.cuda and torch.cuda.is_available():
        K_X_X = K_X_X.cuda()
        K_Xs_X = K_Xs_X.cuda()
    if torch.equal(x_warped, x_basis_):
        K_cov = id
    else:
        K_cov = torch.linalg.solve((K_X_X + jitter).T, K_Xs_X.T).T
    P_t = A @ x_basis_cov @ A.T + Gamma
    # First step where initial covariance is needed as a prior, using initial Sigma computed by the GP optim.
    # Cloning a fitted sklearn kernel round-trips its log parameters through
    # exp/log. CPU libraries can move the reconstructed covariance by a few
    # ulps; that must not turn the initial GP prior into an LDS prediction.
    # Keep the comparison at machine precision, far below learned changes.
    prior_tolerance = 8 * torch.finfo(K_X_X.dtype).eps * K_X_X.abs().max()
    if (cov_prior.to(K_X_X) - K_X_X).abs().max() <= prior_tolerance:
        P_t = x_basis_cov
        f_star, cov_f = backend.pred_dist(x_warped, backend.x_basis,
                                          C @ x_basis_mean, Sigma)
    else:
        mean = C @ x_basis_mean
        f_star, cov_f = backend.pred_dist(x_warped, backend.x_basis, mean, Sigma)
    if h < 1.0:
        # A fractional assignment supplies h times the observation precision,
        # including GP interpolation uncertainty.
        cov_f = cov_f / h
    # Forward equations of Kalman.
    KC = K_cov @ C
    K_t = torch.linalg.solve((KC @ P_t @ KC.T + cov_f).T,
                             (KC @ P_t.T)).T
    mean_post = x_basis_mean + K_t @ (y - f_star)
    # Joshep form
    IKC = id - K_t @ KC
    cov_post = IKC @ P_t @ IKC.T + K_t @ cov_f @ K_t.T
    return mean_post, cov_post


def smooth_sequence(backend, A_prior, Gamma_prior, means, covars, b_prior=None):
    """
    Compute backward mean and cov incorporating full sequence
    information to previous latent states.

    Parameters
    ----------
    A_prior: matrix (sxs_samples)
        Matrix that determine linear transformation.
    Gamma_prior: matrix (sxs_samples)
        Matrix of error projection of linear transformation.
    means : ordered array of arrays (txs_samples)
        List of means computed till moment
    covars : ordered array of matrix (txsxs_samples)
        List of covariance computed till moment


    Returns
    -------
    Lists of new means (txs_samples) and covars (txsxs_samples).

    """
    T = len(means)
    for t in range(T - 2, -1, -1):
        A_prior_ = A_prior[t] if t < len(A_prior) else A_prior[-1]
        Gamma_prior_ = Gamma_prior[t] if t < len(Gamma_prior) else Gamma_prior[-1]
        P_t = torch.linalg.multi_dot([A_prior_, covars[t], A_prior_.T]) + Gamma_prior_
        J_t = torch.linalg.solve(P_t.T, A_prior_ @ covars[t].T).T
        predicted = torch.matmul(A_prior_, means[t])
        if b_prior is not None:
            b = b_prior[t] if t < len(b_prior) else b_prior[-1]
            predicted = predicted + b.reshape(predicted.shape)
        means[t] = means[t] + torch.matmul(J_t, (means[t + 1] - predicted))
        eye = torch.eye(covars[t].shape[0], dtype=covars[t].dtype, device=covars[t].device)
        projection = eye - J_t @ A_prior_
        reverse_conditional = (projection @ covars[t] @ projection.T
                               + J_t @ Gamma_prior_ @ J_t.T)
        covars[t] = reverse_conditional + J_t @ covars[t + 1] @ J_t.T
    return means, covars


def smooth_pair(backend, A_prior, Gamma_prior, means, covars, b_prior=None):
    """
    Compute backward mean and cov incorporating full sequence
    information to previous latent states.

    Parameters
    ----------
    A_prior: matrix (sxs_samples)
        Matrix that determine linear transformation.
    Gamma_prior: matrix (sxs_samples)
        Matrix of error projection of linear transformation.
    means : ordered array of arrays (txs_samples)
        List of means computed till moment
    covars : ordered array of matrix (txsxs_samples)
        List of covariance computed till moment


    Returns
    -------
    Lists of new means (txs_samples) and covars (txsxs_samples).

    """
    T = len(means)
    for t in range(T - 2, -1, -1):
        P_t = torch.linalg.multi_dot([A_prior, covars[t], A_prior.T]) + Gamma_prior
        J_t = torch.linalg.solve(P_t.T, torch.matmul(A_prior, covars[t].T)).T
        predicted = torch.matmul(A_prior, means[t])
        if b_prior is not None:
            predicted = predicted + b_prior.reshape(predicted.shape)
        means[t] = means[t] + torch.matmul(J_t, (means[t + 1] - predicted))
        eye = torch.eye(covars[t].shape[0], dtype=covars[t].dtype, device=covars[t].device)
        projection = eye - J_t @ A_prior
        reverse_conditional = (projection @ covars[t] @ projection.T
                               + J_t @ Gamma_prior @ J_t.T)
        covars[t] = reverse_conditional + J_t @ covars[t + 1] @ J_t.T
    return means, covars
