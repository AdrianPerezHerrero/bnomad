"""Trajectory smoothing and LDS learning on the supplied emission state.

Retained ML and Bayesian batch updates use the same moment collector.
Physical-clock updates use the sampling trajectory, including unobserved ticks.
"""

import numpy as np
import torch
from . import _bouts, _clock, _shared_state
from ._learning import lag_covariance
from ._distributions import matrix_normal_inv_wishart, inv_wishart


def transition_prior(self, A, Gamma, intercept=None):
    """Preserve the legacy prior, or add one conjugate constant predictor."""
    from ._affine import make_transition_prior
    policies = getattr(self, 'lds_pair_policies', None)
    pair = (None, None) if policies is None else policies['transition']
    return make_transition_prior(
        A, Gamma, self.free_deg_MNIV, *pair,
        constant_input=getattr(self, 'constant_input', False) and bool(torch.count_nonzero(torch.as_tensor(Gamma))),
        intercept=getattr(self, 'b_def', None) if intercept is None else intercept,
        intercept_strength=getattr(self, 'constant_input_strength', 1.0))


def _append_input(self, distribution=None, *, replace=False):
    if getattr(self, 'constant_input', False):
        value = (distribution.get_intercept() if hasattr(distribution, 'get_intercept')
                 else self.b[-1])
        if replace:
            self.b[-1] = value
        else:
            self.b.append(value)


def reinit_LDS(self, save_last=False, save_last_diag=False, return_likelihood=False):
    """ Method to reinitiate LDS parameters. Can save some of them.
    """
    input_start = (self.b[-1] if save_last else self.b_def) if getattr(self, 'constant_input', False) else None
    old_input = self.b[-1] if getattr(self, 'constant_input', False) else None
    if return_likelihood:
        A_, Gam_, C_, Sig_ = self.A[-1], self.Gamma[-1], self.C[-1], self.Sigma[-1]
    if save_last:
        ind_ = -1
        if save_last_diag:
            ini_A, ini_Gamma, ini_C, ini_Sigma = self.A_def, torch.diag(torch.diag(self.Gamma[ind_])) * 3.0, self.C_def, torch.diag(torch.diag(self.Sigma[ind_])) * 3.0
        else:
            ini_A, ini_Gamma, ini_C, ini_Sigma = self.A[ind_], self.Gamma[ind_], self.C[ind_], self.Sigma[ind_]
    else:
        ini_A, ini_Gamma, ini_C, ini_Sigma = self.A_def, self.Gamma_def, self.C_def, self.Sigma_def
    transition_policy = getattr(self, 'transition_policy', None)
    if transition_policy is None:
        self.A = [ini_A]
        self.Gamma = [ini_Gamma]
    else:
        from ._transition import TransitionHistory
        self.A = TransitionHistory(transition_policy, 'A')
        self.Gamma = TransitionHistory(transition_policy, 'Gamma')
    policy = getattr(self, 'observation_policy', None)
    if policy is None:
        self.C = [ini_C]
        self.Sigma = [ini_Sigma]
    else:
        from ..emissions._observation import ObservationHistory
        self.C = ObservationHistory(policy, 'C', self)
        self.Sigma = ObservationHistory(policy, 'Sigma', self)
    pair_policies = getattr(self, 'lds_pair_policies', None)
    if pair_policies is None:
        self.internal_params = matrix_normal_inv_wishart(ini_A, torch.eye(ini_A.shape[0], device=self.device), self.free_deg_MNIV, ini_Gamma)
    else:
        from ._parameter_posterior import make_pair_prior
        self.internal_params = make_pair_prior(ini_A, ini_Gamma, self.free_deg_MNIV,
                                               *pair_policies['transition'])
    if getattr(self, 'constant_input', False):
        self.b = [input_start]
        self.internal_params = transition_prior(self, ini_A, ini_Gamma, input_start)
    if transition_policy is not None:
        self.internal_params = transition_policy.posterior
        if getattr(self, 'constant_input', False):
            from ._transition import TransitionHistory
            self.b = TransitionHistory(transition_policy, 'b')
    if policy is not None:
        if getattr(policy, 'factor_analysis', False):
            policy.attach(self)
        else:
            self.observation_params = policy.posterior
    elif pair_policies is not None:
        self.observation_params = make_pair_prior(ini_C, ini_Sigma, self.free_deg_MNIV,
                                                  *pair_policies['observation'])
    elif torch.count_nonzero(ini_Gamma) == 0:
        self.observation_params = inv_wishart(self.free_deg_MNIV, ini_Sigma, ini_C)
    else:
        self.observation_params = matrix_normal_inv_wishart(ini_C, torch.eye(ini_C.shape[0], device=self.device), self.free_deg_MNIV, ini_Sigma)
    if getattr(self, 'factor_analysis', False) and policy is None:
        from ..emissions._factor_analysis import observation_prior, refresh_factor_observation
        self.observation_params = observation_prior(self, self.C_def, self.Sigma_def)
        refresh_factor_observation(self)
    if self.lds_scoring == 'historical':
        self.lds_internal_score_history = []
        self.lds_observation_score_history = []
        record_lds_parameter_score(self)
    if return_likelihood:
        old_transition = torch.cat((A_, old_input),dim=1) if old_input is not None else A_
        from ._distributions import parameter_log_density
        transition = (parameter_log_density(self.internal_params, old_transition, Gam_)
                      if bool(torch.count_nonzero(Gam_)) else Gam_.new_zeros(()))
        return transition, parameter_log_density(self.observation_params, C_, Sig_)


def _lds_parameter_score_components(self):
    """Negative transition and observation MNIW KLs at the current posterior."""
    from ._parameter_posterior import make_pair_prior
    if not self.bayesian:
        zero = self.Sigma_def.new_zeros(())
        return zero, zero

    transition = self.Sigma_def.new_zeros(())
    pair_policies = getattr(self, 'lds_pair_policies', None)
    if torch.count_nonzero(self.Gamma_def) > 0 and getattr(self, 'transition_policy', None) is None:
        if pair_policies is None:
            prior_A = matrix_normal_inv_wishart(
                self.A_def, torch.eye(self.A_def.shape[1], device=self.A_def.device,
                                      dtype=self.A_def.dtype),
                self.free_deg_MNIV, self.Gamma_def)
        else:
            prior_A = make_pair_prior(self.A_def, self.Gamma_def, self.free_deg_MNIV,
                                      *pair_policies['transition'])
        if getattr(self, 'constant_input', False):
            prior_A = transition_prior(self, self.A_def, self.Gamma_def)
        transition = transition - self.internal_params.kl_divergence(prior_A)

    if getattr(self, 'observation_policy', None) is not None:
        return transition, transition.new_zeros(())

    if getattr(self, 'factor_analysis', False):
        from ..emissions._factor_analysis import observation_prior
        prior_C = observation_prior(self, self.C_def, self.Sigma_def)
    elif pair_policies is not None:
        prior_C = make_pair_prior(self.C_def, self.Sigma_def, self.free_deg_MNIV,
                                  *pair_policies['observation'])
    elif isinstance(self.observation_params, inv_wishart):
        prior_C = inv_wishart(self.free_deg_MNIV, self.Sigma_def, self.C_def)
    else:
        prior_C = matrix_normal_inv_wishart(
            self.C_def, torch.eye(self.C_def.shape[1], device=self.C_def.device,
                                  dtype=self.C_def.dtype),
            self.free_deg_MNIV, self.Sigma_def)
    return transition, -self.observation_params.kl_divergence(prior_C)


def record_lds_parameter_score(self, replace_last=False):
    """Cache one KL pair for the LDS history slot just created or updated."""
    if self.lds_scoring != 'historical':
        return
    transition, observation = _lds_parameter_score_components(self)
    pair = (float(transition.detach()), float(observation.detach()))
    if replace_last:
        self.lds_internal_score_history[-1] = pair[0]
        self.lds_observation_score_history[-1] = pair[1]
    else:
        self.lds_internal_score_history.append(pair[0])
        self.lds_observation_score_history.append(pair[1])


def return_LDS_param_likelihood(self, first=False):
    """Return final KL, or the per-observation mean of historical LDS KLs."""
    if not self.bayesian:
        return self.Sigma_def.new_zeros(())
    if self.lds_scoring == 'historical' and self.indexes:
        transition = getattr(self, 'lds_internal_score_history', [])
        observation = getattr(self, 'lds_observation_score_history', [])
        if not transition or not observation:
            raise RuntimeError('historical LDS scoring requires parameter KL history')
        # Beat j uses observation state j+1. Its latent transition (j > 0)
        # uses state j, before beat j was incorporated. Once estimation stops,
        # both scoring paths reuse their final available parameter state.
        total = sum(observation[min(j + 1, len(observation) - 1)]
                    + (transition[min(j, len(transition) - 1)] if j else 0.0)
                    for j in range(len(self.indexes)))
        return self.Sigma_def.new_tensor(total / len(self.indexes))
    transition, observation = _lds_parameter_score_components(self)
    return transition + observation


def backwards(self, h=1.0):
    """Method to compute backward recursion weighted by the responsibility.
    """
    if len(torch.nonzero(self.Gamma[-1])) < 1:
        model_type = 'static'
    else:
        model_type = 'dynamic'
    if _clock.enabled(self):
        return _clock.smooth(self)
    if h > 0.0:
        mean = list(self.f_star[1:])
        covs = list(self.cov_f[1:])
        if _bouts.enabled(self) and model_type == 'dynamic':
            starts = [i for i in range(len(mean)) if _bouts.starts_bout(self.indexes, i)]
            aux_f_star, aux_cov_f = [], []
            for start, end in zip(starts, starts[1:] + [len(mean)]):
                inputs = {'b_prior': self.b[start + 1:end]} if self.constant_input else {}
                smoothed, covariance = self.gp.backward(
                    self.A[start + 1:end], self.Gamma[start + 1:end],
                    mean[start:end], covs[start:end], **inputs)
                aux_f_star.extend(smoothed)
                aux_cov_f.extend(covariance)
        elif model_type == 'dynamic':
            aux_f_star, aux_cov_f = self.gp.backward(self.A[1:], self.Gamma[1:], mean, covs,
                **({'b_prior': self.b[1:]} if getattr(self, 'constant_input', False) else {}))
        else:
            aux_f_star, aux_cov_f = self.gp.backward([self.A[0]], [self.Gamma[0]], mean, covs)
        for i in range(len(mean)):
            self.f_star_sm[i + 1] = aux_f_star[i]
            self.cov_f_sm[i + 1] = aux_cov_f[i]


def backwards_pair(self, h, snr=None):
    """ Fast method to compute the last two backward iterations.
    """
    if _clock.enabled(self):
        return _clock.smooth(self)
    if _bouts.latest_starts_bout(self):
        return  # No transition links a new bout to the previous state.
    if len(self.indexes) > 1:
        if h > 0.0:
            if snr is None:
                mean = list(self.f_star[-2:])
                covs = list(self.cov_f[-2:])
                aux_f_star, aux_cov_f = self.gp.backward_notrange(self.A[-1], self.Gamma[-1], mean, covs,
                    **({'b_prior': self.b[-1]} if getattr(self, 'constant_input', False) else {}))
                for i in range(len(mean)):
                    self.f_star_sm[-(i + 1)] = aux_f_star[-(i + 1)]
                    self.cov_f_sm[-(i + 1)] = aux_cov_f[-(i + 1)]
            else:
                if snr > 0.5:
                    mean = self.f_star_sm[-2:]
                    covs = self.cov_f_sm[-2:]
                    aux_f_star, aux_cov_f = self.gp.backward_notrange(self.A[-1], self.Gamma[-1], mean, covs,
                        **({'b_prior': self.b[-1]} if getattr(self, 'constant_input', False) else {}))
                    for i in range(len(mean)):
                        self.f_star_sm[-(i + 1)] = aux_f_star[-(i + 1)]
                        self.cov_f_sm[-(i + 1)] = aux_cov_f[-(i + 1)]


def new_params(self, batch=None, reestimate=True, model_type='dynamic', verbose=True, check_var=False):
    """One ML step on a smoothed window, excluding the prior and cross-bout lags."""
    if _clock.enabled(self):
        _clock.smooth(self)
        return _clock.update_parameters(self, full_data=True, reestimate=reestimate,
                                        observation_window=batch, check_var=check_var)
    count = self.N if batch is None else min(self.N, int(batch))
    if not reestimate or count <= 0:
        return hold_lds_params(self)
    from ._affine import fit_emission_moments
    static = model_type == 'static' or not bool(torch.count_nonzero(self.Gamma[-1]))
    transition, observation, roots, _ = _retained_statistics(
        self, self.N - count, self.N, allow_warped=True, static=static)
    A, b, Q, C, R = fit_emission_moments(
        self, transition, observation, roots=roots, static=static)
    policies = getattr(self, 'lds_pair_policies', None) or {}
    fixed_q = 'transition' in policies and policies['transition'][1].mode == 'fixed'
    fixed_r = 'observation' in policies and policies['observation'][1].mode == 'fixed'
    if self.annealing:
        if transition is not None and not fixed_q:
            Q = Q + self.Gamma_def / self.N**2
        if not fixed_r and getattr(self, 'direct_observation_offset', None) is None:
            R = R + self.Sigma_def / self.N**2
    if check_var and not fixed_r:
        R = self.check_bound_sigma(R.clone())
    for name, value in (('A', A), ('Gamma', Q), ('C', C), ('Sigma', R)):
        getattr(self, name).append(value)
    if b is not None:
        self.b.append(b)
    self.var.append(Q.diag().clamp_min(0).sqrt().reshape(-1, 1))
    self.y_var.append(R.diag().clamp_min(0).sqrt().reshape(-1, 1))
    record_lds_parameter_score(self)


def new_params_weighted(self, h, batch=None, reestimate=True, model_type='dynamic', min_samples=1, max_samples=6,
                        div_samples=15, verbose=True, check_var=False):
    """ Method to compute iteratively LDS params conditioned on the responsibility.
    """
    if h <= 0:
        return
    if h <= 0.1:
        return hold_lds_params(self)
    num_included = self.N
    if num_included > 500:
        div_samples = 10
    due = (min_samples < num_included < max_samples or
           (num_included > 0 and num_included % div_samples == 0))
    if not due or not reestimate:
        return hold_lds_params(self)
    # The physical-clock updater smooths its own complete sampling chain.
    if not _clock.enabled(self):
        self.backwards()
    self.new_params(batch, reestimate, model_type, verbose=verbose, check_var=check_var)


def _lds_posterior(self, distribution, n_k, y1, y2, cov, cov_, cov_cross,
                   *, sse_matrix=None, annealing=False):
    """Select the configured update without changing sufficient-statistic routing."""
    kwargs = {'sse_matrix': sse_matrix, 'annealing': annealing}
    policy = getattr(self, 'lds_update', 'conjugate_sequential')
    if policy == 'natural_gradient':
        return distribution.posterior_natural_gradient(
            n_k, y1, y2, cov, cov_, cov_cross,
            step_size=getattr(self, 'lds_step_size', 0.2), **kwargs,
        )
    if policy == 'legacy' and isinstance(distribution, matrix_normal_inv_wishart):
        return distribution.posterior_legacy(n_k, y1, y2, cov, cov_, cov_cross, **kwargs)
    if policy not in ('conjugate_sequential', 'legacy'):
        raise ValueError(f'Unknown LDS update policy: {policy}')
    return distribution.posterior(n_k, y1, y2, cov, cov_, cov_cross, **kwargs)


def _require_spd_posterior(distribution, component):
    """Reject an invalid MNIW/IW update before it enters the LDS trajectory."""
    matrices = [('covariance scale', distribution.scale)]
    if isinstance(distribution, matrix_normal_inv_wishart):
        matrices.append(('column precision', distribution.m_r_cov))
    for name, matrix in matrices:
        symmetric = 0.5 * (matrix + matrix.T)
        if not torch.isfinite(symmetric).all():
            raise torch.linalg.LinAlgError(
                f'{component} posterior {name} contains non-finite values')
        _, info = torch.linalg.cholesky_ex(symmetric)
        if int(info.item()) != 0:
            raise torch.linalg.LinAlgError(
                f'{component} posterior {name} is not positive-definite '
                f'(leading minor {int(info.item())})')


def _lds_scale(self, distribution, *, final):
    scale = distribution.get_scale(final=final)
    # The historical MNIW getter inflated the online scale but returned the
    # stored scale for a full-data update. Keep that behavior with legacy.
    if (getattr(self, 'lds_update', 'conjugate_sequential') == 'legacy'
            and isinstance(distribution, matrix_normal_inv_wishart) and not final):
        return scale * distribution.n0 / (distribution.n0 - 2)
    return scale


def hold_lds_params(self):
    """Keep one parameter slot per filtered beat without a sequential update."""
    for name in ('A', 'Gamma', 'C', 'Sigma', 'var', 'y_var'):
        history = getattr(self, name)
        history.append(history[-1])
    _append_input(self)
    record_lds_parameter_score(self)


def _retained_statistics(self, first, stop, *, resp=None, allow_warped=False, static=False):
    """Destination-weighted (mass, Y, X, Vyy, Vxx, Vyx) for each regression.

    Observation i corresponds to filtered state i+1. Filtered state zero is
    the prior. A transition belongs to the window only if both ends do.
    """
    if _shared_state.enabled(self):
        return _shared_state.statistics(self, first, stop, resp=resp)
    obs_y, obs_x, obs_roots = [], [], []
    trans_y, trans_x, trans_roots = [], [], []
    reference = self.cov_f_sm[0]
    obs_xx = torch.zeros_like(reference)
    yy, xx, yx = (torch.zeros_like(reference) for _ in range(3))
    obs_mass = trans_mass = 0.0
    dynamic = not static and bool(torch.count_nonzero(self.Gamma[0]))
    offset = len(self.f_star_sm) - self.N
    for i in range(first, stop):
        weight = (self._retained_weights[i] if resp is None
                  else float(resp[self.indexes[i]].item()))
        if weight <= 0:
            continue
        root = weight ** 0.5
        t = i + offset
        mean = self.f_star_sm[t].reshape(-1, 1)
        covariance = self.cov_f_sm[t]
        if getattr(self, 'observation_policy', None) is None:
            if getattr(self, 'direct_observation_offset', None) is not None:
                y = self.y_train[i].reshape(-1, 1) - self.direct_observation_offset
            else:
                y = self.project_observation_to_basis(
                    self.y_train[i], self.x_train[i], allow_warped=allow_warped)
            if y.shape[0] != self.C[-1].shape[0]:
                raise ValueError('Observation dimension differs from the LDS observation map')
            obs_y.append(root * y.to(reference))
            obs_x.append(root * mean)
            obs_roots.append(root)
            obs_xx = obs_xx + weight * covariance
            obs_mass += weight
        if (not dynamic or i == first
                or (_bouts.enabled(self) and _bouts.starts_bout(self.indexes, i))):
            continue
        # The RTS gain is computed from the filtered source covariance. The
        # smoothed destination covariance multiplies its transpose on the left.
        filtered = self.cov_f[t-1]
        A = self.A[min(i, len(self.A)-1)]
        Q = self.Gamma[min(i, len(self.Gamma)-1)]
        trans_y.append(root * mean)
        trans_x.append(root * self.f_star_sm[t-1].reshape(-1, 1))
        trans_roots.append(root)
        yy = yy + weight * covariance
        xx = xx + weight * self.cov_f_sm[t-1]
        yx = yx + weight * lag_covariance(A, Q, filtered, covariance, chol=self._chol_spd)
        trans_mass += weight
    trans = obs = None
    if trans_y:
        trans = (trans_mass, torch.cat(trans_y, 1), torch.cat(trans_x, 1), yy, xx, yx)
    if obs_y:
        y = torch.cat(obs_y, 1)
        # Observations are known, only the latent predictor has uncertainty.
        obs = (obs_mass, y, torch.cat(obs_x, 1), y.new_zeros((len(y), len(y))),
               obs_xx, y.new_zeros((len(y), len(reference))))
    return trans, obs, trans_roots, obs_roots


def bayesian_batch_params(self, resp, grid_samples=None, *,
                          deterministic_warp=False):
    """One responsibility-weighted MNIW update from the smoothed cluster path.

    The first included state has an observation but no LDS transition. A
    transition receives the responsibility of its destination observation.
    The distributions on entry are the original cluster priors, even when
    filtering was warm-started from a previous offline iteration. A fixed
    point warp is projected onto the LDS basis before pooling its observation
    statistic, like the existing inducing-basis approximation. Projection
    uncertainty is not part of this conjugate surrogate.
    """
    if _clock.enabled(self):
        return _clock.update_parameters(self,batch=True)
    if not self.indexes:
        return
    if not self.bayesian:
        raise ValueError('conjugate_batch requires Bayesian LDS parameters')
    if grid_samples is not None and not deterministic_warp:
        raise NotImplementedError('conjugate_batch does not support uncertain GP-flow input warps')
    if grid_samples is not None and any(len(samples) != 1 for samples in grid_samples):
        raise ValueError('conjugate_batch requires one deterministic input grid per beat')

    count = self.N
    limit = count if np.isinf(self.estimation_limit) else min(count, int(self.estimation_limit))
    if not limit:
        return
    # An explicit full-data call can follow sequential posterior updates.
    # Rebuild the priors on an isolated owner to avoid counting the path twice.
    refit = resp is None
    if refit:
        from copy import copy
        initial = copy(self)
        reinit_LDS(initial)
        prior_obs, prior_int = initial.observation_params, initial.internal_params
    else:
        prior_obs, prior_int = self.observation_params, self.internal_params
    trans, obs, transition_roots, obs_roots = _retained_statistics(
        self, 0, limit, resp=resp, allow_warped=deterministic_warp or refit)
    if obs is not None:
        observation_mass = obs[0]
    elif refit:
        observation_mass = sum(self._retained_weights[:limit])
    else:
        observation_mass = float(resp[self.indexes[:limit]].sum())
    if observation_mass <= 0:
        return

    def posterior(prior, statistics, roots, affine):
        if refit and not affine:
            return _lds_posterior(self, prior, *statistics, annealing=self.annealing)
        extra = {'intercept_weights': roots} if affine else {}
        return prior.posterior(*statistics, **extra)

    new_obs, new_int = prior_obs, prior_int
    if obs is not None:
        if isinstance(prior_obs, inv_wishart):
            _, observations, latent_observations, _, obs_cov, _ = obs
            C_fixed = prior_obs.get_C()
            residual = observations - C_fixed @ latent_observations
            scatter = residual @ residual.T + C_fixed @ obs_cov @ C_fixed.T
            new_n0 = prior_obs.n0 + observation_mass
            new_scale = ((prior_obs.n0 - 2) * prior_obs.scale + scatter) / (new_n0 - 2)
            new_obs = inv_wishart(new_n0, 0.5 * (new_scale + new_scale.T), C_fixed)
        else:
            new_obs = posterior(prior_obs, obs, obs_roots,
                                getattr(prior_obs, 'affine_intercept', False))
    if trans is not None and getattr(self, 'transition_policy', None) is None:
        new_int = posterior(prior_int, trans, transition_roots, getattr(self, 'constant_input', False))
    if refit:
        hold_lds_params(self)

    self.observation_params = new_obs
    self.internal_params = new_int
    A_new = new_int.get_mean()
    Gamma_new = _lds_scale(self, new_int, final=True) if trans is not None else self.Gamma[-1]
    C_new = new_obs.get_mean()
    Sigma_new = _lds_scale(self, new_obs, final=True)
    if self.annealing:
        mass = max(observation_mass, 1.0)
        if trans is not None:
            Gamma_new = Gamma_new + self.Gamma_def / (mass ** 2)
        if getattr(self, 'direct_observation_offset', None) is None:
            Sigma_new = Sigma_new + self.Sigma_def / (mass ** 2)
    if getattr(self, 'lds_pair_policies', None) is not None:
        if self.lds_pair_policies['transition'][1].mode == 'fixed':
            Gamma_new = self.Gamma_def
        if self.lds_pair_policies['observation'][1].mode == 'fixed':
            Sigma_new = self.Sigma_def
    self.A[-1], self.Gamma[-1] = A_new, Gamma_new
    _append_input(self, new_int, replace=True)
    self.C[-1], self.Sigma[-1] = C_new, Sigma_new
    if getattr(self, 'factor_analysis', False):
        from ..emissions._factor_analysis import refresh_factor_observation
        refresh_factor_observation(self)
    self.var[-1] = torch.atleast_2d(torch.sqrt(torch.diag(Gamma_new).clamp_min(0))).T
    self.y_var[-1] = torch.atleast_2d(torch.sqrt(torch.diag(Sigma_new).clamp_min(0))).T
    record_lds_parameter_score(self, replace_last=True)


def bayesian_new_params(self, h, model_type='dynamic', full_data=False, q=None, force=False,
                        snr=1.0, first_observation=False):
    """ Method to compute the variational Bayesian step for LDS parameters. Can deal with dynamic or static models.
        Can use full data batch n-step estimation or 1-step estimation.
        Online first_observation updates C/Sigma from one beat without an A/Gamma transition.
    """
    if not self.bayesian and not _clock.enabled(self):
        if h > 0 and snr > .5:
            return new_params(self, model_type=model_type, verbose=False)
        return hold_lds_params(self)
    if _clock.enabled(self):
        if snr<=.5:return
        if h>0:_clock.smooth(self)
        return _clock.update_parameters(self,h,full_data=full_data,
            first_observation=first_observation,force=force)
    if full_data and h > 0 and snr > .5:
        return bayesian_batch_params(self, None)
    if len(torch.nonzero(self.Gamma[-1]))< 1:
        model_type = 'static'
    first_observation_update = (first_observation and model_type == 'dynamic'
                                and self.N == 1 and not full_data)
    # A first observation, or the start of a jump-clock bout, has no A/Gamma transition.
    no_transition = first_observation_update or (
        model_type == 'dynamic' and _bouts.latest_starts_bout(self))
    if h > 0.0:
        if snr > 0.5:
            if (1 < self.N < self.estimation_limit
                    or force or first_observation_update):
                failure_stage = 'internal predictive covariance'
                try:
                    if model_type == 'dynamic' and not no_transition:
                        A, Gamma = self.A[-1], self.Gamma[-1]
                        samples_A = self.f_star_sm[-1]
                        samples_A_ = self.f_star_sm[-2]
                        cov = self.cov_f_sm[-1]
                        cov_ = self.cov_f_sm[-2]
                        if self.lds_update == 'legacy' and not getattr(self, 'constant_input', False):
                            # Preserve the historical mean-only update.
                            cov = torch.zeros_like(cov)
                            cov_ = torch.zeros_like(cov_)
                            cov_cross = torch.zeros_like(cov)
                        else:
                            # E[f_t f_t^T], E[f_{t-1} f_{t-1}^T], and
                            # E[f_t f_{t-1}^T] use the current smoothed pair.
                            # The RTS gain uses the filtered previous
                            # covariance, before the current beat was seen.
                            filtered_prev = self.cov_f[-2]
                            cov_cross = lag_covariance(
                                A, Gamma, filtered_prev, cov, chol=self._chol_spd)
                        N_k = h
                        if h < 1.0:
                            root_h = np.sqrt(h)
                            samples_A, samples_A_ = samples_A * root_h, samples_A_ * root_h
                            cov, cov_, cov_cross = cov * h, cov_ * h, cov_cross * h
                        failure_stage = 'internal MNIW posterior'
                        if getattr(self, 'transition_policy', None) is None:
                            new_int_dist = _lds_posterior(
                                self, self.internal_params, N_k, samples_A, samples_A_,
                                cov, cov_, cov_cross, annealing=self.annealing,
                            )
                            _require_spd_posterior(new_int_dist, 'internal')
                        else:
                            new_int_dist = self.transition_policy.posterior
                    elif model_type == 'dynamic':
                        # The beat has an observation but no state transition.
                        N_k = h
                        new_int_dist = self.internal_params
                    elif model_type == 'static':
                        N_k = h
                        new_int_dist = self.internal_params
                    else:
                        print("Only programmed static and dynamic models.")
                        new_int_dist = self.internal_params
                    if getattr(self, 'direct_observation_offset', None) is not None:
                        # A direct fixed decoder may be rectangular. Work in the
                        # waveform grid, centered by its calibration mean.
                        # Only latent-state uncertainty enters the noise
                        # posterior; the observed waveform is known.
                        samples_C = self.y_train[-1].reshape(-1, 1) - self.direct_observation_offset
                        samples_C_ = self.f_star_sm[-1]
                        cov_ = self.cov_f_sm[-1]
                        obs_dim = samples_C.shape[0]
                        latent_dim = samples_C_.shape[0]
                        cov = torch.zeros((obs_dim, obs_dim), device=cov_.device, dtype=cov_.dtype)
                        cov_cross = torch.zeros((obs_dim, latent_dim), device=cov_.device, dtype=cov_.dtype)
                    else:
                        sparse_observation = (self.inducing_points and
                                              not torch.equal(self.x_basis, self.x_train[-1]))
                        if sparse_observation:
                            samples_C = self.project_observation_to_basis(
                                self.y_train[-1], self.x_train[-1])
                            samples_C_ = self.f_star_sm[-1]
                            cov_ = self.cov_f_sm[-1]
                        elif torch.equal(self.x_basis, self.x_train[-1]):
                            samples_C = self.y_train[-1]
                            samples_C_ = self.f_star_sm[-1]
                            cov_ = self.cov_f_sm[-1]
                        else:
                            samples_C = self.y_train[-1]
                            samples_C_, cov_ = self.resample_latent_mean(self.x_train[-1])
                        if model_type == 'static' and not sparse_observation:
                            samples_C_, cov_ = self.resample_latent_mean(self.x_train[-1])
                        samples_C_ = self.cond_to_cuda(samples_C_)
                        if self.lds_update == 'legacy':
                            cov_ = torch.zeros_like(cov_)
                        # The observation is known, so only its latent input
                        # contributes posterior covariance to the MNIW update.
                        cov = torch.zeros_like(cov_)
                        cov_cross = torch.zeros_like(cov_)
                    failure_stage = 'observation projection'
                    if (getattr(self, 'direct_observation_offset', None) is not None or
                            torch.equal(self.x_basis, self.x_train[-1]) or
                            sparse_observation):
                        project_mat = None
                    else:
                        project_mat = self.reduce_noise_matrix(self.x_basis, self.x_train[-1])
                    if h < 1.0:
                        root_h = np.sqrt(h)
                        samples_C, samples_C_ = samples_C * root_h, samples_C_ * root_h
                        cov, cov_, cov_cross = cov * h, cov_ * h, cov_cross * h
                    failure_stage = 'observation MNIW posterior'
                    if getattr(self, 'observation_policy', None) is None:
                        new_obs_dist = _lds_posterior(
                            self, self.observation_params, N_k, samples_C, samples_C_,
                            cov, cov_, cov_cross, sse_matrix=project_mat,
                            annealing=self.annealing,
                        )
                        _require_spd_posterior(new_obs_dist, 'observation')
                    elif getattr(self.observation_policy, 'factor_analysis', False):
                        # The pooled policy publishes this cluster's [mu, C] marginal after
                        # every cluster has seen the beat (update_shared_observation).
                        new_obs_dist = self.observation_params
                    else:
                        new_obs_dist = self.observation_policy.posterior
                except torch.linalg.LinAlgError as exc:
                    failures = getattr(self, '_lds_update_failures', 0) + 1
                    self._lds_update_failures = failures
                    if self.verbose and (failures == 1 or failures & (failures - 1) == 0):
                        print(f"LDS update skipped at {failure_stage}: "
                              f"responsibility={h:.3g}, included={self.N}, "
                              f"failures={failures}; {exc}", flush=True)
                    new_int_dist = self.internal_params
                    new_obs_dist = self.observation_params
            else:
                new_int_dist = self.internal_params
                new_obs_dist = self.observation_params
            self.internal_params = new_int_dist
            self.observation_params = new_obs_dist
            if getattr(self, 'factor_analysis', False):
                from ..emissions._factor_analysis import refresh_factor_observation
                refresh_factor_observation(self)
            if 1 < self.N or first_observation_update:
                Gamma_ = (self.Gamma[-1] if no_transition else
                          _lds_scale(self, new_int_dist, final=full_data))
                Sigma_ = _lds_scale(self, new_obs_dist, final=full_data)
            else:
                Gamma_ = self.Gamma[-1]
                Sigma_ = self.Sigma[-1]
            if self.annealing:
                if model_type == 'static':
                    factor_S = self.Sigma[0] / (self.N ** 2)
                    factor_G = self.Gamma[0]
                else:
                    factor_G = (torch.zeros_like(self.Gamma[0]) if no_transition
                                else self.Gamma[0] / (self.N ** 2))
                    factor_S = self.Sigma[0] / (self.N ** 2)
                Gamma_ = Gamma_ + factor_G
                if getattr(self, 'direct_observation_offset', None) is None:
                    Sigma_ = Sigma_ + factor_S
            if getattr(self, 'lds_pair_policies', None) is not None:
                if self.lds_pair_policies['transition'][1].mode == 'fixed':
                    Gamma_ = self.Gamma_def
                if self.lds_pair_policies['observation'][1].mode == 'fixed':
                    Sigma_ = self.Sigma_def
            if self.N < self.estimation_limit or full_data or first_observation_update:
                self.A.append(new_int_dist.get_mean())
                _append_input(self, new_int_dist)
                self.Gamma.append(Gamma_)
                if model_type == 'static':
                    self.C.append(new_obs_dist.get_mean())
                else:
                    self.C.append(new_obs_dist.get_mean())
                self.Sigma.append(Sigma_)
                self.var.append(torch.atleast_2d(torch.sqrt(torch.diag(Gamma_))).T)
                self.y_var.append(torch.atleast_2d(torch.sqrt(torch.diag(Sigma_))).T)
                record_lds_parameter_score(self)
        else:
            new_int_dist = self.internal_params
            new_obs_dist = self.observation_params
            Gamma_ = _lds_scale(self, new_int_dist, final=full_data)
            Sigma_ = _lds_scale(self, new_obs_dist, final=full_data)
            self.A.append(new_int_dist.get_mean())
            _append_input(self, new_int_dist)
            self.Gamma.append(Gamma_)
            if model_type == 'static' and getattr(self, 'observation_policy', None) is None:
                self.C.append(new_obs_dist.get_C())
            else:
                self.C.append(new_obs_dist.get_mean())
            self.Sigma.append(Sigma_)
            self.var.append(torch.atleast_2d(torch.sqrt(torch.diag(Gamma_))).T)
            self.y_var.append(torch.atleast_2d(torch.sqrt(torch.diag(Sigma_))).T)
            record_lds_parameter_score(self)


def refresh_affine_trajectory(emission):
    """Repeat only the offline E-step after changing a shared affine basis.

    Replay exactly the retained measurements, including their original weights
    and tick indices. Never reapply the observations to a parameter posterior.
    """
    if _shared_state.enabled(emission):
        return  # one path spans all clusters; its owner smooths it after this update
    physical = _clock.enabled(emission)
    if physical:
        state = _clock.trajectory(emission)
        weights = [state.observations[t][2] for t in emission.indexes]
        last_tick = len(state.means) - 1
        parameter_tick = state.parameter_tick
    else:
        weights = emission._retained_weights
    retained = zip(emission.indexes, emission.x_train, emission.y_train, weights, strict=True)
    names = ('A', 'Gamma', 'var', 'y_var') + (('b',) if emission.constant_input else ())
    for name in names:
        setattr(emission, name, [getattr(emission, name)[-1]])
    emission.reinit_GP()
    from ..emissions._fixed_observation import _affine_conditioning_pass
    # The replay holds Sigma fixed, as the offline E-step it repeats does.
    with _affine_conditioning_pass(emission):
        for index, grid, observation, weight in retained:
            emission.include_weighted_sample(index, grid, grid, observation, weight)
            hold_lds_params(emission)
    if physical:
        state = _clock.advance(emission, last_tick)
        state.parameter_tick = parameter_tick
        emission._clock_target_index = last_tick
    emission.backwards()
