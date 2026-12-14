"""Streaming schedules with shared observation preparation and state commits."""

import numpy as np
import torch
from ..alignment import _components as _alignment
from ..dynamics import _bouts
from ..model._clusters import copy_emission
from ._assignments import append_hard, force_last, from_labels, hard_pairs


def _flow_grid(self, candidate, original):
    if getattr(self.alignment, 'uses_candidate_input_warp', False):
        return self.alignment.grid_for_candidate(self, int(candidate), original)
    return original


def _flow_score(self, candidate, output, gp, observation, fallback):
    if getattr(self.alignment, 'uses_candidate_input_warp', False):
        return self.alignment.proposal_score(
            self, int(candidate), output, gp, observation, fallback)
    return fallback


def _flow_observation(self, observation, output):
    value = torch.as_tensor(observation)
    if value.ndim == 2 and value.shape[1] == self.n_outputs and output is not None:
        return value[:, [output]]
    return observation


def _include_with_alignment(self, gp, index, candidate, original, observation, h,
                            output=None):
    if getattr(self.alignment, 'uses_candidate_input_warp', False):
        samples = self.alignment.samples_for_candidate(self, int(candidate))
        if samples is not None:
            gp.deterministic_input_warp = not getattr(
                self.alignment, 'uses_posterior_flow', False)
            observation = _flow_observation(self, observation, output)
            return gp.include_weighted_sample_flow(
                index, original, samples, observation, h)
    grid = _flow_grid(self, candidate, original)
    return gp.include_weighted_sample(index, grid, grid, _flow_observation(self, observation, output), h)


def _force_soft_step(resp, resp_pair, state):
    """Condition the final state and pair marginal on an explicit assignment."""
    force_last(resp, resp_pair, state)


def _report_assignment(self, sample_index, model, birth):
    if not self.progress:
        return
    suffix = ' (new cluster)' if birth else ''
    print(f"Sample {sample_index + 1}: cluster {model + 1}{suffix}", flush=True)


def _refresh_shared_point_scores(self, q, weights, reorder, observations, sample_index,
                                 warp_scores=None):
    """Score the committed beat under the newly pooled observation posterior."""
    if self.observation_scope != 'shared':
        return
    for output, models in enumerate(self.gpmodels):
        for cluster, emission in enumerate(models):
            if cluster >= len(weights) or weights[cluster] <= 0:
                continue
            if not emission.indexes or emission.indexes[-1] != sample_index:
                continue
            candidate = reorder[cluster]
            observation = observations[candidate][-1]
            grid = _flow_grid(self, candidate, self.x_train[-1])
            score = emission.log_sq_error(
                grid, _flow_observation(self, observation, output), i=-1,
                first=emission.N == 1 or _bouts.latest_starts_bout(emission))
            if warp_scores is not None:
                score = score + _warp_score(warp_scores, candidate, output)
            q[-1, cluster, output] = _flow_score(
                self, candidate, output, emission, observation, score)


def _online_objective(self, resp, resp_pair, q, q_lat, gpmodels, models, **kwargs):
    """Expose terms already calculated by the objective only for verbose runs."""
    result = self.compute_q_elbo(
        resp, resp_pair, q, q_lat, gpmodels, models,
        verb=False, return_components=self.verbose, **kwargs)
    return result if self.verbose else (*result, None)


def _report_online_objective(self, sample_index, label, q, elbo, components,
                             baseline=None, candidate=None):
    if not self.verbose:
        return
    total = float((q + elbo).item())
    experimental = self.birth_lds_kl_per_dimension
    score_label = 'birth_score' if experimental else 'ELBO'
    delta = '' if baseline is None else f", delta_{score_label}={total - float(baseline):+.6g}"
    warp = getattr(self, '_flow_online_posteriors', {}).get(candidate)
    warp_term = '' if warp is None else f", warp_ELBO_term={-float(warp.kl.item()):.6g}"
    raw_lds = (f", LDS_raw={float(components['lds_raw'].item()):.6g}"
               if experimental else '')
    print(f"Sample {sample_index + 1}: {label}: {score_label}={total:.6g}{delta}, "
          f"emission={float(components['emission'].item()):.6g}, "
          f"latent={float(components['latent'].item()):.6g}, "
          f"HDP={float(components['hdp'].item()):.6g}, "
          f"LDS={float(components['lds'].item()):.6g}{raw_lds}, "
          f"chain_entropy={float(components['chain_entropy'].item()):.6g}{warp_term}", flush=True)


def _last_state(gp, index):
    """State that predicts a new observation: the last one, or the prior at a jump-clock bout."""
    return 0 if _bouts.resets(gp, index) else -1


def _warp_score(scores, candidate, output):
    return scores[candidate, output] if scores.ndim == 2 else scores[candidate]


def _update_ml_component(self, gp, weight, cluster, batch):
    gp.new_params_weighted(
        weight, batch=batch, min_samples=self.min_samples, max_samples=self.max_samples,
        div_samples=self.div_samples, verbose=False, model_type=self.model_type[cluster],
        check_var=self.check_var)


def _birth_component(self, t, template, output, observation, scores):
    """Initialize and score a candidate with the same first-observation policy."""
    candidate = self.M
    gp = copy_emission(self, self.gpmodels[output][template],
                       reset_trajectory=True, for_birth=True)
    grid = _flow_grid(self, candidate, self.x_train[-1])
    y = _flow_observation(self, observation, output)
    update_first = self.bayesian_params and self.model_type_def == 'dynamic'
    if not update_first:
        point = self.estimate_new(t, gp, grid, y, h=1.0)
    _include_with_alignment(self, gp, t, candidate, self.x_train[-1], observation, 1.0, output)
    if update_first:
        gp.bayesian_new_params(1.0, model_type=self.model_type_def, first_observation=True)
        point = gp.log_sq_error(grid, y, i=-1, first=True)
    score = _flow_score(self, candidate, output, gp, observation, point)
    return gp, score + _warp_score(scores, -1, output)


def _classify(self, grid, observation, warp):
    """Score one hypothetical append without advancing the live model."""
    from copy import deepcopy
    if not self.T:
        raise ValueError('Classification requires a fitted model')
    work = deepcopy(self)
    grid = work.cond_cuda(work.cond_to_torch(grid))
    observation = work.cond_cuda(work.cond_to_torch(observation))
    work.x_train.append(grid)
    histories, scores = _alignment.configured(work).prepare_online(
        work, grid, observation, work.T, work.M, [[] for _ in range(work.M)],
        np.zeros(work.M + 1), warp, None, fast=False)
    prefix = work.q[-1][:, :work.M]
    point = prefix.new_empty((1, work.M, work.n_outputs))
    for ld, models in enumerate(work.gpmodels):
        for k, gp in enumerate(models):
            point[0, k, ld] = gp.log_sq_error(
                _flow_grid(work, k, grid), _flow_observation(work, histories[k][-1], ld),
                i=_last_state(gp, work.T)
            ) + _warp_score(scores, k, ld)
    work.snr_norm = torch.cat((work.snr_norm, point.new_ones((1, work.n_outputs))))
    resp, _, _, _ = work.variational_local_terms(torch.cat((prefix, point)))
    return prefix, resp[-1].detach().cpu().numpy(), scores[:work.M]


def _begin_step(self, x_train, y, warp, force_model, minibatch, *, fast):
    t, k = self.T, self.M
    if (self.reduce_outputs and not hasattr(self, 'selected_outputs')
            and round(self.n_outputs * self.reduce_outputs_ratio) < self.n_outputs):
        raise ValueError('Online output reduction requires an initial fit batch')
    if force_model is not None and (not 0 <= force_model <= k or
            (self.max_models is not None and force_model >= self.max_models)):
        raise ValueError('Forced cluster must be active or an allowed next birth')
    _prepare_sampling_clock(self, t)
    self.T += 1
    self.snr_norm = torch.ones(self.T, self.n_outputs, device=self.device, dtype=torch.float64)
    y = self.cond_cuda(self.cond_to_torch(y))
    grid = self.cond_cuda(self.cond_to_torch(x_train))
    if minibatch == 0 and self.batch is not None:
        minibatch = self.batch
    if minibatch >= t:
        minibatch = 0
    if fast:
        if t:
            self._ensure_fast_cache_online()
        else:
            self._init_resp_cache_cold_start()

    self.y.append(y)
    self.x_train.append(grid)
    # Alignment reads the owner history. Each candidate only needs this tick.
    observations, scores = _alignment.configured(self).prepare_online(
        self, grid, y, t, k, [[] for _ in range(k)], np.zeros(k + 1),
        warp, force_model, fast=fast)
    observations.append([y])  # the birth slot, including GP-flow candidate K
    return grid, observations, scores, minibatch or None


def _commit_step(self, resp, pairs, q, latent, observations, scores, order,
                 minibatch, warp, birth, *, fast):
    """Update each channel once in the accepted order and save one prefix."""
    t, k = self.T - 1, self.M
    self.trans_A = self.hdp.commit_online(resp, pairs)
    weights = resp[-1, :k].detach().cpu().numpy()
    model = self.actual_state = int(np.argmax(weights))
    grid = self.x_train[-1]
    sources = order[:k].tolist()
    for ld, models in enumerate(self.gpmodels):
        for m, gp in enumerate(models):
            h = float(weights[m])
            source = sources[m]
            observation = observations[source][-1]
            basis = _include_with_alignment(self, gp, t, source, grid, observation, h, ld)
            self.x_basis[m] = self.cond_cuda(self.cond_to_torch(basis.detach()))
            if self.bayesian_params:
                gp.bayesian_new_params(h, model_type=self.model_type[m], first_observation=True)
            else:
                _update_ml_component(self, gp, h, m, minibatch)
            first = (self.bayesian_params and self.model_type[m] == 'dynamic'
                     and (gp.N == 1 or _bouts.latest_starts_bout(gp)))
            if h > 0 and (not self.hard_assignments or first):
                point = gp.log_sq_error(_flow_grid(self, source, grid),
                                         _flow_observation(self, observation, ld), i=-1, first=first)
                q[-1, m, ld] = _flow_score(self, source, ld, gp, observation, point) + _warp_score(scores, source, ld)
                if self.model_type[m] == 'dynamic':
                    self._update_q_lat_tail(gp, latent[:, m, ld], [t], h_ini=1.0)

    observed = observations[sources[model]][-1].reshape(1, -1, self.n_outputs)
    self.y_train = torch.cat((self.y_train, observed)) if self.y_train.numel() else observed
    self.update_shared_observation(weights, online=True)
    _refresh_shared_point_scores(self, q, weights, sources, observations, t, scores)
    self.resp_assigned.append(resp[:, :k].argmax(dim=1))
    self.q.append(q.detach())
    if self.online_history_limit is not None:
        del self.resp_assigned[:-self.online_history_limit]
        del self.q[:-self.online_history_limit]
    if fast:
        self.q_last = q[:, :k].detach()
        self.q_lat_last = latent[:, :k].detach()
        self.resp_last = resp[:, :k].detach()
        self.respPair_last = pairs[:, :k, :k].detach()
        self._hard_pair_cache_consistent = self.hard_assignments

    if t == 0 and self.verbose:
        initial = _online_objective(
            self, resp[:, :k], pairs[:, :k, :k], self.weight_mean(q[:, :k]),
            self.weight_mean(latent[:, :k]), self.gpmodels, k,
            snr='saved', post=False, one_sample=True)
        _report_online_objective(self, t, 'initial assignment', *initial)
    for ld in range(self.n_outputs):
        _alignment.configured(self).update_selected(self, ld, model, grid, warp)
    _report_assignment(self, t, model, birth)


def update(self, x_train, y, warp=False, force_model=None, minibatch=0, classify=False):
    """
    Include the sample received and restimate all the parameters of the
    full model, including the state-space and the GPS.
    Parameters
    ----------
    y : array sample of shape (s_samples)

    Returns
    -------
    self : returns an instance of self.
    """
    if classify:
        return _classify(self, x_train, y, warp)
    t, M = self.T, self.M
    x_train, y_mod, liks, minibatch = _begin_step(
        self, x_train, y, warp, force_model, minibatch, fast=False)
    q_aux = x_train.new_full((self.T, self.M + 1, self.n_outputs), -np.inf)
    q_lat = torch.zeros_like(q_aux)
    if t > 0:
        q_aux[:-1, :M] = self.q[-1][:, :M]
    grids = torch.stack(self.x_train)
    for ld in range(self.n_outputs):
        for m, gp in enumerate(self.gpmodels[ld]):
            q_lat[:, m, ld] = gp.compute_q_lat_all(grids, h_ini=1.0)
            if getattr(self.alignment, 'uses_candidate_input_warp', False) and m in self._flow_online_scores:
                q_aux[-1, m, ld] = self._flow_online_scores[m][ld]
            elif t > 0 and not self.hard_assignments:
                proposal_grid = _flow_grid(self, m, self.x_train[-1])
                q_aux[-1, m, ld] = self.estimate_new(
                    t, gp, proposal_grid, _flow_observation(self, y_mod[m][-1], ld), h=1.0) + _warp_score(liks, m, ld)
            else:
                q_aux[-1, m, ld] = gp.log_sq_error(self.x_train[-1], _flow_observation(self, y_mod[m][-1], ld),
                                                   i=_last_state(gp, t)) + _warp_score(liks, m, ld)
            if t > 0 and not self.hard_assignments and self.model_type[m] == 'dynamic':
                latent_gp = self.gpmodel_deepcopy(gp)
                _include_with_alignment(self, latent_gp, t, m, self.x_train[-1],
                                        y_mod[m][-1], 1.0, ld)
                latent_gp.backwards_pair(1.0)
                q_lat[:, m, ld] = self._update_q_lat_tail(
                    latent_gp, q_lat[:, m, ld], [t], h_ini=1.0)
            #q_aux[[-1], m, ld] = self.estimate_new(t, gp, self.x_train[-1], y_mod[m][-1], h=1.0)
    if t > 0:
        resp, resp_log, respPair, respPair_log = self.variational_local_terms(q_aux, self.transTheta,
                                                                              self.startTheta)
        q_all, elbo, baseline_parts = _online_objective(
            self, resp[:-1, :-1], respPair[:-1, :-1, :-1],
            self.weight_mean(q_aux)[:-1, :-1],
            self.weight_mean(q_lat)[:-1, :-1], self.gpmodels, self.M,
            snr='saved', post=False, one_sample=True)
    if t > 0:
        # Define order
        q_ord = torch.argsort(self.weight_mean(q_aux)[-1, :-1], descending=True)
        m = q_ord[-1].item()
        if getattr(self.alignment, 'uses_candidate_input_warp', False) and warp:
            self.alignment.prepare_birth(self, m, self.x_train[-1], y_mod[-1][-1])
        # m = q_ord[0].item()
        q_prev = torch.clone(q_aux)
        q_lat_prev = torch.clone(q_lat)
        for ld in range(self.n_outputs):
            prov_gp, q_prev[-1, -1, ld] = _birth_component(
                self, t, m, ld, y_mod[-1][-1], liks)
            self.gpmodels[ld].append(prov_gp)
            # self.M = M + 1
            q_lat_prev[:, -1, ld] = prov_gp.compute_q_lat_all(grids, h_ini=1.0)
        resp_prev, resp_prev_log, respPair_prev, respPair_prev_log = self.variational_local_terms(q_prev,
                                                                                                  self.transTheta,
                                                                                                  self.startTheta)
        q_prev_post, elbo_prev_post, birth_parts = _online_objective(
            self, resp_prev, respPair_prev, self.weight_mean(q_prev),
            self.weight_mean(q_lat_prev), self.gpmodels, self.M,
            snr='saved', one_sample=True, post=True)
        if self.verbose:
            baseline_total = q_all + elbo
            _report_online_objective(self, t, 'baseline before sample',
                                     q_all, elbo, baseline_parts)
            _report_online_objective(self, t, 'birth proposal',
                                     q_prev_post, elbo_prev_post, birth_parts,
                                     baseline_total, candidate=M)
        elbo_prev_post = elbo_prev_post - elbo  # / np.log(self.T + 1)
        q_prev_post = q_prev_post - q_all
        for ld in range(self.n_outputs):
            self.gpmodels[ld].pop()
            self.M = M
        birth_gate = (bool(torch.argmax(resp_prev[-1]).item() == M)
                      if not self.hard_assignments else
                      bool(torch.argmax(self.weight_mean(q_prev)[-1]) == self.M))
        if self.verbose:
            print(f"Sample {t + 1}: birth emission gate="
                  f"{'passed' if birth_gate else 'failed'}; "
                  f"candidate comparisons={'active' if birth_gate else 'diagnostic only'}.",
                  flush=True)
        if birth_gate or self.verbose:
            q_post = torch.clone(q_aux)
            q_lat_post = torch.clone(q_lat)
            q_chos, q_lat_chos = q_prev, q_lat_prev
            resp, resplog, respPair, respPairlog = resp_prev, resp_prev_log, respPair_prev, respPair_prev_log
            absorb_chosen = False
            for m in q_ord:
                if absorb_chosen or not birth_gate:
                    q_post = torch.clone(q_aux)
                    q_lat_post = torch.clone(q_lat)
                saved_gps = [self.gpmodels[ld][m] for ld in range(self.n_outputs)]
                for ld in range(self.n_outputs):
                    post_gp = self.gpmodel_deepcopy(self.gpmodels[ld][m])
                    proposal_grid = _flow_grid(self, m, self.x_train[-1])
                    point_score = self.estimate_new(t, post_gp, proposal_grid,
                                                    _flow_observation(self, y_mod[m][-1], ld), h=1.0) + _warp_score(liks, m, ld)
                    q_post[[-1], m, ld] = _flow_score(self, m, ld, post_gp,
                                                       y_mod[m][-1], point_score)
                    _include_with_alignment(self, post_gp, t, m,
                                            self.x_train[-1], y_mod[m][-1], 1.0, ld)
                    self.gpmodels[ld][m] = post_gp
                    post_gp.backwards_pair(1.0)
                    if self.bayesian_params and self.hard_assignments:
                        post_gp.bayesian_new_params(1.0, first_observation=True)
                    elif self.hard_assignments:
                        _update_ml_component(self, post_gp, 1.0, m, minibatch)
                    q_lat_post[:, m, ld] = post_gp.compute_q_lat_all(grids,
                                                                     h_ini=1.0)
                    # q_post[[-1], m, ld] = self.estimate_new(t, post_gp, self.x_train[-1], y_mod[m][-1], h=1.0)
                resp_post, resp_post_log, respPair_post, respPair_post_log = self.variational_local_terms(q_post,
                                                                                                          self.transTheta,
                                                                                                          self.startTheta)
                q_bas_post, elbo_bas_post, absorb_parts = _online_objective(
                    self, resp_post[:, :-1], respPair_post[:, :-1, :-1],
                    self.weight_mean(q_post)[:, :-1],
                    self.weight_mean(q_lat_post)[:, :-1],
                    self.gpmodels, self.M, snr='saved', post=False,
                    one_sample=True)
                if self.verbose:
                    _report_online_objective(
                        self, t, f'absorb into cluster {int(m) + 1}',
                        q_bas_post, elbo_bas_post, absorb_parts,
                        baseline_total, candidate=int(m))
                elbo_bas_post = elbo_bas_post - elbo  # / np.log(self.T + 1)
                q_bas_post = q_bas_post - q_all

                if birth_gate and not absorb_chosen and q_bas_post + elbo_bas_post > q_prev_post + elbo_prev_post:
                    resp, resplog, respPair, respPairlog = self.variational_local_terms(q_post, self.transTheta,
                                                                                        self.startTheta)
                    q_chos = torch.clone(q_post)
                    q_lat_chos = torch.clone(q_lat_post)
                    absorb_chosen = True
                for ld in range(self.n_outputs):
                    self.gpmodels[ld][m] = saved_gps[ld]
                if absorb_chosen and not self.verbose:
                    break
            if not birth_gate:
                q_chos, q_lat_chos = q_aux, q_lat
                resp, resplog, respPair, respPairlog = self.variational_local_terms(
                    q_aux, self.transTheta, self.startTheta)
        else:
            q_chos = q_aux
            q_lat_chos = q_lat
            resp, resplog, respPair, respPairlog = self.variational_local_terms(q_chos, self.transTheta,
                                                                                self.startTheta)
    else:
        if self.verbose:
            print(f"Sample {t + 1}: initial cluster; birth and absorb ELBO "
                  "comparisons need a previous sample.", flush=True)
        q_chos = q_aux
        q_lat_chos = q_lat
        resp, resplog, respPair, respPairlog = self.variational_local_terms(q_aux, self.transTheta, self.startTheta)

    resp_mod = self.cond_to_numpy(self.cond_cpu(resp[-1]))
    resp_modlog = self.cond_to_numpy(self.cond_cpu(resplog[-1]))
    model = np.argmax(resp_mod)
    if self.max_models is not None and model >= self.max_models:
        force_model = np.argmax(resp_modlog[:-1])
        model = force_model

    # When converged apply all transformations to real models.
    if force_model is not None:
        if self.verbose:
            print(f"Sample {t + 1}: assignment overridden by forced cluster "
                  f"{int(force_model) + 1}.", flush=True)
        resp_mod[:] = 0.0
        resp_mod[force_model] = 1.0
        model = np.argmax(resp_mod)
        force_last(resp, respPair, model)
        # resp = self.normalize_log(resp_mod)

    birth = model == self.M
    if birth:
        self.M = self.M + 1
        M = self.M
        for ld in range(self.n_outputs):
            fitted_kernel = (self.gpmodels[ld][m].gp.kernel
                             if not self.hard_assignments and self.gpmodels[ld][m].fitted
                             else None)
            self.gpmodels[ld].append(self.create_gp_default(fitted_kernel=fitted_kernel))
            self.wp_sys[ld].append(self.create_wp_sys_default())
        if getattr(self.alignment, 'uses_candidate_input_warp', False) and warp:
            self.alignment.bind_birth(self, M - 1)
        self.x_basis.append(self.x_basis_ini)
    if force_model is None or birth:
        resp, respPair, q_chos, q_lat_chos, reorder = self.reorder(resp, respPair, q_chos, q_lat_chos)
    else:
        reorder = torch.arange(M, device=resp.device)
    if force_model is not None:
        model = int(resp[-1].argmax())
        q_chos[-1, model] = torch.max(q_chos[-1])
        q_lat_chos[-1, model] = torch.max(q_lat_chos[-1])
    _commit_step(self, resp, respPair, q_chos, q_lat_chos, y_mod, liks,
                 reorder, minibatch, warp, birth, fast=False)


def _init_resp_cache_cold_start(self, init_state: int = 0):
    T = self.T
    M = self.M
    device = self.device

    resp = self.cond_cuda(torch.zeros((T, M), device=device, dtype=torch.float64))
    resp[0, init_state] = 1.0

    respPair = hard_pairs(resp)

    self.resp_last = resp
    self.respPair_last = respPair
    self._hard_pair_cache_consistent = True


def _ensure_fast_cache_online(self):
    """
    Ensure q_last, q_lat_last, resp_last, respPair_last exist for the ONLINE scheme.
    - q_last: last stored q (T,M,n_outputs)
    - q_lat_last: cached latent error (T,M,n_outputs). If missing, computed ONCE.
    - resp_last/respPair_last: cached hard responsibilities (T,M) and pairs (T,M,M).
    """
    device = self.device

    # q_last
    if not hasattr(self, "q_last") or self.q_last is None:
        if len(self.q) > 0:
            q0 = self.q[-1]
            self.q_last = q0[:, :self.M, :].detach()
        else:
            self.q_last = (torch.zeros((self.T, self.M, self.n_outputs), device=device) - np.inf)

    # resp_last / respPair_last (rebuild from stored hard labels if needed)
    if not hasattr(self, "resp_last") or self.resp_last is None:
        if len(self.resp_assigned) > 0:
            labels = self.resp_assigned[-1].detach().to(device)
            T = labels.shape[0]
            resp, respPair = from_labels(labels, self.M,
                                        torch.empty(0, device=device, dtype=torch.float64))
            self.resp_last = resp
            self.respPair_last = respPair
        else:
            self.resp_last = torch.zeros((self.T, self.M), device=device, dtype=torch.float64)
            self.respPair_last = torch.zeros((self.T, self.M, self.M), device=device, dtype=torch.float64)
            if self.T > 0:
                self.resp_last[0, 0] = 1.0

    if self.hard_assignments and not getattr(self, '_hard_pair_cache_consistent', False):
        # Heal hard caches loaded from versions that stored independently
        # hardened pairs. Normal appends keep the prefix coherent thereafter.
        self.respPair_last = hard_pairs(self.resp_last)
        self._hard_pair_cache_consistent = True

    # q_lat_last (if missing: one-time fill; afterwards we only patch tail indices)
    if not hasattr(self, "q_lat_last") or self.q_lat_last is None:
        x_tr = torch.stack(self.x_train)
        q_lat = torch.zeros((self.T, self.M, self.n_outputs), device=device, dtype=torch.float64)
        for ld in range(self.n_outputs):
            for m, gp in enumerate(self.gpmodels[ld]):
                q_lat[:, m, ld] = gp.compute_q_lat_all(x_tr, h_ini=1.0)
        self.q_lat_last = q_lat


def _update_q_lat_tail(self, gp, q_lat_col, update_idxs, h_ini=1.0):
    """
    Patch q_lat ONLY at a few time indices (tail), using gp.log_lat_error.
    This is the fast replacement for gp.compute_q_lat_all over the whole dataset.
    """
    for t_idx in update_idxs:
        if t_idx in gp.indexes:
            j = gp.indexes.index(t_idx)
            score = gp.log_lat_error(j, h_ini)
            if not torch.isfinite(torch.as_tensor(score)).all():
                raise FloatingPointError(f'Non-finite latent score at observation {t_idx}')
            q_lat_col[t_idx] = score
    return q_lat_col


def _append_hard_step(self, resp_prev, respPair_prev, new_state, K):
    """
    Build (T+1,K) resp and (T+1,K,K) respPair by reusing previous tensors and
    appending the last hard state + last transition.
    """
    return append_hard(resp_prev, respPair_prev, new_state, K)


def _previous_fast_score(self, t):
    base_q, base_elbo, base_parts = _online_objective(
        self, self.resp_last, self.respPair_last,
        self.weight_mean(self.q_last, self.snr_norm[:-1, np.newaxis]),
        self.weight_mean(self.q_lat_last, self.snr_norm[:-1, np.newaxis]),
        self.gpmodels, self.M,
        snr='saved', post=False, one_sample=True
    )
    _report_online_objective(self, t, 'baseline before sample',
                             base_q, base_elbo, base_parts)
    return (base_q + base_elbo).detach()


def update_fast(self, x_train, y, warp=False, force_model=None, minibatch=0, classify=False):
    """
    Fast online include that STILL compares:
      - birth new cluster  vs  absorb into existing clusters
    using estimate_new + ELBO (like update), but without recomputing
    q / q_lat / forward-backward over all past samples.

    Key approximation (as you requested):
      - past resp/respPair are reused; only last step is appended (hard).
      - q_lat is patched only at tail indices (t and maybe t-1).
    """
    if classify:
        return _classify(self, x_train, y, warp)
    t, M = self.T, self.M
    x_train, y_mod, liks, minibatch = _begin_step(
        self, x_train, y, warp, force_model, minibatch, fast=True)
    q_aux = torch.zeros(self.T, M + 1, self.n_outputs, device=self.device) - np.inf
    q_lat = torch.zeros(self.T, M + 1, self.n_outputs, device=self.device, dtype=torch.float64)
    prov_gps = None

    if t > 0:
        q_aux[:-1, :self.q_last.shape[1], :] = self.q_last
        q_lat[:-1, :self.q_lat_last.shape[1], :] = self.q_lat_last

    for ld in range(self.n_outputs):
        for m, gp in enumerate(self.gpmodels[ld]):
            if getattr(self.alignment, 'uses_candidate_input_warp', False) and m in self._flow_online_scores:
                q_aux[-1, m, ld] = self._flow_online_scores[m][ld]
            elif t > 0:
                proposal_grid = _flow_grid(self, m, self.x_train[-1])
                q_aux[-1, m, ld] = self.estimate_new(
                    t, gp, proposal_grid,
                    _flow_observation(self, y_mod[m][-1], ld), h=1.0)
            else:
                q_aux[-1, m, ld] = gp.log_sq_error(
                    self.x_train[-1], _flow_observation(self, y_mod[m][-1], ld),
                    i=_last_state(gp, t)
                )
            if t > 0 and not self.hard_assignments and self.model_type[m] == 'dynamic':
                latent_gp = self.gpmodel_deepcopy(gp)
                _include_with_alignment(self, latent_gp, t, m, self.x_train[-1],
                                        y_mod[m][-1], 1.0, ld)
                latent_gp.backwards_pair(1.0)
                q_lat[:, m, ld] = self._update_q_lat_tail(
                    latent_gp, q_lat[:, m, ld], [t], h_ini=1.0)

    if t and warp and not getattr(self.alignment, 'uses_candidate_input_warp', False):
        q_aux[-1, :M] += torch.as_tensor(liks[:M], device=q_aux.device).reshape(M, -1)

    # --- SPECIAL CASE: first sample (t == 0) ---
    if t == 0:
        if self.verbose:
            print("Sample 1: initial cluster; birth and absorb ELBO "
                  "comparisons need a previous sample.", flush=True)
        init_state = 0 if (force_model is None) else int(force_model)

        # The first step starts from its selected state.
        resp = torch.zeros((self.T, M + 1), device=self.device, dtype=torch.float64)
        resp[0, init_state] = 1.0

        respPair = hard_pairs(resp)

        q_chos, q_lat_chos = q_aux, q_lat

    else:
        # Most hard steps fail the birth gate. Compute the previous score
        # only for diagnostics or an actual comparison.
        if self.verbose:
            base_total = _previous_fast_score(self, t)
        if self.verbose and force_model is not None:
            print(f"Sample {t + 1}: proposal comparisons skipped because "
                  f"cluster {int(force_model) + 1} was forced.", flush=True)

        # Default choice: no birth; rank clusters by the same hypothetical
        # posterior emission score used in the birth/absorb comparisons.
        q_chos, q_lat_chos = q_aux, q_lat
        if self.hard_assignments:
            m_best = int(torch.argmax(self.weight_mean(q_aux)[-1, :-1]).item())
            resp_h, respPair_h = self._append_hard_step(self.resp_last, self.respPair_last,
                                                        new_state=m_best, K=M)
            resp = torch.zeros((self.T, M + 1), device=self.device, dtype=torch.float64)
            resp[:, :M] = resp_h
            respPair = torch.zeros((self.T, M + 1, M + 1), device=self.device, dtype=torch.float64)
            respPair[:, :M, :M] = respPair_h
        else:
            resp, _, respPair, _ = self.variational_local_terms(
                q_aux, self.transTheta, self.startTheta)

    # Compare proposals only after the first sample.
    if t > 0 and force_model is None:
        # Order candidates by their hypothetical posterior emission scores.
        q_ord = torch.argsort(self.weight_mean(q_aux)[-1, :-1], descending=True)
        m_template = int(
            q_ord[-1].item())  # template for prov_gp (same as update)
        if getattr(self.alignment, 'uses_candidate_input_warp', False) and warp:
            self.alignment.prepare_birth(self, m_template, self.x_train[-1], y_mod[-1][-1])

        # ========== Birth candidate ==========
        q_prev = torch.clone(q_aux)
        q_lat_prev = torch.clone(q_lat)
        prov_gps = []
        for ld in range(self.n_outputs):
            prov_gp, q_prev[-1, -1, ld] = _birth_component(
                self, t, m_template, ld, y_mod[-1][-1], liks)
            # The newborn contributes its initial-state term only at t.
            if self.model_type_def == 'dynamic':
                q_lat_prev[:, -1, ld] = self._update_q_lat_tail(
                    prov_gp, q_lat_prev[:, -1, ld], [t], h_ini=1.0)

            prov_gps.append(prov_gp)

        # Gate (same intent as original): only compare absorb if birth is best by emission
        birth_gate = (not self.hard_assignments or
                      int(torch.argmax(self.weight_mean(q_prev)[-1]).item()) == M)
        if self.verbose:
            gate_label = ('disabled for soft assignments' if not self.hard_assignments
                          else 'passed' if birth_gate else 'failed')
            print(f"Sample {t + 1}: birth emission gate={gate_label}; "
                  f"candidate comparisons={'active' if birth_gate else 'diagnostic only'}.",
                  flush=True)
        if birth_gate or self.verbose:
            if not self.verbose:
                base_total = _previous_fast_score(self, t)
            # Birth marginal under the selected assignment policy.
            if self.hard_assignments:
                resp_birth, respPair_birth = self._append_hard_step(
                    self.resp_last, self.respPair_last, new_state=M, K=M + 1)
            else:
                resp_birth, _, respPair_birth, _ = self.variational_local_terms(
                    q_prev, self.transTheta, self.startTheta)
            gpmodels_birth = [[] for _ in range(self.n_outputs)]
            for ld in range(self.n_outputs):
                gpmodels_birth[ld] = list(self.gpmodels[ld]) + [prov_gps[ld]]

            q_b, elbo_b, birth_parts = _online_objective(
                self, resp_birth, respPair_birth,
                self.weight_mean(q_prev), self.weight_mean(q_lat_prev),
                gpmodels_birth, M + 1,
                snr='saved', post=True, one_sample=True
            )
            _report_online_objective(self, t, 'birth proposal', q_b, elbo_b,
                                     birth_parts, base_total, candidate=M)
            birth_map = self.hard_assignments or int(torch.argmax(resp_birth[-1]).item()) == M
            best_total = ((q_b + elbo_b).detach() - base_total if birth_map
                          else torch.full_like(base_total, -torch.inf))
            best_pack = (q_prev, q_lat_prev, resp_birth, respPair_birth)
            absorb_chosen = False

            # ========== Absorb candidates (ordered) ==========
            for m_cand in q_ord:
                m_cand = int(m_cand.item())
                q_post = torch.clone(q_aux)
                q_lat_post = torch.clone(q_lat)

                gpmodels_post = [[] for _ in range(self.n_outputs)]
                for ld in range(self.n_outputs):
                    gpmodels_post[ld] = list(self.gpmodels[ld])
                    post_gp = self.gpmodel_deepcopy(self.gpmodels[ld][m_cand])

                    # Preserve the legacy hard proposal score. Soft proposals
                    # already have a hypothetical score for every candidate.
                    if (self.hard_assignments or
                            getattr(self.alignment, 'uses_candidate_input_warp', False)):
                        proposal_grid = _flow_grid(self, m_cand, self.x_train[-1])
                        point_score = self.estimate_new(t, post_gp, proposal_grid,
                                                        _flow_observation(self, y_mod[m_cand][-1], ld), h=1.0)
                        q_post[-1, m_cand, ld] = _flow_score(self, m_cand, ld, post_gp,
                                                             y_mod[m_cand][-1], point_score) + _warp_score(liks, m_cand, ld)
                    _include_with_alignment(self, post_gp, t, m_cand,
                                            self.x_train[-1], y_mod[m_cand][-1], 1.0, ld)
                    post_gp.backwards_pair(1.0)  # tail-only smoothing
                    if self.hard_assignments and self.bayesian_params:
                        post_gp.bayesian_new_params(
                            1.0, model_type=self.model_type[m_cand], first_observation=True)
                    elif self.hard_assignments:
                        _update_ml_component(self, post_gp, 1.0, m_cand, minibatch)

                    # Patch q_lat only at tail indices (t and maybe t-1) instead of compute_q_lat_all
                    if self.model_type[m_cand] == 'dynamic':
                        upd = [t]
                        if (t - 1) >= 0:
                            upd.append(t - 1)
                        q_lat_post[:, m_cand, ld] = self._update_q_lat_tail(post_gp, q_lat_post[:, m_cand, ld], upd,
                                                                            h_ini=1.0)

                    gpmodels_post[ld][m_cand] = post_gp

                # Absorb marginal has no active birth column.
                if self.hard_assignments:
                    resp_abs, respPair_abs = self._append_hard_step(
                        self.resp_last, self.respPair_last, new_state=m_cand, K=M)
                else:
                    resp_abs_full, _, respPair_abs_full, _ = self.variational_local_terms(
                        q_post, self.transTheta, self.startTheta)
                    resp_abs = resp_abs_full[:, :M]
                    respPair_abs = respPair_abs_full[:, :M, :M]

                q_a, elbo_a, absorb_parts = _online_objective(
                    self, resp_abs, respPair_abs,
                    self.weight_mean(q_post)[:, :M],
                    self.weight_mean(q_lat_post)[:, :M],
                    gpmodels_post, M,
                    snr='saved', post=False, one_sample=True
                )
                _report_online_objective(
                    self, t, f'absorb into cluster {m_cand + 1}',
                    q_a, elbo_a, absorb_parts, base_total, candidate=m_cand)
                absorb_total = (q_a + elbo_a).detach() - base_total

                if birth_gate and not absorb_chosen and absorb_total > best_total:
                    best_total = absorb_total
                    absorb_chosen = True
                    # Expand absorb resp to M+1 columns for downstream compatibility
                    resp_full = torch.zeros((self.T, M + 1), device=self.device, dtype=torch.float64)
                    resp_full[:, :M] = resp_abs
                    respPair_full = torch.zeros((self.T, M + 1, M + 1), device=self.device, dtype=torch.float64)
                    respPair_full[:, :M, :M] = respPair_abs
                    best_pack = (q_post, q_lat_post, resp_full, respPair_full)
                    if not self.verbose:
                        break  # retain the existing first-improvement decision

            if birth_gate:
                q_chos, q_lat_chos, resp, respPair = best_pack

    # ---- Now continue like update: choose model, apply birth, update GPs, etc. ----
    resp_mod = self.cond_to_numpy(self.cond_cpu(resp[-1]))
    resp_modlog = np.log(np.maximum(resp_mod, 1e-12))

    model = int(np.argmax(resp_mod))
    if self.max_models is not None and model >= self.max_models:
        force_model = int(np.argmax(resp_modlog[:-1]))
        model = force_model

    if force_model is not None:
        if self.verbose:
            print(f"Sample {t + 1}: assignment overridden by forced cluster "
                  f"{int(force_model) + 1}.", flush=True)
        resp_mod[:] = 0.0
        resp_mod[force_model] = 1.0
        model = int(np.argmax(resp_mod))
        force_last(resp, respPair, model)

    birth = (model == self.M)
    if birth:
        self.M = self.M + 1
        M = self.M
        for ld in range(self.n_outputs):
            fitted_kernel = (self.gpmodels[ld][m_template].gp.kernel
                             if prov_gps is not None and self.gpmodels[ld][m_template].fitted
                             else None)
            self.gpmodels[ld].append(self.create_gp_default(fitted_kernel=fitted_kernel))
            self.wp_sys[ld].append(self.create_wp_sys_default())
        if getattr(self.alignment, 'uses_candidate_input_warp', False) and warp:
            self.alignment.bind_birth(self, M - 1)
        self.x_basis.append(self.x_basis_ini)
    if force_model is None:
        resp, respPair, q_chos, q_lat_chos, reorder = self.reorder(resp, respPair, q_chos, q_lat_chos)
    else:
        reorder = torch.arange(self.M, device=resp.device)
    _commit_step(self, resp, respPair, q_chos, q_lat_chos, y_mod, liks,
                 reorder, minibatch, warp, birth, fast=True)


def _prepare_sampling_clock(state,index):
    if getattr(state,'dynamics_clock','cluster-clock')=='physical-clock':
        for output in state.gpmodels:
            for emission in output:
                emission._clock_target_index=int(index)
