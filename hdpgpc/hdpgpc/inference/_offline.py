"""Native offline fitting, classification and label-conditioned fitting schedules.
Keep the global/local alternation and mutation order unchanged."""

from typing import NamedTuple

import numpy as np
from ..model._clusters import synchronize_cluster_slots as _synchronize_cluster_slots
import math
import torch
from ..alignment import _components as _alignment
from ._birth_diagnostics import capture_seed, capture_refit
from ._messages import assignment_messages, state_log_weights
from ._assignments import from_labels, from_log_marginals, hard_pairs
from . import _proposal_search


def _reallocation_improves(baseline, proposal, *, atol=1e-6, rtol=1e-8):
    """Require an ELBO gain larger than absolute and scale-relative roundoff.

    Use the complete proposal objective, including LDS/linear terms. Equality,
    nonfinite objectives and improvements within tolerance are rejected.
    """
    baseline, proposal = float(baseline), float(proposal)
    if not (math.isfinite(baseline) and math.isfinite(proposal)):
        return False
    tolerance = atol + rtol * max(abs(baseline), abs(proposal))
    return proposal - baseline > tolerance


def _offline_converged(previous_resp, resp, previous_pair, resp_pair,
                       previous_elbo, elbo, *, reallocation_accepted,
                       birth_accepted):
    """Converge on stable quantities only when no reallocation/birth was committed."""
    if (reallocation_accepted or birth_accepted or previous_elbo is None
            or previous_resp is None or previous_pair is None
            or previous_resp.shape != resp.shape or previous_pair.shape != resp_pair.shape):
        return False
    if not (math.isfinite(float(previous_elbo)) and math.isfinite(float(elbo))):
        return False
    # Absolute responsibility tolerance also checks near-zero soft memberships.
    return (bool(torch.allclose(previous_resp, resp, atol=1e-6, rtol=0))
            and bool(torch.allclose(previous_pair, resp_pair, atol=1e-6, rtol=0))
            and abs(float(elbo) - float(previous_elbo))
            <= 1e-6 + 1e-5 * max(abs(float(previous_elbo)), abs(float(elbo))))


def _log(self, *args, **kwargs):
    """Print offline diagnostics only when the model's verbose mode is enabled."""
    if self.verbose:
        print(*args, **kwargs)


def _owned_indices(resp, cluster):
    """MAP ownership for discrete birth and representer bookkeeping."""
    indices = torch.where(torch.argmax(resp, dim=1) == cluster)[0]
    if (indices.numel() == 0 and torch.any((resp > 0) & (resp < 1))
            and torch.any(resp[:, cluster] > 0)):
        return torch.argmax(resp[:, cluster]).reshape(1)
    return indices


def _owned_scores(scores, resp):
    rows = torch.arange(resp.shape[0], device=resp.device)
    return scores[rows, torch.argmax(resp, dim=1)]


def _fixed_representers(resp, scores, previous, source_order, *, birth_source=None):
    """Keep cluster seeds through a reorder, resolving duplicate seeds by score.

    ``source_order`` maps each destination cluster to its source slot. An
    accepted newborn gets first claim on the beat that seeded its split.
    Existing seeds are deliberately retained even if responsibilities shift;
    this is the experimental fixed-representer policy.
    """
    result = previous.new_full((len(source_order),), -1)
    used = set()
    priority = list(range(len(source_order)))
    if birth_source is not None:
        newborn = torch.where(source_order == birth_source)[0]
        if newborn.numel() != 1:
            raise RuntimeError('Birth representative has no unique cluster slot')
        position = int(newborn.item())
        priority.remove(position)
        priority.insert(0, position)
    for cluster in priority:
        source = int(source_order[cluster].item())
        preferred = int(previous[source].item())
        if 0 <= preferred < len(resp) and preferred not in used:
            chosen = preferred
        else:
            included = _owned_indices(resp, cluster)
            if included.numel() == 0:
                raise RuntimeError('Cannot select a representative for an empty cluster')
            ranking = included[torch.argsort(scores[included, cluster], descending=True)]
            chosen = next((int(index.item()) for index in ranking
                           if int(index.item()) not in used), None)
            if chosen is None:
                # Soft responsibilities can give several clusters the same
                # fallback owner. Use their next best supported beat.
                supported = torch.where(resp[:, cluster] > 0)[0]
                ranking = supported[torch.argsort(scores[supported, cluster], descending=True)]
                chosen = next((int(index.item()) for index in ranking
                               if int(index.item()) not in used), None)
            if chosen is None:
                raise RuntimeError('No distinct representative remains for this cluster')
        result[cluster] = chosen
        used.add(chosen)
    return result


def _cluster_occupied(self, resp):
    """Use concrete MAP ownership only for cluster lifecycle decisions."""
    if self.hard_assignments:
        return torch.sum(resp, dim=0) >= 1.0
    return torch.bincount(torch.argmax(resp, dim=1), minlength=resp.shape[1]) > 0


def _commit_emergency_deletion(self, resp, resp_pair, q, q_lat, snr, models,
                               warped, offsets, warp_scores, reorder, representers):
    """Remove an empty reordered candidate and align every retained cluster slot."""
    old_count = resp.shape[1]
    if (reorder.numel() != old_count or len(models) != self.n_outputs
            or any(len(output) != old_count for output in models)
            or warped.shape[-1] != old_count or offsets.shape[-1] != old_count
            or warp_scores.shape[1] != old_count
            or representers.numel() != old_count):
        raise RuntimeError('Emergency deletion received inconsistent cluster dimensions')
    if torch.count_nonzero(resp[:, -1]):
        raise RuntimeError('Emergency deletion requires a zero-responsibility last candidate')
    kept = reorder[:-1].long()
    resp, resp_pair, q, q_lat, snr = self.remove_last_group(
        resp, resp_pair, q, q_lat, snr)
    if not torch.allclose(resp.sum(dim=1), torch.ones_like(resp[:, 0]), atol=1e-6):
        raise RuntimeError('Emergency deletion would leave unnormalized responsibilities')

    self.gpmodels = [output[:-1] for output in models]
    self.f_ind_old = representers[kept]
    self.x_w = offsets[:, :, :, kept]
    self.liks = warp_scores[:, kept, :]
    warped = warped[:, :, :, kept]
    self.y_w = warped
    self.y_train = self.select_assigned_warp(warped, resp)
    self.snr_norm = self.normalize_snr(snr)
    _synchronize_cluster_slots(self, kept, self.gpmodels)
    self.M = old_count - 1
    if hasattr(self, '_iteration_reallocation_accepted'):
        self._iteration_reallocation_accepted = True
    return resp, resp_pair, q, q_lat, snr, warped, self.gpmodels


def _flow_inputs(self, original, offsets, output, candidate):
    if getattr(self.alignment, 'uses_candidate_input_warp', False) and self.warp:
        return self.alignment.emission_grid_batch(
            self, original, offsets, output, int(candidate))
    return original


def _flow_score(self, gp, fallback, observations, output, candidate):
    if getattr(self.alignment, 'uses_candidate_input_warp', False) and self.warp:
        return self.alignment.score_offline(
            self, gp, fallback, observations, output, int(candidate))
    return fallback


def _fit_emission(self, gp, x_trains, y_trains, resp, offsets,
                  output, candidate, **kwargs):
    if getattr(self.alignment, 'uses_candidate_input_warp', False) and self.warp:
        result_map = self._flow_offline_posteriors
        count = offsets.shape[-1]
        candidate = int(candidate) % count
        samples = [result_map[i, candidate].grid_samples
                   for i in range(len(y_trains))]
        return gp.full_pass_weighted_flow(x_trains, y_trains, resp, samples,
                                          deterministic_warp=getattr(
                                              self.alignment, 'supports_batch_lds_input_warp', False),
                                          **kwargs)
    return gp.full_pass_weighted(x_trains, y_trains, resp, **kwargs)


def _point_warp_classification_scores(self, x_trains, y_trains):
    """Score each beat against current clusters without committing its point warp."""
    scores = y_trains.new_empty((len(y_trains), self.M, self.n_outputs))
    for index in range(len(y_trains)):
        _, candidate_scores = self.alignment.posterior_next(
            self, x_trains[index], y_trains[index])
        for candidate, parts in candidate_scores.items():
            scores[index, candidate] = parts.to(scores.device)
    return scores


def _score_guided_birth_seeds(self, resp, q_simple, q_, q_lat_, f_ind_old, indexes_, M):
    """Original low-fit-score seed ranking, retained without numerical changes."""
    q_sim_s = _owned_scores(self.weight_mean(q_simple), resp)
    q_sim_s = (q_sim_s - torch.max(q_sim_s)) / (torch.max(q_sim_s) - torch.min(q_sim_s))
    q_s = _owned_scores(self.weight_mean(q_), resp)
    q_s = (q_s - torch.max(q_s)) / (torch.max(q_s) - torch.min(q_s))
    q_lat_s = _owned_scores(self.weight_mean(q_lat_), resp)
    q_lat_s = (q_lat_s - torch.max(q_lat_s)) / (torch.max(q_lat_s) - torch.min(q_lat_s))
    f_ind_new_potential = torch.argsort(q_sim_s)
    q_rank = q_sim_s
    potential_ind = {}
    n_steps = min(self.n_explore_steps, len(f_ind_new_potential))
    selected_candidates = []
    selected_beats = set()

    def eligible_birth_seed(beat):
        if beat in selected_beats:
            return False
        m_chosen = -1
        for m in range(M - 1):
            if beat in indexes_[m]:
                m_chosen = m
                break
        if m_chosen == -1:
            m_chosen = int(torch.argmax(resp[beat]).item())
        return beat != int(f_ind_old[m_chosen].item())

    def add_ranked_candidates(ranking, target, *, distinct_score_groups=True):
        last_indexes = torch.tensor([-1], device=resp.device)
        for candidate in ranking:
            if len(selected_candidates) >= target:
                break
            beat = int(candidate.item())
            if not eligible_birth_seed(beat):
                continue
            if beat not in potential_ind:
                potential_ind[beat] = torch.where(torch.isclose(q_rank, q_rank[beat], rtol=0.01))[0]
            group = potential_ind[beat]
            if distinct_score_groups and not any(old not in group for old in last_indexes):
                continue
            selected_candidates.append(beat)
            selected_beats.add(beat)
            last_indexes = group

    # Give each criterion its historical half of the pool, then fill unused
    # positions from the other ranking. A beat selected earlier cannot recur.
    first_quota = min(n_steps, max(n_steps // 2, 1))
    add_ranked_candidates(f_ind_new_potential, first_quota)
    f_ind_new_q = torch.argsort(q_s + q_lat_s)
    add_ranked_candidates(f_ind_new_q, n_steps)
    if len(selected_candidates) < n_steps:
        # Near-equal-score groups may exhaust both diverse lists. Fill the
        # remaining slots with distinct eligible beats, never zero padding.
        add_ranked_candidates(f_ind_new_potential, n_steps, distinct_score_groups=False)
        add_ranked_candidates(f_ind_new_q, n_steps, distinct_score_groups=False)
    return selected_candidates


def _fit_hdp_theta(self, M, transStateCount, startStateCount):
    """Refit the HDP start/transition posteriors: two rounds of theta and rho/omega updates."""
    self.reinit_global_params(M, transStateCount, startStateCount)
    for _ in range(2):
        self.transTheta, self.startTheta = self._calcThetaFull(self.cond_cuda(transStateCount),
                                                               self.cond_cuda(startStateCount), M + 1)
        self.rho, self.omega = self.find_optimum_rhoOmega()


def _update_hdp_globals(self, resp, respPair, M):
    """HDP global update from responsibilities; returns the start and transition counts."""
    startStateCount = self.cond_cuda(resp[0])
    transStateCount = self.cond_cuda(self.hdp.transition_counts(respPair))
    _fit_hdp_theta(self, M, transStateCount, startStateCount)
    return startStateCount, transStateCount


def _update_hdp_after_step(self, resp, respPair, M):
    """HDP global update after a local step.

    Returns start counts, transition counts and the log transition matrix; in
    independent-mixture mode the transition counts are zero and every row is the
    same mixture-weight vector.
    """
    resp, respPair = torch.clone(resp), torch.clone(respPair)
    if self.hmm_switch:
        startStateCount, transStateCount = _update_hdp_globals(self, resp, respPair, M)
        return startStateCount, transStateCount, self.hdp.stored_log_transitions(M, self.transTheta)
    startStateCount = resp.sum(dim=0)
    transStateCount = torch.zeros((M + 1, M + 1), device=resp.device, dtype=resp.dtype)
    self.hdp.update_iid_weights(resp)
    return startStateCount, transStateCount, self.hdp.iid_log_transitions(M)


def fit(self, x_trains, y_trains, it_limit=None, warp=False, *, initial_labels=None, on_birth=None):
    """Fit the full model (HDP, LDS and emissions) to a batch with the legacy offline schedule.

    Each iteration runs the local step (variational_local_terms_batch: one reallocation or
    birth proposal, then refinement), refits the HDP global parameters and evaluates the
    ELBO. It stops at ``it_limit`` iterations, at ``max_models`` clusters, when more than one
    cluster slot is empty, or when responsibilities and ELBO converge with no accepted
    reallocation or birth.

    x_trains : observation grids, shape (n_samples, points, 1)
    y_trains : observations, shape (n_samples, points, outputs)
    """
    if getattr(self, 'transition_topology', 'ergodic') != 'ergodic':
        raise ValueError('Ordered topology requires offline split_merge, not the legacy optimizer')
    self.warp = _alignment.configured(self).enabled(warp)
    _log(self, "------ HDP Hyperparameters ------", flush=True)
    _log(self, "gamma: " + str(self.gamma))
    _log(self, "transAlpha: " + str(self.transAlpha))
    _log(self, "startAlpha: " + str(self.startAlpha))
    _log(self, "kappa: " + str(self.kappa))
    _log(self, "---------------------------------", flush=True)
    if self.reduce_outputs:
        y_trains = self.reduce_num_outputs(y_trains)
    n_samples = np.array(y_trains).shape[0]
    n_outputs = np.array(y_trains).shape[2]
    self.T = self.T + n_samples
    # Compute SNR to ponderate q on each lead.
    self.compute_snr_ini(y_trains)
    M = self.M
    y_trains = self.cond_cuda(self.cond_to_torch(y_trains))
    x_trains = self.cond_cuda(self.cond_to_torch(x_trains))
    self.x_train = self.cond_cuda(self.cond_to_torch(x_trains))
    _proposal_search.initialize(self, y_trains)
    # Even a fit with no accepted reallocation (e.g. at the cap) needs the
    # original observations for a later learning append.
    self.y_train = y_trains
    iteration = 0
    if initial_labels is None:
        resp = self.cond_cuda(torch.zeros((n_samples, M)))
        resp[:, 0] = resp[:, 0] + 1.0
        respPair = hard_pairs(resp)
    else:
        resp, respPair = from_labels(initial_labels, M, y_trains)
    q = self.cond_cuda(torch.zeros((n_samples, M, n_outputs)))
    q_lat = self.cond_cuda(torch.zeros((n_samples, M, n_outputs)))
    snr = self.snr_norm
    y_trains_w = torch.clone(y_trains)
    previous_elbo = None
    previous_resp = previous_pair = None
    # Initial estimation of full group and conditioning the covariance matrices.
    if self.reestimate_initial_params:
        self.redefine_default(x_trains, y_trains, resp)
    startStateCount = None
    transStateCount = None
    if initial_labels is not None:
        # Seed the incumbent before the first reallocation or birth. Use the
        # new decoder's priors and score all observations under each component.
        snr = torch.zeros_like(q)
        _fit_labelled_clusters(self, x_trains, y_trains, resp, q, q_lat, snr, M, fresh=True)
        if _has_shared_terms(self):
            self.update_shared_observation(resp)
            _rescore_shared(self, x_trains, y_trains, q, q_lat, M)
        self.snr_norm = self.normalize_snr(snr)
        self.f_ind_old = _best_scoring_representers(resp, self.weight_mean(q, snr), self.f_ind_old)
        if M > 1:
            startStateCount, transStateCount, self.trans_A = _update_hdp_after_step(self, resp, respPair, M)
    reallocate = False
    while True:
        resp, respPair, q, q_lat, snr, end = self.refill(resp, respPair, startStateCount, transStateCount, q, q_lat,
                                                         snr)
        M = self.M
        if resp.shape[1] == 1:
            if self.hmm_switch:
                startStateCount, transStateCount = _update_hdp_globals(self, resp, respPair, M)
            else:
                startStateCount = self.cond_cuda(resp[0])
                transStateCount = self.cond_cuda(self.hdp.transition_counts(respPair))
                self.hdp.update_iid_weights(resp)
        if end:
            break
        self._iteration_birth_candidates = []
        self._iteration_birth_search_complete = False
        self._iteration_reallocation_accepted = False
        self._birth_iteration = iteration + 1
        self._proposal_iteration = iteration
        _log(self, f'\n=== Offline iteration {iteration + 1} ===', flush=True)
        resp, respPair, q, q_lat, snr, y_trains_w, reallocate = self.variational_local_terms_batch(
            M, x_trains, y_trains, y_trains_w, self.transTheta, self.startTheta, resp, respPair, q, q_lat, snr,
            reallocate)
        if self.observation_scope == 'shared' or self.transition_policies:
            y_trains_w = _rescore_shared_observation(self, x_trains, y_trains, y_trains_w, resp, q, q_lat)
        birth_accepted = resp.shape[1] > M
        if birth_accepted:
            self.M = M + 1
        # An emergency deletion of an empty candidate inside the step also changes M.
        M = self.M
        startStateCount, transStateCount, self.trans_A = _update_hdp_after_step(self, resp, respPair, M)
        resp_group = torch.sum(resp, dim=0).detach().cpu().tolist()
        if self.progress and not self.verbose:
            print(f"Iteration {iteration + 1}: responsibilities="
                  f"{[round(float(value), 2) for value in resp_group]}", flush=True)
            if birth_accepted:
                print(f"Iteration {iteration + 1}: created cluster {self.M}", flush=True)
        if self.T <= 1:
            break
        # TODO: adapt this option to full cuda implementation.
        elbo_ = self.calcELBO_NonlinearTerms(resp=self.cond_to_numpy(self.cond_cpu(resp)),
                                             respPair=self.cond_to_numpy(self.cond_cpu(respPair)))
        q_obs, elbo_lin = self.compute_q_elbo(resp, respPair, self.weight_mean(q), self.weight_mean(q_lat),
                                              self.gpmodels, self.M, snr='saved', post=False,
                                              birth_score=False)
        elbo_ = elbo_ + elbo_lin + q_obs
        birth_search_complete = self._iteration_birth_search_complete
        reallocation_accepted = self._iteration_reallocation_accepted
        converged = _offline_converged(
            previous_resp, resp, previous_pair, respPair, previous_elbo, elbo_,
            reallocation_accepted=reallocation_accepted, birth_accepted=birth_accepted)
        if self.verbose:
            delta = "n/a" if previous_elbo is None else f"{(elbo_ - previous_elbo).item():+.6g}"
            proposed = getattr(self, '_iteration_birth_candidates', [])
            print(f"Iteration {iteration + 1}: clusters={self.M}, "
                  f"responsibility sums={resp_group}, "
                  f"proposed birth samples (1-based)={[i + 1 for i in proposed]}, "
                  f"birth_accepted={birth_accepted}, "
                  f"reallocation_accepted={reallocation_accepted}, "
                  f"birth_search_complete={birth_search_complete}, "
                  f"converged={converged}, "
                  f"ELBO={elbo_.item():.6g}, delta_ELBO={delta}", flush=True)
        previous_elbo = elbo_.detach().clone()
        previous_resp = resp.detach().clone()
        previous_pair = respPair.detach().clone()
        del self._iteration_birth_candidates
        del self._iteration_birth_search_complete
        del self._iteration_reallocation_accepted
        iteration = iteration + 1
        # Keep classification/continuation state even when a configured
        # iteration or cluster limit ends this fit immediately.
        self.q_last, self.q_lat_last, self.snr_last = q, q_lat, snr
        self.startStateCount_last, self.transStateCount_last = startStateCount, transStateCount
        self.resp_last, self.respPair_last = resp, respPair
        self.elbo_last = elbo_
        self.train_elbo.append(elbo_)
        self.resp_assigned.append(torch.argmax(resp, dim=1))
        # Call only after committing the entire path and its fitted emissions.
        if birth_accepted and on_birth is not None and on_birth(self):
            break
        if it_limit is not None and iteration >= it_limit:
            _log(self, 'Stopping offline inference: configured iteration limit reached.')
            break
        if self.max_models is not None and self.M >= self.max_models:
            _log(self, 'Stopping offline inference: configured cluster limit reached.')
            break
        self.q.append(q)
        if converged:
            _log(self, 'Stopping offline inference: responsibilities and ELBO converged '
                 'without an accepted reallocation or birth.')
            break
        if torch.where(torch.sum(resp, dim=0) == 0.0)[0].shape[0] > 1.0:
            _log(self, 'Stopping offline inference: multiple empty cluster slots.')
            break


def _rescore_shared_observation(self, x_trains, y_trains, y_trains_w, resp, q, q_lat):
    """Refit the shared observation model and rescore every fitted cluster in place.

    Returns the (possibly re-warped) observations for the next iteration."""
    self.update_shared_observation(resp)
    point_warp = (self.warp and getattr(
        self.alignment, 'supports_batch_lds_input_warp', False))
    if point_warp:
        y_trains_w, x_w, liks = self.warp_batch_by_resp_amtgp_cached(
            x_trains=x_trains, y_trains=y_trains, resp_temp=resp,
            f_ind_old=self.f_ind_old)
        self.x_w, self.y_w, self.liks = x_w, y_trains_w, liks
    for output, models in enumerate(self.gpmodels):
        for cluster, emission in enumerate(models[:resp.shape[1]]):
            if emission.indexes:
                observations = (y_trains_w[:, :, [output], cluster]
                                if y_trains_w.ndim == 4 else y_trains_w[:, :, [output]])
                grids = (_flow_inputs(self, x_trains, self.x_w, output, cluster)
                         if point_warp else x_trains)
                score = emission.compute_sq_err_all(grids, observations)
                q[:, cluster, output] = (_flow_score(
                    self, emission, score, y_trains, output, cluster)
                    if point_warp else score)
                if self.transition_policies:
                    q_lat[:, cluster, output] = emission.compute_q_lat_all(grids)
    return y_trains_w


def variational_local_terms_batch(self, M, x_trains, y_trains, y_trains_w, transTheta, startTheta, resp, respPair,
                                  q, q_lat, snr, reallocate):
    """One local step of the offline schedule.

    When the partition can change (a single cluster, an occupied newest slot or an
    unfitted first emission), estimate_q_first tries a reallocation or a birth. Unless
    that proposal ended the step, estimate_q_all then alternates assignments and refits
    until two consecutive scores agree to rtol 1e-5 or the round counter reaches 10.
    Returns ``(resp, respPair, q, q_lat, snr, y_trains_w, reallocate)``.
    """
    if transTheta is None:
        transTheta = self.transTheta
    if startTheta is None:
        startTheta = self.startTheta
    transPi = (self.hdp.batch_log_transitions(M, transTheta) if self.hmm_switch
               else self.hdp.iid_log_transitions(M + 1))
    self.trans_A = transPi
    startPi = (self.hdp.batch_log_start(M, startTheta) if self.hmm_switch
               else self.hdp.expected_log_iid_weights(M + 1))
    i = 0
    reparam = True
    resp_per_group = torch.sum(resp, dim=0)
    if resp_per_group.shape[0] == 1.0 or _cluster_occupied(self, resp)[-2] or not self.gpmodels[0][0].fitted:
        resp, respPair, q, q_lat, snr, y_trains_w, reallocate = self.estimate_q_first(M, x_trains=x_trains, y_trains=y_trains,
                                     y_trains_w_=y_trains_w, resp=resp, respPair=respPair, q_=q, q_lat_=q_lat, snr_=snr,
                                     startPi=startPi, transPi=transPi, reallocate_=reallocate, reparam=reparam)
        if reallocate and resp.shape[1] != M:
            return resp, respPair, q, q_lat, snr, y_trains_w, reallocate
        q_bas, elbo_bas = _score(self, _Fit(resp, respPair, q, q_lat, 'saved'), self.gpmodels, self.M,
                                 post=resp.shape[1] > self.M)
        i = i + 1
        _log(self, "First resp: " + str(torch.sum(resp, dim=0).int().cpu().numpy()))
    else:
        q_bas, elbo_bas = _score(self, _Fit(resp, respPair, q, q_lat, 'saved'), self.gpmodels, self.M, post=False)
        _log(self, "Not first estimated q.")
    q_def__, elbo_def__ = torch.clone(q_bas), torch.clone(elbo_bas)
    if not reallocate:
        while True:
            M = resp.shape[1]
            resp, respPair, q, q_lat, snr, y_trains_w, gpmodels = self.estimate_q_all( M, x_trains=x_trains, y_trains=y_trains, y_trains_w_=y_trains_w,
                                           resp=resp, respPair=respPair, q_=q, q_lat_=q_lat, snr_=snr, startPi=startPi, transPi=transPi, q_def=q_def__, elbo_def=elbo_def__,
                                           reparam=reparam)
            # Only refinement committed to the live existing-cluster state
            # counts here; temporary birth-proposal refinements do not.
            if (gpmodels is not self.gpmodels and resp.shape[1] == self.M
                    and hasattr(self, '_iteration_reallocation_accepted')):
                self._iteration_reallocation_accepted = True
            self.gpmodels = gpmodels
            if resp.shape[1] != M:
                return resp, respPair, q, q_lat, snr, y_trains_w, True
            q_post, elbo_post = _score(self, _Fit(resp, respPair, q, q_lat, 'saved'), self.gpmodels, self.M,
                                       post=resp.shape[1] > self.M)
            _log(self, _score_name(self) + ": " + str(((q_post + elbo_post) - (q_bas + elbo_bas)).item()))
            if (torch.isclose(q_bas + elbo_bas, q_post + elbo_post, rtol=1e-5) and i > 0) or i == 10:
                break
            q_bas = q_post
            elbo_bas = elbo_post
            i = i + 1
    return resp, respPair, q, q_lat, snr, y_trains_w, reallocate


# ---------------------------------------------------------------------------
# Proposal search of the legacy offline schedule (estimate_q_first).
#
# A proposal is a candidate partition (responsibilities) with its refitted
# emissions and per-observation scores. It is built by re-running the HMM
# messages on cheap scores, refitting only the clusters whose responsibilities
# changed, refining with estimate_q_all and then comparing its score with the
# current model. The helpers below keep the original order, arguments and
# keyword form of every model and emission call, so the inference traces and
# the numerical results are unchanged.
# ---------------------------------------------------------------------------
class _Data(NamedTuple):
    """Observations and fixed HDP log-probabilities for one proposal round."""
    x: torch.Tensor
    y: torch.Tensor
    start: torch.Tensor  # log start-state probabilities
    trans: torch.Tensor  # log transition probabilities
    reparam: bool


class _Warp(NamedTuple):
    """Observations warped towards every candidate cluster, warp offsets and warp log-likelihoods."""
    y: torch.Tensor
    x: torch.Tensor
    liks: torch.Tensor


class _Fit(NamedTuple):
    """A partition and the per-observation, per-cluster, per-output scores under it."""
    resp: torch.Tensor
    pair: torch.Tensor
    q: torch.Tensor
    q_lat: torch.Tensor
    snr: object  # tensor, or 'saved' to use the model's stored SNR


def _score_name(self):
    return "birth_score_change" if self.birth_lds_kl_per_dimension else "ELBO_reduction"


def _score(self, fit, gpmodels, M, *, post):
    """Objective of a partition: observation score and the remaining ELBO terms."""
    snr = None if isinstance(fit.snr, str) else fit.snr
    return self.compute_q_elbo(fit.resp, fit.pair, self.weight_mean(fit.q, snr),
                               self.weight_mean(fit.q_lat, snr), gpmodels, M,
                               snr=fit.snr, post=post)


def _assign(self, scores, startPi, transPi):
    """Forward-backward responsibilities and pair responsibilities for output-weighted scores."""
    q_norm, _ = self.LogLik(scores)
    alpha, beta, margprob = assignment_messages(self, startPi, transPi, q_norm)
    resplog, _ = self.LogLik(state_log_weights(alpha, beta, margprob), axis=1)
    pairlog, _ = self.LogLik(self.coupled_state_coef(alpha, beta, transPi, q_norm, margprob), axis=1)
    return from_log_marginals(self, resplog, pairlog)


def _sort_by_mass(resp, resp_pair):
    """Order cluster columns by decreasing responsibility mass; also return that order."""
    reorder = torch.argsort(torch.sum(resp, axis=0), descending=True)
    return resp[:, reorder], resp_pair[:, reorder, :][:, :, reorder], reorder


def _reset(gp, **lds_options):
    """Clear a fitted emission so it can be refitted from scratch."""
    if gp.fitted:
        gp.reinit_LDS(save_last=False, **lds_options)
        gp.reinit_GP(save_last=False)
    return gp


def _score_observations(self, gp, data, warp, output, source):
    """Score every observation under ``gp`` as candidate ``source``, with flow and warp terms."""
    q = gp.compute_sq_err_all(_flow_inputs(self, data.x, warp.x, output, source),
                              warp.y[:, :, [output], source])
    return _flow_score(self, gp, q, data.y, output, source) + warp.liks[:, source, output]


def _refit_and_score(self, gp, data, warp, weights, output, source, **seeds):
    """Refit ``gp`` on the weighted observations; return emission score, latent score and SNR."""
    q, q_lat = _fit_emission(self, gp, data.x, warp.y[:, :, [output], source], weights, warp.x,
                             output, source, **seeds, snr=self.snr_norm[:, output])
    q = _flow_score(self, gp, q, data.y, output, source) + warp.liks[:, source, output]
    return q, q_lat, self.compute_snr(warp.y[:, :, output, source], gp)


def _fit_first_cluster(self, data, warp, resp, q, q_lat, M):
    """Fit cluster 0 on every observation; write its scores into ``q``/``q_lat`` and return the SNR."""
    snr = torch.zeros(data.y.shape[0], M, self.n_outputs)
    for ld in range(self.n_outputs):
        if not self.share_gp or ld == 0:
            gp = self.create_gp_default()
        else:
            gp = _reset(self.gpmodel_deepcopy(self.gpmodels[ld - 1][0]), warm_start=False)
        q[:, 0, ld], q_lat[:, 0, ld], snr[:, 0, ld] = _refit_and_score(self, gp, data, warp, resp[:, 0], ld, 0)
        self.gpmodels[ld][0] = gp
    return snr


def _cluster_members(self, resp, M):
    """Observations owned by each cluster (the emission's own record under hard assignments)."""
    members = []
    for m in range(M):
        owned = (torch.tensor(self.gpmodels[0][m].indexes, device=resp.device).long()
                 if self.hard_assignments else _owned_indices(resp, m).long())
        members.append(owned if owned.shape[0] != 0 else _owned_indices(resp, m).long())
    return members


def _representer_scores(self, data, warp, members, representers, q, M):
    """Score observations against each cluster conditioned only on its representer observation."""
    scores = torch.clone(q)
    for ld in range(self.n_outputs):
        for m in range(M):
            gp = _reset(self.gpmodel_deepcopy(self.gpmodels[ld][m]))
            if len(members[m]) > 0:
                seed = representers[m]
                gp.include_weighted_sample(0, data.x[seed], data.x[seed], data.y[seed, :, [ld]], h=1.0)
            scores[:, m, ld] = _score_observations(self, gp, data, warp, ld, m)
    return scores


def _refit_proposal(self, data, warp, previous_resp, resp, reorder, q, q_lat, snr, seeds, kept, newborn=None):
    """Emissions of a reordered proposal; its scores are written into ``q``, ``q_lat`` and ``snr``.

    Proposal cluster ``m`` comes from slot ``reorder[m]``. An unchanged cluster keeps its
    emission and copies its scores from ``kept`` (``q``, ``q_lat`` or None, ``snr``). A changed
    cluster is refitted from a reset copy, warm scores taken from ``seeds``. When given,
    ``newborn = (slot, make)`` builds the new cluster's emission with ``make(output)``.
    """
    seed_q, seed_q_lat = seeds
    kept_q, kept_q_lat, kept_snr = kept
    gpmodels = [[] for _ in range(self.n_outputs)]
    for ld in range(self.n_outputs):
        for m in range(len(reorder)):
            source = reorder[m]
            if newborn is not None and source == newborn[0]:
                gp, refit = newborn[1](ld), True
            elif not torch.allclose(previous_resp[:, source], resp[:, m]):
                gp, refit = _reset(self.gpmodel_deepcopy(self.gpmodels[ld][source])), True
            else:
                gp, refit = self.gpmodels[ld][source], False
            if refit:
                q[:, m, ld], q_lat[:, m, ld], snr[:, m, ld] = _refit_and_score(
                    self, gp, data, warp, resp[:, m], ld, source,
                    q=seed_q[:, source, ld], q_lat=seed_q_lat[:, source, ld])
            else:
                q[:, m, ld] = torch.clone(kept_q[:, source, ld])
                if kept_q_lat is not None:
                    q_lat[:, m, ld] = torch.clone(kept_q_lat[:, source, ld])
                snr[:, m, ld] = torch.clone(kept_snr[:, source, ld])
            gpmodels[ld].append(gp)
    return gpmodels


def _refine(self, M, data, y_w, proposal, gpmodels, score, incumbent, *, limit, score_post, **options):
    """Alternate assignments and refits (estimate_q_all) until the proposal's score settles.

    Stops when two consecutive scores agree to rtol 1e-5 or after ``limit`` rounds.
    Returns ``(proposal, gpmodels, y_w, previous_score, deleted)``; ``deleted`` means
    refinement removed a cluster, which ends this proposal.
    """
    q_def, elbo_def = incumbent
    q_bas, elbo_bas = score
    step = 0
    while True:
        resp, pair, q, q_lat, snr, y_w, gpmodels = self.estimate_q_all(
            M, x_trains=data.x, y_trains=data.y, y_trains_w_=y_w, resp=proposal.resp,
            respPair=proposal.pair, q_=proposal.q, q_lat_=proposal.q_lat, snr_=proposal.snr,
            startPi=data.start, transPi=data.trans, q_def=q_def, elbo_def=elbo_def,
            gpmodels=gpmodels, reparam=data.reparam, **options)
        proposal = _Fit(resp, pair, q, q_lat, snr)
        if resp.shape[1] != M:
            return proposal, gpmodels, y_w, (q_bas, elbo_bas), True
        q_post, elbo_post = _score(self, proposal, gpmodels, M, post=score_post)
        _log(self, _score_name(self) + ": " + str(((q_post + elbo_post) - (q_bas + elbo_bas)).item()))
        if (torch.isclose(q_bas + elbo_bas, q_post + elbo_post, rtol=1e-5) and step > 0) or step == limit:
            return proposal, gpmodels, y_w, (q_bas, elbo_bas), False
        q_bas, elbo_bas = q_post, elbo_post
        step += 1


def _try_emergency_deletion(self, current, proposal, gpmodels, proposal_score, y_w, warp, reorder,
                            representers):
    """Accept a proposal that leaves its last cluster empty by deleting that cluster, if it scores better."""
    _log(self, ">>> Possible emergency reallocation. Prev ----")
    q_bas, elbo_bas = _score(self, current, self.gpmodels, self.M, post=False)
    if (_reallocation_improves(q_bas + elbo_bas, proposal_score[0] + proposal_score[1])
            and not torch.count_nonzero(proposal.resp[:, -1])):
        _log(self, "Emergency reallocation and removing last group.")
        resp, pair, q, q_lat, snr, y_w, _ = _commit_emergency_deletion(
            self, proposal.resp, proposal.pair, proposal.q, proposal.q_lat, proposal.snr,
            gpmodels, y_w, warp.x, warp.liks, reorder, representers)
        return resp, pair, q, q_lat, snr, y_w, True
    _log(self, "Bad estimation")
    return None


def _best_scoring_representers(resp, scores, template):
    """For each cluster, its best-scoring MAP-owned observation not already used by an earlier cluster."""
    representers = torch.full_like(template, -1)
    used = set()
    for k in range(resp.shape[1]):
        owned = _owned_indices(resp, k)
        ranked = owned[torch.argsort(scores[owned, k], descending=True)]
        chosen = next((int(index.item()) for index in ranked if int(index.item()) not in used), None)
        if chosen is None:  # every owned observation already represents another cluster
            chosen = int(ranked[0].item())
        representers[k] = chosen
        used.add(chosen)
    return representers


def _commit(self, proposal, gpmodels, reorder, y_w, warp, representer_scores, representers,
            birth_source=None):
    """Make an accepted proposal the live model state; return its reordered warped observations."""
    self.gpmodels = gpmodels
    _synchronize_cluster_slots(self, reorder, gpmodels)
    self.x_w = warp.x[:, :, :, reorder]
    self.liks = warp.liks[:, reorder, :]
    y_w = y_w[:, :, :, reorder]
    self.y_w = y_w
    self.y_train = self.select_assigned_warp(y_w, proposal.resp)
    scores = self.weight_mean(representer_scores, proposal.snr)
    if self.offline_representer_selection == 'fixed':
        self.f_ind_old = _fixed_representers(proposal.resp, scores, representers, reorder,
                                             birth_source=birth_source)
    else:
        self.f_ind_old = _best_scoring_representers(proposal.resp, scores, representers)
    self.snr_norm = self.normalize_snr(proposal.snr)
    return y_w


def _try_reallocation(self, M, data, warp, current, representer_scores, representers):
    """Reassign observations among the existing clusters from their representer scores.

    Returns the estimate_q_first result when the reallocation, or an emergency
    deletion of a cluster it empties, is accepted; otherwise None.
    """
    q_aux, snr_aux = torch.clone(representer_scores), torch.clone(current.snr)
    if torch.sum(current.resp, dim=0)[-1] == 0:
        q_aux[:, -1, :] = torch.zeros_like(q_aux[:, -1, :]) + torch.min(q_aux) * 2.0
        snr_aux[:, -1, :] = torch.zeros_like(snr_aux[:, -1, :]) + torch.min(snr_aux) * 2.0
    resp, pair, reorder = _sort_by_mass(*_assign(self, self.weight_mean(q_aux, snr_aux), data.start, data.trans))
    q, q_lat = torch.clone(current.q), torch.clone(current.q_lat)
    gpmodels = _refit_proposal(self, data, warp, current.resp, resp, reorder, q, q_lat, snr_aux,
                               seeds=(q, q_lat), kept=(current.q, None, current.snr))
    proposal = _Fit(resp, pair, q, q_lat, snr_aux)
    score = _score(self, proposal, gpmodels, M, post=False)
    incumbent = _score(self, current, self.gpmodels, M, post=False)
    proposal, gpmodels, y_w, score, deleted = _refine(self, M, data, warp.y, proposal, gpmodels, score,
                                                      incumbent, limit=20, score_post=False, post=False)
    if deleted:
        return (*proposal, y_w, True)
    _log(self, ">>> Prev -------")
    q_bas, elbo_bas = _score(self, current, self.gpmodels, M, post=False)
    _log(self, ">>> Post -------")
    q_post, elbo_post = _score(self, proposal, gpmodels, M, post=False)
    if not torch.all(_cluster_occupied(self, proposal.resp)):
        return _try_emergency_deletion(self, current, proposal, gpmodels, score, y_w, warp, reorder,
                                       representers)
    if q_bas < q_post and not _reallocation_improves(q_bas + elbo_bas, q_post + elbo_post):
        _log(self, "Possibly better q_obs but worse elbo.")
    if not _reallocation_improves(q_bas + elbo_bas, q_post + elbo_post):
        _log(self, "Not reallocating, trying to generate new group.")
        return None
    _log(self, "Reallocating beats into existing groups.")
    if hasattr(self, '_iteration_reallocation_accepted'):
        self._iteration_reallocation_accepted = True
    y_w = _commit(self, proposal, gpmodels, reorder, y_w, warp, representer_scores, representers)
    return (*proposal, y_w, True)


def _birth_seeds(self, current, representer_scores, representers, members, M):
    """Observations at which to seed a new cluster, from the configured candidate search."""
    from ._proposal_quotas import canonical_name
    mode = canonical_name(getattr(self, 'offline_candidate_search', 'combined'))
    original = (_score_guided_birth_seeds(self, current.resp, representer_scores, current.q, current.q_lat,
                                          representers, members, M)
                if mode in ('score_guided', 'combined') or self._offline_proposal_geometry is None else [])
    selected = _proposal_search.birth_seeds(self, current.resp, current.q_lat, current.snr, representers,
                                            original_seeds=original)
    return original if selected is None else selected


def _try_birth(self, M, data, current, seeded, widened, representers, seed, parent, progress,
               baseline_warp_results):
    """Propose a new cluster (slot ``M - 1``) seeded at observation ``seed`` taken from ``parent``.

    ``seeded`` and ``widened`` hold the representer scores and the current scores with an
    empty slot for the newborn. Returns the estimate_q_first result when the birth, or an
    emergency deletion, is accepted; otherwise None.
    """
    beat = int(seed.item())
    representers = representers.clone()
    representers[-1] = seed
    seed_scores = torch.clone(seeded.q)
    birth_record = None
    warp = _Warp(*self.warp_batch_by_resp_amtgp_cached(
        x_trains=data.x, y_trains=data.y, resp_temp=seeded.resp, f_ind_old=representers))
    q, q_lat, snr = torch.clone(seeded.q), torch.clone(seeded.q_lat), torch.clone(seeded.snr)
    kept = (torch.clone(widened.q), torch.clone(widened.q_lat), torch.clone(widened.snr))
    _log(self, f'Exploring step {progress}: trying to divide cluster {int(parent)} with beat {int(seed)}',
         flush=True)
    for ld in range(self.n_outputs):
        gp = _reset(self.gpmodel_deepcopy(self.gpmodels[ld][parent]), warm_start=False)
        gp.include_weighted_sample(0, data.x[seed], data.x[seed], data.y[seed, :, [ld]], h=1.0)
        seed_scores[:, -1, ld] = _score_observations(self, gp, data, warp, ld, -1)
        snr[:, -1, ld] = self.compute_snr(warp.y[:, :, ld, -1], gp)
        if ld == 0:
            provisional_birth_gp = gp
    partition = self._offline_birth_allocations.get(beat)
    if partition is not None:
        # The proposal search supplies the initial split; refinement still uses the messages.
        source, allocation = partition
        resp, pair = _proposal_search.split_partition(current.resp, current.pair, source, allocation)
    else:
        resp, pair = _assign(self, self.weight_mean(seed_scores, snr), data.start, data.trans)
    if getattr(self, '_birth_diagnostic_limit', 0):
        birth_record = capture_seed(self, data.x, data.y, beat, int(parent), provisional_birth_gp,
                                    seed_scores, resp, M - 1, baseline_warp_results)
    resp, pair, reorder = _sort_by_mass(resp, pair)
    if not self.hard_assignments:
        birth_position = int(torch.where(reorder == M - 1)[0][0].item())
        if not torch.any(torch.argmax(resp, dim=1) == birth_position):
            return None

    def newborn(ld):
        # With share_gp the newborn starts from its parent's emission, otherwise from the default.
        gp = self.gpmodel_deepcopy(self.gpmodels[ld][parent]) if self.share_gp else self.create_gp_default()
        return _reset(gp, warm_start=False)

    gpmodels = _refit_proposal(self, data, warp, current.resp, resp, reorder, q, q_lat, snr,
                               seeds=kept[:2], kept=kept, newborn=(M - 1, newborn))
    proposal = _Fit(resp, pair, q, q_lat, snr)
    score = _score(self, proposal, gpmodels, M, post=True)
    if birth_record is not None:
        capture_refit(self, birth_record, data.x, data.y, beat, int(parent), M - 1, reorder,
                      current.resp, resp, current.q, q, gpmodels, baseline_warp_results)
    if torch.argmax(torch.sum(resp, dim=0)).item() == resp.shape[1] - 1:
        _log(self, "Bad estimation")
        return None
    if not torch.all(_cluster_occupied(self, resp)):
        return _try_emergency_deletion(self, current, proposal, gpmodels, score, warp.y, warp, reorder,
                                       representers)
    incumbent = _score(self, current, self.gpmodels, self.M, post=False)
    proposal, gpmodels, y_w, _, deleted = _refine(self, M, data, warp.y, proposal, gpmodels, score, incumbent,
                                                  limit=10, score_post=True, f_ind_old=representers)
    if deleted:
        # The old start/transition matrices still have M columns.
        return (*proposal, y_w, True)
    _log(self, "- Trying to divide: " + str(parent) + " with beat " + str(seed.item()))
    _log(self, ">>> Prev -------")
    q_bas, elbo_bas = _score(self, current, self.gpmodels, self.M, post=False)
    _log(self, ">>> Post -------")
    q_post, elbo_post = _score(self, proposal, gpmodels, M, post=True)
    if birth_record is not None:
        birth_record['decision_baseline_score'] = float((q_bas + elbo_bas).item())
        birth_record['decision_proposal_score'] = float((q_post + elbo_post).item())
    if (not torch.all(_cluster_occupied(self, proposal.resp))
            or torch.argmax(torch.sum(proposal.resp, dim=0)).item() == proposal.resp.shape[1] - 1):
        _log(self, "Bad estimation")
        return None
    if q_bas < q_post and not q_bas + elbo_bas < q_post + elbo_post:
        _log(self, "Possibly better q_obs but worse elbo.")
    if not q_bas + elbo_bas < q_post + elbo_post:
        return None
    if birth_record is not None:
        birth_record['accepted'] = True
    _log(self, "Chosen to divide: " + str(parent) + " with beat " + str(seed.item()))
    y_w = _commit(self, proposal, gpmodels, reorder, y_w, warp, seed_scores, representers, birth_source=M - 1)
    return (*proposal, y_w, False)


def estimate_q_first(self, M, x_trains, y_trains, y_trains_w_, resp, respPair, q_, q_lat_, snr_, startPi, transPi, reallocate_=False, reparam=False):
    """Try to improve the current partition: first by reallocating observations among the
    existing clusters, otherwise by proposing a new cluster seeded at one observation.

    Returns ``(resp, respPair, q, q_lat, snr, y_trains_w, reallocate)`` of the accepted
    proposal (``reallocate`` is False only for an accepted birth), or the unchanged inputs
    with ``reallocate=True`` when no proposal was accepted. ``reallocate_`` is unused.
    """
    if (getattr(self, '_offline_observations', None) is None
            or len(self._offline_observations) != len(y_trains)):
        _proposal_search.initialize(self, y_trains)
    data = _Data(x_trains, y_trains, startPi, transPi, reparam)
    warp = _Warp(*self.warp_batch_by_resp_amtgp_cached(
        x_trains=x_trains, y_trains=y_trains, resp_temp=resp, f_ind_old=self.f_ind_old))
    if torch.mean(q_) == 0.0:
        snr_ = _fit_first_cluster(self, data, warp, resp, q_, q_lat_, M)
    current = _Fit(resp, respPair, q_, q_lat_, snr_)
    members = _cluster_members(self, resp, M)
    representers = torch.clone(self.f_ind_old)
    representer_scores = _representer_scores(self, data, warp, members, representers, q_, M)
    if M > 1:
        result = _try_reallocation(self, M, data, warp, current, representer_scores, representers)
        if result is not None:
            return result
    if self.max_models is not None and M >= self.max_models:
        self._iteration_birth_search_complete = True
        return resp, respPair, q_, q_lat_, snr_, y_trains_w_, True
    seeds = _birth_seeds(self, current, representer_scores, representers, members, M)
    baseline_warp_results = (dict(getattr(self, '_flow_offline_posteriors', {}))
                             if getattr(self, '_birth_diagnostic_limit', 0) else {})
    # Each proposal adds an empty slot (the newborn) to the representer and current scores.
    resp_, respPair_, *seeded = self.new_group(resp, respPair, torch.clone(representer_scores),
                                               torch.clone(q_lat_), torch.clone(snr_))
    _, _, *widened = self.new_group(resp, respPair, torch.clone(q_), torch.clone(q_lat_), torch.clone(snr_))
    seeded, widened = _Fit(resp_, respPair_, *seeded), _Fit(resp_, respPair_, *widened)
    M = M + 1
    representers = torch.zeros(M, device=resp.device).long()
    representers[:self.f_ind_old.shape[0]] = torch.clone(self.f_ind_old)
    attempted = set()
    for seed in torch.tensor(seeds, dtype=torch.long, device=resp.device):
        if len(attempted) == len(seeds):
            break
        parent = next((m for m in range(M - 1) if seed in members[m]), None)
        if parent is None:
            parent = torch.argmax(resp[seed])
        beat = int(seed.item())
        if seed == representers[parent] or beat in attempted:
            continue
        attempted.add(beat)
        if hasattr(self, '_iteration_birth_candidates'):
            self._iteration_birth_candidates.append(beat)
        result = _try_birth(self, M, data, current, seeded, widened, representers, seed, parent,
                            f'{len(attempted)}/{len(seeds)}', baseline_warp_results)
        if result is not None:
            return result
    self._iteration_birth_search_complete = True
    return resp, respPair, q_, q_lat_, snr_, y_trains_w_, True


def estimate_q_all(self, M, x_trains, y_trains, y_trains_w_, resp, respPair, q_, q_lat_, snr_, startPi, transPi,
                   q_def, elbo_def, gpmodels=None, reparam=False, post=True, f_ind_old=None):
    """ Internal method to converge the ELBO using the most recent assignation of the examples.
    """
    if gpmodels is None:
        gpmodels = self.gpmodels
    if f_ind_old is None:
        f_ind_old = self.f_ind_old
    q = torch.zeros((len(x_trains), M, self.n_outputs), device=self.device) + torch.min(q_) * 2.0
    q_lat = torch.zeros((len(x_trains), M, self.n_outputs), device=self.device)  # + torch.min(q_lat_) * 2.0
    snr_aux = torch.clone(snr_)
    resp_temp, respPair_temp, reorder = _sort_by_mass(
        *_assign(self, self.weight_mean(q_, snr_aux), startPi, transPi))
    y_trains_w, x_w, liks = self.warp_batch_by_resp_amtgp_cached(
        x_trains=x_trains,
        y_trains=y_trains,
        resp_temp=resp_temp,
        f_ind_old=f_ind_old
    )
    data, warp = _Data(x_trains, y_trains, startPi, transPi, reparam), _Warp(y_trains_w, x_w, liks)
    indexes_ = [[] for _ in range(self.n_outputs)]
    gpmodels_temp = [[] for _ in range(self.n_outputs)]
    for ld in range(self.n_outputs):
        for m in range(M):
            indexes_[ld].append(_owned_indices(resp_temp, m).int())
            if len(gpmodels[ld]) > reorder[m]:
                gp = gpmodels[ld][reorder[m]]
                gp_indexes = torch.tensor(gp.indexes, device=indexes_[ld][m].device).int()
                if not torch.equal(indexes_[ld][m], gp_indexes):
                    gp = self.gpmodel_deepcopy(gpmodels[ld][reorder[m]])
                    if gp.fitted:
                        if reparam:
                            gp.reinit_LDS(save_last=False)
                            gp.reinit_GP(save_last=False)
                        else:
                            gp.reinit_LDS(save_last=True)
                            gp.reinit_GP(save_last=False)
                    else:
                        # No added indexes so createtemp
                        gp = self.create_gp_default(i=reorder[m])
                    q[:, m, ld], q_lat[:, m, ld], snr_aux[:, m, ld] = _refit_and_score(
                        self, gp, data, warp, resp_temp[:, m], ld, reorder[m],
                        q=q_[:, reorder[m], ld], q_lat=q_lat_[:, reorder[m], ld])
                else:
                    gp = gpmodels[ld][reorder[m]]
                    q[:, m, ld] = q_[:, reorder[m], ld]
                    q_lat[:, m, ld] = q_lat_[:, reorder[m], ld]
                    snr_aux[:, m, ld] = torch.clone(snr_[:, m, ld])
            else:
                # New GP to add
                gp = self.create_gp_default(i=reorder[m])
                if len(indexes_[ld][m]) > 0.0:
                    q[:, m, ld], q_lat[:, m, ld], snr_aux[:, m, ld] = _refit_and_score(
                        self, gp, data, warp, resp_temp[:, m], ld, reorder[m],
                        q=q_[:, reorder[m], ld], q_lat=q_lat[:, reorder[m], ld])
                else:
                    q[:, m, ld] = q_[:, m, ld]
                    q_lat[:, m, ld] = q_lat_[:, m, ld]
                    snr_aux[:, m, ld] = torch.zeros(snr_.shape[0])
            gpmodels_temp[ld].append(gp)

    _log(self, ">>> Q_all_loop -------")
    q_bas, elbo_bas = self.compute_q_elbo(resp, respPair, self.weight_mean(q_, snr_),
                                          self.weight_mean(q_lat_, snr_), gpmodels, self.M, snr=snr_, post=post)
    q_bas_post, elbo_post = self.compute_q_elbo(resp_temp, respPair_temp, self.weight_mean(q, snr_aux),
                                                self.weight_mean(q_lat, snr_aux), gpmodels_temp, M, snr=snr_aux,
                                                post=post)
    if torch.all(_cluster_occupied(self, resp_temp)):
        if _reallocation_improves(q_bas + elbo_bas, q_bas_post + elbo_post):
            # self.gpmodels = gpmodels_temp
            if len(reorder) == self.M:
                _synchronize_cluster_slots(self, reorder, gpmodels_temp)
            y_trains_w = y_trains_w[:,:,:,reorder]
            if reorder.shape[0] == self.f_ind_old.shape[0]:
                self.x_w = x_w[:, :, :, reorder]
                self.liks = liks[:, reorder, :]
                self.f_ind_old = f_ind_old[reorder]
                self.y_w = y_trains_w
                self.y_train = self.select_assigned_warp(y_trains_w, resp_temp)
            self.snr_norm = self.normalize_snr(snr_aux)
            return resp_temp, respPair_temp, q, q_lat, snr_aux, y_trains_w, gpmodels_temp
        else:
            return resp, respPair, q_, q_lat_, snr_, y_trains_w_, gpmodels
    else:
        _log(self, f">>> Possible emergency reallocation. Prev ----:\n Q_em: {q_def}, Elbo: {elbo_def}")
        if (_reallocation_improves(q_def + elbo_def, q_bas_post + elbo_post)
                and _reallocation_improves(q_bas + elbo_bas, q_bas_post + elbo_post)
                and not torch.count_nonzero(resp_temp[:, -1])):
            _log(self, "Emergency reallocation and removing last group.")
            resp_temp, respPair_temp, q, q_lat, snr_aux, y_trains_w, gpmodels_temp = (
                _commit_emergency_deletion(
                    self, resp_temp, respPair_temp, q, q_lat, snr_aux,
                    gpmodels_temp, y_trains_w, x_w, liks, reorder, f_ind_old))
            return resp_temp, respPair_temp, q, q_lat, snr_aux, y_trains_w, gpmodels_temp
        else:
            _log(self, "Bad estimation")
            return resp, respPair, q_, q_lat_, snr_, y_trains_w, gpmodels


def _current_cluster_scores(self, x_trains, y_trains, point_warp):
    """Score observations against the current clusters without refitting them; also return their SNR."""
    q = (_point_warp_classification_scores(self, x_trains, y_trains)
         if point_warp else torch.zeros(y_trains.shape[0], self.M, self.n_outputs))
    snr = torch.zeros(y_trains.shape[0], self.M, self.n_outputs)
    for ld in range(self.n_outputs):
        for m in range(self.M):
            gp = self.gpmodels[ld][m]
            if not point_warp:
                for i in range(y_trains.shape[0]):
                    q[i, m, ld] = gp.log_sq_error(x_trains[i], y_trains[i, :, [ld]], i=-1)
            snr[:, m, ld] = self.compute_snr(y_trains[:, :, ld], gp)
    return q, snr


def _refresh_warp(self, x_trains, y_trains, resp, f_ind_old):
    """Recompute the cached warps for ``resp`` and store them on the model; return (y_w, x_w)."""
    y_w, x_w, liks = self.warp_batch_by_resp_amtgp_cached(
        x_trains=x_trains, y_trains=y_trains, resp_temp=resp, f_ind_old=f_ind_old)
    self.x_w, self.y_w, self.liks = x_w, y_w, liks
    return y_w, x_w


def _has_shared_terms(self):
    """Whether emissions share an observation model or transition parameters across clusters."""
    return self.observation_scope == 'shared' or self.transition_policies


def _rescore_shared(self, x_trains, y_trains, q, q_lat, M):
    """Rescore every cluster on the observation grids after a shared update."""
    for ld in range(self.n_outputs):
        for m in range(M):
            q[:, m, ld] = self.gpmodels[ld][m].compute_sq_err_all(x_trains, y_trains[:, :, [ld]])
            if self.transition_policies:
                q_lat[:, m, ld] = self.gpmodels[ld][m].compute_q_lat_all(x_trains)


def _update_shared_with_flow(self, x_trains, y_trains, resp, q, q_lat, M, f_ind_old):
    """Shared update under point warps: re-warp, then rescore every cluster on its warped grids."""
    self.update_shared_observation(resp)
    y_w, x_w = _refresh_warp(self, x_trains, y_trains, resp, f_ind_old)
    for ld in range(self.n_outputs):
        for m in range(M):
            gp = self.gpmodels[ld][m]
            grids = _flow_inputs(self, x_trains, x_w, ld, m)
            q[:, m, ld] = _flow_score(self, gp, gp.compute_sq_err_all(grids, y_trains[:, :, [ld]]), y_trains, ld, m)
            if self.transition_policies:
                q_lat[:, m, ld] = gp.compute_q_lat_all(grids)
    return y_w


def classify_batch(self, x_trains, y_trains, learning=False, it_limit=None, warp=False):
    """Assign new observations to the fitted clusters.

    With ``learning=False`` the model is unchanged and MAP labels are returned. With
    ``learning=True`` the observations are appended to the training batch, every
    cluster is refitted on the joint responsibilities and the offline schedule continues.
    """
    if getattr(self, 'transition_topology', 'ergodic') != 'ergodic':
        raise ValueError('Ordered topology does not support legacy batch classification')
    warp = _alignment.configured(self).enabled(warp)
    point_warp = warp and getattr(self.alignment, 'supports_batch_lds_input_warp', False)
    if warp and getattr(self.alignment, 'uses_candidate_input_warp', False) and not point_warp:
        raise NotImplementedError('GP-flow input warps are supported by offline.fit, not classify_batch')
    x_trains = self.cond_cuda(self.cond_to_torch(x_trains))
    y_trains = self.cond_cuda(self.cond_to_torch(y_trains))
    if not learning:
        q, snr = _current_cluster_scores(self, x_trains, y_trains, point_warp)
        transPi = (self.hdp.classification_log_transitions(self.M, self.transTheta)
                   if self.hmm_switch else self.hdp.iid_log_transitions(self.M))
        startPi = (self.hdp.classification_log_start(self.M, self.startTheta)
                   if self.hmm_switch else self.hdp.expected_log_iid_weights(self.M))
        q_norm, _ = self.LogLik(self.weight_mean(q, snr))
        alpha, beta, margprob = assignment_messages(self, startPi, transPi, q_norm)
        resplog, _ = self.LogLik(state_log_weights(alpha, beta, margprob), axis=1)
        return torch.argmax(self._safe_exp(resplog), dim=1)

    # Learning: score the new block against the current clusters, append it to the training batch.
    q_new, snr_new = _current_cluster_scores(self, x_trains, y_trains, point_warp)
    transPi = (self.hdp.batch_log_transitions(self.M, self.transTheta) if self.hmm_switch
               else self.hdp.iid_log_transitions(self.M))
    startPi = (self.hdp.batch_log_start(self.M, self.startTheta) if self.hmm_switch
               else self.hdp.expected_log_iid_weights(self.M))
    resp_new, respPair_new = _assign(self, self.weight_mean(q_new, snr_new), startPi, transPi)
    x_trains = torch.concatenate([self.x_train, x_trains])
    y_trains = torch.concatenate([self.y_train, y_trains])
    _proposal_search.initialize(self, y_trains)
    y_trains_w = y_trains
    self.T = y_trains.shape[0]
    resp = torch.concatenate([self.resp_last, resp_new])
    respPair = torch.concatenate([self.respPair_last, respPair_new])
    if self.hard_assignments:
        # The appended block now belongs to the same sequence: include its
        # boundary transition and repair any pre-fix retained hard pairs.
        respPair = hard_pairs(resp)
    self.snr_norm = torch.concatenate([self.snr_norm, self.normalize_snr(snr_new)])
    if point_warp:
        self.warp = True
        y_trains_w, x_w = _refresh_warp(self, x_trains, y_trains, resp, self.f_ind_old)
    resp, respPair, reorder = _sort_by_mass(resp, respPair)
    startPi = startPi[reorder]
    transPi = transPi[reorder][:, reorder]

    # Refit every cluster from scratch on the joint batch.
    q = torch.zeros(y_trains.shape[0], self.M, self.n_outputs)
    q_lat = torch.zeros(y_trains.shape[0], self.M, self.n_outputs)
    snr = torch.zeros(y_trains.shape[0], self.M, self.n_outputs)
    gpmodels_temp = [[] for _ in range(self.n_outputs)]
    for ld in range(self.n_outputs):
        for m in range(self.M):
            gp = _reset(self.gpmodel_deepcopy(self.gpmodels[ld][reorder[m]]))
            if point_warp:
                candidate = int(reorder[m])
                q[:, m, ld], q_lat[:, m, ld] = _fit_emission(
                    self, gp, x_trains, y_trains[:, :, [ld]], resp[:, m], x_w, ld, candidate)
                q[:, m, ld] = _flow_score(self, gp, q[:, m, ld], y_trains, ld, candidate)
            else:
                q[:, m, ld], q_lat[:, m, ld] = gp.full_pass_weighted(x_trains, y_trains[:, :, [ld]], resp[:, m])
            snr[:, m, ld] = self.compute_snr(y_trains[:, :, ld], gp)
            gpmodels_temp[ld].append(gp)
    self.gpmodels = gpmodels_temp
    _synchronize_cluster_slots(self, reorder, gpmodels_temp)
    self.f_ind_old = self.f_ind_old[reorder]
    if point_warp and _has_shared_terms(self):
        y_trains_w = _update_shared_with_flow(self, x_trains, y_trains, resp, q, q_lat, self.M, self.f_ind_old)
    resp, respPair = _assign(self, self.weight_mean(q, snr), startPi, transPi)

    # Continue the offline schedule on the joint batch.
    startStateCount = self.cond_cuda(resp[0])
    transStateCount = self.cond_cuda(self.hdp.transition_counts(respPair))
    reallocate = False
    elbo = self.elbo_last
    iteration = 0
    warp_computed = False
    while True:
        self._proposal_iteration = iteration
        resp, respPair, q, q_lat, snr, end = self.refill(resp, respPair, startStateCount, transStateCount, q,
                                                         q_lat, snr)
        M = self.M
        if end:
            break
        _log(self, f'\n=== Offline iteration {iteration + 1} (classification learning) ===', flush=True)
        resp, respPair, q, q_lat, snr, y_trains_w, reallocate = self.variational_local_terms_batch(
            M, x_trains, y_trains, y_trains_w, self.transTheta, self.startTheta, resp, respPair, q, q_lat, snr,
            reallocate)
        if resp.shape[1] > M:
            self.M = M + 1
            M = self.M
        startStateCount, transStateCount, self.trans_A = _update_hdp_after_step(self, resp, respPair, M)
        if self.T <= 1:
            break
        elbo_ = self.calcELBO_NonlinearTerms(resp=self.cond_to_numpy(self.cond_cpu(resp)),
                                             respPair=self.cond_to_numpy(self.cond_cpu(respPair)))
        q_obs, elbo_lin = self.compute_q_elbo(resp, respPair, self.weight_mean(q), self.weight_mean(q_lat),
                                              self.gpmodels, self.M, snr='saved', post=False,
                                              birth_score=False)
        elbo_ = elbo_ + elbo_lin + q_obs
        if self.verbose:
            _log(self, f'Iteration {iteration + 1}: ELBO={float(elbo_):.6g}, '
                 f'delta_ELBO={float(elbo_ - elbo):+.6g}, '
                 f'responsibilities={resp.sum(0).detach().cpu().tolist()}', flush=True)
        iteration = iteration + 1
        resp_group = torch.sum(resp, dim=0)
        self.train_elbo.append(elbo_)
        self.resp_assigned.append(torch.argmax(resp, dim=1))
        self.q_last, self.q_lat_last, self.snr_last = q, q_lat, snr
        self.startStateCount_last, self.transStateCount_last = startStateCount, transStateCount
        self.resp_last, self.respPair_last = resp, respPair
        self.x_train, self.y_train = x_trains, y_trains
        self.y_w = y_trains_w
        self.elbo_last = elbo_
        if it_limit is not None and iteration >= it_limit:
            break
        repeated = (len(self.resp_assigned) > 1
                    and self.resp_assigned[-2].shape[0] == self.resp_assigned[-1].shape[0]
                    and torch.all(self.resp_assigned[-2] == self.resp_assigned[-1]))
        if not (torch.where(resp_group == 0.0)[0].shape[0] > 1.0 or repeated):
            elbo = elbo_
            self.y_train = y_trains
        elif warp_computed or not warp:
            if not warp:
                self.y_train = y_trains
            break
        else:
            # Stopped once without warps: warp the current state and run one more round.
            elbo = elbo_
            q, q_lat, warp_computed, _ = self.compute_warp_actual_state(x_trains, y_trains, q=q, q_lat=q_lat)


def _fit_labelled_clusters(self, x_trains, y_trains, resp, q, q_lat, snr, M, *, fresh=False):
    """Fit each cluster on its labels, using untouched priors or resetting an existing model."""
    for ld in range(self.n_outputs):
        for m in range(M):
            gp = (self.gpmodels[ld][m] if fresh else
                  _reset(self.gpmodel_deepcopy(self.gpmodels[0][0]), warm_start=False))
            q[:, m, ld], q_lat[:, m, ld] = gp.full_pass_weighted(x_trains, y_trains[:, :, [ld]], resp[:, m])
            snr[:, m, ld] = self.compute_snr(y_trains[:, :, ld], gp)
            self.gpmodels[ld][m] = gp


def fit_labels(self, x_trains, y_trains, labels, M, warp=False):
    """Fit the model to a given labelling with ``M`` clusters (no proposal search).

    Every cluster is fitted on the observations with its label, then the HDP global
    parameters, representers and ELBO are set from that partition.
    """
    if getattr(self, 'transition_topology', 'ergodic') != 'ergodic':
        raise ValueError('Ordered topology does not support legacy label-conditioned fitting')
    warp = _alignment.configured(self).enabled(warp)
    point_warp = warp and getattr(self.alignment, 'supports_batch_lds_input_warp', False)
    if warp and getattr(self.alignment, 'uses_candidate_input_warp', False) and not point_warp:
        raise NotImplementedError('GP-flow input warps are supported by offline.fit, not fit_labels')
    self.warp = warp
    assert y_trains.shape[2] == self.n_outputs
    y_trains = self.cond_cuda(self.cond_to_torch(y_trains))
    x_trains = self.cond_cuda(self.cond_to_torch(x_trains))
    if M != self.M:
        gp = self.gpmodels[0][0]
        self.gpmodels = [[] for _ in range(self.n_outputs)]
        for ld in range(self.n_outputs):
            for m in range(M):
                self.gpmodels[ld].append(self.gpmodel_deepcopy(gp))
                self.wp_sys[ld].append(self.create_wp_sys_default())
    self.M = M
    self.T = y_trains.shape[0]
    self.y_train = y_trains
    self.x_train = x_trains
    self.y = y_trains
    self.model_type = [self.model_type[0]] * M
    resp, respPair = from_labels(labels, M, y_trains)
    q = torch.zeros(y_trains.shape[0], M, self.n_outputs)
    q_lat = torch.zeros(y_trains.shape[0], M, self.n_outputs)
    snr = torch.zeros(y_trains.shape[0], M, self.n_outputs)
    _fit_labelled_clusters(self, x_trains, y_trains, resp, q, q_lat, snr, M)
    if _has_shared_terms(self):
        self.update_shared_observation(resp)
        _rescore_shared(self, x_trains, y_trains, q, q_lat, M)
    if point_warp:
        # Refit on the point-warped grids, starting from the label fit above.
        _, x_w = _refresh_warp(self, x_trains, y_trains, resp, getattr(self, 'f_ind_old', None))
        for ld in range(self.n_outputs):
            for m in range(M):
                gp = _reset(self.gpmodel_deepcopy(self.gpmodels[ld][m]), warm_start=False)
                q[:, m, ld], q_lat[:, m, ld] = _fit_emission(
                    self, gp, x_trains, y_trains[:, :, [ld]], resp[:, m], x_w, ld, m)
                q[:, m, ld] = _flow_score(self, gp, q[:, m, ld], y_trains, ld, m)
                snr[:, m, ld] = self.compute_snr(y_trains[:, :, ld], gp)
                self.gpmodels[ld][m] = gp
        if _has_shared_terms(self):
            _update_shared_with_flow(self, x_trains, y_trains, resp, q, q_lat, M, getattr(self, 'f_ind_old', None))
    elif warp:
        # Warp every observation towards its labelled cluster, then refit on the warped data.
        q, q_lat, _, y_trains = self.compute_warp_actual_state(x_trains, y_trains, q=q, q_lat=q_lat)
        _fit_labelled_clusters(self, x_trains, y_trains, resp, q, q_lat, snr, M)
        if _has_shared_terms(self):
            self.update_shared_observation(resp)
            _rescore_shared(self, x_trains, y_trains, q, q_lat, M)
    self.q.append(q)
    # HDP global parameters from the label counts.
    startStateCount = self.cond_cuda(torch.clone(resp)[0])
    transStateCount = self.cond_cuda(self.hdp.transition_counts(torch.clone(respPair)))
    resp, respPair, q, q_lat, snr, end = self.refill(resp, respPair, startStateCount, transStateCount, q, q_lat,
                                                     snr)
    if self.hmm_switch:
        _fit_hdp_theta(self, M, transStateCount, startStateCount)
    else:
        self.hdp.update_iid_weights(resp)
    self.trans_A = (self.hdp.batch_log_transitions(M, self.transTheta) if self.hmm_switch
                    else self.hdp.iid_log_transitions(M))
    self.resp_assigned.append(torch.argmax(resp, dim=1))
    self.q_last, self.q_lat_last, self.snr_last = q, q_lat, snr
    self.startStateCount_last, self.transStateCount_last = startStateCount, transStateCount
    self.resp_last, self.respPair_last = resp, respPair
    self.snr_norm = self.normalize_snr(snr)
    # Representer of each cluster: its best-scoring labelled observation.
    self.f_ind_old = torch.zeros(M, device=self.device).long()
    for m in range(self.M):
        ind = self.gpmodels[0][m].indexes
        self.f_ind_old[m] = ind[torch.argmax(self.weight_mean(q, snr)[ind, m]).long()]
    elbo_ = self.calcELBO_NonlinearTerms(resp=self.cond_to_numpy(self.cond_cpu(resp)),
                                         respPair=self.cond_to_numpy(self.cond_cpu(respPair)))
    q_obs, elbo_lin = self.compute_q_elbo(resp, respPair, self.weight_mean(q), self.weight_mean(q_lat),
                                          self.gpmodels, self.M, snr='saved', post=False,
                                          birth_score=False)
    elbo_ = elbo_ + elbo_lin + q_obs
    _log(self, '\n-------ELBO:' + str(elbo_) + '-------')
    self.elbo_last = elbo_
