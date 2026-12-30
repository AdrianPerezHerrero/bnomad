"""Transactional offline split/merge search using the native GP/LDS and HDP.

Only proposal construction and orchestration live here. Filtering, smoothing,
parameter learning, warp scores, messages and objective terms retain their
existing implementations in the corresponding components. The legacy optimizer
in _offline is deliberately independent of this opt-in strategy.
"""
from copy import copy, deepcopy
from array import array
from hashlib import blake2b
import math

import torch

from ..dynamics import _shared_state
from ..model._clusters import copy_emission, synchronize_cluster_slots
from . import _offline as legacy
from ._birth_diagnostics import capture_seed, capture_refit
from ._messages import assignment_messages, state_log_weights
from ._assignments import from_labels, from_log_marginals
from ..hdp import _recurrence, _topology
from . import _ordered_messages, _proposal_search


def _partition_key(resp, pair=None, *, path_cache=None):
    """Compact MAP membership key, invariant to any permutation of cluster slots.

    The first observed member names each group. Occupancy totals alone cannot
    distinguish partitions, and slot numbers change when components are merged.
    Deliberately omit parameters/representers so refitting cannot disguise a
    structural cycle. Soft-weight refinement is still unrestricted.
    """
    names = {}
    labels = (resp.argmax(1) if pair is None else
              _ordered_messages.posterior_path(resp, pair, cache=path_cache)).detach().cpu().tolist()
    canonical = array('q', (names.setdefault(label, len(names)) for label in labels))
    return blake2b(canonical.tobytes(), digest_size=16).digest()


def _encoder_gain(state):
    """ELBO gain of the shared emission update that produced this state, if any."""
    gains = [float(policy.last_gain) for policy in getattr(state, 'observation_policies', ())
             if hasattr(policy, 'last_gain')]
    return max(gains) if gains else None


def _convergence(previous, current, accepted, streak):
    """Plateau only on stable full assignments, small gains and no structure move.

    A learned shared encoder must also have settled: its last update may gain no
    more than the score tolerance.
    """
    before, after = float(previous._split_merge_score), float(current._split_merge_score)
    tolerance = 1e-6 + getattr(current, 'split_merge_score_rtol', 1e-3) * max(1., abs(before), abs(after))
    finite = math.isfinite(before) and math.isfinite(after)
    assignments_stable = (not accepted
        and previous.resp_last.shape == current.resp_last.shape
        and previous.respPair_last.shape == current.respPair_last.shape
        and bool(torch.allclose(previous.resp_last, current.resp_last, atol=1e-6, rtol=0))
        and bool(torch.allclose(previous.respPair_last, current.respPair_last, atol=1e-6, rtol=0)))
    small_change = finite and abs(after - before) <= tolerance
    encoder_gain = _encoder_gain(current)
    encoder_settled = encoder_gain is None or encoder_gain <= tolerance
    streak = streak + 1 if assignments_stable and small_change and encoder_settled else 0
    return streak, {'assignments_stable': assignments_stable,
                    'score_change': after - before, 'score_tolerance': tolerance,
                    'encoder_gain': encoder_gain,
                    'stable_iterations': streak,
                    'patience': getattr(current, 'split_merge_stability_patience', 3)}


def _stopping_fields(convergence, *extra):
    """Score change, tolerance and, with a learned shared encoder, its last gain."""
    fields = [f'delta_score={convergence["score_change"]:+.6g}',
              f'tolerance={convergence["score_tolerance"]:.6g}']
    if convergence['encoder_gain'] is not None:
        fields.append(f'encoder_gain={convergence["encoder_gain"]:.6g}')
    return '; '.join(fields + list(extra))


def _selection_period(state):
    """Iterations after which proposals drawn from an unchanged state repeat.

    Only quota-selected family search depends on the iteration counter.
    """
    from ._proposal_quotas import canonical_name, period
    if canonical_name(getattr(state, 'offline_candidate_search', 'combined')) not in ('combined', 'dynamics'):
        return 1
    from ._proposal_families import weights
    return period(weights(state))


def _proposal_features(state):
    """Fixed, cluster-independent coordinates for inexpensive split ranking.

    Prefer the shared noise-aware geometry. The original search uses a common
    affine analysis map or waveforms, with a local compact-projection RNG that
    never touches inference's random state.
    """
    from ..emissions._fixed_observation import AffineGaussianObservation

    geometry = getattr(state, '_offline_proposal_geometry', None)
    if geometry is not None:
        return geometry.features
    values = state._split_merge_y.detach()
    outputs = []
    for output, models in enumerate(state.gpmodels):
        model = getattr(models[0], 'fixed_observation_model', None)
        if getattr(models[0], 'factor_analysis', False):
            # Ranking coordinates must not drift with one cluster's learned
            # loading/noise; retain the common affine initialization here.
            model = state.fixed_observation_model
        data = values[:, :, output]
        if isinstance(model, AffineGaussianObservation):
            decoder = torch.tensor(model.C.copy(), dtype=data.dtype, device=data.device)
            offset = torch.tensor(model.offset.copy(), dtype=data.dtype, device=data.device)
            data = (data - offset) @ torch.linalg.pinv(decoder).T
        outputs.append(data)
    features = torch.cat(outputs, dim=1)
    features = features - features.mean(0)
    scale = features.std(0, unbiased=False)
    active = scale > torch.finfo(features.dtype).eps * scale.max().clamp_min(1.)
    if not bool(active.any()):
        return features[:, :1] * 0
    features = features[:, active] / scale[active]
    if features.shape[1] > 20:
        generator = torch.Generator(device=features.device).manual_seed(0)
        basis = torch.randn((features.shape[1], 20), generator=generator,
                            dtype=features.dtype, device=features.device)
        basis, _ = torch.linalg.qr(basis, mode='reduced')
        features = features @ basis
        features = (features - features.mean(0)) / features.std(0, unbiased=False).clamp_min(1e-8)
    return features


def _warps(work, previous, sources):
    """Reuse DTW posteriors with unchanged observation references/hyperparameters."""
    x, y, resp = work.x_train, work._split_merge_y, work.resp_last
    if not (work.warp and getattr(work.alignment, 'supports_batch_lds_input_warp', False)):
        return work.warp_batch_by_resp_amtgp_cached(x, y, resp, work.f_ind_old)
    cached = getattr(previous, '_flow_offline_posteriors', {})
    references = getattr(previous, '_dtw_offline_references', {})
    results, refs, missing = {}, {}, []
    for cluster, source in enumerate(sources):
        ref = references.get(source)
        if (ref is not None and ref['index'] == int(work.f_ind_old[cluster])
                and all((row, source) in cached for row in range(work.T))):
            refs[cluster] = ref
            results.update({(row, cluster): cached[row, source] for row in range(work.T)})
        else:
            missing.append(cluster)
    if missing:
        probe = copy(work)
        probe.gpmodels = [[output[k] for k in missing] for output in work.gpmodels]
        probe.wp_sys = [[output[k] for k in missing] for output in work.wp_sys]
        probe.warp_batch_by_resp_amtgp_cached(x, y, resp[:, missing], work.f_ind_old[missing])
        for local, cluster in enumerate(missing):
            refs[cluster] = probe._dtw_offline_references[local]
            results.update({(row, cluster): probe._flow_offline_posteriors[row, local]
                            for row in range(work.T)})
    work._flow_offline_posteriors, work._dtw_offline_references = results, refs
    offsets = torch.stack([torch.stack([results[row, k].mean_displacement
        .expand(-1, work.n_outputs) for k in range(work.M)], dim=-1)
        for row in range(work.T)])
    return y.unsqueeze(-1).expand(-1, -1, -1, work.M), offsets, y.new_zeros((work.T, work.M, work.n_outputs))


def _fit_transitions(work, pair):
    """Optimize the native HDP factors for these weighted transitions."""
    layout = getattr(work, '_population', None)
    if layout is not None and layout.options.transition_concentration is not None:
        from ..population import _fit_rows
        return _fit_rows(work, pair, _fit_global)
    _fit_global(work, work.hdp.transition_counts(pair))


def _fit_global(work, counts):
    count = work.M
    work.transStateCount_last = counts
    work.reinit_global_params(count, work.transStateCount_last, work.startStateCount_last)
    for _ in range(2):
        work.transTheta, work.startTheta = work._calcThetaFull(
            work.transStateCount_last, work.startStateCount_last, count + 1)
        work.rho, work.omega = work.find_optimum_rhoOmega()
    work.transTheta, work.startTheta = work._calcThetaFull(
        work.transStateCount_last, work.startStateCount_last, count + 1)
    work.trans_A = work.hdp.stored_log_transitions(count, work.transTheta)


def _redraw_change(current, previous):
    """Mean absolute change in self-redraw mass per transition, without cancellation."""
    change = current[1:].diagonal(dim1=1, dim2=2) - previous[1:].diagonal(dim1=1, dim2=2)
    return float(change.abs().sum()) / max(1, len(current) - 1)


def _fit_gated_transitions(work, pair, rounds=50, *, resume=False):
    """Alternate gate, HDP rows and optional shared path at fixed assignments.

    Start with every self-transition persisting, so that only label changes are
    redraws. A self-transition moves to the HDP as far as its row supports it.
    """
    moments = _recurrence.all_moments(work)
    coupled = _recurrence.coupled(work)
    if coupled:
        path = work.gpmodels[0][0]._shared_path
    if work._gates is None:
        work._gates = _recurrence.initial_gates(work)
    if resume:
        # Same assignments and same HDP rows. Recover the exact last q(u)
        # rather than restarting the fixed point at zero self-redraw mass.
        redraws = pair.clone()
        redraws.diagonal(dim1=1, dim2=2).copy_(work._pending_redraws)
    else:
        redraws = pair.clone()
        torch.diagonal(redraws, dim1=1, dim2=2).zero_()
        _fit_transitions(work, redraws)
    gates = work._gates
    for iteration in range(1, rounds + 1):
        weights_stable = gates.fit(moments, pair, work.trans_A)
        previous, redraws = redraws, gates.redraws(pair, work.trans_A)
        change = _redraw_change(redraws, previous)
        if change:
            _fit_transitions(work, redraws)
        path_stable = True
        if coupled:
            updated = _shared_state.smooth(work.gpmodels[0], work._split_merge_y[:, :, 0], work.resp_last,
                                           gate_potential=gates.path_potential(pair, redraws),
                                           drift_gate=getattr(work, '_drift_gate', None))
            path_stable = _shared_state.close(path, updated)
            path = updated
            moments = _recurrence.all_moments(work, path=path)
            gates.update_moments(moments)
        # A new row or trajectory can move q(u) again. The counts and score
        # retain the same explicit q(u), including when we hit the safety cap.
        residual = _redraw_change(gates.redraws(pair, work.trans_A), redraws)
        converged = weights_stable and path_stable and max(change, residual) <= _recurrence.TOLERANCE
        if converged:
            break
    previous_rounds = work._gate_convergence['iterations'] if resume else 0
    work._gate_convergence = dict(iterations=previous_rounds + iteration, converged=converged,
                                  redraw_change=change, redraw_residual=residual, path_stable=path_stable,
                                  weights_stable=weights_stable)
    if coupled:
        work._pending_redraws = None if converged else redraws.diagonal(dim1=1, dim2=2).clone()
        _shared_state._publish(work, path, work.resp_last)
        for k, gp in enumerate(work.gpmodels[0]):
            work.q_last[:, k, 0] = _shared_state.observation_scores(gp, work._split_merge_y[:, :, 0])
            work.q_lat_last[:, k, 0] = _shared_state.latent_scores(gp)
    return redraws


def _transition_table(state):
    """Expected log transitions: one table, or one per step with a persistence gate."""
    return state._gates.transitions(state.trans_A) if _recurrence.enabled(state) else state.trans_A


def _score(work, *, resume_rounds=0):
    """Optimize native HDP factors and score the entire batch, entropy once."""
    resp, pair, count = work.resp_last, work.respPair_last, work.M
    gated = _recurrence.enabled(work)
    layout = getattr(work, '_population', None)
    work.startStateCount_last = resp[0] if layout is None else resp[layout.starts].sum(0)
    redraws = pair
    if gated:
        redraws = (_fit_gated_transitions(work, pair, resume_rounds, resume=True)
                   if resume_rounds else _fit_gated_transitions(
                       work, pair, rounds=getattr(work, 'gate_screen_rounds', None) or 50))
    elif work.hmm_switch:
        _fit_transitions(work, pair)
    else:
        work.transStateCount_last = work.hdp.transition_counts(pair)
        work.startStateCount_last = resp.sum(0)
        work.hdp.update_iid_weights(resp)
        work.trans_A = work.hdp.iid_log_transitions(count)
    # A recurrent shared path replaces the measurement scores during gate
    # fitting. Apply the code correction once, after that final smoothing pass.
    if hasattr(work, 'deep_koopman'):
        # E_q(a) log p(a|z) differs from scoring E[a] by a trace term.
        tau = resp.new_tensor(work.gpmodels[0][0].fixed_observation_model.expected_precision)
        work.q_last[:, :, 0] -= .5 * (work.deep_koopman.variance @ tau)[:, None]
    emission, other, parts = work.compute_q_elbo(
        resp, redraws, work.weight_mean(work.q_last, work.snr_last),
        work.weight_mean(work.q_lat_last, work.snr_last), work.gpmodels, count,
        snr=work.snr_last, post=False, verb=False, return_components=True)
    entropy = torch.as_tensor(work.calcELBO_NonlinearTerms(
        work.cond_to_numpy(work.cond_cpu(resp)), work.cond_to_numpy(work.cond_cpu(pair))),
        device=resp.device, dtype=resp.dtype)
    if hasattr(work, 'deep_koopman'):
        # Shared and constant across the entire proposal round.
        parts['reconstruction_entropy'] = work.deep_koopman.local_score
        emission = emission + work.deep_koopman.local_score
    work._split_merge_score = emission + other + entropy
    if gated:
        parts['gate'] = work._gates.elbo(pair, redraws)
        work._split_merge_score = work._split_merge_score + parts['gate']
    if getattr(work, '_drift_gate', None) is not None:
        # Together with the centered joint entropy in q_lat_last this is
        # H[q(x,r)] + E log p(r|b), conditional on background measurements.
        parts['drift_conditional'] = work.gpmodels[0][0]._shared_path.drift_log_density
        work._split_merge_score = work._split_merge_score + parts['drift_conditional']
    if layout is not None:
        from ..population import _baseline_cost
        from ..dynamics._population import cost
        adjustments = {}
        if layout.options.transition_concentration is not None:
            adjustments['patient_rows'] = work._row_correction
        if layout.options.baseline_scale:
            adjustments['patient_baselines'] = -_baseline_cost(work)
        if work._personal_active:
            ratio = float(parts['lds_raw'] / parts['lds']) if float(parts['lds']) else 1.
            adjustments['patient_dynamics'] = -cost(work, ratio)
        parts.update(adjustments)
        work._split_merge_score = work._split_merge_score + sum(adjustments.values())
    work.elbo_last = work._split_merge_score - parts['lds'] + parts['lds_raw']
    parts['chain_entropy'] = entropy
    work._split_merge_parts = {key: float(value) for key, value in parts.items()}


def _stage(previous, resp, pair, sources, *, force=False, initial=False, birth_seed=None, birth_slot=None,
           path_cache=None):
    """Fit an isolated proposal, copying posterior state only where necessary."""
    ordered = _topology.enabled(previous)
    if ordered:
        path = _ordered_messages.posterior_path(resp, pair, cache=path_cache)
        ownership = torch.nn.functional.one_hot(path, resp.shape[1]).to(resp)
        if not bool((ownership.sum(0) > 0).all()) or not bool((resp.sum(0) >= 1e-8).all()):
            return None
    else:
        ownership = resp
        if not bool(legacy._cluster_occupied(previous, resp).all()):
            return None
    work = copy(previous)
    # Global/list/cache writes in native helpers must stay in this transaction.
    work.__dict__ = {name: value.copy() if isinstance(value, (list, dict)) else value
                     for name, value in previous.__dict__.items()}
    work.M = resp.shape[1]
    work.observation_policies = deepcopy(previous.observation_policies)
    work.transition_policies = deepcopy(previous.transition_policies)
    if hasattr(work, '_population'):
        pair = pair.clone()
        pair[work._population.starts] = 0.
    work.resp_last, work.respPair_last = resp, pair
    sources = [int(source) for source in sources]
    if _recurrence.enabled(work) and previous._gates is not None:
        work._gates = previous._gates.select(sources)
    # Advanced indexing already allocates independent score arrays.
    work.q_last = previous.q_last[:, sources]
    work.q_lat_last = previous.q_lat_last[:, sources]
    work.snr_last = previous.snr_last[:, sources]
    preferred = previous.f_ind_old[sources].clone()
    if work.offline_representer_selection == 'sorted':
        preferred.fill_(-1)
    if birth_seed is not None:
        preferred[-1 if birth_slot is None else birth_slot] = birth_seed
    scores = work.weight_mean(work.q_last, work.snr_last)
    slots = torch.arange(work.M, device=resp.device)
    birth_source = (work.M-1 if birth_slot is None else birth_slot) if birth_seed is not None else None
    try:
        work.f_ind_old = legacy._fixed_representers(
            ownership, scores, preferred, slots, birth_source=birth_source)
    except RuntimeError as error:
        if str(error) != 'No distinct representative remains for this cluster':
            raise
        # Fixed references can outlive membership changes. An earlier slot can
        # then reserve a later singleton's only member. Repair only this failed
        # selection: retain owned seeds, and reselect stale ones from disjoint
        # MAP groups. Every occupied group consequently has an available beat.
        owners = ownership.argmax(1)
        valid = (preferred >= 0) & (preferred < len(resp))
        valid &= owners[preferred.clamp(0, len(resp) - 1)] == slots
        repaired = torch.where(valid, preferred, preferred.new_full((), -1))
        work.f_ind_old = legacy._fixed_representers(
            ownership, scores, repaired, slots, birth_source=birth_source)
        if work.verbose:
            changed_references = torch.where(work.f_ind_old != preferred)[0].tolist()
            print(f'Representative collision repaired: clusters={changed_references}; '
                  f'representatives={work.f_ind_old.tolist()}', flush=True)
    shared_path = _shared_state.enabled(work)  # any change of label moves the path of every cluster
    pooled = work.observation_scope == 'shared' or bool(work.transition_policies) or shared_path
    sampled_warp = work.warp and getattr(work.alignment, 'uses_posterior_flow', False)
    changed = [initial or force or pooled or sampled_warp
               or not previous.gpmodels[0][source].indexes
               or not torch.equal(resp[:, k], previous.resp_last[:, source])
               or (work.warp and int(work.f_ind_old[k]) != int(previous.f_ind_old[source]))
               for k, source in enumerate(sources)]
    owned = bool(work.observation_policies or work.transition_policies)
    # Changed components are reset before filtering. Keep full history for
    # every continuing component, including owned but unchanged copies.
    work.gpmodels = [[copy_emission(work, output[source], reset_trajectory=changed[k])
                      if changed[k] or owned else output[source]
                      for k, source in enumerate(sources)] for output in previous.gpmodels]
    synchronize_cluster_slots(work, sources, work.gpmodels)
    if work.warp:
        # Separate copies also for two children inheriting the same source slot.
        work.wp_sys = [[deepcopy(warper) for warper in output] for output in work.wp_sys]
    for output, models in enumerate(work.gpmodels):
        for cluster, gp in enumerate(models):
            if changed[cluster] or owned:
                source = previous.gpmodels[output][sources[cluster]]
                if hasattr(source, 'fixed_observation_model'):
                    gp.fixed_observation_model = source.fixed_observation_model
                    gp.gp.fixed_observation_model = source.fixed_observation_model
                if work.observation_policies:
                    work.observation_policies[output].attach(gp)
                if work.transition_policies:
                    work.transition_policies[output].attach(gp)
    work.y_w, work.x_w, work.liks = _warps(work, previous, sources)
    if hasattr(work, 'deep_koopman'):
        # Both routes update the pooled Sigma, including the update inside shared_state.fit.
        work.observation_policies[0].code_variance = work.deep_koopman.variance
    if shared_path:
        # Learn dynamics and decoder from a path conditioned on the inherited
        # gate factors. The scoring pass then optimizes them for this proposal.
        potential = None
        if _recurrence.coupled(work) and work._gates is not None:
            inherited = previous.trans_A[..., sources, :][..., sources]
            potential = work._gates.path_potential(pair, work._gates.redraws(pair, inherited))
        _shared_state.fit(work, resp, initial=initial, gate_potential=potential)
    for output, models in enumerate(work.gpmodels):
        for cluster, gp in enumerate(models):
            if shared_path or not changed[cluster]:
                continue
            if initial and work.share_gp and output > 0:
                gp = work.gpmodel_deepcopy(work.gpmodels[0][cluster])
                models[cluster] = gp
                if work.observation_policies:
                    work.observation_policies[output].attach(gp)
                if work.transition_policies:
                    work.transition_policies[output].attach(gp)
            gp.reinit_LDS(save_last=False, warm_start=not initial)
            gp.reinit_GP(save_last=False)
            observations = work.y_w[:, :, [output], cluster]
            work.q_last[:, cluster, output], work.q_lat_last[:, cluster, output] = legacy._fit_emission(
                work, gp, work.x_train, observations, resp[:, cluster], work.x_w, output, cluster,
                q=work.q_last[:, cluster, output], q_lat=work.q_lat_last[:, cluster, output],
                snr=work.snr_norm[:, output])
            work.q_last[:, cluster, output] = legacy._flow_score(
                work, gp, work.q_last[:, cluster, output], work._split_merge_y, output, cluster
            ) + work.liks[:, cluster, output]
            work.snr_last[:, cluster, output] = work.compute_snr(observations[:, :, 0], gp)
    if pooled and not _recurrence.coupled(work):
        if not shared_path:
            work.update_shared_observation(resp)
        for output, models in enumerate(work.gpmodels):
            for cluster, gp in enumerate(models):
                observations = work.y_w[:, :, [output], cluster]
                grids = legacy._flow_inputs(work, work.x_train, work.x_w, output, cluster)
                work.q_last[:, cluster, output] = legacy._flow_score(work, gp,
                    gp.compute_sq_err_all(grids, observations), work._split_merge_y, output, cluster
                ) + work.liks[:, cluster, output]
                work.q_lat_last[:, cluster, output] = gp.compute_q_lat_all(grids)
    work.snr_norm = work.normalize_snr(work.snr_last)
    work.y_train = work.select_assigned_warp(work.y_w, resp)
    _score(work)
    if not math.isfinite(float(work._split_merge_score)):
        raise FloatingPointError('Nonfinite split/merge objective')
    return work


def _assignment_update(state, temperature=1.):
    """Scale the entire chain log density, preserving coherent pair marginals."""
    potential = (state.static_factor * state.weight_mean(state.q_last, state.snr_last)
                 + state.dynamic_factor * state.weight_mean(state.q_lat_last, state.snr_last))
    if getattr(state, 'dynamics_clock', 'cluster-clock') == 'physical-clock':
        # Parallel physical chains contribute to the global objective,
        # while assignments condition only the measurement likelihood.
        potential = state.static_factor * state.weight_mean(state.q_last, state.snr_last)
    evidence, _ = state.LogLik(potential)
    start = (state.hdp.expected_log_start(state.M, state.startTheta) if state.hmm_switch
             else state.hdp.expected_log_iid_weights(state.M))
    transitions = _transition_table(state)
    if temperature != 1.:
        start, transitions, evidence = start / temperature, transitions / temperature, evidence / temperature
    state.fmsg = None  # full batch, never the online tail-message cache
    if _topology.enabled(state):
        resp, pair, _ = _ordered_messages.marginals(start, transitions, evidence,
                                           hard=state.hard_assignments, decode_path=False)
    else:
        layout = getattr(state, '_population', None)
        sections = (slice(0, len(evidence)),) if layout is None else layout.slices
        parts = []
        for s in sections:
            table = transitions[s.start:s.stop - 1] if transitions.ndim == 3 else transitions
            alpha, beta, scales = assignment_messages(state, start, table, evidence[s])
            log_pair = (None if state.hard_assignments else
                        state.coupled_state_coef(alpha, beta, table, evidence[s], scales))
            parts.append(from_log_marginals(state, state_log_weights(alpha, beta, scales), log_pair))
        resp, pair = parts[0] if len(parts) == 1 else (torch.cat(values) for values in zip(*parts))
        if layout is not None:
            pair[layout.starts] = 0.
    return resp, pair


def _tempered_proposal(state, temperatures, trace):
    """Traverse the schedule without greedy rejection. Compare only after cooling."""
    current = copy(state)
    trace.update(accepted=False, baseline_score=float(state._split_merge_score), steps=[])
    try:
        for temperature in temperatures:
            resp, pair = _assignment_update(current, temperature)
            current = _stage(current, resp, pair, range(current.M), force=True)
            if current is None:
                trace.update(reason='empty component')
                return state
            trace['steps'].append(dict(temperature=temperature, score=float(current._split_merge_score)))
        # The schedule ends at one. Give the cold branch several ordinary
        # updates, keeping its best fully refitted, untempered iterate.
        current = _refine(current, max(3, state.split_merge_refine_steps))
    except (torch.linalg.LinAlgError, FloatingPointError) as error:
        trace.update(reason=str(error))
        return state
    trace.update(proposal_score=float(current._split_merge_score))
    if legacy._reallocation_improves(state._split_merge_score, current._split_merge_score):
        trace.update(accepted=True)
        return current
    trace.update(reason='no cold score improvement')
    return state


def _assignment_residual(state, resp, pair):
    return max(float((resp - state.resp_last).abs().max()),
               float((pair - state.respPair_last).abs().max()))


def _refine(state, steps, *, path_cache=None):
    """Keep the best scored iterate. Moving labels change the recurrent smoother.

    After the requested parameter refinements, allow further coupled sweeps
    only while the state or pair marginals still move. Each sweep refits a
    private proposal so an empty cluster or a worse score cannot corrupt best.
    """
    best = state
    coupled = _recurrence.coupled(state)
    # The opt-in screening budget spends only the requested refits during
    # search. The final state is always checked with the full coupled updates.
    screen = getattr(state, 'gate_screen_rounds', None) is not None
    limit = max(steps, 25) if coupled and steps and not screen else steps
    converged = False
    for iteration in range(limit):
        resp, pair = _assignment_update(state)
        # A parameter refit may move the messages even when its incoming
        # assignments were stable. Check the outgoing update before stopping.
        if (iteration >= steps or converged) and _assignment_residual(state, resp, pair) <= 1e-6:
            break
        candidate = _stage(state, resp, pair, range(state.M), force=state.lds_update == 'conjugate_batch',
                           path_cache=path_cache)
        if candidate is None:
            break
        if legacy._reallocation_improves(best._split_merge_score, candidate._split_merge_score):
            best = candidate
        converged = legacy._offline_converged(
            state.resp_last, resp, state.respPair_last, pair,
            state._split_merge_score, candidate._split_merge_score,
            reallocation_accepted=False, birth_accepted=False)
        state = candidate
        if converged and not coupled:
            break
    return best


def _moves(state, features, split_features=None, *, path_cache=None):
    """Rank cheap group splits and close-cluster merges; never fit here."""
    from ._proposal_quotas import canonical_name
    layout = getattr(state, '_population', None)
    if layout is not None and layout.options.window_size and state.n_explore_steps:
        from ._population_search import shared_split
        yield from shared_split(state, layout.options.window_size)
    if canonical_name(getattr(state, 'offline_candidate_search', 'combined')) in ('combined', 'dynamics'):
        yield from _family_moves(state, path_cache=path_cache)
        return
    if _topology.enabled(state):
        from ._ordered_moves import moves
        yield from moves(state, features if split_features is None else split_features, path_cache=path_cache)
        return
    resp, pair, count = state.resp_last, state.respPair_last, state.M
    budget = state.n_explore_steps
    if budget == 0:
        return
    if split_features is None:
        split_features = features
    geometry = getattr(state, '_offline_proposal_geometry', None)
    merge_features = features if geometry is None else geometry.features
    mass = resp.sum(0)
    centers = resp.T @ merge_features / mass[:, None]
    merges = []
    if count > 1:
        distances = torch.cdist(centers, centers).square()
        merges = sorted(((float(distances[a, b]), a, b)
                         for a in range(count) for b in range(a + 1, count)))[:budget]
    split_budget = budget - min(len(merges), budget // 2)
    latent_scores = state.weight_mean(state.q_lat_last, state.snr_last)
    proxy = _proposal_search.observation_scores(state, count)
    observation = state.weight_mean(state.q_last if proxy is None else proxy, state.snr_last)
    losses = -(state.static_factor * observation + state.dynamic_factor * latent_scores)
    splits = _proposal_search.rank_splits(
        state, resp, split_features, losses, latent_scores, split_budget)
    # Reserve merge slots when the exploration budget permits both move types.
    queue = [('split', item) for item in splits]
    queue += [('merge', item[1:]) for item in merges[:budget - len(queue)]]
    for kind, item in queue:
        sources = list(range(count))
        proposed = resp.clone()
        if kind == 'merge':
            first, second = item
            proposed[:, first] += proposed[:, second]
            proposed_pair = pair.clone()
            proposed_pair[:, first, :] += proposed_pair[:, second, :]
            proposed_pair[:, :, first] += proposed_pair[:, :, second]
            sources.remove(second)
            proposed, proposed_pair = proposed[:, sources], proposed_pair[:, sources, :][:, :, sources]
            description = {'kind': kind, 'clusters': [first, second]}
        else:
            candidate, selection = item
            parent, seed, included, assignment, first, second, details = candidate
            allocation = _proposal_search.split_allocation(resp, split_features, candidate)
            proposed, proposed_pair = _proposal_search.split_partition(resp, pair, parent, allocation)
            sources.append(parent)
            description = {'kind': kind, 'clusters': [parent], 'seed': seed,
                           'selection': selection, **details}
        if geometry is not None:
            description.update(candidate_search='noise_aware',
                               ranking_dimension=geometry.features.shape[1])
        yield description, proposed, proposed_pair, sources


def _family_moves(state, *, path_cache=None):
    """Adapt quota-selected families to the native partition transaction format."""
    from . import _proposal_families
    resp, pair, count = state.resp_last, state.respPair_last, state.M
    ordered = _topology.enabled(state)
    path = _ordered_messages.posterior_path(resp, pair, cache=path_cache) if ordered else None
    guide = torch.nn.functional.one_hot(path, count).to(resp) if ordered else resp
    for kind, family, item in _proposal_families.structural(
            state, guide, state.q_lat_last, state.snr_last, ordered=ordered):
        sources = list(range(count))
        description = dict(kind=kind, candidate_family=family,
            candidate_search=getattr(state,'offline_candidate_search','combined'), **item['details'])
        if kind == 'split':
            parent, seed = item['parent'], item['seed']
            description.update(clusters=[parent], seed=seed)
            if ordered:
                cut = item['details'].get('cut', item['details'].get('window_start'))
                labels = path + (path > parent).long()
                labels[(path == parent) & (torch.arange(state.T,device=path.device) >= cut)] += 1
                proposed, proposed_pair = from_labels(labels, count + 1, resp)
                sources.insert(parent + 1, parent)
                description.update(birth_slot=parent + 1, cut=cut)
            else:
                proposed, proposed_pair = _proposal_search.split_partition(
                    resp, pair, parent, item['allocation'])
                sources.append(parent)
        else:
            first, second = item['clusters']
            description.update(clusters=[first,second])
            proposed, proposed_pair = resp.clone(),pair.clone()
            proposed[:,first] += proposed[:,second]
            proposed_pair[:,first,:] += proposed_pair[:,second,:]
            proposed_pair[:,:,first] += proposed_pair[:,:,second]
            sources.remove(second)
            proposed = proposed[:,sources]
            proposed_pair = proposed_pair[:,sources,:][:,:,sources]
        yield description, proposed, proposed_pair, sources


def _refresh_codes(best, path_cache):
    neural = best.deep_koopman.advance(best)
    if neural is None:
        return best
    record = neural.history[-1]
    if record['accepted']:
        candidate = copy(best)
        candidate.deep_koopman = neural
        candidate.y = candidate._split_merge_y = neural.mean[..., None]
        candidate.compute_snr_ini(candidate.y)
        try:
            # Refit the retained partition from the original priors. Proposal scores,
            # trajectories and geometry must all refer to the current representation.
            candidate = _stage(candidate, best.resp_last, best.respPair_last,
                               range(best.M), force=True, path_cache=path_cache)
            # A gain at fixed state moments need not survive the approximate LDS refit.
            # Compare like partitions on the untempered estimate with common MC draws.
            gain = float(candidate.elbo_last - best.elbo_last)
            if not math.isfinite(gain):
                raise FloatingPointError('Nonfinite refit gain')
        except (torch.linalg.LinAlgError, FloatingPointError) as error:
            record.update(refit_gain=None, error=str(error))
        else:
            record['refit_gain'] = gain
            if gain >= 0:
                _proposal_search.initialize(candidate, candidate._split_merge_y)
                return candidate
        record['accepted'] = False
    if best.verbose and 'error' in record:
        print(f'Neural update rejected: {record["error"]}', flush=True)
    retained = copy(best)
    retained.deep_koopman = best.deep_koopman.with_history(neural.history)
    return retained


def _finish_coupled(state, path_cache, *, rounds=900, reassignments=25):
    """Spend extra sweeps only on the winner. Keep score and published moments aligned."""
    initial = state._gate_convergence.copy()
    initial_score = float(state._split_merge_score)
    extra = 0
    updates = 0

    def finish_factors(current):
        nonlocal extra
        if not current._gate_convergence['converged'] and rounds:
            used = current._gate_convergence['iterations']
            _score(current, resume_rounds=rounds)
            extra += current._gate_convergence['iterations'] - used
            if not math.isfinite(float(current._split_merge_score)):
                raise FloatingPointError('Nonfinite score after recurrent refinement')

    finish_factors(state)
    while True:
        resp, pair = _assignment_update(state)
        residual = _assignment_residual(state, resp, pair)
        if residual <= 1e-6:
            stop = 'stable' if state._gate_convergence['converged'] else 'factor_limit'
            break
        if updates >= reassignments:
            stop = 'reassignment_limit'
            break
        # A new gate can change the messages. Only retain occupied, improving
        # refits, never force a label switch merely to pass a stopping test.
        candidate = _stage(state, resp, pair, range(state.M), force=True, path_cache=path_cache)
        if candidate is None:
            stop = 'empty_cluster'
            break
        finish_factors(candidate)
        if not legacy._reallocation_improves(state._split_merge_score, candidate._split_merge_score):
            stop = 'no_score_gain'
            break
        state = candidate
        updates += 1
    state.__dict__.pop('_pending_redraws', None)
    gate = state._gate_convergence
    gate.update(assignment_residual=residual, coupled_converged=gate['converged'] and residual <= 1e-6,
                search_converged=initial['converged'], search_iterations=initial['iterations'],
                extra_rounds=extra, final_reassignments=updates, final_stop=stop,
                final_score_change=float(state._split_merge_score) - initial_score)
    state.train_elbo[-1] = state.elbo_last.detach().clone()
    state.q[-1] = state.q_last
    if updates:
        state.resp_assigned[-1] = (_ordered_messages.posterior_path(
            state.resp_last, state.respPair_last, cache=path_cache).clone()
            if _topology.enabled(state) else state.resp_last.argmax(1))
    return state


def _merge_features(state):
    features = state._split_merge_y.reshape(state.T, -1)
    features = (features - features.mean(0)) / features.std(0, unbiased=False).clamp_min(1e-8)
    state._offline_merge_features = features
    return features, _proposal_features(state)


def fit(self, x_trains, y_trains, it_limit=None, warp=False):
    """Separate offline optimizer; preserve the public state/score/plot layouts."""
    if getattr(self, 'requires_neural_codes', False) and not hasattr(self, 'deep_koopman'):
        raise ValueError('Deep Koopman must be initialized via HDPGPC(config).fit(raw_observations)')
    if not getattr(self, 'drift_codes_ready', True):
        raise ValueError('Koopman drift must be initialized via HDPGPC(config).fit(raw_observations)')
    state = copy(self)
    ordered = _topology.enabled(state)
    path_cache = _ordered_messages.PathCache() if ordered else None
    if ordered and getattr(self, '_birth_diagnostic_limit', 0):
        raise ValueError('Birth-warp diagnostics do not yet support inserted ordered stages')
    state.__dict__ = self.__dict__.copy()
    if ordered and getattr(state, 'ordered_hdp_solver', 'quadrature') == 'row_ratio':
        from ..hdp._row_ratio import FitDiagnostics
        # This observer is shared across branch copies. It never enters scoring.
        state._ordered_hdp_fit_diagnostics = FitDiagnostics()
    state.warp = state.alignment.enabled(warp)
    if state.reduce_outputs:
        y_trains = state.reduce_num_outputs(y_trains)
    state.compute_snr_ini(y_trains)
    state.x_train = state.cond_cuda(state.cond_to_torch(x_trains)).to(dtype=torch.float64)
    state._split_merge_y = state.cond_cuda(state.cond_to_torch(y_trains)).to(dtype=torch.float64)
    state.T = len(y_trains)
    if state.T == 0:
        raise ValueError('split_merge requires at least one observation')
    records = list(getattr(self, '_birth_diagnostics', ()))
    state.y = state._split_merge_y
    state._warp_cache_full = {}
    state._flow_offline_posteriors = {}
    state._dtw_offline_references = {}
    state._gates = None
    state.M = min(state.M, state.T, state.max_models or state.T)
    labels = torch.arange(state.T, device=state.device) * state.M // state.T
    resp, pair = from_labels(labels, state.M, state._split_merge_y)
    state.resp_last, state.respPair_last = resp, pair
    state.q_last = resp.new_zeros((state.T, state.M, state.n_outputs))
    state.q_lat_last, state.snr_last = state.q_last.clone(), torch.ones_like(state.q_last)
    if state.reestimate_initial_params:
        state = copy(state)
        state.gpmodels = [[state.gpmodel_deepcopy(gp) for gp in output] for output in state.gpmodels]
        state.redefine_default(state.x_train, state._split_merge_y, resp)
    layout = getattr(state, '_population', None)
    if layout is not None:
        options = layout.options
        state._alignment_history = []
        state._run_history = []
        warmup = options.warmup_steps if options.local_dynamics != 'none' else 0
        state._warmup_steps = warmup if it_limit is None else min(warmup, max(0, it_limit - 1))
        state._personal_active = options.local_dynamics != 'none' and state._warmup_steps == 0
    _proposal_search.initialize(state, state._split_merge_y)
    state = _stage(state, resp, pair, range(state.M), initial=True, path_cache=path_cache)
    features, split_features = _merge_features(state)
    history, iteration, stable_iterations, stalled_iterations = [], 0, 0, 0
    temperatures = getattr(self, '_temperatures', ())
    tempering = []
    # A state that no longer changes repeats its whole pass once the selection does.
    stall_limit = _selection_period(state)
    visited = {_partition_key(state.resp_last, state.respPair_last if ordered else None, path_cache=path_cache): 0}
    while True:
        state._proposal_iteration = iteration
        if layout is not None and iteration and iteration == state._warmup_steps:
            # Switch objectives once, before making any more comparisons.
            state._personal_active = True
            state = _stage(state, state.resp_last, state.respPair_last, range(state.M), force=True)
            stable_iterations, stalled_iterations = 0, 0
            visited.clear()
        baseline = _refine(state, state.split_merge_refine_steps, path_cache=path_cache)
        visited.setdefault(_partition_key(baseline.resp_last, baseline.respPair_last if ordered else None,
                                         path_cache=path_cache), iteration)
        best, chosen, chosen_record = baseline, None, None
        proposals = _moves(baseline, features, split_features, path_cache=path_cache)
        if getattr(state, 'proposal_order', 'standard') == 'reverse':
            # Reverse only after selecting and deduplicating the finite batch.
            proposals = reversed(list(proposals))
        for description, resp, pair, sources in proposals:
            previous_iteration = visited.get(_partition_key(resp, pair if ordered else None, path_cache=path_cache))
            if previous_iteration is not None:
                history.append(dict(description, iteration=iteration + 1, accepted=False,
                                    reason='partition cycle before refit',
                                    previous_iteration=previous_iteration))
                if self.verbose:
                    print(f'Split/merge rejected {description}: partition already retained '
                          f'at iteration {previous_iteration} (before refit)', flush=True)
                continue
            record = None
            try:
                proposal = _stage(baseline, resp, pair, sources, birth_seed=description.get('seed'),
                                  birth_slot=description.get('birth_slot'), path_cache=path_cache)
                if proposal is None:
                    history.append(dict(description, iteration=iteration + 1, accepted=False,
                                        reason='proposal has an empty MAP component'))
                    continue
                proposal = _refine(proposal, state.split_merge_refine_steps, path_cache=path_cache)
            except (torch.linalg.LinAlgError, FloatingPointError) as error:
                history.append(dict(description, iteration=iteration + 1, accepted=False, error=str(error)))
                if self.verbose:
                    print(f'Split/merge rejected {description}: {error}', flush=True)
                continue
            trace = dict(description, iteration=iteration + 1, accepted=False,
                         baseline_score=float(baseline._split_merge_score),
                         proposal_score=float(proposal._split_merge_score),
                         baseline_elbo=float(baseline.elbo_last), proposal_elbo=float(proposal.elbo_last),
                         baseline_parts=baseline._split_merge_parts, proposal_parts=proposal._split_merge_parts)
            history.append(trace)
            previous_iteration = visited.get(_partition_key(proposal.resp_last, proposal.respPair_last if ordered else None,
                                                           path_cache=path_cache))
            if previous_iteration is not None:
                trace.update(reason='partition cycle after refinement',
                             previous_iteration=previous_iteration)
                if self.verbose:
                    print(f'Split/merge rejected {description}: partition already retained '
                          f'at iteration {previous_iteration} (after refinement)', flush=True)
                continue
            if description['kind'] == 'split' and not ordered:
                diagnostic = copy(baseline)
                diagnostic._birth_diagnostics = records
                diagnostic._birth_iteration = iteration + 1
                diagnostic._flow_offline_posteriors = getattr(proposal, '_flow_offline_posteriors', {})
                diagnostic._dtw_offline_references = getattr(proposal, '_dtw_offline_references', {})
                old_results = getattr(baseline, '_flow_offline_posteriors', {})
                parent, seed = description['clusters'][0], description['seed']
                record = capture_seed(diagnostic, state.x_train, state._split_merge_y,
                    seed=seed, parent_source=parent, provisional_gp=proposal.gpmodels[0][-1],
                    scores=proposal.q_last, responsibilities=proposal.resp_last,
                    birth_source=baseline.M, baseline_results=old_results)
                capture_refit(diagnostic, record, state.x_train, state._split_merge_y,
                    seed, parent, baseline.M, torch.arange(proposal.M, device=proposal.resp_last.device),
                    baseline.resp_last, proposal.resp_last, baseline.q_last, proposal.q_last,
                    proposal.gpmodels, old_results)
                if record is not None:
                    record.update(decision_baseline_score=trace['baseline_score'],
                                  decision_proposal_score=trace['proposal_score'])
            if self.verbose:
                print(f'Split/merge proposal {description}: delta_score='
                      f'{float(proposal._split_merge_score - baseline._split_merge_score):+.6g}; '
                      f'baseline={baseline._split_merge_parts}; proposal={proposal._split_merge_parts}', flush=True)
            if legacy._reallocation_improves(best._split_merge_score, proposal._split_merge_score):
                best, chosen, chosen_record = proposal, trace, record
        if chosen is not None:
            chosen['accepted'] = True
            if chosen_record is not None:
                chosen_record['accepted'] = True
        # Explore once before the first multi-state encoder update and once
        # when structure search first fails to improve a later partition.
        explored = False
        if temperatures and best.M >= 2 and (not tempering or (len(tempering) == 1 and chosen is None)):
            trace = dict(iteration=iteration + 1, states=best.M)
            tempering.append(trace)
            best = _tempered_proposal(best, temperatures, trace)
            explored = trace['accepted']
        if layout is not None and best._personal_active and best.M > 1 and options.alignment_trials:
            from ._population_search import align
            aligned = align(best, options.alignment_trials)
            explored = explored or aligned is not best
            best = aligned
        if (layout is not None and options.run_search != 'off' and options.run_schedule == 'each'
                and iteration >= state._warmup_steps):
            from ._run_search import search
            moved = search(best, options)
            explored = explored or moved is not best
            best = moved
        if hasattr(best, 'deep_koopman'):
            updated = _refresh_codes(best, path_cache)
            if updated._split_merge_y is not best._split_merge_y:
                features, split_features = _merge_features(updated)
                # Reconsider earlier partitions under a genuinely different representation.
                visited.clear()
            best = updated
        iteration += 1
        visited.setdefault(_partition_key(best.resp_last, best.respPair_last if ordered else None,
                                         path_cache=path_cache), iteration)
        best.train_elbo = state.train_elbo + [best.elbo_last.detach().clone()]
        labels = (_ordered_messages.posterior_path(best.resp_last, best.respPair_last, cache=path_cache).clone()
                  if ordered else best.resp_last.argmax(1))
        best.resp_assigned = state.resp_assigned + [labels]
        best.q = state.q + [best.q_last]
        stable_iterations, convergence = _convergence(state, best, chosen is not None or explored, stable_iterations)
        # Rejected refinement and no accepted move keep this very state. The
        # pass is deterministic, so it repeats after a full proposal rotation.
        stalled_iterations = stalled_iterations + 1 if best is state else 0
        convergence.update(stalled_iterations=stalled_iterations, stall_limit=stall_limit)
        if self.progress:
            message = ''
            if chosen:
                message = (f'; split cluster {chosen["clusters"][0]} into '
                           f'{chosen["clusters"][0]} and {chosen.get("birth_slot", best.M - 1)}' if chosen['kind'] == 'split'
                           else f'; merged clusters {chosen["clusters"]}')
            print(f'Iteration {iteration}: responsibilities='
                  f'{[round(value, 2) for value in best.resp_last.sum(0).tolist()]}{message}', flush=True)
        if self.verbose:
            print(f'Iteration {iteration}: score={float(best._split_merge_score):.6g}; '
                  f'raw ELBO={float(best.elbo_last):.6g}; parts={best._split_merge_parts}', flush=True)
            print(f'Stopping check: assignments_stable={convergence["assignments_stable"]}; '
                  + _stopping_fields(convergence,
                  f'stable iterations={stable_iterations}/{convergence["patience"]}',
                  f'stalled iterations={stalled_iterations}/{stall_limit}'), flush=True)
        warming = layout is not None and iteration <= state._warmup_steps
        stable = stable_iterations >= convergence['patience'] and not warming
        stalled = stalled_iterations >= stall_limit and not warming
        state = best
        if stable or stalled or (it_limit is not None and iteration >= it_limit):
            reason = ('stable_assignments_and_small_score_change' if stable
                      else 'stalled' if stalled else 'iteration_limit')
            state._split_merge_convergence = dict(convergence, reason=reason, iteration=iteration)
            if self.progress:
                print(f'Stopping split/merge: {reason} at iteration {iteration}; '
                      + _stopping_fields(convergence), flush=True)
            break
    if _recurrence.enabled(state):
        if _recurrence.coupled(state):
            state = _finish_coupled(state, path_cache)
        state._split_merge_convergence['gate'] = dict(state._gate_convergence)
    if layout is not None and options.run_search != 'off' and options.run_schedule == 'final':
        from ._run_search import search
        state = search(state, options)
    state._tempering_history = tempering
    state._split_merge_history = history
    state._birth_diagnostics = records
    diagnostics = state.__dict__.pop('_ordered_hdp_fit_diagnostics', None)
    if diagnostics is not None:
        state._ordered_hdp_summary = diagnostics.summary()
    state._offline_merge_features = None
    self.__dict__.update(state.__dict__)
