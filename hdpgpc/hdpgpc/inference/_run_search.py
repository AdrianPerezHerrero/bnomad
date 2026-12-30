"""Transactional whole-run and cut proposals for hard population fits."""

from copy import copy

import numpy as np
import torch

from ..hdp import _recurrence
from ._assignments import from_labels
from ._run_cuts import Cutter
from ._run_evidence import RunEvidence


def _key(labels):
    """First-occurrence numbering, invariant to permutations of cluster slots."""
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    return first[inverse].tobytes()


def _parts(old, proposed):
    """Try individual transfers from a rejected regrouping, largest first."""
    _, groups = np.unique(proposed, return_inverse=True)
    overlap = np.zeros((int(groups.max())+1, int(old.max())+1), int)
    np.add.at(overlap, (groups, old), 1)
    keep = overlap.argmax(1)
    for g, a in sorted(zip(*np.nonzero(overlap)), key=lambda t: -overlap[t]):
        if keep[g] != a:
            target = keep[g]
        elif np.count_nonzero(keep == a) > 1 and g != overlap[:, a].argmax():
            target = old.max()+1
        else:
            continue
        yield np.where((old == a) & (groups == g), target, old)


def _proposals(state, kind, options):
    """One generator per fixed posterior. A new accepted refit discards all rejections."""
    if kind == 'refine':
        return
    ev = RunEvidence(state)
    old = ev.labels.copy()
    seen = {_key(old)}

    def candidate(name, labels, edits, regroup_gain=None):
        key = _key(labels)
        if key not in seen and len(np.unique(labels)) <= ev.limit:
            seen.add(key)
            yield name, labels.copy(), edits, regroup_gain

    if kind == 'runs':
        gain = ev.regroup()
        yield from candidate('runs', ev.labels, [], gain)
        for part in _parts(old, ev.labels):
            yield from candidate('run_part', part, [])
        return
    edits = Cutter(state, ev, options).search()
    if not edits:
        return
    cut = ev.labels.copy()
    if kind in ('cut_regroup', 'runs_cuts'):
        gain = ev.regroup()
        yield from candidate('cut_regroup', ev.labels, edits, gain)
    if kind in ('cuts', 'runs_cuts'):
        yield from candidate('cuts', cut, edits)
        for edit in sorted(edits, key=lambda e: -e['gain'])[:3]:
            i, j, a = edit['start'], edit['stop'], edit['source']
            if np.all(old[i:j] == a):
                single = old.copy()
                single[i:j] = edit['target']
                yield from candidate('single_cut', single, [edit])


def _refit(state, labels, final):
    """Inherit by overlap, preserving each person's effective operator where possible."""
    from . import _split_merge as sm
    old = state.resp_last.argmax(1).cpu().numpy()
    _, labels = np.unique(labels, return_inverse=True)
    overlap = np.zeros((int(labels.max()) + 1, state.M), int)
    np.add.at(overlap, (labels, old), 1)
    sources = overlap.argmax(1).tolist()
    previous = copy(state)
    if state._personal_active:
        previous.gpmodels = [[copy(gp) for gp in state.gpmodels[0]]]
        person = state._population.person
        for g, t in enumerate(sources):
            if sources.count(t) > 1:
                continue
            dest = previous.gpmodels[0][t]
            D = dest._local['D'].copy()
            for p in np.unique(person[labels == g]):
                k = np.bincount(old[(labels == g) & (person == p)]).argmax()
                source = state.gpmodels[0][k]._local
                D[p] = source['G'] + source['D'][p] - dest._local['G']
            if state._population.options.local_dynamics == 'offset':
                D[:, :, :-1] = 0.
            dest._local = dict(dest._local, D=D)
    resp, pair = from_labels(labels, len(sources), state.resp_last)
    trial = sm._stage(previous, resp, pair, sources, force=True)
    if trial is None:
        return None
    trial = sm._refine(trial, max(2, state.split_merge_refine_steps))
    if final and _recurrence.coupled(trial):
        trial = sm._finish_coupled(trial, None)
    return trial


def _edges(labels, starts):
    return set((np.flatnonzero(labels[1:] != labels[:-1]) + 1).tolist()).difference(starts)


def search(state, options):
    """Spend a bounded number of refits, retaining only full-score improvements.

    Final-stage arms use unchanged-label refits to fill unused proposal slots.
    The interleaved schedule stops early when no candidates remain.
    """
    from . import _split_merge as sm
    if options.run_search == 'off':
        return state
    final = options.run_schedule == 'final'
    trace = list(state._run_history)
    candidates, previous_kind = None, None
    initial = state
    for step in range(options.run_trials):
        kind = 'runs' if options.run_search == 'runs_cuts' and step == 0 else options.run_search
        old = state.resp_last.argmax(1).cpu().numpy()
        if candidates is None or kind != previous_kind:
            candidates = _proposals(state, kind, options)
            previous_kind = kind
        proposal = next(candidates, None)
        if proposal is None:
            if not final and kind != 'refine':
                if kind != options.run_search:
                    continue
                break
            proposal = ('refine', old, [], None)
        name, labels, edits, gain = proposal
        starts = state._population.starts
        before = _edges(old, starts)
        proposed = _edges(labels, starts)
        entry = dict(iteration=state._proposal_iteration+1, trial=step+1, schedule=options.run_schedule,
                     kind=name, screen=options.run_screen, cuts=edits, regroup_gain=gain,
                     proposed_added=sorted(proposed-before), proposed_removed=sorted(before-proposed),
                     baseline_score=float(state._split_merge_score), accepted=False)
        try:
            trial = _refit(state, labels, final)
        except (torch.linalg.LinAlgError, FloatingPointError) as error:
            trial = None
            entry['error'] = str(error)
        if trial is None and 'error' not in entry:
            entry['error'] = 'Unoccupied proposed component'
        if trial is not None:
            after = _edges(trial.resp_last.argmax(1).cpu().numpy(), starts)
            entry.update(score=float(trial._split_merge_score), added=sorted(after-before),
                         removed=sorted(before-after), states=trial.M)
            if sm.legacy._reallocation_improves(state._split_merge_score, trial._split_merge_score):
                state, candidates = trial, None
                entry['accepted'] = True
        trace.append(entry)
    if final:
        # Keep a fork's reports independent even when every move was refused.
        state = copy(state)
        state._split_merge_convergence = dict(state._split_merge_convergence,
            final_search=dict(strategy=options.run_search, start_score=float(initial._split_merge_score),
                              final_score=float(state._split_merge_score)))
        if _recurrence.enabled(state):
            state._split_merge_convergence['gate'] = dict(state._gate_convergence)
        if state.resp_assigned:
            state.resp_assigned = state.resp_assigned[:-1] + [state.resp_last.argmax(1)]
            state.train_elbo = state.train_elbo[:-1] + [state.elbo_last.detach().clone()]
            state.q = state.q[:-1] + [state.q_last]
    state._run_history = trace
    return state
