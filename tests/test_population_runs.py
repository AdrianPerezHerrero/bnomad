"""Numerical and transactional checks for the optional population run search."""
from copy import copy
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from hdpgpc.dynamics._population import _numpy
from hdpgpc.dynamics._trajectory import transition_prior
from hdpgpc.experiments.population import metrics
from hdpgpc.experiments._population_view import write_view
from hdpgpc.inference import _run_search as search
from hdpgpc.inference._assignments import from_labels
from hdpgpc.inference._population_search import evidence
from hdpgpc.inference._run_cuts import CutPenalty, Cutter
from hdpgpc.inference._run_evidence import RunEvidence, runs
from hdpgpc.population import PopulationConfig
from test_population import example


@pytest.fixture(scope='module')
def fitted():
    model, records = example(gate='recurrent')
    model.fit_population(records, patient_ids=[10, 11, 10], population=PopulationConfig(gate_bias_scale=.5))
    return model


@pytest.mark.parametrize('mode', ['none', 'offset', 'full'])
def test_cached_window_evidence_agrees_with_direct_patient_regression(fitted, mode):
    state = copy(fitted._backend)
    state._personal_active = mode != 'none'
    state._population = replace(state._population, options=PopulationConfig(local_dynamics=mode))
    state.resp_last, _ = from_labels([0]*6 + [1]*6 + [0]*6, 2, state.resp_last)
    state.M = 2
    ev = RunEvidence(state)
    gp = state.gpmodels[0][0]
    q = transition_prior(gp, gp.A_def, gp.Gamma_def)
    prior = _numpy(q.m_mean), _numpy(q.m_r_cov), float(q.n0), _numpy(q.scale)
    path, layout = gp._shared_path, state._population
    assert ev.window(6, 7)[0][-1, -1] == 0.
    assert ev.window(0, 18)[0][-1, -1] == 15.

    def direct(labels):
        total = 0.
        for k in np.unique(labels):
            d = path.means.shape[1]
            S, Q, Y = np.zeros((2, d+1, d+1)), np.zeros((2, d, d+1)), np.zeros((2, d, d))
            for t in np.flatnonzero(labels == k):
                if t in layout.starts:
                    continue
                p = layout.person[t]
                z = np.r_[path.means[t-1], 1]
                S[p] += np.outer(z, z)
                S[p, :-1, :-1] += path.covariances[t-1]
                Q[p] += np.outer(path.means[t], z)
                Q[p, :, :-1] += path.lag[t]
                Y[p] += np.outer(path.means[t], path.means[t]) + path.covariances[t]
            if mode == 'none':
                # Restrict to a pooled model by eliminating the local column.
                tau = (1e20, 1e20)
            else:
                tau = state._local_tau
            total += evidence(S, Q, Y, S[:, -1, -1], prior, tau, mode)
        return total

    original = direct(ev.labels)
    assert sum(ev.values.values()) == pytest.approx(original, abs=1e-8)
    i, j = np.array([0, 1, 13]), np.array([3, 5, 18])
    w = ev.window(i, j)
    for k in (1, 2):
        gains = ev.change(0, 0, w, -1) + ev.change(k, 0, w, 1)
        for a, b, delta in zip(i, j, gains):
            trial = ev.labels.copy()
            trial[a:b] = k
            assert delta == pytest.approx(direct(trial) - original, abs=1e-8)


@pytest.mark.parametrize('pooled', [True, False])
def test_gate_cost_matches_full_chain_including_endpoints_and_repeated_visits(fitted, pooled):
    state = fitted._backend
    if pooled:
        model, records = example(gate='recurrent')
        state = model.fit_population(records, population=PopulationConfig(transition_concentration=None))._backend
    assert state.M >= 2
    y = np.array([0]*6 + [0]*5 + [1]*4 + [0]*3)
    cost = CutPenalty(state, y, 'gate')
    table = _numpy(state._gates.transitions(state.trans_A))
    initial = _numpy(state.hdp.expected_log_start(state.M, state.startTheta))

    def direct(z):
        return sum(initial[z[t]] if t in state._population.starts else table[t-1, z[t-1], z[t]]
                   for t in range(len(z)))

    for s, end in runs(y, state._population.starts):
        i, j = np.triu_indices(end-s+1, 1)
        i, j = i+s, j+s
        targets = [1-y[s], state.M]
        gains = cost.delta(y, i, j, targets)
        assert np.isfinite(gains).all()
        for a, b, row in zip(i, j, gains):
            moved = y.copy()
            moved[a:b] = targets[0]
            assert row[0] == pytest.approx(direct(moved)-direct(y), abs=1e-9)


def test_global_cost_counts_only_added_within_record_switches(fitted):
    state = fitted._backend
    y = np.array([0]*6 + [0]*5 + [1]*4 + [0]*3)
    assert runs(y, state._population.starts) == [(0, 6), (6, 11), (11, 12), (12, 15), (15, 18)]
    cost = CutPenalty(state, y, 'global')
    delta = cost.delta(y, np.array([6, 7, 7]), np.array([8, 9, 11]), [1])[:, 0]
    np.testing.assert_allclose(delta / cost.price, [-1, -2, 0])


def test_cut_limits_and_cache_are_local_to_the_screen(fitted):
    state = copy(fitted._backend)
    state.M = state.max_models = 1
    state.resp_last, _ = from_labels([0]*18, 1, state.resp_last)
    e = RunEvidence(state)
    opts = PopulationConfig(cut_min=3)
    assert Cutter(state, e, opts).search() == []
    state.max_models = 2
    e = RunEvidence(state)
    first = Cutter(state, e, opts)
    assert first.best(0, 3) is None
    gain, a, g, i, j = first.best(6, 12)
    assert 6 <= i < j <= 12 and 3 <= j-i < 6 and g == 1
    fresh = Cutter(state, e, opts)
    assert first.cache and not fresh.cache
    # Warm the unaffected window's evidence cache. Both screens must retain
    # the original switching rate when one of the states changes elsewhere.
    first.best(0, 6)
    e.move(i, j, g)
    assert first.best(0, 6) == fresh.best(0, 6)


def test_rejection_does_not_veto_same_partition_after_parameter_change(fitted):
    state = fitted._backend
    old = fitted.labels_.copy()
    moved = old.copy()
    moved[0] = 1 - old[0]
    options = PopulationConfig(run_search='cuts', run_trials=3)
    attempts = []

    def candidates(current, kind, opts):
        yield 'cuts', moved, [], None

    def refit(current, labels, final):
        attempts.append(labels.copy())
        trial = copy(current)
        trial._split_merge_score = current._split_merge_score + (-1. if len(attempts) == 1 else 1.)
        trial.resp_last, trial.respPair_last = from_labels(labels, state.M, state.resp_last)
        return trial

    with patch.object(search, '_proposals', candidates), patch.object(search, '_refit', refit):
        result = search.search(state, options)
    np.testing.assert_array_equal(attempts, [moved, old, moved])
    assert [r['accepted'] for r in result._run_history] == [False, True, True]
    assert not state._run_history
    np.testing.assert_array_equal(fitted.labels_, old)
    assert search._key(old) == search._key(1-old)


def test_terminal_branches_do_not_change_start_and_use_equal_trial_counts(fitted):
    state = fitted._backend
    before = state.respPair_last.clone()
    score = fitted.population_['score']
    for kind in ('refine', 'runs', 'cuts', 'cut_regroup', 'runs_cuts'):
        branch = search.search(state, PopulationConfig(run_search=kind, run_trials=2, cut_min=2, run_screen='gate'))
        assert len(branch._run_history) == 2
        assert branch._split_merge_score >= score
        assert branch._run_history[0]['baseline_score'] == score
        assert not branch.respPair_last[state._population.starts].any()
        torch.testing.assert_close(branch.resp_assigned[-1], branch.resp_last.argmax(1))
        for entry in branch._run_history:
            if entry['accepted']:
                assert entry['score'] > entry['baseline_score']
        torch.testing.assert_close(state.respPair_last, before)
        assert not state._run_history and fitted.population_['score'] == score


@pytest.mark.parametrize('schedule', ['final', 'each'])
def test_opt_in_fit_publishes_its_refit_and_masks_starts(schedule):
    model, records = example(it_limit=2)
    opts = PopulationConfig(run_schedule=schedule, run_search='refine', run_trials=2, warmup_steps=1)
    model.fit_population(records, population=opts)
    result = model.population_
    assert len(result['run_history']) == 2
    assert all(r['iteration'] == 2 for r in result['run_history'])
    assert not model._backend.respPair_last[result['starts']].any()
    assert ('final_search' in model.split_merge_convergence_) == (schedule == 'final')
    result['run_history'][0]['accepted'] = None
    assert model.population_['run_history'][0]['accepted'] is not None


def test_invalid_run_controls_and_soft_assignments():
    model, records = example(hard=False)
    with pytest.raises(ValueError, match='hard_assignments'):
        model.fit_population(records, population=PopulationConfig(run_search='cuts'))
    model, records = example()
    with pytest.raises(ValueError, match='recurrent'):
        model.fit_population(records, population=PopulationConfig(run_search='cuts', run_screen='gate'))
    for kw in [dict(run_search='bad'), dict(run_screen='bad'), dict(run_schedule='bad'), dict(cut_min=0),
               dict(cut_points=1), dict(run_trials=0), dict(run_search='runs_cuts', run_trials=1)]:
        with pytest.raises(ValueError):
            PopulationConfig(**kw)


def test_metric_and_view_count_only_internal_record_edges(tmp_path):
    truth = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    z = np.array([1, 2, 1, 1, 2, 2, 1, 1])
    stats = metrics(truth, z, [0, 4], 2)
    assert stats['reference_switches'] == 1 and stats['switches'] == 3
    assert stats['boundary_f1'] == .5
    write_view(tmp_path, [np.ones((4, 2))]*2, truth, dict(runs=truth, cuts=z), None, None)
    assert 'Record 1,Regime 0,0,4,1,3' in (tmp_path/'exercises.csv').read_text()
    assert '/*DATA*/' not in (tmp_path/'inspect.html').read_text()


def test_new_regime_to_another_new_regime_is_a_switch(fitted):
    state = fitted._backend
    y = np.full(18, state.M)
    cost = CutPenalty(state, y, 'gate')
    delta = cost.delta(y, np.array([1]), np.array([4]), [state.M+1])
    assert delta[0, 0] == pytest.approx(2*cost.fresh_switch)
    assert delta[0, 0] < 0


def test_ablation_cli_defaults_and_saved_reports(tmp_path, monkeypatch):
    from hdpgpc.experiments import population_ablation as experiment
    import csv
    import json
    original = experiment.pop.synthetic
    monkeypatch.setattr(experiment.pop, 'synthetic', lambda seed, scenario: original(seed, 2, 14, scenario))
    experiment.main(['--output-dir', str(tmp_path), '--iterations', '1', '--exploration-steps', '1',
                     '--local-dynamics', 'none', '--plots', '--run-trials', '2'])
    with (tmp_path/'comparison.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r['arm'] for r in rows] == ['baseline', *experiment.ARMS]
    for row in rows[1:]:
        assert row['attempts'] == '2'
        report = json.loads((tmp_path/row['case']/row['arm']/'report.json').read_text())
        assert report['run_history'][0]['baseline_score'] == float(rows[0]['score'])
    assert (tmp_path/'index.html').is_file()
