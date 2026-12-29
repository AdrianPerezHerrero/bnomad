"""Recurrent continuation, proposal scheduling and label-free lag selection."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from hdpgpc import HDPGPC, HDPGPCConfig
from hdpgpc.inference import _split_merge
from test_proposal_search import configuration, observations
from test_shared_clock import koopman, section
from tools.predictive_koopman import lag_selection, lag_search, lag_robustness


def test_gate_continuation_matches_uninterrupted_fixed_partition(monkeypatch):
    # Hold the LDS parameters fixed as well as the labels at the interruption.
    monkeypatch.setattr(_split_merge, '_refine', lambda state, *args, **kw: state)
    cfg, data = koopman(gate='recurrent')
    cfg = section(cfg, hdp=dict(max_models=1),
                  inference=dict(n_explore_steps=0, it_limit=1))
    limited = section(cfg, inference=dict(gate_screen_rounds=1))
    assert HDPGPCConfig.from_yaml(limited.to_yaml()) == limited
    expected = HDPGPC(cfg).fit(data)
    resumed = HDPGPC(limited).fit(data)
    gate = resumed.split_merge_convergence_['gate']
    assert not gate['search_converged']
    assert gate['extra_rounds'] > 0
    assert gate['coupled_converged']
    assert gate['iterations'] == gate['extra_rounds'] + 1
    assert '_pending_redraws' not in vars(resumed._backend)
    np.testing.assert_allclose(resumed.shared_path_['mean'], expected.shared_path_['mean'], atol=1e-10)
    for key in ('trans_A', 'q_last', 'q_lat_last', '_split_merge_score'):
        torch.testing.assert_close(getattr(resumed._backend, key), getattr(expected._backend, key))
    state = resumed._backend
    torch.testing.assert_close(state.q[-1], state.q_last)
    torch.testing.assert_close(state.train_elbo[-1], state.elbo_last)


def test_rejected_assignment_keeps_state_and_reports_residual(monkeypatch):
    cfg, data = koopman(gate='recurrent')
    model = HDPGPC(section(cfg, inference=dict(it_limit=1))).fit(data)
    state = model._backend
    assert state.M >= 2
    resp = torch.zeros_like(state.resp_last)
    resp[:, 0] = 1.
    monkeypatch.setattr(_split_merge, '_assignment_update',
                        lambda current: (resp, torch.zeros_like(state.respPair_last)))
    before = state.resp_last.clone()
    result = _split_merge._finish_coupled(state, None)
    assert not result._gate_convergence['coupled_converged']
    assert result._gate_convergence['assignment_residual'] > 1e-6
    torch.testing.assert_close(result.resp_last, before)


def test_proposal_order_changes_priority_or_reverses_the_same_batch():
    values, decoder = observations(points=16, dimension=2)
    cfg = configuration(decoder)
    def run(order):
        opts = replace(cfg.inference, offline_candidate_search='combined',
                       n_explore_steps=2, proposal_order=order)
        config = replace(cfg, inference=opts)
        assert HDPGPCConfig.from_yaml(config.to_yaml()) == config
        return HDPGPC(config).fit(values, grid=decoder.grid)
    normal, reverse = run('standard'), run('reverse')
    a, b = normal.split_merge_history_, reverse.split_merge_history_
    assert len(a) == 2
    assert [r['candidate_family'] for r in a] == ['score_guided', 'noise_aware']
    assert [r['candidate_family'] for r in b] == [r['candidate_family'] for r in reversed(a)]
    np.testing.assert_allclose([r['proposal_score'] for r in a], [r['proposal_score'] for r in reversed(b)])
    np.testing.assert_array_equal(normal.labels_, reverse.labels_)
    for order, family in [('dynamics_first', 'dynamics'), ('noise_first', 'noise_aware')]:
        assert run(order).split_merge_history_[0]['candidate_family'] == family
    with pytest.raises(ValueError, match='combined'):
        replace(cfg, inference=replace(cfg.inference, proposal_order='dynamics_first'))
    with pytest.raises(ValueError, match='gate_screen_rounds'):
        replace(cfg, inference=replace(cfg.inference, gate_screen_rounds=2))


def test_lag_selection_is_invariant_to_rotations_and_penalizes_lost_axes(monkeypatch):
    q = np.eye(6)[:, :2]
    np.testing.assert_allclose(lag_selection.overlap(q, -q[:, ::-1]), 1.)
    assert lag_selection.overlap(q, q[:, :1]) == .5
    assert lag_selection.overlap(q, q[:, :0]) == 0.
    def basis(values, lag, components):
        return q if lag in values else q[:, :0]
    monkeypatch.setattr(lag_selection, 'background', basis)
    durations = np.arange(1., 6.)
    chosen, _ = lag_selection.select({'a': ([1, 2, 3, 4], np.arange(4.)),
                                      'b': ([4, 6, 8, 10], np.arange(4.) / 2)}, durations)
    assert chosen == 3.
    with pytest.raises(ValueError, match='nonempty'):
        lag_selection.select({'a': ([0, 0, 0], np.arange(3.))}, durations)


def test_record_crops_keep_original_annotation_and_time_indices():
    time = np.arange(23)
    record = (time[:, None], time.astype(str), time / 10.)
    for version, keep in [('full',slice(None)), ('no-start',slice(2,None)), ('no-end',slice(None,-2))]:
        for value, original in zip(lag_search.crop(record, version), record):
            np.testing.assert_array_equal(value, original[keep])


def test_robust_contrasts_need_paired_complete_records():
    rows = []
    for record in ['worm1','worm2']:
        for search in ['combined','dynamics']:
            for version in ['full','no-start','no-end']:
                if record == 'worm2' and search == 'dynamics' and version == 'no-start':
                    continue
                rows.append(dict(domain='worm', record=record, cohort='calibration', version=version,
                                 search=search, order='standard', variant='affine', screen=2, steps=12,
                                 iterations=20, mode='plain', switches=10, reference_switches=11,
                                 f1_1s=.2, states=3, score=1., homogeneity=.5, completeness=.4,
                                 coupled=True, ari=.5 if search=='combined' else .25))
    records = lag_robustness.record_means(pd.DataFrame(rows))
    assert len(records) == 3
    contrasts = lag_robustness.paired(records)
    assert contrasts.record.tolist() == ['worm1']
    assert contrasts.d_ari.tolist() == [.25]
