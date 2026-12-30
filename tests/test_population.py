"""Small, independent references for the experimental population path."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from scipy.linalg import block_diag

from hdpgpc import HDPGPC
from hdpgpc.dynamics import _shared_state
from hdpgpc.dynamics._population import solve_local
from hdpgpc.inference import _population_search, _split_merge
from hdpgpc.inference._assignments import from_labels
from hdpgpc.model_selection._noise_base import increment_moments
from hdpgpc.population import PopulationConfig, _prepare, calibration_data
from test_shared_clock import bound, dense, koopman, one_hot, system


POOL = PopulationConfig(baseline_scale=0, transition_concentration=None, local_dynamics='none')


def example(hard=True, gate='none', **kwargs):
    config, raw = koopman(hard, gate, **kwargs)
    return HDPGPC(config), list(np.split(raw[:, :, 0], 3))


def test_d0_excludes_record_changes_even_inside_a_regime():
    values = np.array([0., 1., 3., 50., 53., 57.])[:, None]
    d0, d1, n = increment_moments(values, np.zeros(6), 1e6, sections=(slice(0, 3), slice(3, 6)))
    assert n == 4
    np.testing.assert_allclose(d0, [[7.5]])
    np.testing.assert_allclose(d1, [[7.]])


@pytest.mark.parametrize('mode', ['full', 'offset'])
def test_schur_complement_matches_dense_joint_regression(mode):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(3, 12, 3))
    X[:, :, -1] = 1.
    Y = rng.normal(size=(3, 12, 2))
    X[-1] = Y[-1] = 0  # one person never used this regime
    mean = rng.normal(size=(2, 3))
    precision = np.diag([1., 1., 4.])
    G, D, scatter, logdet, _ = solve_local(
        X.transpose(0, 2, 1) @ X, Y.transpose(0, 2, 1) @ X, Y.transpose(0, 2, 1) @ Y,
        mean, precision, (3., 5.), mode)
    j = slice(2, 3) if mode == 'offset' else slice(0, 3)
    V = np.diag(np.array([3., 3., 5.])[j])
    design = np.c_[np.concatenate(X), block_diag(*X[:, :, j])]
    prior = block_diag(precision, V, V, V)
    initial = np.zeros((2, len(prior)))
    initial[:, :3] = mean
    posterior = prior + design.T @ design
    fit = np.linalg.solve(posterior, design.T @ np.concatenate(Y) + prior @ initial.T).T
    residual = np.concatenate(Y) - design @ fit.T
    np.testing.assert_allclose(np.column_stack([G, *D[:, :, j]]), fit, atol=1e-12)
    np.testing.assert_allclose(scatter, residual.T @ residual + (fit-initial) @ prior @ (fit-initial).T)
    expected = (np.linalg.slogdet(posterior)[1] - np.linalg.slogdet(posterior[:3, :3])[1]
                - 3 * np.linalg.slogdet(V)[1])
    assert logdet == pytest.approx(expected)
    assert not D[-1].any()
    if mode == 'offset':
        assert not D[:, :, :-1].any()


def test_record_smoother_and_scores_equal_independent_dense_gaussians():
    prior, model, emissions = system(clusters=2)
    rng = np.random.default_rng(42)
    records = [rng.normal(size=(n, 3)) for n in (4, 1, 5)]
    layout, values, _ = _prepare(records, ['a', 'b', 'b'], None)
    labels = rng.integers(2, size=len(values))
    for e in emissions:
        e._population = layout
        e._local = dict(D=rng.normal(size=(2, 2, 3)) * .2)
    weights = one_hot(labels, 2)
    path = _shared_state.smooth(emissions, torch.as_tensor(values), weights)
    np.testing.assert_array_equal(path.lag[layout.starts], 0.)
    evidence = 0.
    for p, s in zip(layout.patient_index, layout.slices):
        local = deepcopy(emissions)
        for e in local:
            e.A[0] += e._local['D'][p, :, :-1]
            e.b[0] += e._local['D'][p, :, -1:]
        (mean, _), score = dense(prior, model, local, values[s], labels[s])
        np.testing.assert_allclose(path.means[s].ravel(), mean, atol=1e-11)
        evidence += score
    assert bound(emissions, values, path, weights)[1] == pytest.approx(evidence)


@pytest.mark.parametrize('hard,gate', [(True, 'none'), (False, 'none'), (True, 'recurrent')])
def test_visit_pooling_starts_rows_and_warmup(hard, gate):
    m, records = example(hard, gate)
    ids = ['a', 'b', 'a']
    seen = []
    original = _split_merge._score

    def observe(state, **kwargs):
        seen.append((state._personal_active, getattr(state, '_proposal_iteration', None)))
        return original(state, **kwargs)

    with patch.object(_split_merge, '_score', observe):
        m.fit_population(records, patient_ids=ids)
    state, result = m._backend, m.population_
    assert not seen[0][0] and any(active for active, _ in seen)
    assert all(active == (iteration >= 2) for active, iteration in seen if iteration is not None)
    assert result['patients'] == ('a', 'b')
    assert result['record_patient_index'] == (0, 1, 0)
    np.testing.assert_array_equal(np.concatenate(m.record_labels_), m.labels_)
    starts = [0, 6, 12]
    pair, resp = state.respPair_last, state.resp_last
    np.testing.assert_array_equal(pair[starts], 0.)
    np.testing.assert_array_equal(m.shared_path_['lag_covariance'][starts], 0.)
    np.testing.assert_allclose(result['start_counts'], resp[starts].sum(0))
    assert result['start_counts'].sum() == pytest.approx(3.)
    counts = result['patient_counts']
    if gate == 'none':
        np.testing.assert_allclose(counts[0], pair[:6].sum(0) + pair[12:].sum(0))
        np.testing.assert_allclose(counts[1], pair[6:12].sum(0))
        assert counts.sum() == pytest.approx(15.)
    else:
        expected = state._gates.redraws(pair, state.trans_A)
        np.testing.assert_allclose(counts.sum(0), expected.sum(0), atol=1e-5)
        assert counts.sum() < 15.
    theta = result['population_theta']
    prior = 10 * theta / theta.sum(1, keepdims=True)
    np.testing.assert_allclose(result['patient_theta'], prior + np.pad(counts, ((0, 0), (0, 0), (0, 1))))
    assert np.all(result['baseline_variance'] > 0)
    for gp in state.gpmodels[0]:
        np.testing.assert_allclose(np.c_[gp.A[-1], gp.b[-1]], gp._local['G'], atol=1e-10)
    if not hard:
        h = 0.
        for start in starts:
            r = resp[start].numpy()
            h -= (r * np.log(r + 1e-30)).sum()
        joint = pair.numpy()
        h -= (joint * np.log(joint / (joint.sum(2, keepdims=True) + 1e-30) + 1e-30)).sum()
        assert result['score_parts']['chain_entropy'] == pytest.approx(h)


def test_patient_offsets_shared_across_visits_prediction_and_fresh_fit():
    m, records = example()
    records = [records[0]+2, records[1]-2, records[2]+2]
    opts = replace(POOL, baseline_scale=2.)
    m.fit_population(records, patient_ids=[10, 11, 10], population=opts)
    result = m.population_
    assert result['baseline_mean'][0].mean() > 0 and result['baseline_mean'][1].mean() < 0
    assert result['patient_theta'] is None
    np.testing.assert_allclose(m._backend._split_merge_y[:, :, 0],
        np.concatenate(records) - result['baseline_mean'][np.repeat([0, 1, 0], 6)])
    result['baseline_mean'][:] = 0.
    assert m.population_['baseline_mean'].any()
    gp = m._backend.gpmodels[0][0]
    prediction = m.predictive(0)
    mean, cov = gp.observe_last(torch.as_tensor(m._default_grid()))
    p = m._backend._population.person[gp.indexes[-1]]
    np.testing.assert_allclose(prediction.mean[:, 0], mean.numpy().ravel() + m.population_['baseline_mean'][p])
    np.testing.assert_allclose(prediction.covariance[0], cov.numpy() + np.diag(result['baseline_variance'][p]))
    m.fit(np.concatenate(records))
    with pytest.raises(RuntimeError, match='fit_population'):
        _ = m.population_


def test_single_record_pooled_is_native_fit_and_input_validation():
    m, records = example()
    data = np.concatenate(records)
    expected = HDPGPC(m.config).fit(data)
    m.fit_population([data], population=POOL)
    np.testing.assert_array_equal(expected.labels_, m.labels_)
    np.testing.assert_allclose(expected.shared_path_['mean'], m.shared_path_['mean'])
    assert m.population_['score'] == pytest.approx(float(expected._backend._split_merge_score))
    for invalid in ([], [data, data[:, :2]], [data[:0]], [np.array([[np.inf]])]):
        with pytest.raises(ValueError):
            calibration_data(invalid)
    with pytest.raises(ValueError, match='patient ID'):
        m.fit_population(records, patient_ids=['only-one'])
    with pytest.raises(ValueError):
        PopulationConfig(transition_concentration=0)


def test_shared_birth_can_group_disjoint_visits_without_using_truth():
    layout, _, _ = _prepare([np.zeros((24, 1))]*2, [1, 2], None)
    x = np.tile(np.r_[np.ones(12), np.tile([1., -1.], 6)], 2)[:, None]
    path = SimpleNamespace(means=x, lag=np.zeros((48, 1, 1)), covariances=np.zeros((48, 1, 1)))
    resp, pair = from_labels([0]*48, 1, torch.zeros(1, dtype=torch.float64))
    pair[layout.starts] = 0
    state = SimpleNamespace(_population=layout, T=48, M=1, max_models=None,
        gpmodels=[[SimpleNamespace(_shared_path=path)]], resp_last=resp, respPair_last=pair)
    (desc, moved, edges, _), = _population_search.shared_split(state, 12)
    assert desc['proposal'] == 'shared_windows'
    torch.testing.assert_close(moved[:24], moved[24:])
    assert not torch.equal(moved[0], moved[12])
    assert not edges[layout.starts].any()


@pytest.mark.parametrize('gate', ['recurrent', 'constant'])
def test_record_baselines_and_patient_persistence_are_distinct(gate):
    m, records = example(gate=gate, it_limit=1)
    opts = PopulationConfig(baseline_scope='record', gate_bias_scale=.5, local_dynamics='offset')
    m.fit_population(records, patient_ids=[10, 11, 10], population=opts)
    result, gates = m.population_, m.persistence_gates_
    assert result['baseline_mean'].shape == (3, 6)
    assert result['patient_A'].shape[0] == 2
    assert result['warmup_steps'] == 0
    np.testing.assert_allclose(result['patient_A'][0], result['population_A'])
    assert gates['patient_bias'].shape == (m.n_clusters_, 2)
    assert gates['weights'].shape[1] == (2 if gate == 'recurrent' else 0)
    assert np.isnan(gates['redraw_probability'][[5, 11]]).all()
    codes = m.koopman_axes_['codes']
    codes = codes - codes.mean(0)
    pairs = np.setdiff1d(np.arange(len(codes)), result['starts'])
    cross = codes[pairs - 1].T @ codes[pairs] / len(pairs)
    np.testing.assert_allclose((cross + cross.T) / 2, np.diag(m.koopman_axes_['lag']), atol=1e-10)


def test_soft_hmm_is_a_product_of_independent_chains_including_singleton():
    from itertools import product
    from scipy.special import softmax
    m, records = example(hard=False)
    m.fit_population(records, patient_ids=[1, 2, 1])
    state = m._backend
    assert state.M == 2
    layout, _, _ = _prepare([records[0][:1], records[0][1:], *records[1:]], [1, 1, 2, 1], None)
    state._population = layout
    r, pair = _split_merge._assignment_update(state)
    potential = state.static_factor * state.q_last[:, :, 0] + state.dynamic_factor * state.q_lat_last[:, :, 0]
    start = np.asarray(state.hdp.expected_log_start(state.M, state.startTheta))
    for section in layout.slices:
        scores, chains = [], []
        for chain in product(range(2), repeat=section.stop - section.start):
            z, edges = from_labels(chain, 2, r)
            chains.append((z.numpy(), edges.numpy()))
            terms = (potential[section] * z).sum()
            terms += (state.trans_A[section.start:section.stop-1] * edges[1:]).sum()
            scores.append(start[chain[0]] + float(terms))
        expected = [np.einsum('n,n...->...', softmax(scores), values) for values in zip(*chains)]
        np.testing.assert_allclose(r[section], expected[0], atol=1e-11)
        np.testing.assert_allclose(pair[section], expected[1], atol=1e-11)


def test_alignment_must_win_after_refit_and_leaves_rejected_state_unchanged():
    m, records = example(hard=False)
    m.fit_population(records, patient_ids=[1, 2, 1])
    state = m._backend
    original = state.respPair_last.clone()
    assert state.M == 2
    targets = [(1e6, 0, (1, 0))]
    with patch.object(_population_search, 'matches', return_value=targets), \
         patch.object(_split_merge, '_refine', side_effect=lambda candidate, _: candidate), \
         patch.object(_split_merge.legacy, '_reallocation_improves', return_value=False):
        result = _population_search.align(state, 1)
    assert result is state
    assert result._alignment_history[-1][-1] is False
    torch.testing.assert_close(original, result.respPair_last)


def test_invalid_personal_options_fail_before_fitting():
    m, records = example()
    with pytest.raises(ValueError, match='gate_bias_scale'):
        m.fit_population(records, population=PopulationConfig(gate_bias_scale=1.))
    with pytest.raises(ValueError, match='baseline_scope'):
        PopulationConfig(baseline_scope='unknown')
    with pytest.raises(ValueError, match='window_size'):
        PopulationConfig(window_size=1)
