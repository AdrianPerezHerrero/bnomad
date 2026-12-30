"""One joint population fit on MoCap6 or a synthetic heterogeneous population."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, homogeneity_completeness_v_measure
from sklearn.metrics.cluster import contingency_matrix

from .. import HDPGPC
from ..population import RUN_SEARCHES, PopulationConfig, calibration_data
from ._calms21_metrics import boundary_matches, cuts
from ._arguments import ExplicitValue, add_model_arguments
from .adaptive_koopman import configuration


SCENARIOS = ('same', 'offset', 'dynamics', 'switching', 'all')


def synthetic(seed, people=6, frames=200, scenario='all'):
    """Four shared rotation regimes with optional person-specific heterogeneity."""
    if scenario not in SCENARIOS:
        raise ValueError(f'Unknown scenario {scenario}')
    rng = np.random.default_rng(1000 + seed)
    rates = [.12, .35, .7, 1.2]
    basis = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in rates]
    b = .15 * rng.normal(size=(4, 3))
    C = np.linalg.qr(rng.normal(size=(10, 3)))[0]
    tempo = np.exp(.3 * rng.normal(size=(4, people))) if scenario in ('dynamics', 'all') else np.ones((4, people))
    offset = (.2 * rng.normal(size=(4, people, 3)) if scenario in ('offset', 'dynamics', 'all')
              else np.zeros((4, people, 3)))
    shared = rng.dirichlet(np.ones(3), 4)
    switching = scenario in ('switching', 'all')
    stay = 1 - np.exp(-rng.uniform(np.log(8), np.log(80), people)) if switching else np.full(people, .96)
    records, truth = [], []
    for p in range(people):
        operators = []
        for k, rate in enumerate(rates):
            w = rate * tempo[k, p]
            c, s = np.cos(w), np.sin(w)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
            operators.append(.95 * basis[k] @ R @ basis[k].T)
        rows = rng.dirichlet(.6 * np.ones(3), 4) if switching else shared
        labels = [rng.integers(4)]
        while len(labels) < frames:
            k = labels[-1]
            others = [j for j in range(4) if j != k]
            labels.append(k if rng.random() < stay[p] else others[rng.choice(3, p=rows[k])])
        path, x = [], np.zeros(3)
        for k in labels:
            x = operators[k] @ x + b[k] + offset[k, p] + .2 * rng.normal(size=3)
            path.append(x)
        records.append(np.asarray(path) @ C.T + .1 * rng.normal(size=(frames, 10)))
        truth.extend(labels)
    return records, list(range(people)), np.asarray(truth)


def mocap(directory):
    with (directory / 'metadata_per_seq.csv').open() as stream:
        metadata = sorted(csv.DictReader(stream), key=lambda row: int(row['seq_id']))
    with np.load(directory / 'dataset.npz') as data:
        bounds = data['doc_range']
        if len(bounds) != len(metadata) + 1:
            raise ValueError('MoCap metadata and record boundaries differ')
        return (list(np.split(data['X'], bounds[1:-1])),
                [row['subj_uid'] for row in metadata], data['TrueZ'].reshape(-1))


def parser(*, ablation=False):
    cli = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(cli)
    cli.add_argument('--mocap-dir', type=Path, help='Use all MoCap6 sequences instead of synthetic data')
    cli.add_argument('--output-dir', type=Path, required=True)
    cli.add_argument('--seed', type=int, default=0)
    cli.add_argument('--components', type=int, default=3)
    cli.add_argument('--koopman-rank', type=int, default=argparse.SUPPRESS)
    cli.add_argument('--koopman-steps', type=int, default=argparse.SUPPRESS)
    cli.add_argument('--sigma-prior', type=float, action=ExplicitValue, default=.1)
    cli.add_argument('--gamma-prior', type=float, action=ExplicitValue, default=.1)
    cli.add_argument('--gate-bias-scale', type=float, default=0.)
    cli.add_argument('--gate-screen-rounds', type=int)
    cli.add_argument('--proposal-order', choices=['standard', 'reverse', 'noise_first', 'dynamics_first'],
                     default='standard')
    cli.add_argument('--baseline-scope', choices=['patient', 'record'], default='patient')
    cli.add_argument('--baseline-scale', type=float, default=1.)
    cli.add_argument('--transition-concentration', type=float, default=10.)
    cli.add_argument('--pooled-rows', action='store_true')
    cli.add_argument('--local-dynamics', choices=['none', 'offset', 'full'], default='full')
    cli.add_argument('--operator-precision', type=float, default=10.)
    cli.add_argument('--offset-precision', type=float, default=10.)
    cli.add_argument('--learn-precision', action=argparse.BooleanOptionalAction, default=True)
    cli.add_argument('--warmup-steps', type=int, default=2)
    cli.add_argument('--window-size', type=int, help='Extra cross-patient split, window length in frames')
    cli.add_argument('--alignment-trials', type=int, default=2)
    cli.add_argument('--record-effects', action='store_true', help='Treat each visit as its own patient')
    cli.add_argument('--center-records', action='store_true', help='Center each recording before pooled scaling')
    cli.add_argument('--run-trials', type=int, default=3, help='Additional candidate refits per search invocation')
    cli.add_argument('--cut-min', type=int, default=5, help='Minimum moved window in frames')
    cli.add_argument('--cut-points', type=int, default=16, help='Coarse intervals per run before local refinement')
    if not ablation:
        cli.add_argument('--scenario', choices=SCENARIOS, default='all')
        cli.add_argument('--run-search', choices=RUN_SEARCHES, default='off')
        cli.add_argument('--run-screen', choices=('global', 'gate'), default='global')
        cli.add_argument('--run-schedule', choices=('each', 'final'), default='final')
    else:
        cli.set_defaults(run_search='off', run_screen='global', run_schedule='final')
    cli.set_defaults(dynamics_clock='shared-clock', constant_input=True, lds_degrees=5,
                     schedule='offline', offline_strategy='split_merge', lds_update='conjugate_batch',
                     lds_step_size=.2, sigma_mode='shared_diagonal', representation='koopman',
                     hmm_switch=True, calibration_sampling='uniform', noise_floor=1e-6,
                     d0_sigma_prior=.1, d0_gamma_prior=.1, hard_assignments=True,
                     split_merge_refine_steps=1, iterations=10, exploration_steps=6)
    return cli


def dataset(args):
    records, patients, truth = (synthetic(args.seed, scenario=args.scenario) if args.mocap_dir is None
                                else mocap(args.mocap_dir))
    if getattr(args, 'order', None):
        order = list(map(int, args.order))
        if sorted(order) != list(range(len(records))):
            raise ValueError('Each order must be a permutation of zero-based record indices')
        parts = np.split(truth, np.cumsum(list(map(len, records)))[:-1])
        truth = np.concatenate([parts[i] for i in order])
        records, patients = [records[i] for i in order], [patients[i] for i in order]
    if args.record_effects:
        patients = list(range(len(records)))
    if args.center_records:
        records = [r - r.mean(0) for r in records]
    x = np.concatenate(records)
    records = [(y - x.mean(0)) / np.maximum(x.std(0), 1e-8) for y in records]
    args.calibration_samples = len(x)
    return records, patients, truth


def population_options(args):
    return PopulationConfig(baseline_scale=args.baseline_scale, baseline_scope=args.baseline_scope,
        transition_concentration=None if args.pooled_rows else args.transition_concentration,
        gate_bias_scale=args.gate_bias_scale, local_dynamics=args.local_dynamics,
        operator_precision=args.operator_precision,
        offset_precision=args.offset_precision, learn_precision=args.learn_precision,
        warmup_steps=args.warmup_steps, alignment_trials=args.alignment_trials, window_size=args.window_size,
        run_search=args.run_search, run_screen=args.run_screen, run_schedule=args.run_schedule,
        run_trials=args.run_trials, cut_min=args.cut_min, cut_points=args.cut_points)


def fit(args, records, patients):
    options = population_options(args)
    initial = calibration_data(records, patient_ids=patients, population=options)
    return HDPGPC(configuration(initial, args)).fit_population(records, patient_ids=patients, population=options)


def metrics(truth, labels, starts, tolerance):
    matrix = contingency_matrix(truth, labels)
    matched = matrix[linear_sum_assignment(matrix, maximize=True)].sum()
    actual = predicted = hits = 0
    for y, z in zip(np.split(truth, starts[1:]), np.split(labels, starts[1:])):
        a, b = cuts(y), cuts(z)
        actual += len(a)
        predicted += len(b)
        hits += boundary_matches(a, b, tolerance)
    return dict(frame_error=float(1 - matched / len(labels)), switches=predicted,
                reference_switches=actual, matched_switches=hits, tolerance_frames=tolerance,
                boundary_precision=hits / predicted if predicted else float(not actual),
                boundary_recall=hits / actual if actual else 1.,
                boundary_f1=2 * hits / (actual + predicted) if actual + predicted else 1.)


def save(args, model, patients, truth):
    result, labels = model.population_, model.labels_
    h, c, _ = homogeneity_completeness_v_measure(truth, labels)
    per_record = [adjusted_rand_score(y, z) for y, z in
                  zip(np.split(truth, result['starts'][1:]), model.record_labels_)]
    summary = dict(ari=adjusted_rand_score(truth, labels), mean_record_ari=float(np.mean(per_record)),
                   homogeneity=h, completeness=c,
                   states=len(np.unique(labels)), records=len(patients), patients=len(set(patients)),
                   **metrics(truth, labels, result['starts'], 10 if args.mocap_dir else 2),
                   score=result['score'], precision=result['precision'])
    args.output_dir.mkdir(exist_ok=True, parents=True)
    arrays = {key: value for key, value in result.items() if isinstance(value, np.ndarray)}
    observation = model.observation_parameters_
    arrays.update({key: observation[key] for key in ('encoder', 'C', 'offset', 'Sigma')})
    if model.persistence_gates_ is not None:
        arrays.update({'gate_' + key: value for key, value in model.persistence_gates_.items()
                       if isinstance(value, np.ndarray)})
    np.savez_compressed(args.output_dir / 'fit.npz', **arrays, labels=labels, truth=truth,
                        patient_ids=patients, path=model.shared_path_['mean'])
    report = dict(summary=summary, arguments=vars(args), convergence=model.split_merge_convergence_,
                  record_ari=per_record, effective_warmup=result['warmup_steps'],
                  score_parts=result['score_parts'], alignment=result['alignment_history'],
                  search=model.split_merge_history_, run_history=result['run_history'])
    (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
    return summary


def main(argv=None):
    args = parser().parse_args(argv)
    records, patients, truth = dataset(args)
    print(json.dumps(save(args, fit(args, records, patients), patients, truth)))


if __name__ == '__main__':
    main()
