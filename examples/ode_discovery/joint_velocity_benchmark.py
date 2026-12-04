"""Compare joint affine state–velocity smoothing with affine RTS followed by a temporal GP."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from expanded_benchmark_data import load_trial
from gap_length_benchmark import LEVELS, MEASURED_SEEDS, SYNTHETIC_SEEDS, fixed_gaps
from gp_reconstruction import choose_field
from kalman_sindy_reference import fit_brownian, solve_brownian
from linear_pilots import filter_smooth, oracle_lds
from run_full_benchmark import RESULTS, configure_imports


DATASETS = ("duffing", "lorenz", "double_pendulum")
LABELS = ("affine_temporal_gp", "joint_affine", "joint_temporal_gp", "brownian_velocity")
WIDTHS = np.array([4, 8, 16, 24])
EM_ITERATIONS = 100
INTEGRATED_NOISE = np.array([[1 / 3, .5], [.5, 1.]])
CONSTANT_VELOCITY = np.array([[1., 1.], [0., 1.]])


def positive_covariance(matrix, floor=1e-10):
    """Remove numerical asymmetry and floor covariance eigenvalues."""
    eigenvalues, directions = np.linalg.eigh((matrix + matrix.T) / 2)
    return (directions * np.maximum(eigenvalues, floor)) @ directions.T


def augmented_parameters(acceleration, innovation):
    return chain_parameters(acceleration, innovation, CONSTANT_VELOCITY, INTEGRATED_NOISE)


def chain_parameters(drift, innovation, baseline, noise):
    dimension = len(innovation)
    injection = np.kron(noise[:, -1:], np.eye(dimension))
    return (np.kron(baseline, np.eye(dimension)) + injection @ drift[:, :-1],
            injection @ drift[:, -1], np.kron(noise, innovation))


def fit_joint(values, visible, R, state_prior, brownian_states, brownian_slopes, dt):
    """Fit a left-step affine acceleration with integrated process noise by EM."""
    dimension = values.shape[1]
    eye = np.eye(dimension)
    H = np.column_stack((eye, np.zeros_like(eye)))
    # Measure time in ticks within the smoother, so v is displacement per tick.
    # Brownian estimates initialize the latent velocities and are never observations.
    initial = np.column_stack((brownian_states, dt * brownian_slopes))
    velocity = initial[:, dimension:]
    prior = np.r_[state_prior, np.zeros(dimension)]
    prior_covariance = np.diag(np.r_[np.ones(dimension), np.maximum(velocity.var(axis=0), 1e-4)])
    fitted = fit_integrated_chain(values, visible, R, H, initial, prior, prior_covariance,
                                  CONSTANT_VELOCITY, INTEGRATED_NOISE)
    return fitted, H, prior, prior_covariance


def fit_integrated_chain(values, visible, R, H, initial, prior, prior_covariance, baseline, noise,
                         *, initial_ridge=1e-5, covariance_floor=1e-10):
    """EM for an integrated derivative chain with affine drift on the last block."""
    order = len(noise)
    dimension = initial.shape[1] // order
    last = slice(-dimension, None)
    design = np.column_stack((initial[:-1], np.ones(len(initial) - 1)))
    increment = np.diff(initial[:, last], axis=0)
    drift = np.linalg.lstsq(design, increment, rcond=None)[0].T
    residual = increment - design @ drift.T
    innovation = positive_covariance(residual.T @ residual / len(design) + initial_ridge * np.eye(dimension),
                                     covariance_floor)
    noise_precision = np.linalg.inv(noise)
    selector = np.zeros_like(drift)
    selector[:, -dimension-1:-1] = np.eye(dimension)
    for _ in range(EM_ITERATIONS):
        A, b, Q = chain_parameters(drift, innovation, baseline, noise)
        *_, mean, covariance, lag = filter_smooth(values, visible, A, b, Q, R, prior, prior_covariance, H=H)
        design = np.column_stack((mean[:-1], np.ones(len(mean) - 1)))
        xx, yx, yy = design.T @ design, mean[1:].T @ design, mean[1:].T @ mean[1:]
        xx[:-1, :-1] += covariance[:-1].sum(axis=0)
        yx[:, :-1] += lag.sum(axis=0)
        yy += covariance[1:].sum(axis=0)
        # The drift injection is the last column of the noise block. Its
        # precision-weighted vector selects the next highest derivative.
        drift = np.linalg.solve(xx, yx[last].T).T - selector
        A, b, _ = chain_parameters(drift, innovation, baseline, noise)
        parameters = np.column_stack((A, b))
        product = parameters @ yx.T
        residual = yy - product - product.T + parameters @ xx @ parameters.T
        blocks = residual.reshape(order, dimension, order, dimension)
        innovation = positive_covariance(np.einsum("ij,iajb->ab", noise_precision, blocks) / (order * len(design)),
                                         covariance_floor)
    return chain_parameters(drift, innovation, baseline, noise)


def evaluate(trial, records, masks, coords, sensor, seed):
    from expanded_benchmark import ps, score_rollout, tune_sparse
    from parallel_nonlinear import temporal_candidates
    from run import nrmse

    train, validation, test = map(coords.encode, records)
    visible_train, visible_test = masks
    truth_test = coords.encode(trial.states[2])
    dt = trial.dt
    ticks = dt * np.arange(len(train))
    grid = dt * np.arange(round(trial.horizon / dt) + 1)
    starts = np.linspace(0, len(test) - len(grid), 3, dtype=int)
    dimension = train.shape[1]
    prior = train[visible_train].mean(axis=0)
    R = np.diag(sensor**2)
    state_fit = oracle_lds(train, visible_train, sensor, iterations=EM_ITERATIONS)
    state_train, state_test = [filter_smooth(x, mask, *state_fit, R, prior, np.eye(dimension))[4]
                               for x, mask in ((train, visible_train), (test, visible_test))]
    brownian_train, brownian_velocity, ratios = fit_brownian(train, visible_train, dt)
    brownian_test, brownian_test_velocity = map(np.column_stack, zip(*(
        solve_brownian(test[:, [k]], visible_test, alpha) for k, alpha in enumerate(ratios)
    )))
    joint_fit, H, joint_prior, joint_covariance = fit_joint(
        train, visible_train, R, prior, brownian_train, brownian_velocity, dt)
    joint_train, joint_test = [filter_smooth(x, mask, *joint_fit, R, joint_prior, joint_covariance, H=H)[4]
                               for x, mask in ((train, visible_train), (test, visible_test))]

    pseudo_noise = np.full(dimension, .01)
    labels = {
        "affine_temporal_gp": list(temporal_candidates(ticks, state_train, pseudo_noise, ticks, dt * WIDTHS)),
        "joint_affine": [(0, joint_train[:, :dimension], joint_train[:, dimension:] / dt)],
        "joint_temporal_gp": list(temporal_candidates(ticks, joint_train[:, :dimension], pseudo_noise,
                                                       ticks, dt * WIDTHS)),
        "brownian_velocity": [(0, brownian_train, brownian_velocity)],
    }
    test_states = {"affine_temporal_gp": state_test, "joint_affine": joint_test[:, :dimension],
                   "joint_temporal_gp": joint_test[:, :dimension], "brownian_velocity": brownian_test}
    test_slopes = {"joint_affine": joint_test[:, dimension:] / dt, "brownian_velocity": brownian_test_velocity / dt}
    library = ps.PolynomialLibrary(degree=3).fit(train[visible_train])
    # The measured angular velocities are the available reference for the
    # derivatives of angles. No measured acceleration is used as truth.
    if trial.field is None:
        derivative_columns = slice(0, 2)
        derivative_truth = trial.states[2][:, 2:4] / coords.scale[:2]
    else:
        derivative_columns = slice(None)
        derivative_truth = np.stack([trial.field(x) for x in trial.states[2]]) / coords.scale
    gap = ~visible_test
    rows = {}
    example = {"truth_test": truth_test, "derivative_truth": derivative_truth, "test_observed": test[visible_test],
               "test_visible": visible_test, "time": ticks}
    for key, candidates in labels.items():
        row = {"gap_state_rmse": float(np.sqrt(np.mean((test_states[key][gap] - truth_test[gap])**2)))}
        try:
            field, width, val = choose_field(candidates, validation[:len(grid)], grid)
        except RuntimeError:
            gp = None
        else:
            gp = val, field, {"label_setting_seconds": float(width) or None}
        if key in ("affine_temporal_gp", "joint_temporal_gp") and gp is not None:
            test_slopes[key] = next(temporal_candidates(ticks, test_states[key], pseudo_noise, ticks, (width,)))[2]
        row["gap_derivative_nrmse"] = (nrmse(test_slopes[key][gap, derivative_columns], derivative_truth[gap])
                                       if key in test_slopes else None)
        sparse = tune_sparse(((width, np.asarray(library.transform(x)), v) for width, x, v in candidates),
                             library.powers_, validation[:len(grid)], grid)
        for name, fit in (("gp", gp), ("sindy", sparse)):
            if fit is None:
                row[name] = {"status": "validation_failed", "rollout_nrmse": None}
                continue
            error, model, settings = fit
            predictions, scores = score_rollout(model, truth_test, grid, starts)
            complete = None not in scores
            row[name] = {"status": "ok" if complete else "rollout_failed", "validation_mse": error,
                         "rollout_nrmse": float(np.mean(scores)) if complete else None, "rollout_errors": scores,
                         "field_nrmse": nrmse(model.predict(truth_test)[:, derivative_columns], derivative_truth),
                         **settings}
            if seed == 0 and name == "gp":
                example[f"forecast_{key}"] = predictions
        if seed == 0:
            example[f"state_{key}"] = test_states[key]
            if key in test_slopes:
                example[f"velocity_{key}"] = test_slopes[key][:, derivative_columns]
        rows[key] = row
    return rows, {**example, "forecast_grid": grid, "forecast_starts": starts}


def task(dataset, fold, seed, source, vendor, out):
    configure_imports(vendor)
    from expanded_benchmark import estimate_noise
    from run import Coordinates, write_json

    target = out / dataset / f"fold_{fold}" / f"seed_{seed}"
    metrics = target / "metrics.json"
    if metrics.is_file():
        previous = json.loads(metrics.read_text(encoding="utf-8"))
        if all(set(row) == set(LABELS) for row in previous["conditions"].values()):
            return target, "reused"
    with threadpool_limits(limits=1):
        trial = load_trial(dataset, fold, source, seed=seed)
        records = trial.states
        train_masks = [fixed_gaps(len(records[0]), count, seed) for count in (12, 6, 3)]
        test_masks = [fixed_gaps(len(records[2]), count, seed + 600) for count in (12, 6, 3)]
        if trial.field is not None:
            noise = records[0].std(axis=0) * .05
            rng = np.random.default_rng([seed, 56])
            records = [x + rng.normal(0, noise, x.shape) for x in records]
        coords = Coordinates.fit(records[0][np.logical_and.reduce(train_masks)])
        prefix = min(40, len(records[0]) // 9)
        sensor = (noise / coords.scale if trial.field is not None else
                  estimate_noise(coords.encode(records[0][:prefix]), np.ones(prefix, dtype=bool)))
        target.mkdir(parents=True, exist_ok=True)
        conditions = {}
        for level, mask_train, mask_test in zip(LEVELS, train_masks, test_masks):
            masks = mask_train, mask_test
            conditions[level], traces = evaluate(trial, records, masks, coords, sensor, seed)
            if seed == 0:
                np.savez_compressed(target / f"{level}_paths.npz", **traces)
        np.savez_compressed(target / "masks.npz", train_masks=train_masks, test_masks=test_masks,
                            training_scale=coords.scale, measurement_sd=sensor)
        staging = metrics.with_suffix(".tmp")
        write_json(staging, {"dataset": dataset, "fold": fold, "seed": seed, "source": trial.source,
                             "dt": trial.dt, "em_iterations": EM_ITERATIONS, "conditions": conditions})
        staging.replace(metrics)
    return target, "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--source", type=Path, default=RESULTS / "expanded_benchmark" / "source")
    parser.add_argument("--vendor", type=Path, default=RESULTS / "expanded_benchmark" / "vendor")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "joint_velocity" / "cases")
    args = parser.parse_args()
    cases = [(dataset, fold, seed, args.source.resolve(), args.vendor.resolve(), args.out_dir.resolve())
             for dataset in args.datasets for fold, seed in product(
                 (1, 2, 3) if dataset == "double_pendulum" else (1,),
                 args.seeds or (MEASURED_SEEDS if dataset == "double_pendulum" else SYNTHETIC_SEEDS))]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(task, *case) for case in cases]
        for job in as_completed(jobs):
            path, status = job.result()
            print(f"{path}: {status}", flush=True)


if __name__ == "__main__":
    main()
