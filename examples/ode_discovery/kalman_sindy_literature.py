"""Run a paper-aligned Duffing/Lorenz noise and duration benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter
from threadpoolctl import threadpool_limits

from expanded_benchmark_data import lorenz
from gap_length_benchmark import equation_scores, true_coefficients
from kalman_sindy_reference import fit_brownian
from run_full_benchmark import RESULTS, configure_imports


DT = .01
DURATIONS = (2., 8.)
NOISE_LEVELS = (.05, .20)
SYSTEMS = ("duffing", "lorenz")
SEEDS = (19, 37, 71, 89, 109)
PROTOCOL = 2


def duffing(values):
    position, velocity = values
    return np.array([velocity, -.05 * position - .2 * velocity - position**3])


def ensemble(dataset, seed):
    field, center = (duffing, [0., 0.]) if dataset == "duffing" else (lorenz, [0., 0., 15.])
    rng = np.random.default_rng(seed)
    initial = rng.normal(center, 3., size=(17, len(center)))
    times = DT * np.arange(round(max(DURATIONS) / DT))
    values = [solve_ivp(lambda _, x: field(x), (0., times[-1]), start, t_eval=times,
                        method="DOP853", rtol=1e-10, atol=1e-12) for start in initial]
    if not all(result.success for result in values):
        raise RuntimeError("A literature reference trajectory failed to integrate")
    clean = np.stack([result.y.T for result in values], axis=1)
    return field, clean, rng.standard_normal(clean[:, :12].shape)


def pooled_rts(values, coefficients, process, observation):
    """Smooth replicate trajectories with a shared covariance and separate priors."""
    ticks, _, dimension = values.shape
    A, b = coefficients[:, :-1], coefficients[:, -1]
    identity = np.eye(dimension)
    filtered, predicted = np.empty_like(values), np.empty_like(values)
    cov = np.empty((ticks, dimension, dimension))
    pred_cov = np.empty_like(cov)
    for t in range(ticks):
        predicted[t] = filtered[t - 1] @ A.T + b if t else values[0]
        pred_cov[t] = A @ cov[t - 1] @ A.T + process if t else identity
        gain = np.linalg.solve(pred_cov[t] + observation, pred_cov[t]).T
        filtered[t] = predicted[t] + (values[t] - predicted[t]) @ gain.T
        projection = identity - gain
        cov[t] = projection @ pred_cov[t] @ projection.T + gain @ observation @ gain.T
    lag_cov = np.empty_like(cov[1:])
    for t in range(ticks - 2, -1, -1):
        gain = np.linalg.solve(pred_cov[t + 1], A @ cov[t]).T
        filtered[t] += (filtered[t + 1] - predicted[t + 1]) @ gain.T
        cov[t] += gain @ (cov[t + 1] - pred_cov[t + 1]) @ gain.T
        lag_cov[t] = cov[t + 1] @ gain.T
    return filtered, cov, lag_cov


def affine_smoother(values, measurement_sd, iterations=30):
    """Pool within-trajectory EM statistics without transitions between records."""
    _, replicates, dimension = values.shape
    starts, targets = (part.reshape(-1, dimension) for part in (values[:-1], values[1:]))
    design = np.column_stack((starts, np.ones(len(starts))))
    coef = np.linalg.lstsq(design, targets, rcond=None)[0].T
    identity = np.eye(dimension)
    Q, R = identity * .003, np.diag(measurement_sd**2)
    for _ in range(iterations):
        means, covariance, lag = pooled_rts(values, coef, Q, R)
        starts, targets = (part.reshape(-1, dimension) for part in (means[:-1], means[1:]))
        design = np.column_stack((starts, np.ones(len(starts))))
        xx, yx, yy = design.T @ design, targets.T @ design, targets.T @ targets
        xx[:-1, :-1] += replicates * covariance[:-1].sum(axis=0)
        yx[:, :-1] += replicates * lag.sum(axis=0)
        yy += replicates * covariance[1:].sum(axis=0)
        coef = np.linalg.solve(xx, yx.T).T
        estimate = (yy - coef @ yx.T) / len(design)
        Q = (estimate + estimate.T) / 2 + 1e-8 * identity
    return pooled_rts(values, coef, Q, R)[0]


def pool_candidates(records):
    combined = {}
    for record in records:
        for width, design, target in record:
            designs, targets = combined.setdefault(width, ([], []))
            designs.append(design)
            targets.append(target)
    return [(width, np.concatenate(designs), np.concatenate(targets))
            for width, (designs, targets) in combined.items()]


def evaluate(dataset, field, clean, normals, noise, seed, duration):
    from expanded_benchmark import ps, strong_candidates, tune_sparse, weak_candidates
    from gp_reconstruction import rollout
    from run import Coordinates, nrmse

    ticks = round(duration / DT)
    reference = clean[:ticks, 12:]
    sd = np.sqrt(np.mean(reference**2) * noise)
    observed = clean[:ticks, :12] + normals[:ticks] * sd
    dimension = clean.shape[-1]
    coords = Coordinates(np.zeros(dimension), observed[:, :10].reshape(-1, dimension).std(axis=0))
    training = coords.encode(observed[:, :10])
    length = min(ticks, 1 + round((2. if dataset == "duffing" else 1.5) / DT))
    times = DT * np.arange(length)
    # Use short reset windows to tune on noisy validation data, with a shared
    # local estimate of each starting state. Test rollouts still use longer horizons.
    val_length = 1 + round((.50 if dataset == "duffing" else .30) / DT)
    val_times = DT * np.arange(val_length)
    validation = []
    for record in coords.encode(observed[:, 10:12]).transpose(1, 0, 2):
        initial = savgol_filter(record, 11, 3, axis=0)
        for start in np.linspace(0, ticks - val_length, 3, dtype=int):
            segment = record[start:start + val_length].copy()
            segment[0] = initial[start]
            validation.append(segment)
    validation = np.stack(validation)
    members = np.ones(ticks, dtype=bool)
    library = ps.PolynomialLibrary(degree=3).fit(training.reshape(-1, dimension))
    truth = true_coefficients(dataset, library.powers_, paper_duffing=True)
    brownian, slopes, alphas = fit_brownian(training.reshape(ticks, -1), members, DT)
    brownian = brownian.reshape(training.shape)
    slopes = slopes.reshape(training.shape)
    residuals = np.diff(training, n=3, axis=0).reshape(-1, dimension)
    mad = np.median(np.abs(residuals - np.median(residuals, axis=0)), axis=0)
    sensor = np.maximum(1.4826 * mad / np.sqrt(20), .005)
    affine = affine_smoother(training, sensor)
    trim = slice(1, -1)
    brownian_strong = [(0, np.asarray(library.transform(brownian[trim].reshape(-1, dimension))),
                        slopes[trim].reshape(-1, dimension))]
    affine_strong = [(0, np.asarray(library.transform(affine[trim].reshape(-1, dimension))),
                      ((affine[2:] - affine[:-2]) / (2 * DT)).reshape(-1, dimension))]
    candidates = {"savgol_sindy": pool_candidates(strong_candidates(segment, members, DT, library)
                                                 for segment in training.transpose(1, 0, 2)),
                  "brownian_sindy": brownian_strong, "affine_rts_sindy": affine_strong}
    weak = {"raw_weak": [], "brownian_weak": [], "affine_rts_weak": []}
    for index in range(training.shape[1]):
        variants = {"raw_weak": training[:, index], "brownian_weak": brownian[:, index],
                    "affine_rts_weak": affine[:, index]}
        per_record = {key: [] for key in weak}
        for key, candidate in weak_candidates(variants, members, DT, seed + index):
            per_record[key].append(candidate)
        for key in weak:
            weak[key].append(per_record[key])
    candidates.update({key: pool_candidates(records) for key, records in weak.items()})

    physical_field = np.array([field(x) for x in reference.transpose(1, 0, 2).reshape(-1, dimension)]) / coords.scale
    test = coords.encode(reference).transpose(1, 0, 2)
    metrics = {}
    for key, designs in candidates.items():
        fit = tune_sparse(designs, library.powers_, validation, val_times)
        if fit is None:
            metrics[key] = {"rollout_nrmse": None, "status": "validation_failed"}
            continue
        val, model, settings = fit
        errors = [nrmse(rollout(model.predict, segment[0], times), segment[:length]) for segment in test]
        scores = equation_scores(model, coords, truth)
        coefficient_mae = np.mean(np.abs(np.asarray(scores["physical_coefficients"]) - truth))
        complete = None not in errors
        metrics[key] = {**scores, **settings, "rollout_nrmse": float(np.mean(errors)) if complete else None,
                        "rollout_errors": errors, "validation_mse": val, "coefficient_mae": float(coefficient_mae),
                        "field_nrmse": nrmse(model.predict(test.reshape(-1, dimension)), physical_field),
                        "status": "ok" if complete else "rollout_failed"}
    return {"duration_seconds": duration, "noise_to_signal_power": noise, "noise_sd": float(sd),
            "affine_estimated_noise_sd_standardized": sensor.tolist(),
            "brownian_alpha_per_tick": alphas.tolist(), "rollout_seconds": float(times[-1]),
            "validation_seconds": float(val_times[-1]), "methods": metrics}


def literature_task(dataset, seed, out, vendor):
    configure_imports(vendor)
    from run import write_json

    target = out / dataset / f"seed_{seed}" / "metrics.json"
    if target.is_file() and json.loads(target.read_text(encoding="utf-8")).get("protocol") == PROTOCOL:
        return target, "reused"
    with threadpool_limits(limits=1):
        field, clean, normals = ensemble(dataset, seed)
        rows = [evaluate(dataset, field, clean, normals, noise, seed, duration)
                for duration, noise in product(DURATIONS, NOISE_LEVELS)]
        target.parent.mkdir(parents=True, exist_ok=True)
        write_json(target, {"protocol": PROTOCOL, "dataset": dataset, "seed": seed, "dt": DT, "conditions": rows})
    return target, "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--vendor", type=Path, default=RESULTS / "expanded_benchmark" / "vendor")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "gap_length_study" / "literature")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(literature_task, dataset, seed, args.out_dir.resolve(), args.vendor.resolve())
                   for dataset, seed in product(args.datasets, args.seeds)]
        for future in as_completed(futures):
            location, status = future.result()
            print(f"{location}: {status}", flush=True)


if __name__ == "__main__":
    main()
