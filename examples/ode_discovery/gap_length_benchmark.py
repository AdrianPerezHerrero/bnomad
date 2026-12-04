"""Compare learned and Brownian-velocity smoothers at fixed missing fractions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json

import numpy as np
from threadpoolctl import threadpool_limits

from kalman_sindy_reference import apply_brownian, fit_brownian
from run_full_benchmark import DATASETS, MEASURED, RESULTS, configure_imports


LEVELS = ("short", "medium", "long")
SYNTHETIC_SEEDS = (0, 3, 7, 11, 17, 23, 29, 37)
MEASURED_SEEDS = (0, 3, 11, 17)


def fixed_gaps(length, count, seed, delay=0):
    """Distribute exactly 30% missing state rows across a specified number of gaps."""
    withheld = round(.30 * length)
    widths = np.full(count, withheld // count)
    widths[:withheld % count] += 1
    if min(widths) < max(1, 2 * delay):
        raise ValueError("The gap budget is too small for this delay embedding")

    # Reserve a common prefix for calibrating sensor noise, and leave enough
    # space to contain the delay guard within each contiguous missing state span.
    first = min(40, length // 9)
    retained = np.full(count + 1, max(delay, 1))
    retained[0] = max(first, retained[0])
    rng = np.random.default_rng(seed)
    weights = rng.uniform(.8, 1.2, len(retained))
    proportional = (length - withheld - retained.sum()) * weights / weights.sum()
    allocated = np.floor(proportional).astype(int)
    leftover = length - withheld - retained.sum() - allocated.sum()
    allocated[np.argsort(-(proportional - allocated))[:leftover]] += 1
    retained += allocated
    if min(retained) < max(delay, 1):
        raise ValueError("Invalid retained span allocation")
    observed_raw = np.ones(length, dtype=bool)
    start = retained[0]
    for width, next_span in zip(widths, retained[1:]):
        observed_raw[start:start + width - delay] = False
        start += width + next_span
    visible = observed_raw.copy()
    if delay:
        visible[delay:] &= observed_raw[:-delay]
    if (~visible).sum() != withheld or np.count_nonzero(visible[:-1] & ~visible[1:]) != count:
        raise AssertionError("Fixed-missingness mask construction failed")
    return visible


def true_coefficients(dataset, powers, *, paper_duffing=False):
    """Return the simulator coefficients in uncentered physical coordinates."""
    if dataset == "duffing":
        k, cubic = (.05, 1.) if paper_duffing else (1., .8)
        terms = {(0, 1): (1., -.2), (1, 0): (0., -k), (3, 0): (0., -cubic)}
    elif dataset == "lorenz":
        terms = {(1, 0, 0): (-10., 28., 0.), (0, 1, 0): (10., -1., 0.), (1, 0, 1): (0., -1., 0.),
                 (0, 0, 1): (0., 0., -8. / 3.), (1, 1, 0): (0., 0., 1.)}
    else:
        return None
    return np.array([terms.get(tuple(power), (0.,) * len(power)) for power in powers])


def equation_scores(model, coords, truth):
    coefficients = model.in_physical_units(coords).coefficients
    # Threshold term contributions in standardized state/time units, without
    # shifting the polynomial origin for the support calculation.
    scale = np.prod(coords.scale**model.powers, axis=1)[:, None] / coords.scale
    guess, known = np.abs(coefficients * scale) >= .05, truth != 0.
    overlap = np.sum(guess & known)
    return {"coefficient_nrmse": float(np.linalg.norm((coefficients - truth) * scale) /
                                        np.linalg.norm(truth * scale)),
            "support_f1": float(2 * overlap / (guess.sum() + known.sum())),
            "physical_coefficients": coefficients.tolist()}


def evaluate_condition(dataset, trial, seed, visible_train, visible_test, train, validation, noisy_test, sensor, coords,
                       *, coupling_ablation=False, include_bnomad=True, paths=None,
                       temporal_lengths_ticks=(4, 8, 16, 24)):
    from expanded_benchmark import ps, score_rollout, tune_sparse, weak_candidates
    from gp_reconstruction import choose_field
    from linear_pilots import filter_smooth, oracle_lds
    from paired_clock import conditional_fit
    from parallel_nonlinear import temporal_candidates
    from run import nrmse

    dt = trial.dt
    reference = coords.encode(trial.states[2])
    horizon = dt * np.arange(min(round(trial.horizon / dt) + 1, len(validation), len(reference)))
    validation = coords.encode(validation[:len(horizon)])
    grid = dt * np.arange(len(train))
    observed, test = np.zeros_like(train), np.zeros_like(reference)
    observed[visible_train] = coords.encode(train[visible_train])
    test[visible_test] = coords.encode(noisy_test[visible_test])
    prior = observed[visible_train].mean(axis=0)
    covariance = np.eye(len(sensor))
    R = np.diag(sensor**2)
    smooth, gaps = {}, {}
    smooth["brownian"], brownian_slopes, alphas = fit_brownian(observed, visible_train, dt)
    path = apply_brownian(test, visible_test, alphas)
    gaps["brownian"] = float(np.sqrt(np.mean((path[~visible_test] - reference[~visible_test])**2)))
    if paths is not None:
        paths["gap_brownian"] = coords.decode(path)
    params = {"affine_rts": oracle_lds(observed, visible_train, sensor, iterations=100)}
    if include_bnomad:
        params["bnomad"] = conditional_fit(observed, visible_train, sensor, seed, "physical-clock")
    if coupling_ablation:
        for name, structure in (("coupled_rts", "diagonal_process"), ("diagonal_rts", "diagonal")):
            params[name] = oracle_lds(observed, visible_train, sensor, iterations=100, structure=structure)
        known = np.flatnonzero(visible_test)
        linear = np.column_stack([np.interp(np.arange(len(test)), known, column[visible_test]) for column in test.T])
        gaps["linear"] = float(np.sqrt(np.mean((linear[~visible_test] - reference[~visible_test])**2)))
        if paths is not None:
            paths["gap_linear"] = coords.decode(linear)
    for name, fit in params.items():
        *_, smooth[name], _, _ = filter_smooth(observed, visible_train, *fit, R, prior, covariance)
        *_, path, _, _ = filter_smooth(test, visible_test, *fit, R, prior, covariance)
        gaps[name] = float(np.sqrt(np.mean((path[~visible_test] - reference[~visible_test])**2)))
        if paths is not None:
            paths[f"gap_{name}"] = coords.decode(path)

    library = ps.PolynomialLibrary(degree=3).fit(observed[visible_train])
    weak = {"raw_weak": observed, **{name + "_weak": values for name, values in smooth.items()}}
    options = list(weak_candidates(weak, visible_train, dt, seed))
    models = {name: tune_sparse((option for key, option in options if key == name), library.powers_, validation, horizon)
              for name in weak}
    strong = [(0, np.asarray(library.transform(smooth["brownian"][visible_train])), brownian_slopes[visible_train])]
    models["brownian_sindy"] = tune_sparse(strong, library.powers_, validation, horizon)
    gp = {"direct_gp": (grid[visible_train], observed[visible_train], sensor),
          **{name + "_gp": (grid, values, np.full(len(sensor), .01)) for name, values in smooth.items()}}
    for name, (ticks, values, noise) in gp.items():
        try:
            field, length, error = choose_field(temporal_candidates(ticks, values, noise, grid,
                                                                   dt * np.asarray(temporal_lengths_ticks)),
                                                validation, horizon)
            models[name] = error, field, {"temporal_length_seconds": float(length)}
        except RuntimeError:
            models[name] = None

    starts = np.linspace(0, len(reference) - len(horizon), 3, dtype=int)
    if paths is not None:
        paths.update(test_states=trial.states[2], test_visible=visible_test, rollout_times=horizon,
                     rollout_starts=starts)
    actual_field = None if trial.field is None else np.array([trial.field(x) for x in trial.states[2]]) / coords.scale
    truth = true_coefficients(dataset, library.powers_)
    scores = {}
    for name, fit in models.items():
        if fit is None:
            scores[name] = {"status": "validation_failed", "rollout_nrmse": None}
            continue
        val, model, settings = fit
        predictions, errors = score_rollout(model, reference, horizon, starts)
        if paths is not None:
            paths[f"rollout_{name}"] = coords.decode(predictions)
        completed = None not in errors
        scores[name] = {"status": "ok" if completed else "rollout_failed", "rollout_errors": errors,
                        "rollout_nrmse": float(np.mean(errors)) if completed else None,
                        "validation_mse": val, **settings}
        if actual_field is not None:
            scores[name]["field_nrmse"] = nrmse(model.predict(reference), actual_field)
            if hasattr(model, "powers"):
                scores[name].update(equation_scores(model, coords, truth))
    result = {"methods": scores, "gap_rmse_training_sd": gaps, "brownian_alpha_per_tick": alphas.tolist(),
            "train_missing": int((~visible_train).sum()), "test_missing": int((~visible_test).sum()),
            "train_ticks": len(train), "test_ticks": len(reference)}
    if coupling_ablation:
        result["transition_matrices_standardized"] = {key: fit[0].tolist() for key, fit in params.items()}
    return result


def gap_task(dataset, fold, seed, source, out, vendor):
    configure_imports(vendor)
    from expanded_benchmark import estimate_noise
    from expanded_benchmark_data import load_trial
    from run import Coordinates, write_json

    target = out / dataset / f"fold_{fold}" / f"seed_{seed}"
    if (target / "metrics.json").is_file():
        return str(target), "reused"
    with threadpool_limits(limits=1):
        data = load_trial(dataset, fold, source, seed=seed)
        train, validation, test = data.states
        counts = (3, 2, 1) if data.delay else (12, 6, 3)
        train_masks = [fixed_gaps(len(train), count, seed, data.delay) for count in counts]
        test_masks = [fixed_gaps(len(test), count, seed + 600, data.delay) for count in counts]
        if data.field is not None:
            noise = train.std(axis=0) * .05
            rng = np.random.default_rng([seed, 56])
            train, validation, test = [values + rng.normal(0, noise, values.shape) for values in data.states]
        common = np.logical_and.reduce(train_masks)
        coords = Coordinates.fit(train[common])
        prefix = min(40, len(train) // 9)
        sensor = (noise / coords.scale if data.field is not None else
                  estimate_noise(coords.encode(train[:prefix]), np.ones(prefix, dtype=bool)))
        conditions = {}
        for level, members, visible, count in zip(LEVELS, train_masks, test_masks, counts):
            row = evaluate_condition(dataset, data, seed, members, visible, train, validation, test, sensor, coords)
            conditions[level] = {**row, "gaps": count, "mean_train_gap_seconds": row["train_missing"] * data.dt / count}
        target.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target / "masks.npz", train_masks=train_masks, test_masks=test_masks,
                            training_scale=coords.scale, measurement_sd=sensor)
        write_json(target / "metrics.json", {"dataset": dataset, "fold": fold, "seed": seed, "source": data.source,
                   "dt": data.dt, "conditions": conditions})
    return str(target), "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--source", type=Path, default=RESULTS / "expanded_benchmark" / "source")
    parser.add_argument("--vendor", type=Path, default=RESULTS / "expanded_benchmark" / "vendor")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "gap_length_study" / "gaps")
    args = parser.parse_args()
    tasks = [(dataset, fold, seed, args.source.resolve(), args.out_dir.resolve(), args.vendor.resolve())
             for dataset in args.datasets for fold in (range(1, 4) if dataset in MEASURED else (1,))
             for seed in (args.seeds or (MEASURED_SEEDS if dataset in MEASURED else SYNTHETIC_SEEDS))]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(gap_task, *task) for task in tasks]
        for future in as_completed(futures):
            location, status = future.result()
            print(f"{location}: {status}", flush=True)


if __name__ == "__main__":
    main()
