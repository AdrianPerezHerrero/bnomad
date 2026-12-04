"""Held-out ODE readouts on independent synthetic trajectories and two measured datasets."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from scipy.signal import savgol_filter
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from benchmark_dependencies import load_pysindy
from expanded_benchmark_data import PILOT_SEEDS, SYSTEMS, load_trial
from gp_reconstruction import choose_field, rollout, validation_score
from linear_pilots import filter_smooth, oracle_lds
from paired_clock import conditional_fit
from parallel_nonlinear import temporal_candidates
from run import Coordinates, nrmse, repository_metadata, write_json
from weak_baseline import SparsePolynomial, save_polynomial


ps, pysindy_version = load_pysindy()


def masks(length, seed, delay):
    rng = np.random.default_rng(seed)
    base = np.ones(length, dtype=bool)
    for centre in (.19, .43, .69):
        start = round(length * (centre + rng.uniform(-.025, .025)))
        base[start:start + round(.09 * length)] = False
    visible = base.copy()
    if delay:
        visible[delay:] &= base[:-delay]
    return visible, ~base


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return tuple(slice(first, last) for first, last in edges.reshape(-1, 2))


def estimate_noise(values, members):
    residuals = np.concatenate([np.diff(values[block], n=3, axis=0) for block in runs(members)])
    mad = np.median(np.abs(residuals - np.median(residuals, axis=0)), axis=0)
    return np.clip(1.4826 * mad / np.sqrt(20), .005, .20)


def strong_candidates(values, members, dt, library):
    for length in (5, 9, 15):
        differentiation = ps.FiniteDifference(order=2)
        segments = [savgol_filter(values[block], length, 3, axis=0) for block in runs(members)
                    if block.stop - block.start >= length]
        smooth = [segment[length // 2:-(length // 2)] for segment in segments if len(segment) >= length + 2]
        target = [differentiation(segment, dt)[length // 2:-(length // 2)] for segment in segments
                  if len(segment) >= length + 2]
        if smooth:
            yield length, np.asarray(library.transform(np.concatenate(smooth))), np.concatenate(target)


def weak_candidates(trajectories, members, dt, seed):
    """Reuse PySINDy's test functions across the raw and smoothed inputs."""
    funcs = [lambda a: a, lambda a, b: a * b, lambda a, b, c: a * b * c]
    function_names = [lambda a: a, lambda a, b: f"{a} {b}", lambda a, b, c: f"{a} {b} {c}"]
    for half_width in (3, 5, 8):
        designs = {key: [] for key in trajectories}
        targets = {key: [] for key in trajectories}
        np.random.seed((seed + half_width) % 2**32)
        for block in runs(members):
            length = block.stop - block.start
            if length < 2 * half_width + 3:
                continue
            library = ps.WeakPDELibrary(library_functions=funcs, function_names=function_names,
                                        interaction_only=False, include_bias=True,
                                        spatiotemporal_grid=dt * np.arange(length)[:, None], K=max(32, length),
                                        H_xt=half_width * dt, p=4)
            for key, data in trajectories.items():
                segment = data[block]
                designs[key].append(np.asarray(library.fit_transform(segment)))
                targets[key].append(library.convert_u_dot_integral(segment))
        for key in trajectories:
            if designs[key]:
                yield key, (half_width, np.concatenate(designs[key]), np.concatenate(targets[key]))


def tune_sparse(candidates, powers, validation, times, *, ensemble_seed=None, model_factory=None, validation_mask=None):
    make_model = model_factory if model_factory is not None else lambda c: SparsePolynomial(powers, c)
    best = None
    for width, design, target in candidates:
        if design.shape[0] < design.shape[1]:
            continue
        for threshold, ridge in product((.01, .05, .15, .35), (1e-5, .001)):
            optimizer = ps.STLSQ(threshold=threshold, alpha=ridge, normalize_columns=True)
            if ensemble_seed is not None:
                np.random.seed(ensemble_seed)
                optimizer = ps.EnsembleOptimizer(optimizer, bagging=True, n_models=30,
                                                 n_subset=round(.8 * len(design)))
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                warnings.filterwarnings("ignore", message="Sparsity parameter is too big.*")
                optimizer.fit(design, target)
            model = make_model(optimizer.coef_.T)
            score = validation_score(model.predict, validation, times, validation_mask)
            if np.isfinite(score) and (best is None or score < best[0]):
                best = score, model, {"window_setting_ticks": width, "threshold": threshold, "ridge": ridge}
    return best


def score_rollout(model, reference, grid, starts):
    predictions, scores = [], []
    for start in starts:
        actual = reference[start:start + len(grid)]
        prediction = rollout(model.predict, actual[0], grid)
        predictions.append(prediction)
        scores.append(nrmse(prediction, actual))
    return np.stack(predictions), scores


def run_trial(name, repeat, root, out, *, seed=None, ensemble_only=False, include_ensemble=False):
    start = perf_counter()
    rng_seed = PILOT_SEEDS[repeat - 1] if seed is None else seed
    trial = load_trial(name, repeat, root, seed=rng_seed)
    train, validation, test = trial.states
    members, _ = masks(len(train), rng_seed, trial.delay)
    visible, blackout = masks(len(test), rng_seed + 600, trial.delay)
    dt = trial.dt
    horizon = dt * np.arange(min(round(trial.horizon / dt) + 1, len(validation), len(test)))
    measurement = train[members]
    if trial.field:
        rng = np.random.default_rng([rng_seed, 56])
        sd = measurement.std(axis=0) * .05
        train, validation, observed_test = [values + rng.normal(0, sd, values.shape) for values in trial.states]
    else:
        observed_test = test
    coords = Coordinates.fit(train[members])
    observed = np.zeros_like(train)
    observed[members] = coords.encode(train[members])
    sensor = sd / coords.scale if trial.field else estimate_noise(observed, members)
    R, prior, covariance = np.diag(sensor**2), observed[members].mean(axis=0), np.eye(train.shape[1])
    y_test = np.zeros_like(test)
    y_test[visible] = coords.encode(observed_test[visible])
    reference = coords.encode(test)
    val = coords.encode(validation[:len(horizon)])
    grid = dt * np.arange(len(train))

    smooth, gaps, fit_times = {}, {}, {}
    library = ps.PolynomialLibrary(degree=3).fit(observed[members])
    strong = list(strong_candidates(observed, members, dt, library))
    if ensemble_only:
        models = {"ensemble_sindy": tune_sparse(strong, library.powers_, val, horizon, ensemble_seed=rng_seed)}
    else:
        for key in ("affine_rts", "bnomad"):
            begun = perf_counter()
            if key == "bnomad":
                parameters = conditional_fit(observed, members, sensor, rng_seed, "physical-clock")
            else:
                parameters = oracle_lds(observed, members, sensor, iterations=100)
            fit_times[key] = perf_counter() - begun
            *_, smooth[key], _, _ = filter_smooth(observed, members, *parameters, R, prior, covariance)
            *_, path, _, _ = filter_smooth(y_test, visible, *parameters, R, prior, covariance)
            gaps[key] = float(np.sqrt(np.mean((path[blackout] - reference[blackout])**2)))

        models = {"sindy": tune_sparse(strong, library.powers_, val, horizon)}
        trajectories = {"weak_sindy": observed, **{key + "_weak": value for key, value in smooth.items()}}
        options = list(weak_candidates(trajectories, members, dt, rng_seed))
        for key in trajectories:
            models[key] = tune_sparse((features for name, features in options if name == key), library.powers_, val, horizon)
        gp_inputs = {"direct_gp": (grid[members], observed[members], sensor)}
        gp_inputs.update({key + "_gp": (grid, value, np.full(len(sensor), .01)) for key, value in smooth.items()})
        for key, (times, values, noise) in gp_inputs.items():
            try:
                model, length, loss = choose_field(temporal_candidates(times, values, noise, grid, dt * np.array([4, 8, 16, 24])),
                                                   val, horizon)
                models[key] = loss, model, {"temporal_length_seconds": float(length)}
            except RuntimeError:
                models[key] = None
        if include_ensemble:
            models["ensemble_sindy"] = tune_sparse(strong, library.powers_, val, horizon, ensemble_seed=rng_seed)

    field = None if trial.field is None else np.stack([trial.field(state) for state in test]) / coords.scale
    scores, paths = {}, {}
    starts = np.linspace(0, len(reference) - len(horizon), 3, dtype=int)
    out.mkdir(parents=True, exist_ok=False)
    for key, candidate in models.items():
        if candidate is None:
            scores[key] = {"status": "validation_failed"}
            continue
        loss, model, settings = candidate
        paths[key], windows = score_rollout(model, reference, horizon, starts)
        finite = all(error is not None for error in windows)
        scores[key] = {"status": "ok" if finite else "rollout_failed", "rollout_window_nrmse": windows,
                       "rollout_nrmse": float(np.mean(windows)) if finite else None,
                       "validation_mse": loss, **settings}
        if field is not None:
            scores[key]["field_nrmse"] = nrmse(model.predict(reference), field)
        if isinstance(model, SparsePolynomial):
            scores[key]["physical_equation"] = save_polynomial(out / f"{key}.npz", model, coords)
        else:
            np.savez_compressed(out / f"{key}.npz", centres=model.centres, weights=model.weights, offset=model.offset,
                                length=model.length, ridge=model.ridge, coordinate_mean=coords.mean, coordinate_scale=coords.scale)
    np.savez_compressed(out / "test_paths.npz", reference=reference, test_starts=starts, horizon=horizon,
                        test_visible=visible, scored_blackout=blackout, train_visible=members, **paths)
    write_json(out / "metrics.json", {"dataset": name, "repeat": repeat, "seed": rng_seed, "source": trial.source, "dt": dt,
               "horizon_seconds": float(horizon[-1]), "train_observations": int(members.sum()), "train_ticks": len(train),
               "standardized_measurement_sd": sensor.tolist(), "gap_rmse_in_training_sd": gaps,
               "smoother_fit_seconds": fit_times, "methods": scores, "elapsed_seconds": perf_counter() - start,
               "pysindy_version": pysindy_version, **repository_metadata()})
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SYSTEMS, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, nargs="+", choices=(1, 2, 3), default=(1, 2, 3))
    parser.add_argument("--ensemble-only", action="store_true", help="Run the independent PySINDy ensemble baseline")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for repeat in args.repeats:
            scores = run_trial(args.dataset, repeat, args.source, args.out_dir / args.dataset / f"repeat_{repeat}",
                               ensemble_only=args.ensemble_only)
            print(f"{args.dataset} {repeat}: " + ", ".join(f"{key}={row.get('rollout_nrmse')}"
                                                            for key, row in scores.items()), flush=True)


if __name__ == "__main__":
    main()
