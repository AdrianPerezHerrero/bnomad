"""Compare stationary vector-field kernels on the original Isle Royale masks."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky
from threadpoolctl import threadpool_limits

from ecosystem_benchmark import CONDITIONS, HORIZONS, SUBSTEPS, affine_rts, annual_validation, load_counts
from ecosystem_lag_benchmark import SOURCE
from gp_reconstruction import VectorFieldGP, field_covariance, rollout, space_filling, validation_score
from run_full_benchmark import RESULTS, configure_imports
from summarize_ecosystem_lags import equilibrium_search
from summarize_gap_length_study import compare, load, quartiles


KERNELS = ("rbf", "matern32", "matern52", "rq")
LENGTHS = ((.5, .5), (1., 1.), (2., 2.), (.7, 1.4), (1.4, .7))
RIDGES = (.001, .01)
TEMPORAL_LENGTHS = (1., 2., 4., 6.)


def profile_log_likelihood(field, targets):
    """GP log likelihood with the empirical mean and profiled per-output signal variance."""
    covariance = field_covariance(field.centres, field.centres, field.length, field.kernel)
    n, outputs = targets.shape
    diagonal = cholesky(covariance + field.ridge * np.eye(n), lower=True).diagonal()
    residual = targets - field.offset
    signal_variances = np.sum(residual * field.weights, axis=0) / n
    signal_variances = np.maximum(signal_variances, np.finfo(float).tiny)
    determinant = 2 * np.log(diagonal).sum()
    likelihood = -.5 * (n * np.log(signal_variances).sum() + outputs * (determinant + n * (1 + np.log(2 * np.pi))))
    return float(likelihood), signal_variances


def select_fields(kernel, temporal, validation, grid, valid_ticks, *, mean="empirical"):
    choices = []
    best_likelihood_per_width = []
    for width, states, derivatives, indices in temporal:
        candidates = []
        for length, ridge in product(LENGTHS, RIDGES):
            field = VectorFieldGP.fit(states, derivatives, np.asarray(length), ridge, indices, kernel=kernel, mean=mean)
            score = validation_score(field.predict, validation, grid, valid_ticks)
            likelihood, variance = profile_log_likelihood(field, derivatives[indices])
            candidates.append({"field": field, "width": width, "score": score, "likelihood": likelihood,
                               "signal_variance": variance})
        choices.extend(candidates)
        # Only compare likelihoods on the same derivative labels.
        best_likelihood_per_width.append(max(candidates, key=lambda c: c["likelihood"]))
    return {"validation": min(choices, key=lambda c: c["score"]),
            "likelihood": min(best_likelihood_per_width, key=lambda c: c["score"])}


def field_results(choice, values, coords, smoothed, mask, test_start, test_stop, *, find_equilibria=True):
    if not np.isfinite(choice["score"]):
        return None
    field = choice["field"]
    forecasts = {}
    for h in HORIZONS:
        targets = np.arange(test_start + h - 1, test_stop)
        grid = np.arange(h * SUBSTEPS + 1) / SUBSTEPS
        ends = np.array([rollout(field.predict, values[t-h], grid)[-1] for t in targets])
        complete = np.isfinite(ends).all(axis=1)
        forecasts[str(h)] = {"rmse": float(np.sqrt(np.mean((ends - values[targets])**2))) if complete.all() else None,
                             "completed": int(complete.sum()), "total": len(targets),
                             "prediction_log": [coords.decode(v).tolist() if ok else None for v, ok in zip(ends, complete)]}

    effects = {}
    training = values[:len(mask)][mask]
    for source, name in ((1, "wolves_to_moose"), (0, "moose_to_wolves")):
        offset = np.zeros(2)
        offset[source] = np.log(1.10) / coords.scale[source]
        difference = field.predict(training + offset) - field.predict(training - offset)
        effects[name] = float(np.median(difference[:, 1-source]) * coords.scale[1-source] / 2)

    roots = equilibrium_search(field.predict, lambda x: field.jacobian(x)[0], smoothed, (coords.mean, coords.scale)) if find_equilibria else []
    return {"kernel": field.kernel, "temporal_length_years": choice["width"], "field_length": field.length.tolist(),
            "relative_noise_variance": field.ridge, "profile_signal_variance": choice["signal_variance"].tolist(),
            "validation_mse": choice["score"], "profile_log_likelihood": choice["likelihood"],
            "forecast": forecasts, "interaction": effects,
            "equilibria": [root for root in roots if root["within_plot_radius"]]}


def evaluate(mask, values, coords, original, start, stop):
    from parallel_nonlinear import temporal_candidates

    n = len(mask)
    _, smoothed = affine_rts(values[:n], mask, np.full(2, .20))
    grid, validation_ticks, validation = annual_validation(values[n:start])
    times = np.arange(n)
    labels = temporal_candidates(times, smoothed, np.full(2, .05), times, TEMPORAL_LENGTHS)
    temporal = [(width, states, velocities, space_filling(states, 150)) for width, states, velocities in labels]
    choices = {kernel: select_fields(kernel, temporal, validation, grid, validation_ticks) for kernel in KERNELS}
    methods = {f"{rule}_{kernel}": field_results(choice, values, coords, smoothed, mask, start, stop)
               for kernel, by_rule in choices.items() for rule, choice in by_rule.items()}
    winner = min(KERNELS, key=lambda name: choices[name]["validation"]["score"])
    methods["validation_select_kernel"] = methods[f"validation_{winner}"]
    baseline = methods["validation_rbf"]
    archived = original["methods"]["affine_gp"]
    np.testing.assert_allclose([baseline["temporal_length_years"], baseline["validation_mse"]],
                               [archived["temporal_length_years"], archived["validation_mse"]], rtol=1e-10, atol=1e-10)
    for h in HORIZONS:
        observed, expected = baseline["forecast"][str(h)], archived["forecast"][str(h)]
        if observed["rmse"] is not None and expected["rmse_training_sd"] is not None:
            np.testing.assert_allclose(observed["prediction_log"], expected["prediction_log"], rtol=1e-10, atol=1e-10)
        elif (observed["rmse"] is None) != (expected["rmse_training_sd"] is None):
            raise ValueError("Baseline forecast completion differs from the archive")
    return methods


def run_case(archive, source, out, vendor):
    configure_imports(vendor)
    from run import Coordinates, write_json

    original = load(archive)
    fold, seed = original["test_start"], original["seed"]
    output = out / "cases" / str(fold) / f"seed_{seed}.json"
    if output.is_file():
        return output
    with threadpool_limits(limits=1):
        years, counts, _ = load_counts(source)
        test_start = int(np.searchsorted(years, fold))
        test_end = test_start + 8
        with np.load(archive.with_name("masks.npz")) as exported:
            masks = exported["masks"]
        logged = np.log(counts)
        coords = Coordinates.fit(logged[:test_start-6][masks.all(axis=0)])
        values = coords.encode(logged)
        results = {condition: evaluate(mask, values, coords, original["conditions"][condition], test_start, test_end)
                   for condition, mask in zip(CONDITIONS, masks)}
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, {"test_start": fold, "seed": seed, "conditions": results})
    return output


def summarize(rows):
    baseline = "validation_rbf"
    summary = {}
    for name in rows[0]:
        available = [row[name] for row in rows if row[name] is not None]
        data = {"cases": len(rows), "kernel_counts": dict(Counter(x["kernel"] for x in available)),
                "field_length_counts": dict(Counter(str(x["field_length"]) for x in available)),
                "ridge_counts": dict(Counter(str(x["relative_noise_variance"]) for x in available)),
                "equilibrium_counts": quartiles([len(x["equilibria"]) for x in available]),
                "wolves_to_moose_effect": quartiles([x["interaction"]["wolves_to_moose"] for x in available]),
                "negative_wolves_to_moose": sum(x["interaction"]["wolves_to_moose"] < 0 for x in available),
                "forecast": {}}
        for h in map(str, HORIZONS):
            errors = [row[name]["forecast"][h]["rmse"] if row[name] else None for row in rows]
            reference = [row[baseline]["forecast"][h]["rmse"] for row in rows]
            data["forecast"][h] = {"rmse": quartiles(errors), "paired_vs_validation_rbf": compare(errors, reference, False)}
        summary[name] = data
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=RESULTS / "ecosystem_study" / "cases" / "log")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "ecosystem_kernels")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--vendor", type=Path, default=RESULTS / "expanded_benchmark" / "vendor")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    archives = sorted(args.cases.glob("*/*/metrics.json"))
    if not archives:
        parser.error(f"No original case bundles at {args.cases}")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        pending = [pool.submit(run_case, p, args.source, args.out_dir, args.vendor) for p in archives]
        paths = []
        for task in as_completed(pending):
            path = task.result()
            paths.append(path)
            print(f"Completed {path.parent.name}/{path.name}", flush=True)

    runs = [load(path) for path in sorted(paths)]
    masked = [run["conditions"][condition] for run in runs for condition in CONDITIONS[1:]]
    summary = {"masked": summarize(masked), "intact": summarize([run["conditions"]["intact"] for run in runs]),
               "masked_by_fold": {str(fold): summarize([x["conditions"][c] for x in runs if x["test_start"] == fold
                                                        for c in CONDITIONS[1:]])
                                  for fold in sorted({x["test_start"] for x in runs})}}
    configure_imports(args.vendor)
    from run import write_json
    write_json(args.out_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
