"""Refit the derivative benchmark with exact along-trajectory RBF kernel derivatives."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import product
from math import factorial
import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from ecosystem_acceleration_benchmark import ACCELERATION_NOISE
from ecosystem_benchmark import CONDITIONS, HORIZONS, affine_rts, annual_validation, load_counts
from ecosystem_gp_mean_benchmark import OUT as GP_RESULTS, ROOT
from ecosystem_higher_derivative_benchmark import DEST as MATERN_RESULTS
from ecosystem_higher_derivative_benchmark import NOISE_GRID, ORDERS, draw_fields, gallery, score_field, summary, temporal_labels
from ecosystem_interaction_benchmark import AR, GP_METHODS, SINDY, shared_states
from ecosystem_kernel_benchmark import LENGTHS, RIDGES, TEMPORAL_LENGTHS
from ecosystem_lag_benchmark import SOURCE
from gp_reconstruction import VectorFieldGP, validation_score
from run_full_benchmark import RESULTS, configure_imports
from summarize_gap_length_study import compare, load


DEST = RESULTS / "ecosystem_rbf_derivatives"


def rbf_jet(left, right):
    """Covariance derivatives for two paths supplied as standardized Taylor coefficients."""
    m, n = len(left), len(right)
    delta = left[0, :, None, :] - right[0, None, :, :]
    exponent = np.zeros((m, n, len(left[0]), len(right[0])))
    exponent[0, 0] = -.5 * np.sum(delta**2, axis=-1)
    for a in range(1, m):
        correction = sum(np.sum(left[i] * left[a-i], axis=1) for i in range(1, a))
        exponent[a, 0] = -np.einsum("ijd,id->ij", delta, left[a]) - .5 * np.broadcast_to(correction, (len(left[0]),))[:, None]
    for b in range(1, n):
        correction = sum(np.sum(right[j] * right[b-j], axis=1) for j in range(1, b))
        exponent[0, b] = np.einsum("ijd,jd->ij", delta, right[b]) - .5 * np.broadcast_to(correction, (len(right[0]),))[None, :]
    for a, b in product(range(1, m), range(1, n)):
        exponent[a, b] = left[a] @ right[b].T

    # Differentiate exp(q) as q' exp(q), then equate Taylor coefficients.
    coefficients = np.zeros_like(exponent)
    coefficients[0, 0] = np.exp(exponent[0, 0])
    for b in range(1, n):
        coefficients[0, b] = sum(j * exponent[0, j] * coefficients[0, b-j] for j in range(1, b+1)) / b
    for a, b in product(range(1, m), range(n)):
        coefficients[a, b] = sum(i * exponent[i, j] * coefficients[a-i, b-j]
                                 for i in range(1, a+1) for j in range(b+1)) / a
    for a, b in product(range(m), range(n)):
        coefficients[a, b] *= factorial(a) * factorial(b)
    return coefficients


@dataclass(frozen=True)
class RBFDerivativeField:
    path: np.ndarray
    length: np.ndarray
    offset: np.ndarray
    weights: np.ndarray

    def predict(self, query):
        x = np.atleast_2d(query) / self.length
        covariance = rbf_jet(x[None, ...], self.path)[0]
        return self.offset + np.hstack(covariance) @ self.weights


def fit(labels, length, noises):
    order = len(noises)
    n = len(labels[0])
    path = np.array([labels[i] / (factorial(i) * length) for i in range(order)])
    covariance = rbf_jet(path, path).transpose(0, 2, 1, 3).reshape(order * n, order * n)
    covariance = (covariance + covariance.T) / 2
    covariance.flat[::len(covariance)+1] += np.repeat(noises, n)
    offset = labels[1].mean(axis=0)
    target = np.vstack((labels[1] - offset, *labels[2:order+1]))
    factor = cho_factor(covariance, lower=True)
    weights = cho_solve(factor, target)
    signal = np.maximum(np.mean(target * weights, axis=0), np.finfo(float).tiny)
    likelihood = -.5 * (len(target) * np.log(signal).sum() + 2 * target.shape[1] * np.log(factor[0].diagonal()).sum())
    return RBFDerivativeField(path, length, offset, weights), float(likelihood)


def select_acceleration(candidates, validation, grid, valid):
    trials = []
    for width, labels in candidates.items():
        for acceleration in ACCELERATION_NOISE:
            batch = []
            for length, ridge in product(LENGTHS, RIDGES):
                field, evidence = fit(labels, np.array(length), [ridge, acceleration])
                batch.append((evidence, field, ridge))
            _, field, ridge = max(batch, key=lambda x: x[0])
            score = validation_score(field.predict, validation, grid, valid)
            trials.append((score, field, width, [ridge, acceleration]))
    return min(trials, key=lambda x: x[0])[1:]


def fit_pipeline(pipeline, values, coords, start, mask, smoothed, shared, base_card, scale):
    n = len(mask)
    track, seen, noise = (values[:n], mask, .20) if pipeline == "direct" else (smoothed, np.ones(n, bool), .05)
    ticks = np.arange(n)
    candidates = {width: temporal_labels(ticks[seen], track[seen], ticks, width, noise) for width in TEMPORAL_LENGTHS}
    length = np.array(base_card["field_length"])
    base_labels = candidates[base_card["temporal_length_years"]]
    base = VectorFieldGP.fit(*base_labels[:2], length, base_card["relative_noise_variance"], kernel="rbf")
    grid, valid, validation = annual_validation(values[n:start])
    field, width, noises = select_acceleration(candidates, validation, grid, valid)
    fields = [base, field]
    settings = [None, noises[-1]]
    for _ in ORDERS[2:]:
        trials = []
        for penalty in NOISE_GRID:
            candidate, _ = fit(candidates[width], field.length, [*noises, penalty])
            loss = validation_score(candidate.predict, validation, grid, valid)
            trials.append((loss, penalty, candidate))
        _, penalty, field = min(trials, key=lambda x: x[0])
        settings.append(penalty)
        noises.append(penalty)
        fields.append(field)
    results = [score_field(model, values, start, coords, values[:n][mask], shared, scale) for model in fields]
    expected = [base_card["forecast"][str(h)]["rmse"] for h in HORIZONS]
    np.testing.assert_allclose(list(results[0]["forecast"].values()), expected, atol=1e-10)
    for i in (1, 2, 3):
        results[i].update(added_derivative_ridge=settings[i], temporal_length_years=width,
                          field_length=fields[i].length.tolist(), noise_ratios=noises[:i+1])
    return fields, results


def execute(archive, masks, years, logged, scale, shared, gp_case):
    configure_imports(RESULTS / "expanded_benchmark" / "vendor")
    from run import Coordinates

    fold, seed = archive["test_start"], archive["seed"]
    start = int(np.searchsorted(years, fold))
    n = masks.shape[1]
    coords = Coordinates.fit(logged[:n][masks.all(axis=0)])
    values = coords.encode(logged)
    records = []
    with threadpool_limits(limits=1):
        for condition, mask in zip(CONDITIONS, masks):
            _, smoothed = affine_rts(values[:n], mask, np.full(2, .20))
            ref = values[shared[seed, condition]]
            fields, results = {}, {}
            for pipeline, _ in GP_METHODS:
                case = gp_case[condition][f"{pipeline}/rbf/likelihood/empirical"]
                fields[pipeline], results[pipeline] = fit_pipeline(pipeline, values, coords, start, mask, smoothed, ref, case, scale)
            image = f"fields/{fold}_seed_{seed}_{condition}.png"
            draw_fields(fields, results, coords, logged[:n][mask], scale, fold, seed, condition, DEST / image, kernel="RBF")
            controls = archive["conditions"][condition]["methods"]
            scores = {m: {str(h): controls[m].get("forecast", {}).get(str(h), {}).get("rmse_training_sd")
                          for h in HORIZONS} for m in SINDY + AR}
            records.append({"fold": fold, "seed": seed, "condition": condition, "image": image, "gp": results, "controls": scores})
    return records


def paired_kernels(rows):
    def identity(row):
        return row["fold"], row["seed"], row["condition"]

    matern = {identity(row): row for row in load(MATERN_RESULTS / "cases.json")}
    result = {}
    for group in ("masked", "intact"):
        selected = [row for row in rows if (row["condition"] == "intact") == (group == "intact")]
        result[group] = {}
        for pipeline, _ in GP_METHODS:
            result[group][pipeline] = {
                str(order): {str(h): compare([row["gp"][pipeline][i]["forecast"][str(h)] for row in selected],
                                             [matern[identity(row)]["gp"][pipeline][i]["forecast"][str(h)] for row in selected], False)
                             for h in HORIZONS} for i, order in enumerate(ORDERS)}
    return result


def main():
    gp = {(r["fold"], r["seed"]): r["conditions"] for r in load(GP_RESULTS / "cases.json")}
    bundles = []
    for path in sorted(ROOT.glob("*/*/metrics.json")):
        with np.load(path.with_name("masks.npz")) as data:
            bundles.append((load(path), data["masks"]))
    years, counts, _ = load_counts(SOURCE)
    years, logged = years[:-1], np.log(counts[:-1])
    support = dict(shared_states(bundles, years, logged))
    scale = logged.std(axis=0)
    (DEST / "fields").mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        tasks = [pool.submit(execute, a, masks, years, logged, scale, support, gp[a["test_start"], a["seed"]])
                 for a, masks in bundles]
        for task in as_completed(tasks):
            result = task.result()
            rows.extend(result)
            print(f"Plotted RBF fold {result[0]['fold']}, seed {result[0]['seed']}", flush=True)
    rows.sort(key=lambda r: (r["fold"], r["seed"], CONDITIONS.index(r["condition"])))
    masked = [r for r in rows if r["condition"] != "intact"]
    report = {"masked": summary(masked), "intact": summary([r for r in rows if r["condition"] == "intact"]),
              "by_gap": {c: summary([r for r in masked if r["condition"] == c]) for c in CONDITIONS[1:]},
              "by_fold": {str(f): summary([r for r in masked if r["fold"] == f]) for f in sorted({r["fold"] for r in rows})}}
    for name, data in (("cases.json", rows), ("summary.json", report), ("paired_kernels.json", paired_kernels(rows))):
        (DEST / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    gallery(rows, DEST, "Isle Royale RBF derivative fields")
    print(f"Saved {len(rows)} RBF case figures and the gallery")


if __name__ == "__main__":
    main()
