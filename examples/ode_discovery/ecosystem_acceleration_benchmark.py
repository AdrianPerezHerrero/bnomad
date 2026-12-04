"""Condition the Matérn vector field on growth and directional acceleration labels."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import product
import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from ecosystem_benchmark import CONDITIONS, HORIZONS, SUBSTEPS, affine_rts, annual_validation, load_counts
from ecosystem_gp_mean_benchmark import OUT as GP_RESULTS, ROOT
from ecosystem_interaction_benchmark import AR, DIRECTIONS, GP_METHODS, PERTURBATION, SINDY, restore_gp, shared_states
from ecosystem_kernel_benchmark import LENGTHS, RIDGES, TEMPORAL_LENGTHS
from ecosystem_lag_benchmark import SOURCE
from gp_reconstruction import field_covariance, rbf, rollout, temporal_mixed_derivative, validation_score
from run_full_benchmark import RESULTS, configure_imports
from summarize_gap_length_study import compare, load, quartiles


DEST = RESULTS / "ecosystem_acceleration"
ACCELERATION_NOISE = (.03, .3, 3.)


def matern_parts(query, centres, length):
    difference = (query[:, None, :] - centres[None, :, :]) / length
    radius = np.linalg.norm(difference, axis=-1)
    return difference, radius, 3 * np.exp(-np.sqrt(3) * radius)


def with_direction(query, centres, directions, length):
    difference, _, factor = matern_parts(query, centres, length)
    return factor * np.einsum("nmd,md->nm", difference, directions / length)


def acceleration_covariance(states, velocity, length):
    difference, radius, factor = matern_parts(states, states, length)
    scaled = velocity / length
    unit = np.divide(difference, radius[..., None], out=np.zeros_like(difference), where=radius[..., None] > 0)
    left = np.einsum("ijd,id->ij", unit, scaled)
    right = np.einsum("ijd,jd->ij", difference, scaled)
    return factor * (scaled @ scaled.T - np.sqrt(3) * left * right)


@dataclass(frozen=True)
class AccelerationGP:
    states: np.ndarray
    velocity: np.ndarray
    offset: np.ndarray
    length: np.ndarray
    weights: np.ndarray

    def predict(self, states):
        query = np.atleast_2d(states)
        growth = field_covariance(query, self.states, self.length, "matern32")
        directions = with_direction(query, self.states, self.velocity, self.length)
        return self.offset + np.column_stack((growth, directions)) @ self.weights


def fit_field(states, velocity, acceleration, length, ridge, acceleration_noise):
    offset = velocity.mean(axis=0)
    target = np.vstack((velocity - offset, acceleration))
    cross = with_direction(states, states, velocity, length)
    covariance = np.block([[field_covariance(states, states, length, "matern32"), cross],
                           [cross.T, acceleration_covariance(states, velocity, length)]])
    covariance.flat[::len(covariance)+1] += np.repeat([ridge, acceleration_noise], len(states))
    factor = cho_factor(covariance, lower=True)
    weights = cho_solve(factor, target)
    signal = np.maximum((target * weights).mean(axis=0), np.finfo(float).tiny)
    likelihood = -.5 * (len(target) * np.log(signal).sum() + 2 * target.shape[1] * np.log(factor[0].diagonal()).sum())
    return AccelerationGP(states, velocity, offset, length, weights), float(likelihood)


def temporal_acceleration(ticks, samples, query, width, noise):
    x = ticks[:, None]
    kernel = rbf(x, x, width) + noise**2 * np.eye(len(ticks))
    second = -temporal_mixed_derivative(query, ticks, width)
    return second @ cho_solve(cho_factor(kernel, lower=True), samples)


def select(track, visible, noise, validation, grid, valid_ticks):
    from parallel_nonlinear import temporal_candidates

    times = np.arange(len(track))
    ticks = times[visible]
    observed = track[visible]
    choices = []
    for width, states, velocity in temporal_candidates(ticks, observed, np.full(2, noise), times, TEMPORAL_LENGTHS):
        acceleration = temporal_acceleration(ticks, observed, times, width, noise)
        for variance in ACCELERATION_NOISE:
            candidates = []
            for length, ridge in product(LENGTHS, RIDGES):
                field, likelihood = fit_field(states, velocity, acceleration, np.array(length), ridge, variance)
                candidates.append((likelihood, field, ridge))
            _, field, ridge = max(candidates, key=lambda x: x[0])
            score = validation_score(field.predict, validation, grid, valid_ticks)
            choices.append((score, field, {"temporal_length_years": width, "field_length": field.length.tolist(),
                                           "velocity_ridge": ridge, "acceleration_ridge": variance}))
    score, field, parameters = min(choices, key=lambda x: x[0])
    if not np.isfinite(score):
        raise RuntimeError("No finite validation rollout with acceleration")
    return field, {**parameters, "validation_mse": score}


def forecast(field, values, start):
    outcomes = {}
    for horizon in HORIZONS:
        targets = np.arange(start + horizon - 1, start + 8)
        grid = np.arange(horizon * SUBSTEPS + 1) / SUBSTEPS
        ends = np.array([rollout(field.predict, values[t-horizon], grid)[-1] for t in targets])
        rmse = np.sqrt(np.mean((ends - values[targets])**2))
        outcomes[str(horizon)] = float(rmse) if np.isfinite(rmse) else None
    return outcomes


def response(field, states, coords):
    grid = np.linspace(0., 1., SUBSTEPS + 1)
    base = np.array([rollout(field.predict, state, grid)[-1] for state in states])
    medians = {}
    for source, name in DIRECTIONS:
        shift = np.eye(2)[source] * PERTURBATION / coords.scale[source]
        shifted = np.array([rollout(field.predict, state + shift, grid)[-1] for state in states])
        effects = (shifted - base)[:, 1-source] * (100 * coords.scale[1-source])
        valid = effects[np.isfinite(effects)]
        medians[name] = float(np.median(valid)) if len(valid) else None
    return medians


def evaluate(archive, masks, years, logged, shared, gp_cases):
    configure_imports(RESULTS / "expanded_benchmark" / "vendor")
    from run import Coordinates

    n = masks.shape[1]
    start = int(np.searchsorted(years, archive["test_start"]))
    coords = Coordinates.fit(logged[:n][masks.all(axis=0)])
    values = coords.encode(logged)
    grid, valid, validation = annual_validation(values[n:start])
    records = []
    with threadpool_limits(limits=1):
        for condition, mask in zip(CONDITIONS, masks):
            _, smoothed = affine_rts(values[:n], mask, np.full(2, .20))
            states = values[shared[archive["seed"], condition]]
            results = {}
            for pipeline, method in GP_METHODS:
                old = gp_cases[condition][f"{pipeline}/matern32/likelihood/empirical"]
                base, _, _ = restore_gp(pipeline, old, values, mask, smoothed)
                scores = forecast(base, values, start)
                np.testing.assert_allclose(list(scores.values()), [old["forecast"][str(h)]["rmse"] for h in HORIZONS], atol=1e-10)
                track, visible, noise = (values[:n], mask, .20) if pipeline == "direct" else (smoothed, np.ones(n, bool), .05)
                field, options = select(track, visible, noise, validation, grid, valid)
                results[method] = {"forecast": scores, "interaction": response(base, states, coords)}
                results[method + "_acceleration"] = {"forecast": forecast(field, values, start),
                                                      "interaction": response(field, states, coords), "settings": options}
            for name in SINDY + AR:
                reference = archive["conditions"][condition]["methods"][name].get("forecast", {})
                results[name] = {"forecast": {str(h): reference.get(str(h), {}).get("rmse_training_sd") for h in HORIZONS}}
            records.append({"fold": archive["test_start"], "seed": archive["seed"], "condition": condition, "methods": results})
    return records


def summarize(rows):
    report = {}
    for method in rows[0]["methods"]:
        scores = {str(h): [r["methods"][method]["forecast"][str(h)] for r in rows] for h in HORIZONS}
        report[method] = {"forecast": {h: quartiles(x) for h, x in scores.items()}}
        if "interaction" in rows[0]["methods"][method]:
            effects = {name: [r["methods"][method]["interaction"][name] for r in rows] for _, name in DIRECTIONS}
            report[method]["interaction"] = {k: {**quartiles(v), "negative": sum(x is not None and x < 0 for x in v),
                                                   "positive": sum(x is not None and x > 0 for x in v)} for k, v in effects.items()}
        if method.endswith("_acceleration"):
            base = method.removesuffix("_acceleration")
            report[method]["paired_vs_velocity_only"] = {h: compare(x, [r["methods"][base]["forecast"][h] for r in rows], False)
                                                         for h, x in scores.items()}
    return report


def main():
    gp_cases = {(r["fold"], r["seed"]): r["conditions"] for r in load(GP_RESULTS / "cases.json")}
    bundles = []
    for path in sorted(ROOT.glob("*/*/metrics.json")):
        with np.load(path.with_name("masks.npz")) as file:
            bundles.append((load(path), file["masks"]))
    years, counts, _ = load_counts(SOURCE)
    years, logged = years[:-1], np.log(counts[:-1])
    support = dict(shared_states(bundles, years, logged))
    rows = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        tasks = [pool.submit(evaluate, a, masks, years, logged, support, gp_cases[a["test_start"], a["seed"]])
                 for a, masks in bundles]
        for task in as_completed(tasks):
            records = task.result()
            rows.extend(records)
            print(f"Completed fold {records[0]['fold']} seed {records[0]['seed']}", flush=True)
    rows.sort(key=lambda r: (r["fold"], r["seed"], CONDITIONS.index(r["condition"])))
    masked = [r for r in rows if r["condition"] != "intact"]
    report = {"masked": summarize(masked), "intact": summarize([r for r in rows if r["condition"] == "intact"]),
              "by_gap": {c: summarize([r for r in masked if r["condition"] == c]) for c in CONDITIONS[1:]},
              "by_fold": {str(f): summarize([r for r in masked if r["fold"] == f]) for f in sorted({r["fold"] for r in rows})}}
    DEST.mkdir(exist_ok=True, parents=True)
    for name, payload in (("cases.json", rows), ("summary.json", report)):
        (DEST / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
