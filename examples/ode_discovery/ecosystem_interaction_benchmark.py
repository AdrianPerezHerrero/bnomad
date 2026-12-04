"""Measure responses to a 10% increase in one species on shared census support."""

from collections import defaultdict
import json

import numpy as np
from scipy.spatial import Delaunay, cKDTree
from threadpoolctl import threadpool_limits

from ecosystem_benchmark import CONDITIONS, SUBSTEPS, affine_rts, load_counts
from ecosystem_lag_benchmark import SOURCE
from ecosystem_gp_mean_benchmark import ROOT, OUT as GP_RESULTS
from gp_reconstruction import VectorFieldGP, rollout
from run_full_benchmark import RESULTS, configure_imports
from summarize_gap_length_study import load


DESTINATION = RESULTS / "ecosystem_interactions"
RADIUS = .65
PERTURBATION = np.log(1.10)
DIRECTIONS = ((1, "wolves_to_moose"), (0, "moose_to_wolves"))
GP_METHODS = (("direct", "gp"), ("affine", "affine_gp"))
SINDY = ("sindy", "weak", "ensemble_sindy", "brownian_sindy", "affine_sindy", "affine_weak")
AR = ("independent_ar", "cross_species_ar")
LABELS = dict(gp="Direct GP", affine_gp="Affine RTS + GP", sindy="SINDy", weak="Weak SINDy",
              ensemble_sindy="Ensemble SINDy", brownian_sindy="Brownian + SINDy",
              affine_sindy="Affine RTS + SINDy", affine_weak="Affine RTS + weak SINDy",
              independent_ar="Independent AR", cross_species_ar="Coupled AR")


def shared_states(bundles, years, states):
    coords = (states - states.mean(axis=0)) / states.std(axis=0)
    offset = PERTURBATION / states.std(axis=0)
    periods = np.digitize(years, [1981, 1997])
    near = [cKDTree(coords[periods == k]).query(coords)[0] <= RADIUS for k in range(3)]
    repeated = np.sum(near, axis=0) >= 2
    supported = defaultdict(lambda: repeated.copy())
    for saved, masks in bundles:
        for condition, mask in zip(CONDITIONS, masks):
            kept = coords[:len(mask)][mask]
            hull, tree = Delaunay(kept), cKDTree(kept)
            key = saved["seed"], condition
            for probes in (coords, coords + [offset[0], 0.], coords + [0., offset[1]]):
                supported[key] &= (hull.find_simplex(probes) >= 0) & (tree.query(probes)[0] <= RADIUS)
    return supported


def restore_gp(pipeline, saved, values, mask, smoothed):
    from parallel_nonlinear import temporal_candidates

    n = len(mask)
    visible, noise, track = (mask, .20, values[:n]) if pipeline == "direct" else (np.ones(n, bool), .05, smoothed)
    ticks = np.arange(n)
    width = saved["temporal_length_years"]
    _, inputs, targets = next(temporal_candidates(ticks[visible], track[visible], np.full(2, noise), ticks, (width,)))
    model = VectorFieldGP.fit(inputs, targets, np.array(saved["field_length"]), saved["relative_noise_variance"],
                              kernel="matern32")
    return model, inputs, targets


def evaluate(archive, masks, log_counts, years, estimates, shared):
    from run import Coordinates
    from weak_baseline import SparsePolynomial

    n = masks.shape[1]
    coords = Coordinates.fit(log_counts[:n][masks.all(axis=0)])
    values = coords.encode(log_counts)
    step_grid = np.linspace(0., 1., SUBSTEPS + 1)
    result = []
    for condition, mask in zip(CONDITIONS, masks):
        keep = shared[archive["seed"], condition]
        states = values[keep]
        perturbations = {name: states + shift for (source, name), shift in zip(
            DIRECTIONS, (np.array([0., PERTURBATION / coords.scale[1]]), np.array([PERTURBATION / coords.scale[0], 0.])))}
        summary = {"fold": archive["test_start"], "seed": archive["seed"], "condition": condition,
                   "state_years": years[keep].tolist(), "methods": {}}
        _, smoothed = affine_rts(values[:n], mask, np.full(2, .20))
        predictors = {}
        for pipeline, name in GP_METHODS:
            saved = estimates[condition][f"{pipeline}/matern32/likelihood/empirical"]
            model, _, _ = restore_gp(pipeline, saved, values, mask, smoothed)
            indices = np.searchsorted(years, archive["test_start"]) + np.arange(8) - 1
            annual = np.array([rollout(model.predict, values[i], step_grid)[-1] for i in indices])
            np.testing.assert_allclose(coords.decode(annual), saved["forecast"]["1"]["prediction_log"], atol=1e-10, rtol=1e-10)
            predictors[name] = model.predict

        methods = archive["conditions"][condition]["methods"]
        for name in SINDY:
            if methods[name]["status"] == "fit":
                fit = methods[name]
                predictors[name] = SparsePolynomial(np.array(fit["powers"]), np.array(fit["coefficients"])).predict

        for name in LABELS:
            if name in AR:
                matrix = np.asarray(methods[name]["growth_coefficients"])
                annual_growth = lambda x: np.column_stack((np.ones(len(x)), x)) @ matrix
                instantaneous = None
            elif name in predictors:
                instantaneous = predictors[name]
                annual_growth = lambda x: np.array([rollout(instantaneous, point, step_grid)[-1] for point in x]) - x
            else:
                continue
            baseline = annual_growth(states)
            effects = {}
            for source, direction in DIRECTIONS:
                target = 1 - source
                changed = perturbations[direction]
                annual = 100 * (annual_growth(changed) - baseline)[:, target] * coords.scale[target]
                record = {"annual": [float(x) if np.isfinite(x) else None for x in annual]}
                if instantaneous is not None:
                    rates = (instantaneous(changed) - instantaneous(states))[:, target]
                    record["instantaneous"] = (100 * rates * coords.scale[target]).tolist()
                effects[direction] = record
            summary["methods"][name] = effects
        result.append(summary)
    return result


def stats(rows):
    summary = {}
    for method in LABELS:
        directions = {}
        for _, direction in DIRECTIONS:
            metrics = {}
            for measure in ("annual", "instantaneous"):
                effects = [r["methods"].get(method, {}).get(direction, {}).get(measure, []) for r in rows]
                valid = [[x for x in row if x is not None] for row in effects]
                medians = np.array([np.median(x) for x in valid if x])
                if len(medians):
                    tolerance = 1e-6  # Percentage points in log growth.
                    neg = medians < -tolerance
                    pos = medians > tolerance
                    metrics[measure] = {"q25_median_q75": np.quantile(medians, [.25, .5, .75]).tolist(),
                                        "negative": int(neg.sum()), "positive": int(pos.sum()),
                                        "zero": int((~(neg | pos)).sum()), "fits": len(medians),
                                        "fraction_negative_by_state": float(np.mean([x < -tolerance for row in valid for x in row])),
                                        "failed_probe_pairs": sum(len(x)-len(y) for x, y in zip(effects, valid))}
            directions[direction] = metrics
        summary[method] = directions
    return summary


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True, layout="constrained")
    for ax, (_, direction), title in zip(axes, DIRECTIONS, ("10% more wolves", "10% more moose")):
        for i, (method, label) in enumerate(LABELS.items()):
            low, center, high = summary[method][direction]["annual"]["q25_median_q75"]
            color = "#176988" if method in ("gp", "affine_gp") else "#53636f"
            ax.plot([low, high], [i, i], color=color, linewidth=2)
            ax.scatter(center, i, color=color, s=25)
        ax.set_yticks(np.arange(len(LABELS)), list(LABELS.values()))
        ax.axvline(0, color="#a8afb5", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Change in annual " + ("moose" if direction == "wolves_to_moose" else "wolf") + " log growth (pp)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("Isle Royale interaction estimates\nMedian and interquartile range across masked fits", fontsize=14)
    fig.savefig(DESTINATION / "interaction_effects.png", dpi=180)
    plt.close(fig)


def main():
    configure_imports(RESULTS / "expanded_benchmark" / "vendor")
    gp_archive = {(r["fold"], r["seed"]): r["conditions"] for r in load(GP_RESULTS / "cases.json")}
    bundles = []
    for path in sorted(ROOT.glob("*/*/metrics.json")):
        with np.load(path.with_name("masks.npz")) as f:
            bundles.append((load(path), f["masks"]))
    years, counts, _ = load_counts(SOURCE)
    log_counts = np.log(counts[:-1])
    years = years[:-1]
    shared = shared_states(bundles, years, log_counts)
    with threadpool_limits(limits=1):
        rows = [r for archive, masks in bundles for r in evaluate(archive, masks, log_counts, years,
                gp_archive[archive["test_start"], archive["seed"]], shared)]
    masked = [r for r in rows if r["condition"] != "intact"]
    report = {"masked": stats(masked), "intact": stats([r for r in rows if r["condition"] == "intact"]),
              "by_fold": {str(f): stats([r for r in masked if r["fold"] == f]) for f in sorted({r["fold"] for r in rows})},
              "by_gap": {k: stats([r for r in masked if r["condition"] == k]) for k in CONDITIONS[1:]},
              "masked_states_per_fit": [min(len(r["state_years"]) for r in masked), max(len(r["state_years"]) for r in masked)]}
    DESTINATION.mkdir(exist_ok=True, parents=True)
    for filename, data in (("summary.json", report), ("state_effects.json", rows)):
        (DESTINATION / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    plot(report["masked"])
    print(f"Verified GP forecast reconstruction and evaluated {len(masked)} masked and {len(rows)-len(masked)} intact fits")


if __name__ == "__main__":
    main()
