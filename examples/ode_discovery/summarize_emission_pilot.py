"""Summarize paired emission comparisons and plot the preset example case."""

import argparse
from itertools import product
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import Delaunay

from coupling_factorial import CORRELATIONS, DT, GAPS
from emission_pilot import METHODS, PROTOCOL, SENSORS, SYSTEMS
from enso_benchmark import write_json
from run_full_benchmark import RESULTS


LABELS = {"identity": "Identity", "bnomad_pca": "BNOMAD PCA",
          "nonlinear": "Learned nonlinear", "oracle": "Known sensor"}
COLORS = {"identity": "#4b5563", "bnomad_pca": "#7357aa",
          "nonlinear": "#14776b", "oracle": "#c14b25"}
METRICS = {"gap_rmse": "Gap reconstruction", "physical_drift_rmse": "Physical drift",
           "rollout_rmse": "Decoded rollout", "sensor_drift_rmse": "Sensor-space drift"}
PAIRS = (("bnomad_pca", "identity"), ("nonlinear", "identity"), ("oracle", "identity"),
         ("nonlinear", "bnomad_pca"), ("oracle", "nonlinear"))


def load_records(directory):
    results = [json.loads(path.read_text(encoding="utf-8"))
               for path in sorted((directory / "cases").rglob("seed_*.json"))]
    if not results:
        raise ValueError(f"No emission cases in {directory}")
    expected = set(product(SYSTEMS, CORRELATIONS, {row["seed"] for row in results}, SENSORS))
    actual = {(row["system"], row["rho"], row["seed"], row["sensor"]) for row in results}
    if actual != expected or len(actual) != len(results):
        raise ValueError("The case archive must have both sensor maps for each seed, system and correlation.")
    if any(row["protocol"] != PROTOCOL or set(row["conditions"]) != set(GAPS) for row in results):
        raise ValueError("The archive contains an incompatible protocol or incomplete gap conditions.")
    rows = []
    for row in results:
        for width, condition in row["conditions"].items():
            if set(condition["methods"]) != set(METHODS):
                raise ValueError("Each condition needs metrics for all four methods.")
            rows.append({**{k: row[k] for k in ("seed", "rho", "system", "sensor", "hidden_channel")},
                         "width": width, **condition})
    for key in ("seed", "rho", "system", "width", "hidden_channel"):
        if any(row[key] is None for row in rows):
            raise ValueError(f"Missing comparison key {key}")
    hashes = {}
    for row in rows:
        key = tuple(row[name] for name in ("seed", "rho", "system", "width"))
        match = row["mask_sha256"]
        if hashes.setdefault(key, match) != match:
            raise ValueError(f"Direct and warped conditions have different masks for {key}")
    return rows, next((row["example"] for row in results if row["example"] is not None), None)


def paired(rows, method, baseline, metric):
    by_seed = {}
    for row in rows:
        a = row["methods"][method][metric]
        b = row["methods"][baseline][metric]
        if a is not None and b is not None and b > 0:
            by_seed.setdefault(row["seed"], []).append(100. * (1. - a / b))
    values = np.array([gain for gains in by_seed.values() for gain in gains])
    if not len(values):
        return {"pct": None, "ci95": None, "wins": 0, "n": 0}
    bundles = list(by_seed.values())
    rng = np.random.default_rng(7466)
    indices = rng.integers(len(bundles), size=(4000, len(bundles)))
    if len(set(map(len, bundles))) == 1:
        array = np.asarray(bundles)
        medians = np.median(array[indices].reshape(len(indices), -1), axis=1)
    else:
        medians = [np.median(np.concatenate([bundles[i] for i in draw])) for draw in indices]
    return {"pct": float(np.median(values)), "ci95": np.quantile(medians, [.025, .975]).tolist(),
            "wins": int(np.sum(values > 0)), "n": len(values)}


def summarize(rows):
    groups = {}
    for sensor, system, width, rho, hidden in product(
        SENSORS, ("all", *SYSTEMS), ("all", *GAPS), ("all", *CORRELATIONS), ("all", 0, 1)
    ):
        # Keep aggregate, single-factor cuts, and the system-by-gap cut.
        if rho != "all" and (system, width, hidden) != ("all", "all", "all"):
            continue
        if hidden != "all" and (width, rho) != ("all", "all"):
            continue
        values = (sensor, system, width, rho, hidden)
        filters = dict(zip(("sensor", "system", "width", "rho", "hidden_channel"), values))
        subset = [row for row in rows if all(value == "all" or row[key] == value for key, value in filters.items())]
        metrics = {}
        for metric in METRICS:
            medians = {}
            for name in METHODS:
                errors = [row["methods"][name][metric] for row in subset if row["methods"][name][metric] is not None]
                medians[name] = float(np.median(errors)) if errors else None
            metrics[metric] = {"median": medians, "paired": {
                f"{method}_vs_{baseline}": paired(subset, method, baseline, metric)
                for method, baseline in PAIRS
            }}
        key = "/".join(map(str, values))
        groups[key] = {"n": len(subset), "metrics": metrics}
    return {"protocol": PROTOCOL, "conditions": len(rows), "seeds": sorted({row["seed"] for row in rows}),
            "completed": {name: sum(row["methods"][name]["rollout_completed"] for row in rows) for name in METHODS},
            "rollouts_per_method": 4 * len(rows), "groups": groups}


def overview(summary, target):
    fig, axes = plt.subplots(2, 3, figsize=(12.7, 6.8), sharex=True)
    for i, sensor in enumerate(SENSORS):
        for j, (metric, label) in enumerate(list(METRICS.items())[:3]):
            ax = axes[i, j]
            ax.axhline(0, color="#67717b", lw=.9, ls="--", zorder=1)
            for offset, method in zip((-.19, 0, .19), METHODS[1:]):
                points = [summary["groups"][f"{sensor}/all/{width}/all/all"]["metrics"][metric]["paired"][
                    f"{method}_vs_identity"] for width in GAPS]
                x = np.arange(len(points)) + offset
                y = np.array([point["pct"] for point in points])
                lo, hi = np.array([point["ci95"] for point in points]).T
                ax.vlines(x, lo, hi, color=COLORS[method], lw=1.5, alpha=.7)
                ax.scatter(x, y, color=COLORS[method], s=32, label=LABELS[method], zorder=5)
            ax.grid(axis="y", alpha=.18)
            ax.set_xticks(np.arange(len(GAPS)), ["3 ticks", "12 ticks", "36 ticks"])
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(label, fontweight="semibold")
            if j == 0:
                ax.set_ylabel(("Linear sensors" if i == 0 else "Warped sensors") + "\nRMSE reduction (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, .012))
    fig.suptitle("Does a latent emission improve the affine RTS + GP pipeline?", fontsize=16, y=.98)
    fig.text(.5, .915, "Paired improvement over identity emission, with 95% seed-cluster bootstrap intervals",
             ha="center", color="#43505c", fontsize=10)
    fig.subplots_adjust(left=.085, right=.985, bottom=.13, top=.86, hspace=.34, wspace=.34)
    fig.savefig(target, dpi=185, bbox_inches="tight")
    plt.close(fig)


def plot_example(example, target):
    fig = plt.figure(figsize=(14, 6.3), layout="constrained")
    layout = fig.add_gridspec(2, 10, height_ratios=(1.03, 1))
    observed = np.asarray(example["observed"])
    truth = np.asarray(example["truth"])
    visible = np.asarray(example["mask"])
    time = np.arange(len(observed)) * DT
    missing = np.flatnonzero(~visible)
    first_gap = np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1)[0]
    gap = slice(max(first_gap[0] - 13, 0), first_gap[-1] + 14)
    ax = fig.add_subplot(layout[0, :6])
    ax.axvspan(time[first_gap[0]] - DT/2, time[first_gap[-1]] + DT/2, color="#eaecef")
    ax.scatter(time[gap], np.where(visible, observed, np.nan)[gap], c="#7a8591", s=10, label="Visible measurements")
    ax.plot(time[gap], truth[gap], color="black", lw=1.6, label="True signal")
    for method in METHODS:
        ax.plot(time[gap], np.asarray(example["methods"][method]["gap"])[gap], color=COLORS[method],
                lw=1.3, label=LABELS[method])
    ax.set(title="An observed-channel gap", xlabel="Time", ylabel="Scaled sensor 1")
    ax.legend(ncol=3, fontsize=8, loc="best", frameon=False)

    ax = fig.add_subplot(layout[0, 6:])
    reference = np.asarray(example["reference"])[0]
    lead = DT * np.arange(len(reference))
    ax.plot(lead, reference, color="black", lw=2)
    for method in METHODS:
        forecast = np.asarray(example["methods"][method]["rollout"])[0]
        ax.plot(lead, forecast, color=COLORS[method], lw=1.5)
    ax.set(title="Decoded rollout from a held-out issue state", xlabel="Lead time", ylabel="Scaled sensor 1")

    path = np.asarray(example["physical"])
    grid = np.asarray(example["grid"])
    keep = Delaunay(path).find_simplex(grid) >= 0
    skip = np.arange(len(grid)).reshape(17, 17)
    show = np.zeros(len(grid), dtype=bool)
    show[skip[::2, ::2].ravel()] = True
    keep &= show
    for j, method in enumerate(("truth", *METHODS)):
        ax = fig.add_subplot(layout[1, 2*j:2*j+2])
        values = example["field"] if method == "truth" else example["methods"][method]["field"]
        vectors = np.asarray(values)[keep]
        ax.plot(*path.T, lw=.5, color="#8c98a4", alpha=.35)
        ax.quiver(*grid[keep].T, *vectors.T, color=COLORS.get(method, "#18232e"),
                  angles="xy", scale_units="xy", scale=21, width=.006)
        ax.set(xlabel="Physical state 1", ylabel="Physical state 2" if j == 0 else None,
               title=LABELS.get(method, "True drift"), aspect="equal")
        ax.set_xlim(path[:, 0].min(), path[:, 0].max())
        ax.set_ylim(path[:, 1].min(), path[:, 1].max())
    fig.suptitle("Warped sensors, rotating system, 36-tick gaps, seed 0", fontsize=14)
    fig.savefig(target, dpi=185, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "emission_pilot")
    args = parser.parse_args()
    rows, example = load_records(args.out_dir)
    summary = summarize(rows)
    write_json(args.out_dir / "summary.json", summary)
    overview(summary, args.out_dir / "comparison.png")
    if example is not None:
        plot_example(example, args.out_dir / "warped_rotation_example.png")
    print(f"Summarized {len(rows)} matched conditions across {len(summary['seeds'])} seeds.")


if __name__ == "__main__":
    main()
