"""Compare sensor-space and latent-space GP fits to the same reconstructed paths."""

import argparse
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import Delaunay

from coupling_factorial import DT, GAPS
from emission_pilot import METHODS, SENSORS, SYSTEMS
from enso_benchmark import write_json
from run_full_benchmark import RESULTS
from summarize_emission_pilot import COLORS, LABELS, load_records, paired


METRICS = ("physical_drift_rmse", "sensor_drift_rmse", "rollout_rmse")
LATENT_METHODS = METHODS[1:]
SYSTEM_NAMES = {"all": "Both systems", "rotational": "Rotation", "driven": "One-way"}


def verify_archives(rows, original):
    def key(row):
        return tuple(row[name] for name in ("sensor", "system", "rho", "seed", "width"))

    original_by_key = {key(row): row for row in original}
    for row in rows:
        before = original_by_key[key(row)]
        if row["mask_sha256"] != before["mask_sha256"] or row["hidden_channel"] != before["hidden_channel"]:
            raise ValueError(f"The comparison changed the mask for {key(row)}")
        if row["methods"] != before["methods"]:
            raise ValueError(f"The original readouts were not reproduced for {key(row)}")
        if set(row.get("decode_first", {})) != set(METHODS):
            raise ValueError(f"Missing decode-first methods for {key(row)}")
        prior, decoded = row["methods"]["identity"], row["decode_first"]["identity"]
        np.testing.assert_allclose([prior[name] for name in METRICS], [decoded[name] for name in METRICS],
                                   atol=1e-12, rtol=1e-12)
        if prior["rollout_completed"] != decoded["rollout_completed"]:
            raise ValueError(f"Identity completion changed for {key(row)}")


def finite_median(values):
    observed = [value for value in values if value is not None]
    return float(np.median(observed)) if observed else None


def group_results(rows, method):
    comparisons = []
    for row in rows:
        decoded = row["decode_first"][method]
        identity = row["decode_first"]["identity"]
        comparisons.append({"seed": row["seed"], "methods": {
            "latent_first": row["methods"][method], "decode_first": decoded, "identity": identity,
            "raw": {"rollout_rmse": decoded["raw_issue_rollout_rmse"]},
            "raw_identity": {"rollout_rmse": identity["raw_issue_rollout_rmse"]},
        }})
    return {
        "decode_vs_latent": {
            name: paired(comparisons, "decode_first", "latent_first", name) for name in METRICS
        },
        "decode_vs_identity": {
            name: paired(comparisons, "decode_first", "identity", name) for name in METRICS
        },
        "shared_raw_issue_rollout_vs_identity": paired(comparisons, "raw", "raw_identity", "rollout_rmse"),
        "median_rmse": {
            name: {pipeline: finite_median(row["methods"][pipeline][name] for row in comparisons)
                   for pipeline in ("latent_first", "decode_first", "identity")}
            for name in METRICS
        },
        "median_normal_sensor_drift_rmse": {
            pipeline: finite_median(row["decode_first"][method][name] for row in rows)
            for pipeline, name in (("latent_first", "latent_first_normal_drift_rmse"),
                                   ("decode_first", "normal_drift_rmse"))
        },
    }


def summarize(rows):
    groups = {}
    for sensor, system, width in product(SENSORS, ("all", *SYSTEMS), ("all", *GAPS)):
        subset = [row for row in rows if row["sensor"] == sensor
                  and (system == "all" or system == row["system"])
                  and (width == "all" or width == row["width"])]
        groups[f"{sensor}/{system}/{width}"] = {name: group_results(subset, name) for name in LATENT_METHODS}
    completed = {
        method: {
            "latent_first": sum(row["methods"][method]["rollout_completed"] for row in rows),
            "decode_first": sum(row["decode_first"][method]["rollout_completed"] for row in rows),
            "decode_first_raw_issue": sum(row["decode_first"][method]["raw_issue_rollout_completed"] for row in rows),
        }
        for method in METHODS
    }
    return {"conditions": len(rows), "seeds": sorted({row["seed"] for row in rows}),
            "rollouts_per_method": 4 * len(rows), "completed": completed, "groups": groups}


def plot_results(summary, target):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.9), sharex=True)
    systems = ("all", *SYSTEMS)
    for i, sensor in enumerate(SENSORS):
        for j, (metric, label) in enumerate((("physical_drift_rmse", "Physical drift"),
                                             ("rollout_rmse", "Decoded rollout"))):
            ax = axes[i, j]
            ax.axhline(0, color="#67717b", lw=.9, ls="--")
            for offset, method in zip((-.19, 0, .19), LATENT_METHODS):
                stats = [summary["groups"][f"{sensor}/{sys}/all"][method]["decode_vs_latent"][metric]
                         for sys in systems]
                x = np.arange(len(stats)) + offset
                y = [point["pct"] for point in stats]
                lo, hi = np.array([point["ci95"] for point in stats]).T
                ax.vlines(x, lo, hi, color=COLORS[method], lw=1.5, alpha=.7)
                ax.scatter(x, y, color=COLORS[method], s=34, label=LABELS[method], zorder=5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.18)
            ax.set_xticks(np.arange(len(systems)), [SYSTEM_NAMES[sys] for sys in systems])
            if i == 0:
                ax.set_title(label, fontweight="semibold")
            if j == 0:
                ax.set_ylabel(("Linear sensors" if i == 0 else "Warped sensors") + "\nRMSE reduction (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, .012))
    fig.suptitle("Fit the GP after decoding or in latent space?", fontsize=16, y=.98)
    fig.text(.5, .92, "Paired improvement from decoding first, with 95% seed-cluster bootstrap intervals",
             ha="center", color="#43505c", fontsize=10)
    fig.subplots_adjust(left=.097, right=.985, bottom=.13, top=.86, hspace=.29, wspace=.23)
    fig.savefig(target, dpi=185, bbox_inches="tight")
    plt.close(fig)


def plot_fields(example, target):
    fig, axes = plt.subplots(2, 4, figsize=(11.8, 5.85), sharex="col", layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.4]})
    states = np.array(example["physical"])
    grid = np.array(example["grid"])
    candidates = np.arange(len(grid)).reshape(17, 17)
    sparse = candidates[::2, ::2].ravel()
    inside = sparse[Delaunay(states).find_simplex(grid[sparse]) >= 0]
    reference = np.array(example["reference"])[0]
    t = DT * np.arange(len(reference))
    for i, method in enumerate(("nonlinear", "oracle")):
        latent = example["methods"][method]
        decoded = example["decode_first"][method]
        for j, (name, field, color) in enumerate((
            ("True drift", example["field"], "#19232d"),
            ("Fit in latent space", latent["field"], COLORS[method]),
            ("Decode first", decoded["field"], "#2b67a0"),
        )):
            ax = axes[i, j]
            ax.plot(*states.T, lw=.5, color="#8c98a4", alpha=.35)
            ax.quiver(*grid[inside].T, *np.asarray(field)[inside].T, color=color, angles="xy",
                      scale_units="xy", scale=21, width=.006)
            ax.set(xlim=(states[:, 0].min(), states[:, 0].max()), ylim=(states[:, 1].min(), states[:, 1].max()),
                   aspect="equal")
            if i == 0:
                ax.set_title(name)
            if i == 1:
                ax.set_xlabel("Physical state 1")
            if j == 0:
                ax.set_ylabel(f"{LABELS[method]}\nPhysical state 2")
        ax = axes[i, 3]
        ax.plot(t, reference, color="#19232d", lw=1.8, label="True signal")
        ax.plot(t, latent["rollout"][0], color=COLORS[method], lw=1.4, label="Latent-space fit")
        ax.plot(t, decoded["rollout"][0], color="#2b67a0", lw=1.4, label="Decode first")
        if i == 0:
            ax.set_title("Held-out rollout")
        if i == 1:
            ax.set_xlabel("Lead time")
        ax.set_ylabel("Scaled sensor 1")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Warped sensors, rotating system, 36-tick gaps, seed 0", fontsize=14)
    fig.savefig(target, dpi=185, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    pilot = RESULTS / "emission_pilot"
    parser.add_argument("--out-dir", type=Path, default=pilot / "readout_order")
    parser.add_argument("--original", type=Path, default=pilot)
    args = parser.parse_args()
    rows, example = load_records(args.out_dir)
    original, _ = load_records(args.original)
    verify_archives(rows, original)
    summary = summarize(rows)
    write_json(args.out_dir / "summary.json", summary)
    plot_results(summary, args.out_dir / "readout_order_comparison.png")
    if example is not None:
        plot_fields(example, args.out_dir / "warped_rotation_fields.png")
    print(f"Verified the original arm and summarized {len(rows)} matched conditions across {len(summary['seeds'])} seeds.")


if __name__ == "__main__":
    main()
