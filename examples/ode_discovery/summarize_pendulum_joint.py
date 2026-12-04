"""Summarize and plot the measured double-pendulum joint-smoothing controls."""

import argparse
import json
from pathlib import Path

import numpy as np

from gap_length_benchmark import LEVELS
from pendulum_joint_diagnostics import FORMULAS
from run_full_benchmark import RESULTS


def compare(values, reference):
    valid = np.isfinite(values) & np.isfinite(reference)
    diff = values[valid] - reference[valid]
    return {"wins": int(np.sum(diff < 0)), "paired": int(np.sum(valid)),
            "median_difference": float(np.median(diff)) if len(diff) else None}


def summarize(cases):
    original = np.asarray([case["original_rollout_nrmse"] for case in cases])
    joint = np.asarray([case["fields"]["joint_direct"]["rollout_nrmse"] for case in cases], dtype=float)
    result = {"cases": len(cases), "original_median_rollout_nrmse": float(np.median(original)),
              "field": {}, "reconstruction": {}}
    for arm in FORMULAS:
        rows = [case["fields"][arm] for case in cases]
        medians = {}
        for metric in ("rollout_nrmse", "label_angle_mismatch", "field_angle_nrmse", "field_acceleration_proxy_nrmse"):
            values = np.asarray([row.get(metric) for row in rows], dtype=float)
            medians[metric] = float(np.nanmedian(values)) if np.isfinite(values).any() else None
        rollouts = np.asarray([row["rollout_nrmse"] for row in rows], dtype=float)
        result["field"][arm] = {"medians": medians, "completed": int(np.isfinite(rollouts).sum()),
                                "vs_original": compare(rollouts, original), "vs_joint_direct": compare(rollouts, joint)}
    for metric in cases[0]["reconstruction"]["joint"]:
        raw, kinematic = [np.asarray([case["reconstruction"][arm][metric] for case in cases])
                          for arm in ("joint", "kinematic")]
        result["reconstruction"][metric] = {
            "joint_median": float(np.median(raw)), "kinematic_median": float(np.median(kinematic)),
            "kinematic_vs_joint": compare(kinematic, raw),
        }
    return result


def draw(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("RTS states + direct slopes", "Temporal states + direct slopes",
              "RTS states + temporal slopes", "Temporal states + temporal slopes",
              "Exact angle equation in field", "Kinematic RTS + direct slopes",
              "Kinematic RTS + exact angle field", "Kinematic RTS + temporal GP")
    blue, green = "#35639b", "#337c66"
    fig, panels = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained", sharey=True)
    rows = np.arange(len(labels))
    for ax, key, title in zip(panels, ("all", "long"), ("All gap widths", "Longest gaps")):
        part = data[key]
        values = [100 * (part["field"][arm]["medians"]["rollout_nrmse"] or 0) for arm in FORMULAS]
        ax.barh(rows, values, color=[blue] * 5 + [green] * 3, height=.61)
        ax.axvline(100 * part["original_median_rollout_nrmse"], color="#303235", linestyle="--",
                   label="Original affine RTS + temporal GP")
        ax.set_title(f"{title} · {part['cases']} cases")
        ax.set_xlabel("Median held-out GP rollout NRMSE (%)")
        ax.set_xlim(0, max(values) * 1.13)
        ax.set_yticks(rows, labels)
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
        for i, value in enumerate(values):
            ax.text(value + 2, i, f"{value:.1f}", fontsize=9, va="center")
    panels[0].invert_yaxis()
    panels[1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Measured double pendulum · derivative-label and kinematic controls", weight="bold")
    fig.savefig(output / "rollout_diagnostics.png", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "joint_velocity" / "pendulum_diagnostics")
    args = parser.parse_args()
    bundles = [json.loads(path.read_text(encoding="utf-8"))
               for path in sorted((args.out_dir / "cases").glob("*/*/metrics.json"))]
    if not bundles:
        parser.error("No completed double-pendulum cases")
    summary = {level: summarize([b["conditions"][level] for b in bundles]) for level in LEVELS}
    summary["all"] = summarize([case for b in bundles for case in b["conditions"].values()])
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    draw(summary, args.out_dir)


if __name__ == "__main__":
    main()
