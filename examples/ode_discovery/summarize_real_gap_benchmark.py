"""Summarize matched smoother comparisons and illustrate held-out predictions."""

import argparse
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from gap_length_benchmark import LEVELS
from real_gap_benchmark import SETTINGS
from run_full_benchmark import RESULTS
from summarize_gap_length_study import compare, load, outcomes, quartiles


TITLES = {"pendulum_short_air": "Short pendulum, air",
          "pendulum_long_air": "Long pendulum, air",
          "pendulum_short_baffle": "Short pendulum, large baffle",
          "santafe_laser": "Santa Fe laser"}
GAP_MODELS = ("linear", "brownian", "diagonal_rts", "coupled_rts", "affine_rts")
READOUT_MODELS = {"weak": ("raw_weak", *(model + "_weak" for model in GAP_MODELS[1:])),
                  "gp": ("direct_gp", *(model + "_gp" for model in GAP_MODELS[1:]))}
PAIRS = (("coupled_rts", "diagonal_rts"), ("coupled_rts", "brownian"), ("affine_rts", "coupled_rts"),
         ("affine_rts", "brownian"))

LABELS = {"linear": "Linear interpolation", "raw_weak": "Raw weak SINDy", "direct_gp": "Direct GP",
          "brownian": "Brownian Kalman", "diagonal_rts": "Diagonal A and Q",
          "coupled_rts": "Full A, diagonal Q", "affine_rts": "Full A and Q"}
COLORS = {"linear": "#666565", "raw_weak": "#666565", "direct_gp": "#666565",
          "brownian": "#aa4d26", "diagonal_rts": "#74529d", "coupled_rts": "#237250", "affine_rts": "#17628a"}


def summarize(paths):
    groups = defaultdict(list)
    for path in paths:
        bundle = load(path)
        for level, condition in bundle["conditions"].items():
            groups[bundle["dataset"], level, "all"].append(condition)
            groups[bundle["dataset"], level, str(bundle["fold"])].append(condition)
    rows = []
    pairs = tuple((a + "_" + mode, b + "_" + mode) for mode in READOUT_MODELS for a, b in PAIRS)
    pairs += tuple((name, models[0]) for models in READOUT_MODELS.values() for name in models[1:])
    for (setting, level, split), cases in groups.items():
        missing = {case["train_missing"] for case in cases} | {case["test_missing"] for case in cases}
        if missing != {144}:
            raise ValueError(f"Unexpected missing budget in {setting} {level}")
        gap = {method: [case["gap_rmse_training_sd"][method] for case in cases] for method in GAP_MODELS}
        scores = outcomes(cases, pairs)
        rows.append({"dataset": setting, "level": level, "split": split, "gap_width": cases[0]["mean_train_gap"],
                     "gap_rmse": {method: quartiles(values) for method, values in gap.items()},
                     "gap_paired": {f"{a} vs {b}": compare(gap[a], gap[b], False) for a, b in PAIRS},
                     **scores})
    return rows


def plot_summary(plt, rows, out):
    lookup = {(row["dataset"], row["level"]): row for row in rows if row["split"] == "all"}
    present = [setting for setting in SETTINGS if all((setting, level) in lookup for level in LEVELS)]
    fig, axs = plt.subplots(len(present), 3, figsize=(12.5, 2.25 * len(present) + 1.4), squeeze=False)
    groups = (GAP_MODELS, READOUT_MODELS["weak"], READOUT_MODELS["gp"])
    headings = ("Gap RMSE (training SD)", "Weak-SINDy rollout NRMSE (%)", "GP rollout NRMSE (%)")
    for index, setting in enumerate(present):
        cells = [lookup[setting, level] for level in LEVELS]
        lengths = [row["gap_width"] for row in cells]
        unit = "samples" if setting == "santafe_laser" else "s"
        for column, methods in enumerate(groups):
            ax = axs[index, column]
            for method in methods:
                family = method.removesuffix("_weak").removesuffix("_gp") if method not in LABELS else method
                stats = [row["gap_rmse"][method] if not column else row["methods"][method]["rollout_nrmse"]
                         for row in cells]
                qs = np.asarray([s["q25_median_q75"] or [np.nan] * 3 for s in stats]) * (100 if column else 1)
                color = COLORS[family]
                ax.plot(lengths, qs[:, 1], ".-", color=color, lw=1.4, label=LABELS[family])
                ax.fill_between(lengths, qs[:, 0], qs[:, 2], alpha=.09, color=color, linewidth=0)
                for width, median, stats_row in zip(lengths, qs[:, 1], stats):
                    if stats_row["available"] < stats_row["total"] and np.isfinite(median):
                        ax.plot(width, median, "o", color=color, markerfacecolor="white", markersize=4)
            ax.set_xticks(lengths, [f"{x:g} {unit}" for x in lengths])
            ax.grid(axis="y", alpha=.24)
            ax.spines[["top", "right"]].set_visible(False)
            if index == 0:
                ax.set_title(headings[column], fontsize=11)
                ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.18), ncols=2, fontsize=7, frameon=False)
            if column == 0:
                ax.set_ylabel(TITLES[setting])
    fig.suptitle("Affine transition ablation at 30% contiguous missingness", y=.98)
    fig.text(.5, .018, "Bands show the middle 50%. Hollow points indicate one or more failed rollouts.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(.01, .046, 1, .905))
    fig.savefig(out / "error_by_gap_length.png", dpi=170)
    plt.close(fig)


def plot_examples(plt, paths, out):
    available = [s for s in ("pendulum_short_baffle", "santafe_laser")
                 if (paths / s / "fold_1" / "seed_0" / "medium_paths.npz").exists()]
    if not available:
        return
    fig, axes = plt.subplots(len(available), 2, figsize=(10.4, 3.3 * len(available)), squeeze=False)
    for index, setting in enumerate(available):
        row = axes[index]
        with np.load(paths / setting / "fold_1" / "seed_0" / "medium_paths.npz") as trace:
            state, visible = trace["test_states"][:, 0], trace["test_visible"]
            horizon = trace["rollout_times"]
            dt = horizon[1] - horizon[0]
            gap, stop = np.flatnonzero(np.diff(np.r_[False, ~visible, False]))[:2]
            xs = np.arange(gap - 8, stop + 8)
            row[0].plot(xs * dt, state[xs], color="#1e2528", label="Recorded", lw=1.5)
            row[0].scatter(xs[visible[xs]] * dt, state[xs[visible[xs]]], color="#1e2528", s=7)
            row[0].axvspan(gap * dt, (stop - 1) * dt, color="#dbe0e6", alpha=.7)
            for model in ("brownian", "diagonal_rts", "coupled_rts", "affine_rts"):
                row[0].plot(xs * dt, trace["gap_" + model][xs, 0], label=LABELS[model],
                            color=COLORS[model], lw=1.1, linestyle="--")
            start = trace["rollout_starts"][1]
            row[1].plot(horizon, state[start:start + len(horizon)], color="#1e2528", label="Recorded", lw=1.55)
            for model in ("direct_gp", "brownian", "diagonal_rts", "coupled_rts", "affine_rts"):
                key = "rollout_" + (model if model == "direct_gp" else model + "_gp")
                if key in trace:
                    rollout = trace[key][1, :, 0]
                    row[1].plot(horizon, rollout, label=LABELS[model], color=COLORS[model], lw=1.2, linestyle="--")
        unit = "samples" if setting == "santafe_laser" else "s"
        row[0].set_xlabel(f"Time within test record ({unit})")
        row[1].set_xlabel(f"Autonomous prediction horizon ({unit})")
        row[0].set_ylabel("Laser intensity (counts)" if setting == "santafe_laser" else "Pendulum angle (rad)")
        for col, title in enumerate(("Reconstruction in a withheld gap", "Held-out GP rollout")):
            row[col].set_title(f"{TITLES[setting]} · {title}", fontsize=9)
            row[col].spines[["top", "right"]].set_visible(False)
            row[col].grid(axis="y", alpha=.22)
            if index == 0:
                row[col].legend(fontsize=7, frameon=False, ncols=2)
    fig.tight_layout()
    fig.savefig(out / "held_out_examples.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "real_gap_study")
    args = parser.parse_args()
    case_dir = args.out_dir / "cases"
    paths = sorted(case_dir.glob("*/fold_*/seed_*/metrics.json"))
    if not paths:
        raise SystemExit(f"No cases found in {case_dir}")
    rows = summarize(paths)
    (args.out_dir / "summary.json").write_text(
        json.dumps({"case_bundles": len(paths), "conditions": rows}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_summary(plt, rows, args.out_dir)
    plot_examples(plt, case_dir, args.out_dir)
    print(f"Summarized {len(paths)} matched case bundles")


if __name__ == "__main__":
    main()
