"""Audit benchmark bundles, preserve paired comparisons, and plot gap-length results."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from gap_length_benchmark import LEVELS
from run_full_benchmark import DATASETS, RESULTS


TITLES = {"duffing": "Duffing", "lorenz": "Lorenz",
          "double_pendulum": "Measured double pendulum", "flexural": "Measured flexural beam"}
READOUT_PAIRS = (
    ("affine_rts_weak", "raw_weak"), ("bnomad_weak", "raw_weak"), ("brownian_weak", "raw_weak"),
    ("affine_rts_weak", "brownian_weak"), ("bnomad_weak", "affine_rts_weak"),
    ("affine_rts_gp", "direct_gp"), ("bnomad_gp", "direct_gp"), ("brownian_gp", "direct_gp"),
    ("affine_rts_gp", "brownian_gp"), ("bnomad_gp", "affine_rts_gp"),
    ("brownian_sindy", "affine_rts_weak"),
)
LITERATURE_PAIRS = (
    ("brownian_sindy", "savgol_sindy"), ("affine_rts_sindy", "brownian_sindy"),
    ("affine_rts_weak", "brownian_sindy"), ("raw_weak", "brownian_sindy"),
    ("brownian_weak", "raw_weak"), ("affine_rts_weak", "raw_weak"),
    ("affine_rts_weak", "brownian_weak"),
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def quartiles(values):
    selected = [value for value in values if value is not None]
    return {"available": len(selected), "total": len(values),
            "q25_median_q75": np.quantile(selected, [.25, .50, .75]).tolist() if selected else None}


def compare(first, second, higher_is_better):
    jointly_available = [(a, b) for a, b in zip(first, second) if a is not None and b is not None]
    changes = [a - b for a, b in jointly_available]
    sign = -1 if higher_is_better else 1
    return {**quartiles(changes), "paired_wins": sum(sign * delta < 0 for delta in changes),
            "paired_ties": changes.count(0), "only_first_available": sum(a is not None and b is None
                                                                        for a, b in zip(first, second)),
            "only_second_available": sum(a is None and b is not None for a, b in zip(first, second)),
            "total": len(first)}


def outcomes(rows, comparisons):
    metrics = ("rollout_nrmse", "field_nrmse", "coefficient_nrmse", "support_f1", "coefficient_mae")
    names = sorted(set().union(*(row["methods"] for row in rows)))
    values = {name: {metric: [row["methods"].get(name, {}).get(metric) for row in rows] for metric in metrics}
              for name in names}
    methods = {name: {metric: quartiles(series) for metric, series in data.items()
                      if metric == "rollout_nrmse" or any(value is not None for value in series)}
               for name, data in values.items()}
    paired = {}
    for first, second in comparisons:
        if first in values and second in values:
            paired[f"{first} vs {second}"] = {
                metric: compare(values[first][metric], values[second][metric], metric == "support_f1")
                for metric in methods[first].keys() & methods[second].keys()
            }
    return {"cases": len(rows), "methods": methods, "paired": paired}


def physical_unit(row):
    source = row["source"]
    if "releases_train_validation_test" in source:
        return f"release {source['releases_train_validation_test'][-1]}"
    return source.get("specimen")


def verify_masks(path, bundle):
    with np.load(path.with_name("masks.npz")) as archive:
        for part in ("train", "test"):
            for mask, level in zip(archive[part + "_masks"], LEVELS):
                row = bundle["conditions"][level]
                if (len(mask) != row[part + "_ticks"]
                        or int((~mask).sum()) != round(.30 * len(mask))
                        or int((~mask).sum()) != row[part + "_missing"]
                        or np.count_nonzero(mask[:-1] & ~mask[1:]) != row["gaps"]):
                    raise ValueError(f"Unexpected {part} mask budget for {path} at {level}")


def summarize_gaps(paths):
    grouped = defaultdict(list)
    for path in paths:
        bundle = load(path)
        verify_masks(path, bundle)
        for level, condition in bundle["conditions"].items():
            grouped[bundle["dataset"], level, "all"].append(condition)
            unit = physical_unit(bundle)
            if unit is not None:
                grouped[bundle["dataset"], level, unit].append(condition)
    summaries = []
    for (dataset, level, unit), rows in grouped.items():
        gap_values = {key: [row["gap_rmse_training_sd"][key] for row in rows]
                      for key in ("brownian", "affine_rts", "bnomad")}
        pairs = (("affine_rts", "brownian"), ("bnomad", "brownian"), ("bnomad", "affine_rts"))
        summaries.append({"dataset": dataset, "level": level, "unit": unit,
                          "train_gap_seconds": quartiles([row["mean_train_gap_seconds"] for row in rows]),
                          "gap_error": {key: quartiles(values) for key, values in gap_values.items()},
                          "paired_gap_error": {f"{a} vs {b}": compare(gap_values[a], gap_values[b], False)
                                               for a, b in pairs},
                          **outcomes(rows, READOUT_PAIRS)})
    return summaries


def summarize_sweep(paths):
    grouped = defaultdict(list)
    for path in paths:
        row = load(path)
        grouped[row["dataset"], "all"].append(row)
        unit = physical_unit(row)
        if unit is not None:
            grouped[row["dataset"], unit].append(row)
    pairs = tuple((first, "weak_sindy" if second == "raw_weak" else second) for first, second in READOUT_PAIRS)
    return [{"dataset": dataset, "unit": unit, **outcomes(rows, pairs)}
            for (dataset, unit), rows in grouped.items()]


def summarize_literature(paths):
    grouped = defaultdict(list)
    for path in paths:
        bundle = load(path)
        for row in bundle["conditions"]:
            grouped[bundle["dataset"], row["duration_seconds"], row["noise_to_signal_power"]].append(row)
    return [{"dataset": dataset, "duration_seconds": duration, "noise_to_signal_power": noise,
             **outcomes(rows, LITERATURE_PAIRS)} for (dataset, duration, noise), rows in grouped.items()]


def plot_gaps(summaries, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = [
        ("Gap RMSE (training SD)", [("brownian", "Brownian Kalman"), ("affine_rts", "Affine RTS"),
                                    ("bnomad", "BNOMAD")]),
        ("Weak-SINDy rollout NRMSE (%)", [("raw_weak", "Raw"), ("brownian_weak", "Brownian Kalman"),
                                         ("affine_rts_weak", "Affine RTS"), ("bnomad_weak", "BNOMAD")]),
        ("GP rollout NRMSE (%)", [("direct_gp", "Direct GP"), ("brownian_gp", "Brownian Kalman + GP"),
                                  ("affine_rts_gp", "Affine RTS + GP"), ("bnomad_gp", "BNOMAD + GP")]),
    ]
    colors = {"raw": "#4d555b", "direct": "#4d555b", "brownian": "#aa4d26",
              "affine": "#17628a", "bnomad": "#237250"}
    lookup = {(row["dataset"], row["level"]): row for row in summaries if row["unit"] == "all"}
    fig, axes = plt.subplots(4, 3, figsize=(12.5, 10.3))
    for index, dataset in enumerate(DATASETS):
        rows = [lookup[dataset, level] for level in LEVELS]
        xs = [row["train_gap_seconds"]["q25_median_q75"][1] for row in rows]
        for column, (heading, methods) in enumerate(curves):
            ax = axes[index, column]
            for key, label in methods:
                parts = [row["gap_error"][key] if not column else row["methods"][key]["rollout_nrmse"] for row in rows]
                q = np.array([part["q25_median_q75"] or [np.nan] * 3 for part in parts]) * (100 if column else 1)
                color = colors[key.split("_")[0]]
                ax.plot(xs, q[:, 1], ".-", label=label, color=color, linewidth=1.35, markersize=6)
                ax.fill_between(xs, q[:, 0], q[:, 2], color=color, alpha=.12, linewidth=0)
                for x, middle, part in zip(xs, q[:, 1], parts):
                    if part["available"] < part["total"] and np.isfinite(middle):
                        ax.plot(x, middle, marker="o", markerfacecolor="white", markeredgecolor=color, markersize=5)
            ax.set_xticks(xs, [f"{x:.3g}" for x in xs])
            ax.grid(axis="y", color="#ccd5dd", alpha=.55, linewidth=.6)
            ax.spines[["top", "right"]].set_visible(False)
            if not index:
                ax.set_title(heading, fontsize=10)
            if not column:
                ax.set_ylabel(TITLES[dataset], fontsize=9)
            if index == 3:
                ax.set_xlabel("Mean training gap duration (s)")
    for ax in axes[0]:
        ax.legend(frameon=False, fontsize=7, ncols=2, loc="lower center",
                  bbox_to_anchor=(.5, 1.17), borderaxespad=0)
    fig.suptitle("Gaps of different lengths at 30% missing state rows", y=.978, fontsize=15)
    fig.text(.5, .018, "Band shows the middle 50% of cases. Hollow points indicate at least one failed rollout.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(.02, .048, 1, .93))
    fig.savefig(target, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=RESULTS / "gap_length_study")
    parser.add_argument("--sweep", type=Path, default=RESULTS / "expanded_benchmark_robustness")
    args = parser.parse_args()
    old = sorted(args.sweep.glob("*/seed_*/fold_*/metrics.json"))
    gaps = sorted((args.study / "gaps").glob("*/fold_*/seed_*/metrics.json"))
    literature = sorted((args.study / "literature").glob("*/seed_*/metrics.json"))
    result = {"bundles": {"seed_sweep": len(old), "fixed_missingness": len(gaps), "literature": len(literature)},
              "seed_sweep": summarize_sweep(old), "fixed_missingness": summarize_gaps(gaps),
              "literature": summarize_literature(literature)}
    (args.study / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if all(any(row["dataset"] == name and row["level"] == level for row in result["fixed_missingness"])
           for name in DATASETS for level in LEVELS):
        plot_gaps(result["fixed_missingness"], args.study / "gap_length_curves.png")
    print(result["bundles"])


if __name__ == "__main__":
    main()
