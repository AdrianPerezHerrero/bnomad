"""Summarize paired joint state–velocity experiments and plot held-out examples."""

import argparse
import json
from pathlib import Path

import numpy as np

from joint_velocity_benchmark import DATASETS, LABELS
from gap_length_benchmark import LEVELS
from run_full_benchmark import RESULTS


NAMES = dict(zip(LABELS, ("Affine RTS + temporal GP", "Joint affine state–velocity",
                          "Joint affine + temporal GP", "Brownian velocity")))
COLORS = dict(zip(LABELS, ("#265a91", "#bc5530", "#865291", "#529181")))
TITLES = ("Duffing", "Lorenz", "Measured double pendulum")
ENDPOINTS = ("Gap state", "Gap derivative", "GP field", "GP rollout", "SINDy field", "SINDy rollout")


def metrics(row):
    return dict(zip(ENDPOINTS, (
        row["gap_state_rmse"], row["gap_derivative_nrmse"], row["gp"].get("field_nrmse"),
        row["gp"]["rollout_nrmse"], row["sindy"].get("field_nrmse"), row["sindy"]["rollout_nrmse"],
    )))


def summarize(cases):
    result = {}
    for endpoint in ENDPOINTS:
        scores = {label: np.array([metrics(case[label])[endpoint] for case in cases], dtype=float)
                  for label in LABELS}
        comparisons = {}
        for arm in ("joint_affine", "joint_temporal_gp"):
            counts = {}
            for name in ("affine_temporal_gp", "brownian_velocity", "joint_affine"):
                if arm == name:
                    continue
                valid = np.isfinite(scores[arm]) & np.isfinite(scores[name])
                delta = scores[arm][valid] - scores[name][valid]
                counts[name] = {"wins": int(np.sum(delta < 0)), "paired": int(valid.sum()),
                                "median_difference": float(np.median(delta)) if len(delta) else None}
            comparisons[arm] = counts
        result[endpoint] = {
            "medians": {label: float(np.nanmedian(v)) if np.isfinite(v).any() else None
                        for label, v in scores.items()},
            "completed": {label: int(np.isfinite(v).sum()) for label, v in scores.items()},
            "paired": comparisons,
        }
    return result


def gap_shading(axis, ticks, visible):
    edges = np.flatnonzero(np.diff(np.r_[False, ~visible, False])).reshape(-1, 2)
    dt = ticks[1] - ticks[0]
    for first, end in edges:
        axis.axvspan(ticks[first] - dt / 2, ticks[end - 1] + dt / 2, color="#ebedf0", lw=0)


def example_figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, panels = plt.subplots(3, 3, figsize=(13, 8.3), layout="constrained")
    for index, (dataset, title) in enumerate(zip(DATASETS, TITLES)):
        path = out / "cases" / dataset / "fold_1" / "seed_0" / "long_paths.npz"
        if not path.exists():
            plt.close(fig)
            return
        a, b, c = panels[index]
        with np.load(path) as saved:
            time, visible = saved["time"], saved["test_visible"]
            gap_shading(a, time, visible)
            gap_shading(b, time, visible)
            a.plot(time, saved["truth_test"][:, 0], color="#1a1b1e", linewidth=1.)
            b.plot(time, saved["derivative_truth"][:, 0], color="#1a1b1e", linewidth=1.)
            a.scatter(time[visible], saved["test_observed"][:, 0], s=3, color="#657683", alpha=.2)
            start = saved["forecast_starts"][0]
            grid = saved["forecast_grid"]
            c.plot(grid, saved["truth_test"][start:start + len(grid), 0], color="#1a1b1e", linewidth=1.)
            for label in LABELS:
                for axis, key in ((a, "state"), (b, "velocity"), (c, "forecast")):
                    if label == "joint_temporal_gp" and key == "state":
                        continue  # Same state reconstruction for both joint arms.
                    item = f"{key}_{label}"
                    if item in saved:
                        values = saved[item]
                        axis.plot(grid if key == "forecast" else time,
                                  values[0, :, 0] if key == "forecast" else values[:, 0],
                                  color=COLORS[label], linewidth=1.3)
        a.set_ylabel(title + "\nState (training SD)")
        b.set_ylabel("Training SD / s")
        c.set_ylabel("State (training SD)")
        for ax in (a, b, c):
            ax.set_xlabel("Time (s)")
    for axis, title in zip(panels[0], ("Withheld state", "Withheld derivative", "Autonomous GP rollout")):
        axis.set_title(title)
    legend = [Line2D([0], [0], color="#1a1b1e", label="Reference"),
              *(Line2D([0], [0], color=COLORS[m], label=NAMES[m]) for m in LABELS),
              Patch(facecolor="#ebedf0", label="Withheld interval")]
    fig.legend(handles=legend, loc="outside lower center", ncol=6, frameon=False, fontsize=9)
    fig.suptitle("Held-out examples with long gaps · seed 0, first fold", weight="bold")
    fig.savefig(out / "held_out_examples.png", dpi=180)
    plt.close(fig)


def aggregate_figure(out, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    units = ("Training SD", "NRMSE (%)", "NRMSE (%)", "NRMSE (%)")
    endpoints = ("Gap state", "Gap derivative", "GP rollout", "SINDy rollout")
    fig, panels = plt.subplots(3, 4, figsize=(13, 8), layout="constrained")
    for i, (dataset, title) in enumerate(zip(DATASETS, TITLES)):
        if dataset not in summaries:
            continue
        for j, (endpoint, unit) in enumerate(zip(endpoints, units)):
            ax = panels[i, j]
            x = np.arange(len(LEVELS))
            for k, label in enumerate(LABELS):
                rows = [summaries[dataset][level][endpoint]["medians"][label] for level in LEVELS]
                values = np.asarray(rows, dtype=float) * (1 if j == 0 else 100)
                ax.bar(x + .19 * (k - 1.5), values, width=.18, color=COLORS[label])
            if i == 0:
                ax.set_title("SINDy rollout (completed fits)" if endpoint == "SINDy rollout" else endpoint)
            ax.set_xticks(x, LEVELS)
            ax.set_ylabel(f"{title}\n{unit}" if j == 0 else unit)
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
    fig.legend(handles=[Patch(facecolor=COLORS[m], label=NAMES[m]) for m in LABELS],
               loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("Joint state–velocity smoothing across gap widths · 30% missing", weight="bold")
    fig.savefig(out / "comparison.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "joint_velocity")
    args = parser.parse_args()
    groups = {}
    for path in sorted((args.out_dir / "cases").glob("*/*/*/metrics.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        groups.setdefault(item["dataset"], []).append(item)
    if not groups:
        parser.error("No completed benchmark cases")
    summary = {}
    for key, items in groups.items():
        pooled = [row for item in items for row in item["conditions"].values()]
        summary[key] = {"cases": len(pooled), "all": summarize(pooled),
                        **{level: summarize([item["conditions"][level] for item in items]) for level in LEVELS},
                        "by_fold": {fold: summarize([row for item in items if item["fold"] == fold
                                                     for row in item["conditions"].values()])
                                    for fold in sorted({item["fold"] for item in items})}}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    aggregate_figure(args.out_dir, summary)
    example_figure(args.out_dir)


if __name__ == "__main__":
    main()
