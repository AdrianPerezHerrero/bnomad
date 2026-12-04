"""Plot held-out association and rollout scores for the independent tracking benchmark."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.ticker import FixedLocator, NullFormatter, PercentFormatter

from plots import plt
from tracking_benchmark import read_json


TRACKERS = {
    "cubic_beam": "Cubic\nbeam",
    "affine_particle": "Affine\nparticle filter",
    "cubic_particle": "Cubic EKF\nparticle filter",
}
ASSIGNMENT = {
    "ari": ("Offline path", "#196283"),
    "causal_ari": ("Past-only labels", "#a45024"),
}
ROLLOUT = {
    "native": ("Tracker dynamics", "#626c7d"),
    "direct_temporal_gp": ("Direct temporal GP + field GP", "#87488b"),
    "physical-clock": ("Physical-clock BNOMAD + GP", "#167d63"),
}
PANELS = (
    ("measured", "Measured damped pendulums", "2-second rollout", "test_rollout_nrmse"),
    ("van_der_pol", "Overlapping Van der Pol oscillators", "6-second rollout", "rollout_nrmse"),
)


def trial_values(trial, key, *, metric):
    arm = trial["arms"][key]
    if arm["status"] != "ok":
        return {}
    values = {name: arm["assignment"]["test"][name] for name in ASSIGNMENT}
    native = list(arm["native_rollout_nrmse"].values())
    if len(native) == 2 and all(score is not None for score in native):
        values["native"] = float(np.mean(native))
    processes = arm["reconstruction"].get("processes", {})
    for name in ("direct_temporal_gp", "physical-clock"):
        scores = [process.get(name, {}).get(metric) for process in processes.values()]
        if len(scores) == 2 and all(score is not None for score in scores):
            values[name] = float(np.mean(scores))
    return values


def plot_scores(axis, values, series):
    offsets = np.linspace(-0.24, 0.24, len(series))
    for series_index, ((metric, (label, color)), dx) in enumerate(zip(series.items(), offsets)):
        axis.scatter([], [], marker="D", s=34, color=color, label=label)
        for x, trials in enumerate(values):
            points = [trial[metric] for trial in trials if metric in trial]
            if not points:
                continue
            jitter = np.linspace(-0.065, 0.065, len(points)) if len(points) > 1 else np.zeros(1)
            axis.scatter(x + dx + jitter, points, s=23, color=color, alpha=0.43, zorder=2)
            axis.scatter(x + dx, np.median(points), marker="D", s=55, color=color,
                         edgecolor="white", linewidth=0.7, zorder=3)
            if len(points) < len(trials):
                axis.text(x + dx, 0.04 + 0.07 * series_index, f"{len(points)}/{len(trials)}",
                          transform=axis.get_xaxis_transform(), ha="center", color=color, fontsize=8)
    axis.set_xticks(range(len(TRACKERS)), TRACKERS.values())
    axis.set_xlim(-0.55, len(TRACKERS) - 0.45)
    axis.grid(axis="y", color="#d8dce2", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines[["right", "top"]].set_visible(False)
    axis.tick_params(axis="both", length=0, pad=6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    figure, axes = plt.subplots(2, 2, figsize=(11.8, 7.8))
    figure.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.17, hspace=0.65, wspace=0.29)
    for (folder, title, horizon, metric), (assignment, rollout) in zip(PANELS, axes):
        trials = [read_json(path) for path in sorted((args.source / folder).glob("seed_*/metrics.json"))]
        if not trials:
            raise ValueError(f"No completed trials in {args.source / folder}")
        values = [[trial_values(t, key, metric=metric) for t in trials] for key in TRACKERS]
        plot_scores(assignment, values, ASSIGNMENT)
        assignment.set_ylim(-0.08, 1.09)
        assignment.set_yticks(np.linspace(0, 1, 5))
        assignment.axhline(0, color="#9dabb8", linewidth=0.9)
        assignment.set_title(f"{title}\n{len(trials)} masks · source assignment", loc="left", fontsize=11.5)
        assignment.set_ylabel("Adjusted Rand index")
        plot_scores(rollout, values, ROLLOUT)
        rollout.set_yscale("log")
        ticks = (0.06, 0.1, 0.2, 0.5, 1., 2., 5., 10.)
        rollout.yaxis.set_major_locator(FixedLocator(ticks))
        rollout.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        rollout.yaxis.set_minor_formatter(NullFormatter())
        rollout.margins(y=0.15)
        rollout.set_title(f"{title}\n{horizon}", loc="left", fontsize=11.5)
        rollout.set_ylabel("Held-out NRMSE (log scale)")

    figure.suptitle("Independent source assignment and ODE recovery", x=0.08, y=0.962, ha="left", fontsize=20)
    figure.text(0.08, 0.907, "Dots show individual trials. Diamonds show the median across trials.",
                color="#505968", fontsize=11)
    for axes_index, x in ((0, 0.07), (1, 0.575)):
        handles, labels = axes[0, axes_index].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower left", bbox_to_anchor=(x, 0.022),
                      frameon=False, ncols=2 if axes_index == 0 else 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=165)
    plt.close(figure)


if __name__ == "__main__":
    main()
