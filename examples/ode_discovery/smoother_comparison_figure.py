"""Plot paired gap and ODE scores for the two affine smoothers."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.ticker import PercentFormatter

from plots import plt
from tracking_benchmark import read_json


GROUPS = (
    ("measured", "affine_particle", "Measured pendulums · affine particle labels", "2 s", (11, 37, 71)),
    ("van_der_pol", "affine_particle", "Van der Pol · affine particle labels", "6 s", (11, 23, 37, 53, 71)),
    ("van_der_pol", "cubic_beam", "Van der Pol · cubic beam labels", "6 s", (11, 23, 37, 53, 71)),
)


def rollout_score(trial, name, score):
    values = [row[name].get(score) for row in trial["processes"].values()]
    return np.mean(values) if all(value is not None for value in values) else np.nan


def pairs_for(trial, dataset):
    if dataset == "measured":
        gaps = trial["gap_rmse_training_sd"]
        score = "test_rollout_nrmse"
    else:
        gaps = {name: value["rmse"] for name, value in trial["smoothed_blackout"].items()}
        score = "rollout_nrmse"
    return (tuple(gaps[name] for name in ("physical-clock", "affine-rts")),
            tuple(rollout_score(trial, name, score) for name in ("physical-clock", "affine-rts")),
            tuple(rollout_score(trial, name, score) for name in ("bnomad_weak_sparse", "affine_weak_sparse")))


def draw_pairs(axis, scores):
    colors = ("#176682", "#ac552a")
    for pair in scores:
        axis.plot((0, 1), pair, color="#a0aab3", alpha=.65, linewidth=.95, zorder=1)
    for index, (color, values) in enumerate(zip(colors, scores.T)):
        finite = values[np.isfinite(values)]
        if len(finite):
            axis.scatter(np.full(len(finite), index), finite, color=color, s=25, alpha=.55, zorder=2)
            axis.scatter(index, np.median(finite), s=77, marker="D", color=color, edgecolors="white", zorder=3)
    axis.set(xticks=(0, 1), xticklabels=("BNOMAD", "Affine EM"), xlim=(-.31, 1.31))
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dde1e7", linewidth=.7)
    axis.tick_params(length=0, pad=5)
    axis.margins(y=.18)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    figure, axes = plt.subplots(3, 3, figsize=(12.2, 9.6), layout="constrained")
    for (dataset, tracker, title, horizon, seeds), row in zip(GROUPS, axes):
        trials = [read_json(args.source / dataset / tracker / f"seed_{seed}" / "metrics.json") for seed in seeds]
        data = np.array([pairs_for(trial, dataset) for trial in trials])
        labels = ("Blackout state RMSE", f"GP rollout · {horizon}", f"Weak-form rollout · {horizon}")
        for col, (axis, label) in enumerate(zip(row, labels)):
            draw_pairs(axis, data[:, col])
            axis.set_title(f"{title}\n{label}" if col == 0 else f"\n{label}", loc="left", fontsize=10)
            if col:
                axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                axis.set_ylabel("NRMSE")
            else:
                axis.set_ylabel("Training standard deviations")
    figure.suptitle("Same source assignments, different affine parameter fits\n"
                    "Each line pairs one mask. Diamonds show medians.", fontsize=16)
    figure.savefig(args.out, dpi=165)
    plt.close(figure)


if __name__ == "__main__":
    main()
