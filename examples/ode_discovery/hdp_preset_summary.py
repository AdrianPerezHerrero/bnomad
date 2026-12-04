"""Summarize paired native-assignment and held-out scores for the HDP preset sweep."""

import argparse
from pathlib import Path

import numpy as np

from hdp_preset_sweep import PRESETS, SEEDS
from plots import plt
from tracking_benchmark import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    panels = (("measured", "Measured pendulums"), ("van_der_pol", "Overlapping Van der Pol"))
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.3), layout="constrained", sharey=True)
    print("Dataset | Sigma multiplier | Preset | Completed | K=1/2/3 | Train ARI | Test ARI | Test aligned accuracy | Test NLL")
    for (dataset, title), row in zip(panels, axes):
        for sigma, color, offset in ((1, "#42668b", -.16), (100, "#bb612d", .16)):
            median_scores = {"train": [], "test": []}
            for index, preset in enumerate(PRESETS):
                fits = [read_json(args.source / dataset / f"seed_{seed}" / f"sigma_{sigma}_{preset}.json")
                        for seed in SEEDS[dataset]]
                valid = [fit for fit in fits if fit["status"] == "ok"]
                for split, axis in zip(median_scores, row):
                    points = [fit["assignment"][split]["ari"] for fit in valid]
                    jitter = np.linspace(-.065, .065, len(points)) if len(points) > 1 else np.zeros(len(points))
                    axis.scatter(index + offset + jitter, points, color=color, alpha=.45, s=26, zorder=2)
                    median_scores[split].append(float(np.median(points)) if points else np.nan)
                counts = [sum(fit["occupied"] == k for fit in valid) for k in (1, 2, 3)]
                accuracy = np.median([fit["assignment"]["test"]["accuracy_training_alignment"] for fit in valid]) if valid else np.nan
                nll = np.median([fit["test_nll"] for fit in valid]) if valid else np.nan
                print(f"{dataset} | {sigma} | {preset} | {len(valid)}/{len(fits)} | "
                      f"{'/'.join(map(str, counts))} | {median_scores['train'][-1]:.4f} | "
                      f"{median_scores['test'][-1]:.4f} | {accuracy:.4f} | {nll:.4f}")
            for axis, medians in zip(row, median_scores.values()):
                axis.scatter(np.arange(len(PRESETS)) + offset, medians, s=53, marker="D", color=color,
                             linewidth=.65, edgecolor="white", zorder=3, label=f"{sigma}× covariance")
        for axis, subtitle in zip(row, ("Native training assignment", "Frozen decoder on test")):
            axis.set_title(f"{title}\n{subtitle}", loc="left", fontsize=11.5)
            axis.set(xticks=np.arange(len(PRESETS)), xticklabels=PRESETS, ylim=(-.05, 1.04),
                     xlim=(-.48, len(PRESETS) - .52), ylabel="Adjusted Rand index")
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#dce0e6", linewidth=.7)
            axis.spines[["top", "right"]].set_visible(False)
            axis.axhline(0, color="#9ea9b5", linewidth=.8)
            axis.tick_params(length=0, pad=5)
    axes[0, 1].legend(loc="upper left", frameon=False, ncols=2)
    fig.suptitle("BNOMAD source assignments under three HDP presets\n"
                 "Dots show individual masks. Diamonds show medians.", fontsize=15)
    fig.savefig(args.out, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
