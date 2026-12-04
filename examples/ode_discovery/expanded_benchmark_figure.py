"""Draw held-out ODE rollout scores with explicit trial completion counts."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter

from plots import plt


METHODS = {
    "sindy": ("SINDy", "#657384"), "ensemble_sindy": ("Ensemble-SINDy", "#657384"),
    "weak_sindy": ("Weak SINDy", "#657384"), "affine_rts_weak": ("Affine RTS + weak SINDy", "#ba602f"),
    "bnomad_weak": ("BNOMAD + weak SINDy", "#206185"), "direct_gp": ("Direct temporal + field GP", "#657384"),
    "affine_rts_gp": ("Affine RTS + GP", "#ba602f"), "bnomad_gp": ("BNOMAD + GP", "#206185"),
    "physics": ("Fitted mechanical ODE", "#188063"),
}
DATASETS = {"duffing": "Duffing · 4 s", "lorenz": "Lorenz · 1.5 s",
            "double_pendulum": "Measured double pendulum · 1 s", "flexural": "Measured beam free decay · 70 ms"}


def load_results(root, dataset):
    rows = {method: [] for method in METHODS if method != "physics" or dataset == "double_pendulum"}
    for repeat in (1, 2, 3):
        entry = {}
        folders = ("trials", "ensemble", "physics") if dataset == "double_pendulum" else ("trials", "ensemble")
        for kind in folders:
            path = root / kind / dataset / f"repeat_{repeat}" / "metrics.json"
            entry.update(json.loads(path.read_text(encoding="utf-8"))["methods"])
        for method in rows:
            rows[method].append(entry[method].get("rollout_nrmse"))
    return rows


def plot_panel(axis, title, results):
    for i, (method, trials) in enumerate(results.items()):
        _, color = METHODS[method]
        finished = [max(score, 1e-4) for score in trials if score is not None]
        if finished:
            axis.scatter(finished, np.full(len(finished), i), s=27, alpha=.4, color=color, zorder=2)
            axis.scatter(np.median(finished), i, marker="D", color=color, s=58, edgecolors="white", zorder=3)
        if len(finished) != len(trials):
            axis.text(.99, i, f"{len(finished)}/{len(trials)} completed", transform=axis.get_yaxis_transform(),
                      color="#586373", fontsize=8.5, va="center", ha="right")
    axis.set_yticks(range(len(results)), [METHODS[method][0] for method in results])
    finite = [max(score, 1e-4) for trials in results.values() for score in trials if score is not None]
    minimum = min(.009, .8 * min(finite, default=1.))
    maximum = max(4., 1.4 * max(finite, default=1.))
    axis.set(xscale="log", xlim=(minimum, maximum), ylim=(len(results) - .5, -.55), title=title, xlabel="Rollout NRMSE")
    ticks = [ratio * 10.**power for power in range(-4, int(np.ceil(np.log10(maximum))) + 1)
             for ratio in (1, 3) if minimum <= ratio * 10.**power <= maximum]
    axis.xaxis.set_major_locator(FixedLocator(ticks))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda score, _: f"{100 * score:g}%"))
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(length=0, pad=5)
    axis.grid(axis="x", color="#dce1e6", linewidth=.75)
    axis.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    figure, axes = plt.subplots(2, 2, figsize=(13, 8.3), layout="constrained")
    for (dataset, title), axis in zip(DATASETS.items(), axes.flat):
        plot_panel(axis, title, load_results(args.source, dataset))
    figure.suptitle("Held-out ODE rollouts on simulated and measured systems\n"
                    "Dots show trials. Diamonds show medians among completed trials.", fontsize=15)
    figure.savefig(args.out, dpi=165)
    plt.close(figure)


if __name__ == "__main__":
    main()
