"""Plot the native assignment and label-free validation scores of each prior pair."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

from assignment_prior_sweep import GAMMAS, SIGMAS, choices
from plots import plt
from tracking_benchmark import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    datasets = (("measured", "Measured pendulums"), ("van_der_pol", "Overlapping Van der Pol"))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.9), layout="constrained")
    for (dataset, title), panels in zip(datasets, axes):
        directory = args.source / dataset / "screen_seed_11"
        selected = choices(directory)
        rows = {(r["sigma_multiplier"], r["gamma_prior"]): r
                for r in (read_json(path) for path in directory.glob("sigma_*.json"))}
        specifications = (("Native training assignment · ARI", "Blues",
                           lambda row: row["assignment"]["train"]["ari"]),
                          ("Held-out validation · negative log density", "magma_r",
                           lambda row: row["validation_nll"]))
        for ax, (sub, palette, metric) in zip(panels, specifications):
            values = np.array([[metric(rows[(s, g)]) if rows[(s, g)]["status"] == "ok" else np.nan
                                for g in GAMMAS] for s in SIGMAS])
            if sub.startswith("Native"):
                vmin, vmax = min(-.01, np.nanmin(values)), max(.1, np.nanmax(values))
            else:
                vmin, vmax = np.nanmin(values), max(np.nanmax(values), np.nanmin(values) + .01)
            image = ax.imshow(values, aspect="auto", cmap=palette, vmin=vmin, vmax=vmax)
            for i, s in enumerate(SIGMAS):
                for j, g in enumerate(GAMMAS):
                    value = values[i, j]
                    row = rows[(s, g)]
                    message = f"{value:.3f}\nK={row['occupied']}" if np.isfinite(value) else "Failed"
                    color = image.cmap(image.norm(value))
                    brightness = np.dot(color[:3], [.2126, .7152, .0722])
                    ax.text(j, i, message, color="white" if brightness < .48 else "#172538",
                            fontsize=9, ha="center", va="center")
                    if (s, g) == selected["predictive"]:
                        ax.add_patch(Rectangle((j - .47, i - .46), .94, .92, fill=False,
                                               edgecolor="#17a48b", linewidth=2.5))
            ax.set(title=f"{title}\n{sub}", xticks=np.arange(len(GAMMAS)), yticks=np.arange(len(SIGMAS)),
                   xticklabels=[f"{g:g}" for g in GAMMAS], yticklabels=[f"{s:g}×" for s in SIGMAS],
                   xlabel="Initial process variance Γ", ylabel="Observation covariance Σ multiplier")
            ax.tick_params(length=0)
            fig.colorbar(image, ax=ax, shrink=.84, pad=.02)
    fig.suptitle("BNOMAD assignments under different noise priors\n"
                 "Screen on seed 11 · K is occupied training components · outline shows the validation choice",
                 fontsize=15)
    fig.savefig(args.out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
