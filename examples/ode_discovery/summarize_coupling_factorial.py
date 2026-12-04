"""Summarize paired effects of transition coupling and innovation correlation."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from coupling_factorial import CORRELATIONS, COUPLINGS, DT, GAPS, METHODS, SYSTEMS, TICKS
from run_full_benchmark import RESULTS


ENDPOINTS = ("gap_state", "gap_drift", "gp_field", "gp_rollout", "sindy_field", "sindy_rollout")
CONTRASTS = {
    "coupled_a_fullq": ("full_fullq", "diagonal_fullq"),
    "coupled_a_diagq": ("full_diagq", "diagonal_diagq"),
    "affine_vs_identity_fullq": ("full_fullq", "identity_fullq"),
    "correlated_q_at_identity": ("identity_fullq", "identity_diagq"),
    "correlated_q_at_full_a": ("full_fullq", "full_diagq"),
    "affine_vs_brownian": ("full_fullq", "brownian_velocity"),
    "affine_vs_direct": ("full_fullq", "direct_gp"),
}
LABELS = {
    "gap_state": "Gap state",
    "gap_drift": "Gap drift",
    "gp_field": "GP field",
    "gp_rollout": "GP rollout",
    "sindy_field": "SINDy field",
    "sindy_rollout": "SINDy rollout",
}


def scores(row):
    return np.array([row["gap_state_rmse"], row["gap_drift_rmse"], row["gp"]["field_rmse"], row["gp"]["rollout_rmse"],
                     row["sindy"]["field_rmse"], row["sindy"]["rollout_rmse"]], dtype=float)


def pairing(values, comparison, *, bootstrap=False):
    valid = np.isfinite(values) & np.isfinite(comparison)
    a, b = values[valid], comparison[valid]
    delta = a - b
    win = delta < -1e-12
    base = b > 1e-12
    relative = 100 * (1 - a[base] / b[base])
    summary = {"paired": len(delta), "wins": int(win.sum()), "ties": int((np.abs(delta) <= 1e-12).sum()),
               "median_difference": float(np.median(delta)) if len(delta) else None,
               "relative_pairs": len(relative),
               "median_relative_gain_pct": float(np.median(relative)) if len(relative) else None}
    if bootstrap and len(relative) > 1:
        rng = np.random.default_rng(746)
        draws = np.median(rng.choice(relative, size=(2000, len(relative))), axis=1)
        summary["bootstrap_95_pct_by_seed"] = np.percentile(draws, (2.5, 97.5)).tolist()
    return summary


def aggregate(cases, *, bootstrap=False):
    values = {method: np.stack([scores(case[method]) for case in cases]) for method in METHODS}
    result = {"n": len(cases), "methods": {}, "contrasts": {}}
    for method, matrix in values.items():
        result["methods"][method] = {
            endpoint: {"completed": int(np.isfinite(column).sum()),
                       "median": float(np.nanmedian(column)) if np.isfinite(column).any() else None}
            for endpoint, column in zip(ENDPOINTS, matrix.T)
        }
    for key, (name, control) in CONTRASTS.items():
        result["contrasts"][key] = {
            endpoint: pairing(a, b, bootstrap=bootstrap)
            for endpoint, a, b in zip(ENDPOINTS, values[name].T, values[control].T)
        }
    native = [case["brownian_velocity"]["direct_sindy"] for case in cases]
    result["native_brownian_sindy"] = {
        endpoint: pairing(values["full_fullq"][:, ENDPOINTS.index(endpoint)],
                          np.array([case[endpoint.removeprefix("sindy_") + "_rmse"] for case in native], dtype=float),
                          bootstrap=bootstrap)
        for endpoint in ("sindy_field", "sindy_rollout")
    }
    return result


def draw(cells, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    durations = np.array([DT * round(.30 * TICKS) / n for n in GAPS.values()])
    colors = ("#566678", "#2B80A0", "#BF552D")
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6), layout="constrained")
    for i, system in enumerate(SYSTEMS[:2]):
        for j, endpoint in enumerate(ENDPOINTS[:4]):
            axis = axes[i, j]
            for coupling, color in zip(COUPLINGS, colors):
                for rho in CORRELATIONS:
                    items = [cells.get((system, coupling, rho, gap), {}).get("contrasts", {})
                             .get("coupled_a_fullq", {}).get(endpoint, {}) for gap in GAPS]
                    y = [case.get("median_relative_gain_pct") for case in items]
                    axis.plot(durations, np.asarray(y, dtype=float), ls="-" if rho else "--", color=color, marker="o",
                              markersize=4, alpha=1 if rho else .63)
            axis.axhline(0, color="#858585", lw=.9, zorder=-1)
            axis.set(xticks=durations, xticklabels=(".225", ".90", "2.70"))
            if j == 0:
                axis.set_ylabel(f"{system.capitalize()}\nPaired median gain (%)")
            if i == 0:
                axis.set_title(LABELS[endpoint])
            if i == 1:
                axis.set_xlabel("Gap length / reference time")
            axis.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], color=color, marker="o", label=f"Drift coupling {c:g}")
               for c, color in zip(COUPLINGS, colors)]
    handles += [Line2D([], [], color="#4d5967", ls=style, label=f"Innovation correlation {rho:g}")
                for rho, style in ((0., "--"), (.7, "-"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Effects of allowing a full transition at the same innovation covariance", weight="bold")
    fig.savefig(output / "coupling_vs_gap.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11.7, 4.5), sharey=True, layout="constrained")
    for axis, system in zip(axes, SYSTEMS):
        levels = (0.,) if system == "random_walk" else COUPLINGS
        x = np.arange(len(levels))
        for index, gap in enumerate(GAPS):
            y = [cells.get((system, coupling, .7, gap), {}).get("contrasts", {}).get("correlated_q_at_identity", {})
                 .get("gap_state", {}).get("median_relative_gain_pct") for coupling in levels]
            axis.bar(x + (index - 1) * .23, np.asarray(y, dtype=float), width=.22, label=gap.capitalize(),
                     color=("#5996b4", "#397595", "#234f70")[index])
        axis.set(xticks=x, xticklabels=[f"{c:g}" for c in levels], title=system.replace("_", " ").capitalize(),
                 xlabel="Drift coupling")
        axis.axhline(0, color="#858585", lw=.9, zorder=-1)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Paired median gap RMSE gain (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Effect of correlated innovations at a fixed identity transition", weight="bold")
    fig.savefig(output / "innovation_covariance.png", dpi=180)
    plt.close(fig)


def directional_audit(main_cases, swapped_cases):
    """Compare both masking directions on the same strong one-way realizations."""
    indexed = {(case["rho"], case["seed"]): case for case in main_cases
               if case["system"] == "driven" and case["coupling"] == 2.}
    checks = []
    for rho, gap in product(CORRELATIONS, GAPS):
        sides = {0: [], 1: []}
        gain_differences = []
        for swapped in sorted(swapped_cases, key=lambda case: case["seed"]):
            if swapped["rho"] != rho:
                continue
            main = indexed[rho, swapped["seed"]]
            assert main["hidden_channel"] != swapped["hidden_channel"]
            original, alternative = main["conditions"][gap], swapped["conditions"][gap]
            for name in ("train_hidden", "test_hidden"):
                assert original[name] == alternative[name]
            by_channel = {main["hidden_channel"]: original["methods"],
                          swapped["hidden_channel"]: alternative["methods"]}
            gains = {}
            for channel, scores in by_channel.items():
                sides[channel].append(scores)
                gains[channel] = 100 * (1 - scores["full_fullq"]["gap_state_rmse"]
                                        / scores["diagonal_fullq"]["gap_state_rmse"])
            gain_differences.append(gains[0] - gains[1])
        if gain_differences:
            checks.append({"rho": rho, "width": gap, "seeds": len(gain_differences),
                           "hidden_receiver": aggregate(sides[0], bootstrap=True),
                           "hidden_driver": aggregate(sides[1], bootstrap=True),
                           "median_seed_matched_gap_gain_difference_pp": float(np.median(gain_differences))})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "coupling_factorial")
    args = parser.parse_args()
    cases = [json.loads(path.read_text(encoding="utf-8"))
             for path in sorted((args.out_dir / "cases").glob("*/*/*.json"))]
    if not cases:
        parser.error("No completed case files")
    groups = {}
    for case in cases:
        for gap, condition in case["conditions"].items():
            groups.setdefault((case["system"], case["coupling"], case["rho"], gap), []).append(condition["methods"])
    cells = {key: aggregate(rows, bootstrap=True) for key, rows in groups.items()}
    pooled = []
    for family, coupling in product(SYSTEMS, COUPLINGS):
        rows = [row for key, group in groups.items() if key[:2] == (family, coupling) for row in group]
        if rows:
            pooled.append({"family": family, "coupling": coupling, **aggregate(rows)})
    data = {"bundles": len(cases), "conditions": sum(len(case["conditions"]) for case in cases),
            "cells": [{"family": family, "coupling": c, "rho": rho, "width": gap, **result}
                      for (family, c, rho, gap), result in cells.items()],
            "pooled": pooled}
    swapped = [json.loads(path.read_text(encoding="utf-8"))
               for path in (args.out_dir / "target_swap/cases/driven").glob("c_2_*/*.json")]
    data["directional_audit"] = directional_audit(cases, swapped)
    (args.out_dir / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    draw(cells, args.out_dir)


if __name__ == "__main__":
    main()
