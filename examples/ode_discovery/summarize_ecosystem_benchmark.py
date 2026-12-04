"""Summarize forward forecasts and estimated interactions on Isle Royale."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from ecosystem_benchmark import CONDITIONS, HORIZONS, METHODS
from run_full_benchmark import RESULTS
from summarize_gap_length_study import compare, load, quartiles


PAIRS = (("affine_gp", "gp"), ("affine_sindy", "sindy"), ("affine_weak", "weak"),
         ("brownian_sindy", "sindy"), ("ensemble_sindy", "sindy"),
         ("cross_species_ar", "independent_ar"), ("winter_ar", "cross_species_ar"),
         *((key, "persistence") for key in METHODS if key != "persistence"))


def forecast(record, method, horizon):
    return record["methods"][method].get("forecast", {}).get(str(horizon), {})


def gap_summary(rows):
    keys = ("linear", "brownian", "affine")
    values = {k: [row["gap_rmse"].get(k) for row in rows] for k in keys}
    return {"methods": {k: quartiles(v) for k, v in values.items()},
            "affine_vs_brownian": compare(values["affine"], values["brownian"], False),
            "affine_vs_linear": compare(values["affine"], values["linear"], False)}


def summarized(rows):
    levels = {}
    for horizon in HORIZONS:
        scores = {k: [forecast(row, k, horizon) for row in rows] for k in METHODS}
        values = {k: [r.get("rmse_training_sd") for r in runs] for k, runs in scores.items()}
        methods = {}
        for method, histories in scores.items():
            if not any(histories):
                continue
            physical = [h.get("species_rmse_log") for h in histories]
            methods[method] = {"forecast_rmse": quartiles(values[method]),
                               "moose_rmse_log": quartiles([p[0] if p else None for p in physical]),
                               "wolves_rmse_log": quartiles([p[1] if p else None for p in physical]),
                               "valid_initializations": sum(h.get("completed", 0) for h in histories),
                               "possible_initializations": sum(h.get("possible", len(forecast(row, "persistence", horizon)
                                                                                   ["target_years"]))
                                                               for h, row in zip(histories, rows))}
        levels[str(horizon)] = {"methods": methods,
                                "pairs": {f"{a} vs {b}": compare(values[a], values[b], False)
                                          for a, b in PAIRS if a in methods and b in methods}}
    interactions = {}
    for key in METHODS:
        by_record = [row["methods"][key].get("interaction", {}) for row in rows]
        if any(by_record):
            interactions[key] = {}
            for direction in ("wolves_to_moose", "moose_to_wolves"):
                changes = [r[direction]["median_delta_log_growth"] for r in by_record if direction in r]
                interactions[key][direction] = {"median_delta_log_growth": quartiles(changes),
                                                "negative": sum(d < -1e-8 for d in changes),
                                                "positive": sum(d > 1e-8 for d in changes)}
    return {"forecasts": levels, "interactions": interactions, "gap_score": gap_summary(rows)}


def read_cases(paths):
    grouping = defaultdict(list)
    for path in paths:
        case = load(path)
        with np.load(path.with_name("masks.npz")) as masks:
            m = masks["masks"]
        if m.shape[0] != 4 or not m[0].all() or not np.all((~m[1:]).sum(axis=1) == round(.30 * m.shape[1])):
            raise ValueError(f"Unexpected masking budget for {path}")
        for name, condition in case["conditions"].items():
            mode, fold = case["coordinates"], case["test_start"]
            grouping[mode, "all", name].append(condition)
            grouping[mode, fold, name].append(condition)
            if name != "intact":
                grouping[mode, "all", "masked"].append(condition)
                grouping[mode, fold, "masked"].append(condition)
    return grouping


def plot(plt, grouping, summaries, destination):
    series = (("persistence", "Persistence", "#24292c"), ("sindy", "SINDy", "#a37327"),
              ("weak", "Weak SINDy", "#cd7b42"), ("gp", "Direct GP", "#858c91"),
              ("affine_gp", "Affine RTS + GP", "#176988"), ("affine_sindy", "Affine RTS + SINDy", "#4c788f"),
              ("affine_weak", "Affine RTS + weak SINDy", "#28836c"),
              ("brownian_sindy", "Brownian + SINDy", "#76569a"),
              ("independent_ar", "Independent-species AR", "#a03e53"))
    fig, axes = plt.subplots(2, 2, figsize=(11.3, 7.4))
    for i, h in enumerate(HORIZONS):
        ax = axes[0, i]
        for key, label, color in series:
            levels = [summaries["log", "all", condition]["forecasts"][str(h)]["methods"].get(key, {})
                      for condition in CONDITIONS]
            stats = [level.get("forecast_rmse", {}) for level in levels]
            qs = [entry.get("q25_median_q75") for entry in stats]
            mid = [q[1] if q else np.nan for q in qs]
            ax.plot(range(4), mid, "-o", lw=1.35, markersize=4, color=color, label=label)
            for x, y, entry in zip(range(4), mid, stats):
                if np.isfinite(y) and entry["available"] < entry["total"]:
                    ax.plot(x, y, "o", markerfacecolor="white", markeredgecolor=color, markersize=4)
        ax.set_xticks(range(4), ["Intact", "Short", "Medium", "Long"])
        ax.set_ylabel("RMSE (training log SD)")
        ax.set_title(f"{h}-year forecast error across test periods")
    handle, label = axes[0, 0].get_legend_handles_labels()
    fig.legend(handle, label, ncols=3, loc="upper center", frameon=False, fontsize=8)
    rows = grouping["log", 2011, "long"]
    for j, species in enumerate(("Moose", "Wolves")):
        ax = axes[1, j]
        first = forecast(rows[0], "persistence", 1)
        targets = np.asarray(first["target_years"])
        actual = np.asarray(rows[0]["test_counts"])[:, j]
        ax.plot(targets, actual, "-o", color="#151515", label="Census", lw=1.4, markersize=4)
        for key, label, color in (series[0], series[3], series[4], series[6]):
            predicted = np.asarray([[x[j] if x is not None else np.nan for x in forecast(r, key, 1)
                                     .get("prediction_log", [None] * len(targets))] for r in rows])
            valid = np.isfinite(predicted).any(axis=0)
            if not valid.any():
                continue
            quantile = np.exp(np.nanquantile(predicted[:, valid], [.25, .5, .75], axis=0))
            ax.plot(targets[valid], quantile[1], "--", lw=1.0, label=label, color=color)
            ax.fill_between(targets[valid], quantile[0], quantile[2], color=color, alpha=.11, linewidth=0)
        ax.set_title(f"{species} · one-year forecasts, longest training gap")
        ax.set_xlabel("Held-out year")
        ax.set_ylabel(f"{species} count")
        if not j:
            ax.legend(frameon=False, fontsize=7, ncols=2)
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.23)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .015, "Hollow points summarize the cases with complete forecasts.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .032, 1, .885))
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=RESULTS / "ecosystem_study")
    args = parser.parse_args()
    paths = sorted((args.study / "cases").glob("*/*/*/metrics.json"))
    if not paths:
        raise SystemExit("No ecosystem benchmark cases")
    grouping = read_cases(paths)
    data = {key: summarized(rows) for key, rows in grouping.items()}
    result = {"case_bundles": len(paths), "groups": [{"coordinates": mode, "test_start": fold, "condition": level,
                                                     "cases": len(grouping[mode, fold, level]), **values}
                                                    for (mode, fold, level), values in data.items()]}
    (args.study / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if all(("log", "all", condition) in data for condition in CONDITIONS) and ("log", 2011, "long") in grouping:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plot(plt, grouping, data, args.study / "isle_royale_forecasts.png")
    print(f"Summarized {len(paths)} case bundles")


if __name__ == "__main__":
    main()
