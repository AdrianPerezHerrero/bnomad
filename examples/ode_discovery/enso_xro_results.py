"""Summarize matched ORAS5 gap reconstruction, forecasts and conditional vector fields."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from enso_xro_comparison import GAPS, LEADS, ROOT, configure, read_inputs, write_json


LABELS = {"xro": "XRO", "affine_xro": "Affine RTS + XRO", "xro_two_state": "XRO, two-state",
          "affine_gp": "Affine RTS + GP", "direct_gp": "Direct GP", "brownian_gp": "Brownian + GP",
          "sindy": "SINDy", "affine_weak_sindy": "Affine RTS + weak SINDy", "seasonal_var": "Seasonal VAR",
          "affine_only": "Affine only", "persistence": "Persistence", "desn": "Interpolation + DESN",
          "affine_desn": "Affine RTS + DESN", "saits_gp": "SAITS + GP", "saits": "SAITS",
          "affine_rts": "Affine RTS", "diagonal_rts": "Diagonal RTS", "xro_ek_rts": "XRO + extended RTS",
          "temporal_gp": "Temporal GP", "brownian": "Brownian RTS", "interpolation": "Linear interpolation"}
COLORS = {"xro": "#d57c2b", "affine_xro": "#983e12", "xro_two_state": "#a67250",
          "affine_gp": "#125a8c", "direct_gp": "#608542", "brownian_gp": "#92729b",
          "sindy": "#a39c62", "affine_weak_sindy": "#b1ac6d", "seasonal_var": "#7a7e85",
          "affine_only": "#375958", "persistence": "#a5a6a6", "desn": "#955f94", "affine_desn": "#6f3676",
          "saits_gp": "#37787a", "saits": "#37787a", "affine_rts": "#125a8c", "diagonal_rts": "#7a7e85",
          "xro_ek_rts": "#d57c2b", "temporal_gp": "#608542", "brownian": "#92729b", "interpolation": "#a5a6a6"}


def load_rows(root, *, matched_ml=False):
    rows = []
    for path in sorted((root / "cases").glob("*.json")):
        base = json.loads(path.read_text(encoding="utf-8"))
        if matched_ml:
            candidate = root / "ml_cases" / path.name
            if not candidate.is_file():
                continue
            extra = json.loads(candidate.read_text(encoding="utf-8"))
            if not all(base[key] == extra[key] for key in ("fold", "condition", "seed")):
                raise ValueError(f"Unpaired baseline result {candidate}")
            base["gap"].update(extra["gap"])
            base["forecasts"].update(extra["forecasts"])
            if extra["figure"]:
                base["figure"]["gap_paths"].update(extra["figure"]["gap_paths"])
        rows.append(base)
    return rows


def event_medians(rows, metric):
    out = {}
    for fold in sorted({row["fold"] for row in rows}):
        scores = [score for row in rows if row["fold"] == fold and (score := metric(row)) is not None]
        if scores:
            out[fold] = np.median(scores, axis=0).tolist()
    return out


def completed_rmse(row, model, lead):
    fit = row["forecasts"].get(model)
    result = fit["lead"][str(lead)] if fit else None
    return result["rmse"] if result and result["n"] == result["complete"] else None


def acc_3_month(rows, model, lead, physical):
    groups = {}
    for row in rows:
        if completed_rmse(row, model, lead) is None:
            continue
        result = row["forecasts"][model]["lead"][str(lead)]
        actual = physical[result["target"], 0]
        forecast = np.asarray(result["prediction"])[:, 0]
        mark = row["condition"], row["seed"]
        groups.setdefault(mark, []).append((np.convolve(actual, np.ones(3)/3, "valid"),
                                            np.convolve(forecast, np.ones(3)/3, "valid")))
    values = []
    for cases in groups.values():
        if len(cases) >= 2:
            actual = np.concatenate([a for a, _ in cases])
            pred = np.concatenate([p for _, p in cases])
            if pred.std() and actual.std():
                values.append(float(np.corrcoef(actual, pred)[0, 1]))
    return float(np.median(values)) if values else None


def paired(rows, reference, comparison, lead, physical):
    def difference(row):
        a, b = (completed_rmse(row, model, lead) for model in (reference, comparison))
        return None if a is None or b is None else np.asarray(b)-np.asarray(a)

    common = [row for row in rows if difference(row) is not None]
    values = [difference(row) for row in common]
    if not values:
        return None
    events = event_medians(rows, difference)
    return {"cases_compared": len(values), "case_wins": (np.asarray(values) > 0).sum(axis=0).tolist(),
            "median_difference": np.median(values, axis=0).tolist(), "event_differences": events,
            "event_wins": (np.asarray(list(events.values())) > 0).sum(axis=0).tolist(),
            "paired_acc_3_month": {method: acc_3_month(common, method, lead, physical)
                                   for method in (reference, comparison)}}


def summarize(rows, physical):
    data = {}
    for condition in ("intact", *GAPS, "masked"):
        group = [row for row in rows if row["condition"] == condition or (condition == "masked" and row["seed"] is not None)]
        if not group:
            continue
        out = data[condition] = {"cases": len(group), "models": {}, "gap": {}}
        for name in sorted({model for row in group for model in row["gap"]}):
            complete = [row["gap"][name] for row in group if row["gap"].get(name) is not None]
            differences = [row["gap"][name] - row["gap"]["affine_rts"] for row in group if row["gap"].get(name) is not None]
            out["gap"][name] = {"complete": len(complete), "median": float(np.median(complete)),
                                "affine_wins": int(np.sum(np.asarray(differences) > 0)),
                                "paired_median_gain": float(np.median(differences)),
                                "event_rmse": event_medians(group, lambda row: row["gap"].get(name))}
        for model in sorted({model for row in group for model in row["forecasts"]}):
            leads = {}
            fields = [r["forecasts"][model]["feedback"] for r in group if model in r["forecasts"] and
                      r["forecasts"][model]["feedback"] is not None]
            effects = None
            if fields:
                effects = {"fields": len(fields), "median_of_medians": [float(np.median([r[k] for r in fields]))
                                                                        for k in ("heat_to_sst", "sst_to_heat")],
                           "median_fraction_both": float(np.median([r["both_directions"] for r in fields])),
                           "both_median_signs": sum(r["heat_to_sst"] > 0 and r["sst_to_heat"] < 0 for r in fields)}
            for h in LEADS:
                entries = [r["forecasts"][model]["lead"][str(h)] for r in group if model in r["forecasts"]]
                event = event_medians(group, lambda row: completed_rmse(row, model, h))
                score = None if not event else np.median(list(event.values()), axis=0).tolist()
                leads[str(h)] = {"case_count": len(entries), "complete_cases": sum(m["n"] == m["complete"] for m in entries),
                                 "complete_rollouts": sum(m["complete"] for m in entries), "rollouts": sum(m["n"] for m in entries),
                                 "event_rmse": event, "median_event_rmse": score, "acc_3_month": acc_3_month(group, model, h, physical)}
            out["models"][model] = {"lead": leads, "feedback": effects}
        for reference in ("affine_gp", "affine_xro", "affine_desn"):
            out[f"paired_{reference}"] = {model: {str(h): paired(group, reference, model, h, physical) for h in LEADS}
                                           for model in out["models"] if model != reference}
    return data


def gap_plot(ax, summary, models):
    for model in models:
        ax.plot(list(GAPS), [summary[k]["gap"][model]["median"] for k in GAPS], "o-", color=COLORS[model],
                label=LABELS[model], lw=1.9)
    ax.set(title="Withheld warm-water volume", ylabel="Median reconstruction RMSE (m)")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=.2)


def lead_plot(ax, summary, models, channel):
    for model in models:
        fits = summary["masked"]["models"][model]["lead"]
        errors = [fits[str(h)]["median_event_rmse"][channel] if fits[str(h)]["median_event_rmse"] else np.nan for h in LEADS]
        ax.plot(LEADS, errors, "o-", label=LABELS[model], color=COLORS[model], lw=1.75)
    ax.set(title=("Niño 3.4 forecast", "Warm-water-volume forecast")[channel], xlabel="Lead (months)", xticks=LEADS,
           ylabel=("Event-median RMSE (°C)", "Event-median RMSE (m)")[channel])
    ax.grid(alpha=.2)


def comparisons(root, summary, matched):
    fig, ax = plt.subplots(2, 2, figsize=(11.7, 8.6), layout="constrained")
    gap_plot(ax[0, 0], summary, ("affine_rts", "xro_ek_rts", "diagonal_rts", "temporal_gp", "brownian"))
    chosen = ("direct_gp", "affine_gp", "affine_xro", "xro", "affine_only")
    lead_plot(ax[0, 1], summary, chosen, 0)
    lead_plot(ax[1, 0], summary, chosen, 1)
    for model in chosen:
        fits = summary["masked"]["models"][model]["lead"]
        ax[1, 1].plot(LEADS, [fits[str(h)]["complete_cases"] for h in LEADS], "o-", label=LABELS[model],
                      color=COLORS[model], lw=1.8)
    ax[1, 1].set(title="Cases with every forecast completed", ylabel="Completed cases out of 108", xlabel="Lead (months)",
                 xticks=LEADS, ylim=(82, 110))
    ax[1, 1].legend(fontsize=8, frameon=False, loc="lower left")
    ax[1, 1].grid(alpha=.2)
    fig.suptitle("Full XRO and nonparametric ODE discovery on matched ORAS5 inputs", fontsize=15)
    fig.savefig(root / "xro_comparison.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(14.4, 4.6), layout="constrained")
    gap_plot(ax[0], matched, ("affine_rts", "xro_ek_rts", "saits", "brownian"))
    chosen = ("affine_gp", "xro", "affine_xro", "desn", "affine_desn", "saits_gp")
    lead_plot(ax[1], matched, chosen, 0)
    lead_plot(ax[2], matched, chosen, 1)
    ax[2].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("SAITS and DESN on the same 18 masked histories", fontsize=15)
    fig.savefig(root / "ml_comparison.png", dpi=170)
    plt.close(fig)


def example_figures(root, rows, dates, values):
    field_case = (1997, 2020)
    models = ("direct_gp", "affine_gp", "xro", "affine_xro")
    fig, axes = plt.subplots(2, len(models), figsize=(14.5, 7.4), sharex=True, sharey=True, layout="constrained")
    for fold, row in zip(field_case, axes):
        case = next(r for r in rows if r["fold"] == fold and r["condition"] == "long" and r["seed"] == 0)
        use = (dates >= np.datetime64(case["test"][0])) & (dates <= np.datetime64(case["test"][-1]))
        path = values[use, :2]
        december = dates[use].astype(int) % 12 == 11
        for i, (ax, model) in enumerate(zip(row, models)):
            field = case["figure"][model]["11"]
            points, velocity = np.asarray(field["points"]), np.asarray(field["velocity"])
            valid = (np.isfinite(velocity).all(axis=1) & (np.linalg.norm(velocity, axis=1) > 1e-6))
            mag = np.linalg.norm(velocity[valid]/[1., 8.], axis=1)
            ax.quiver(*points[valid].T, *(velocity[valid]/mag[:, None]).T, color=COLORS[model], width=.003,
                      alpha=.58, scale=10., scale_units="xy", angles="xy")
            for k, color in enumerate(("#a15658", "#428976")):
                ax.contour(*(v.reshape(25, 25) for v in points.T), velocity[:, k].reshape(25, 25),
                           colors=[color], levels=[0], linewidths=1.1)
            ax.plot(*path.T, color="#242424", lw=1.6, zorder=3)
            ax.scatter(*path[december].T, color="#ec9c28", edgecolor="white", s=45, zorder=4)
            ax.scatter(*path[0], color="#242424", edgecolor="white", s=35, marker="s", zorder=4)
            ax.set(title=LABELS[model], xlim=(-2.65, 2.95), ylim=(-30., 20.), xlabel="Niño 3.4 (°C)")
            if i == 0:
                ax.set_ylabel(f"{fold} event window\nWWV depth proxy (m)")
    fig.suptitle("December slices of ten-state models with the held-out ENSO trajectories", fontsize=15)
    fig.legend(handles=[Line2D([0], [0], color="#242424", label="Observed monthly path"),
                        Line2D([0], [0], color="#ec9c28", marker="o", lw=0, label="December"),
                        Line2D([0], [0], color="#a15658", label="Zero SST tendency"),
                        Line2D([0], [0], color="#428976", label="Zero WWV tendency")],
               loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(root / "conditional_fields.png", dpi=175)
    plt.close(fig)

    case = next(r for r in rows if r["fold"] == 2014 and r["condition"] == "long" and r["seed"] == 0)
    hidden = np.array(case["masked_months"])
    gaps = np.split(hidden, np.flatnonzero(np.diff(hidden) != 1)+1)
    gap = gaps[1]
    window = np.arange(gap[0]-12, gap[-1]+13)
    view = (dates >= np.datetime64(case["test"][0])) & (dates <= np.datetime64(case["test"][-1]))
    fig, axes = plt.subplots(3, 1, figsize=(10.4, 9.), layout="constrained")
    axes[0].plot(dates[window], values[window, 1], color="#202020", label="ORAS5 reference", linewidth=1.8)
    for name in ("affine_rts", "xro_ek_rts", "saits", "brownian"):
        path = np.asarray(case["figure"]["gap_paths"][name], dtype=float)
        axes[0].plot(dates[window], path[window], label=LABELS[name], color=COLORS[name], linewidth=1.5)
    axes[0].axvspan(dates[gap[0]], dates[gap[-1]]+1, color="#dde8ef", zorder=0)
    axes[0].set(title="One blinded subsurface training interval", ylabel="WWV depth proxy (m)")
    axes[0].legend(ncols=3, fontsize=8, frameon=False)
    for i, ax in enumerate(axes[1:]):
        ax.plot(dates[view], values[view, i], color="#202020", label="ORAS5 reference", lw=1.8)
        for model in ("affine_gp", "xro", "affine_xro", "affine_desn", "saits_gp"):
            chart = case["forecasts"][model]["lead"]["6"]
            ax.plot(dates[chart["target"]], np.asarray(chart["prediction"], dtype=float)[:, i], color=COLORS[model],
                    label=LABELS[model], linewidth=1.35)
        ax.set(title="Held-out 2014–2017 window, six-month lead", ylabel=("Niño 3.4 (°C)", "WWV depth proxy (m)")[i])
        ax.grid(alpha=.2)
    axes[1].legend(ncols=3, fontsize=8, frameon=False)
    fig.savefig(root / "event_example.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    configure(args.root)
    dates, physical = read_inputs(args.root)
    rows, matched = load_rows(args.root), load_rows(args.root, matched_ml=True)
    if len(rows) != 114 or len(matched) != 24:
        raise ValueError("The report expects all 114 core cases and 24 matched SAITS/DESN cases")
    s, m = summarize(rows, physical), summarize(matched, physical)
    write_json(args.root / "summary.json", {"all_cases": s, "matched_ml": m})
    comparisons(args.root, s, m)
    example_figures(args.root, matched, dates, physical)


if __name__ == "__main__":
    main()
