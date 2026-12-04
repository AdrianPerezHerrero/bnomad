"""Ablate cross-channel transition coefficients before reading out the ENSO GP field."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from enso_benchmark import masked_rts, temporal_labels
from enso_xro_comparison import (FOLDS, GAPS, MODES, ROOT, SEEDS, TEST_START, affine_smooth,
                                 choose_gp, configure, design, feedback, figure_fields, fixed_gaps,
                                 read_inputs, score_predictions, write_json)


ARMS = ("direct", "diagonal", "frozen", "coupled")
LEADS = (3, 6, 12, 18)
EXAMPLES = (2014, 2020)
WIDTH = 2.5
FIELD_MONTH = 11
LABELS = {"direct": "Direct temporal GP", "diagonal": "Diagonal RTS, refitted",
          "frozen": "Off-diagonals removed, same Q and R", "coupled": "Coupled Affine RTS"}
COLORS = {"direct": "#8c642d", "diagonal": "#c36145", "frozen": "#8b7aa5", "coupled": "#00647d"}


def rmse(errors):
    return np.sqrt(np.mean(errors**2, axis=0))


def run_case(task):
    root, fold, condition, seed = task
    configure(root)
    with threadpool_limits(1):
        dates, physical = read_inputs(root)
        first = int(np.searchsorted(dates, np.datetime64(TEST_START[fold])))
        end, last = first - 24, first + 36
        t = np.arange(end)
        hidden = ~fixed_gaps(end, GAPS[condition], seed)
        visible = np.ones((end, len(MODES)), dtype=bool)
        visible[:, 1] = ~hidden
        complete = np.ones_like(visible)
        center = np.array([physical[:end][visible[:, j], j].mean() for j in range(len(MODES))])
        scale = np.array([physical[:end][visible[:, j], j].std() for j in range(len(MODES))])
        values = (physical - center) / scale
        x = np.where(visible, values[:end], np.nan)
        coupled, A, b, fitted = affine_smooth(x, visible, diagnostics=True)
        diagonal, B, _ = affine_smooth(x, visible, structure="diagonal")
        A_diag = np.diag(np.diag(A))
        frozen, _, _, frozen_prediction_covariance = masked_rts(x, visible, A_diag, b, fitted["Q"], fitted["R"])

        archive = json.loads((root / "cases" / f"{fold}_{condition}_{seed}.json").read_text(encoding="utf-8"))
        np.testing.assert_array_equal(np.flatnonzero(hidden), archive["masked_months"])
        origin = np.arange(first-1, last-1)
        inside_gap = np.flatnonzero(hidden[:-2] & hidden[1:-1] & hidden[2:]) + 1
        probe_test = np.arange(first+1, last-1)
        derivative = (physical[2:] - physical[:-2]) / 2
        example = fold in EXAMPLES and condition == "long" and seed == 0
        row = {"fold": fold, "condition": condition, "seed": seed, "hidden_months": int(hidden.sum()),
               "interior_months": len(inside_gap), "scores": {}}
        if example:
            fields = row["example"] = {"train_last": end, "test_range": [first, last], "mask": hidden.tolist(),
                                       "A": A.tolist(), "A_refit_diagonal": B.tolist(), "q_diagonal": fitted["Q"].diagonal().tolist(),
                                       "prediction_cross_covariance": fitted["prediction_covariance"][:, 1, 0].tolist(),
                                       "frozen_cross_covariance": frozen_prediction_covariance[:, 1, 0].tolist(),
                                       "tracks": {}}
        for name, path, mask in (("direct", x, visible), ("diagonal", diagonal, complete), ("frozen", frozen, complete),
                                 ("coupled", coupled, complete)):
            forecast, rhs, cfg, _ = choose_gp(path, mask, values, end, first)
            track, slope = temporal_labels(path, mask, WIDTH)
            state = (track if name == "direct" else path)[:, 1]*scale[1] + center[1]
            tendency = slope[:, 1] * scale[1]
            predictions = forecast(values[origin], origin, max(LEADS))
            entries = score_predictions(predictions, origin, last, values, scale, center)
            held_field = rhs(values[probe_test], probe_test)[:, :2] * scale[:2]
            scores = row["scores"][name] = {
                "gap_rmse_m": float(rmse(state[hidden] - physical[:end, 1][hidden])),
                "gap_tendency_rmse_m_per_month": float(rmse(tendency[inside_gap] - derivative[inside_gap-1, 1])),
                "field_tendency_rmse": rmse(held_field - derivative[probe_test-1, :2]).tolist(),
                "feedback": feedback(rhs, values, x, visible, first, last, scale),
                "gp_temporal_bandwidth": cfg["temporal_bandwidth"],
                "forecasts": {str(h): {k: v for k, v in entries[str(h)].items() if k not in ("target", "prediction")}
                              for h in LEADS},
            }
            if name in ("diagonal", "coupled"):
                prior_key = {"diagonal": "diagonal_rts", "coupled": "affine_rts"}[name]
                np.testing.assert_allclose(scores["gap_rmse_m"], archive["gap"][prior_key], rtol=1e-9, atol=1e-10)
            if name in ("direct", "coupled"):
                prior_key = {"direct": "direct_gp", "coupled": "affine_gp"}[name]
                for h in LEADS:
                    saved = archive["forecasts"][prior_key]["lead"][str(h)]
                    assert entries[str(h)]["complete"] == saved["complete"]
                    if "rmse" in saved:
                        np.testing.assert_allclose(entries[str(h)]["rmse"], saved["rmse"], rtol=1e-8, atol=1e-10)
            if example:
                field = figure_fields(rhs, values, t[~hidden], scale, center, FIELD_MONTH)
                query = np.tile(np.r_[0., 0., (np.array(field["fixed_modes"])-center[2:])/scale[2:]],
                                (len(field["points"]), 1))
                query[:, :2] = (np.array(field["points"]) - center[:2]) / scale[:2]
                weights = np.r_[1., 1., np.repeat(.25, len(MODES)-2), np.repeat(.35, 4)]
                points = design(query, np.full(len(query), FIELD_MONTH))*weights
                field["nearest_distance"] = cdist(points, design(x[~hidden], t[~hidden])*weights).min(axis=1).tolist()
                fields["tracks"][name] = {"state": state.tolist(), "tendency": tendency.tolist(),
                                          "forecast": entries["6"], "slice": field}
    return row


def summarise(rows):
    summary = {}
    for condition in (*GAPS, "all"):
        group = [r for r in rows if r["condition"] == condition or condition == "all"]
        if not group:
            continue
        report = summary[condition] = {"cases": len(group), "methods": {}}
        for name in ARMS:
            def values(key):
                return np.array([r["scores"][name][key] for r in group])

            record = report["methods"][name] = {}
            for key in ("gap_rmse_m", "gap_tendency_rmse_m_per_month", "field_tendency_rmse"):
                v = values(key)
                follow = np.array([r["scores"]["coupled"][key] for r in group])
                delta = v-follow
                record[key] = {"median": np.median(v, axis=0).tolist(), "coupled_wins": (delta>0).sum(axis=0).tolist(),
                               "paired_gain": np.median(delta, axis=0).tolist()}
            signs = [r["scores"][name]["feedback"]["both_directions"] for r in group if r["scores"][name]["feedback"]]
            record["median_joint_feedback_fraction"] = float(np.median(signs))
            record["forecasts"] = {}
            for h in LEADS:
                metric = str(h)
                fits = [r["scores"][name]["forecasts"][metric] for r in group]
                pairs, events, by_fold = [], {}, {}
                for r, score in zip(group, fits):
                    comparison = r["scores"]["coupled"]["forecasts"][metric]
                    if score["complete"] == score["n"]:
                        by_fold.setdefault(r["fold"], []).append(score["rmse"])
                        if comparison["complete"] == comparison["n"]:
                            delta = np.asarray(score["rmse"]) - np.asarray(comparison["rmse"])
                            pairs.append(delta)
                            events.setdefault(r["fold"], []).append(delta)
                event_rmse = [np.median(v, axis=0) for v in by_fold.values()]
                pair_differences = np.asarray(pairs).reshape(-1, 2)
                event_differences = np.asarray([np.median(v, axis=0) for v in events.values()]).reshape(-1, 2)
                record["forecasts"][metric] = {"completed": sum(len(v) for v in by_fold.values()),
                                                "median_event_rmse": np.median(event_rmse, axis=0).tolist() if event_rmse else None,
                                                "paired": len(pairs), "coupled_wins": (pair_differences>0).sum(axis=0).tolist(),
                                                "coupled_event_wins": (event_differences>0).sum(axis=0).tolist(),
                                                "paired_gain": np.median(pair_differences, axis=0).tolist() if pairs else None}
    return summary


def plot_gap_and_transition(plt, out, row, dates, observed):
    ev = row["example"]
    hidden = np.array(ev["mask"])
    track = ev["tracks"]
    withheld = np.flatnonzero(hidden)
    span = np.split(withheld, np.flatnonzero(np.diff(withheld) > 1)+1)[1]
    window = np.arange(span[0]-9, span[-1]+10)
    a = np.asarray(ev["A"])
    off_diag = a - np.diag(np.diag(a))
    fig = plt.figure(figsize=(14, 8.2), layout="constrained")
    layout = fig.add_gridspec(3, 2, width_ratios=(1, 1.85), height_ratios=(1.15, 1, .72))
    ax = fig.add_subplot(layout[:2, 0])
    extent = np.max(np.abs(off_diag))
    image = ax.imshow(np.ma.masked_where(np.eye(len(MODES)), off_diag), cmap="RdBu_r", vmin=-extent, vmax=extent)
    names = ["Niño 3.4", *MODES[1:]]
    ax.set(xticks=np.arange(len(MODES)), yticks=np.arange(len(MODES)), xticklabels=names, yticklabels=names,
           xlabel="Predictor at month t", ylabel="Target at month t + 1", title="Cross-channel coefficients in A")
    ax.tick_params(axis="x", labelrotation=42)
    ax.add_patch(plt.Rectangle((-.5, .5), len(MODES), 1, fill=False, edgecolor="#203647", lw=1.8))
    fig.colorbar(image, ax=ax, shrink=.72, label="Standardized coefficient")
    ax_q = fig.add_subplot(layout[2, 0])
    mode = np.arange(len(MODES))
    off = mode != 1
    ax_q.bar(mode[off], a[1, off], color=["#b84839" if v > 0 else "#236f90" for v in a[1, off]])
    ax_q.set(xticks=mode[off], xticklabels=np.asarray(names)[off], ylabel="Coefficient", title="Other modes predicting next-month WWV")
    ax_q.tick_params(axis="x", labelrotation=44, labelsize=8)
    ax_q.axhline(0., color="#7b8792", lw=.8)
    state = fig.add_subplot(layout[0, 1])
    tendency = fig.add_subplot(layout[1, 1], sharex=state)
    cov = fig.add_subplot(layout[2, 1], sharex=state)
    for ax_right in (state, tendency, cov):
        ax_right.axvspan(dates[span[0]], dates[span[-1]]+1, color="#e0edf1", zorder=0)
        ax_right.grid(alpha=.22)
    state.plot(dates[window], observed[window, 1], color="#232629", ls="--", lw=1.7, label="ORAS5 reference")
    vis = window[~hidden[window]]
    state.scatter(dates[vis], observed[vis, 1], color="#232629", s=10, zorder=4, label="Visible WWV")
    tendency.plot(dates[window], (observed[window+1, 1] - observed[window-1, 1])/2,
                  color="#232629", ls="--", lw=1.35, label="Centered ORAS5 differences")
    for name in ARMS:
        for key, ax_right in (("state", state), ("tendency", tendency)):
            ax_right.plot(dates[window], np.asarray(track[name][key])[window], label=LABELS[name], color=COLORS[name],
                          lw=1.65, alpha=.95)
    cov.plot(dates[window], np.asarray(ev["prediction_cross_covariance"])[window], lw=1.7, color=COLORS["coupled"], label="Coupled A")
    cov.plot(dates[window], np.asarray(ev["frozen_cross_covariance"])[window], lw=1.4, color=COLORS["frozen"], label="Off-diagonals removed")
    state.legend(ncols=2, frameon=False, fontsize=8, loc="best")
    tendency.legend(handles=tendency.get_lines()[:1], frameon=False, fontsize=8, loc="upper right")
    cov.legend(ncols=2, frameon=False, fontsize=8, loc="best")
    state.set(title=f"{len(span)}-month training gap with surface observations available", ylabel="WWV depth proxy (m)")
    tendency.set(title="Temporal RBF derivative estimates with a common bandwidth", ylabel="WWV tendency (m/month)")
    cov.set(title="Predicted WWV–Niño 3.4 cross-covariance", ylabel="Standardized covariance")
    state.tick_params(labelbottom=False)
    tendency.tick_params(labelbottom=False)
    fig.savefig(out / "transition_and_gap_estimates.png", dpi=170)
    plt.close(fig)


def plot_fields(plt, out, rows, dates, observed):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    names = ("direct", "diagonal", "coupled")
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.9), sharex=True, sharey=True, layout="constrained")
    forecast_fig, forecast_axes = plt.subplots(2, 2, figsize=(12.8, 6.9), layout="constrained")
    for row, panels, forecast_panels in zip(rows, axes, forecast_axes):
        ev = row["example"]
        first, last = ev["test_range"]
        trajectory = observed[first:last, :2]
        month = dates[first:last].astype(int) % 12
        for j, (name, ax) in enumerate(zip(names, panels)):
            f = ev["tracks"][name]["slice"]
            points, velocity = np.array(f["points"]), np.array(f["velocity"])
            grid = [v.reshape(25, 25) for v in points.T]
            near = np.array(f["nearest_distance"]).reshape(25, 25)
            ax.contourf(*grid, near, levels=[0., 1.1], colors=["#e3eef1"], zorder=0)
            speed = np.maximum(np.linalg.norm(velocity/[1., 8.], axis=1), 1e-7)
            ax.quiver(*points.T, *(velocity/speed[:, None]).T, color=COLORS[name], width=.003,
                      alpha=.64, angles="xy", scale_units="xy", scale=11.)
            for channel, color in enumerate(("#a55757", "#308571")):
                component = velocity[:, channel]
                if component.min() < 0 < component.max():
                    ax.contour(*grid, component.reshape(25, 25), levels=[0.], colors=[color], linewidths=1.)
            ax.plot(*trajectory.T, color="#303134", lw=1.55, zorder=4)
            ax.scatter(*trajectory[month == FIELD_MONTH].T, marker="o", color="#eb952c", edgecolor="white", s=44, zorder=5)
            ax.scatter(*trajectory[0], color="#303134", edgecolor="white", s=32, marker="s", zorder=5)
            title = LABELS[name] + (" + GP" if name != "direct" else " + field GP")
            ax.set(title=title, xlim=(-2.65, 2.95), ylim=(-30., 20.), xlabel="Niño 3.4 (°C)")
            if not j:
                ax.set_ylabel(f"{row['fold']} test window\nWWV depth proxy (m)")
        for channel, ax in enumerate(forecast_panels):
            ax.plot(dates[first:last], trajectory[:, channel], color="#303134", lw=1.85, label="ORAS5 reference")
            for name in names:
                record = ev["tracks"][name]["forecast"]
                ax.plot(dates[record["target"]], np.asarray(record["prediction"], dtype=float)[:, channel],
                        color=COLORS[name], lw=1.45, label=LABELS[name])
            ax.set(title=f"{row['fold']} event window", ylabel=("Niño 3.4 (°C)", "WWV depth proxy (m)")[channel])
            ax.grid(alpha=.2)
    fig.suptitle("December GP fields after different training reconstructions", fontsize=15)
    fig.legend(handles=[Line2D([0], [0], color="#303134", label="Observed held-out trajectory"),
                        Line2D([0], [0], color="#eb952c", marker="o", lw=0, label="December"),
                        Line2D([0], [0], color="#a55757", label="Zero SST tendency"),
                        Line2D([0], [0], color="#308571", label="Zero WWV tendency"),
                        Patch(facecolor="#e3eef1", label="Near complete training states")],
               loc="outside lower center", ncols=5, frameon=False, fontsize=9)
    forecast_fig.suptitle("Six-month forecasts from the same observed issue states", fontsize=15)
    forecast_axes[0, 0].legend(ncols=2, frameon=False, fontsize=8, loc="best")
    fig.savefig(out / "matched_gp_fields.png", dpi=175)
    forecast_fig.savefig(out / "matched_gp_forecasts.png", dpi=165)
    plt.close(fig)
    plt.close(forecast_fig)


def plot_summary(plt, out, summary):
    fig, ax = plt.subplots(2, 2, figsize=(10.9, 7.5), layout="constrained")
    for name in ARMS:
        for key, panel, label, title in (
            ("gap_rmse_m", ax[0, 0], "RMSE (m)", "Withheld WWV levels"),
            ("gap_tendency_rmse_m_per_month", ax[0, 1], "RMSE (m/month)", "WWV tendency inside gaps"),
        ):
            panel.plot(list(GAPS), [summary[k]["methods"][name][key]["median"] for k in GAPS], "o-",
                       c=COLORS[name], label=LABELS[name])
            panel.set(title=title, ylabel=label)
        for channel, panel in enumerate(ax[1]):
            forecast = summary["all"]["methods"][name]["forecasts"]
            curves = [forecast[str(h)]["median_event_rmse"] for h in LEADS]
            panel.plot(LEADS, [point[channel] if point is not None else np.nan for point in curves], "o-",
                       c=COLORS[name], label=LABELS[name])
            panel.set(title=("SST forecast from the GP field", "WWV forecast from the GP field")[channel],
                      ylabel=("Event-median RMSE (°C)", "Event-median RMSE (m)")[channel], xlabel="Forecast lead (months)", xticks=LEADS)
    for panel in ax.ravel():
        panel.grid(alpha=.2)
    ax[0, 0].legend(fontsize=8, frameon=False, loc="best")
    fig.savefig(out / "coupling_ablation.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    out = args.root / "coupling"
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(args.root, *z) for z in product(FOLDS, GAPS, SEEDS)]
    with ProcessPoolExecutor(max_workers=args.workers) as runner:
        rows = []
        for row in runner.map(run_case, tasks):
            print(row["fold"], row["condition"], row["seed"], flush=True)
            rows.append(row)
    configure(args.root)
    dates, observed = read_inputs(args.root)
    summary = summarise(rows)
    write_json(out / "results.json", {"temporal_width_for_label_diagnostic_months": WIDTH, "rows": rows, "summary": summary})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    examples = [r for r in rows if "example" in r]
    plot_gap_and_transition(plt, out, examples[0], dates, observed)
    plot_fields(plt, out, examples, dates, observed)
    plot_summary(plt, out, summary)


if __name__ == "__main__":
    main()
