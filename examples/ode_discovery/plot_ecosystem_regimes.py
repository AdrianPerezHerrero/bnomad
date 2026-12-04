"""Visualize SINDy regime fields and matched Isle Royale forecast controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ecosystem_benchmark import load_counts
from ecosystem_regimes import KNOWN_BREAK
from run_full_benchmark import RESULTS
from summarize_gap_length_study import load


MODELS = (("historical_1981_refit", "Affine RTS + SINDy"),
          ("bnomad_fixed_1981", "BNOMAD / RTS + SINDy"))
MOOSERATE = "#168078"
WOLFRATE = "#ad5632"
SUPPORT_RADIUS = .65


def log_coordinates(result):
    data = result["coordinates"]
    return np.asarray(data["log_mean"]), np.asarray(data["log_scale"])


def predict_log(states, spec, mean, scale):
    x = (np.atleast_2d(states) - mean) / scale
    powers = np.asarray(spec["powers"])
    features = np.prod(x[:, None, :] ** powers, axis=-1)
    return (features @ np.asarray(spec["coefficients"])) * scale


def trajectory_support(points, card, mean, scale):
    z = (points - mean) / scale
    return cKDTree(np.asarray(card["smoothed_state_z"])).query(z)[0] <= SUPPORT_RADIUS


def cross_response(points, card, spec, mean, scale, source):
    shift = np.zeros(2)
    shift[source] = np.log(1.10)
    plus, minus = points + shift, points - shift
    valid = trajectory_support(plus, card, mean, scale) & trajectory_support(minus, card, mean, scale)
    target = 1 - source
    contrast = (predict_log(plus, spec, mean, scale) - predict_log(minus, spec, mean, scale))[:, target] / 2
    return contrast, valid


def field_figure(plt, years, counts, result, destination):
    from matplotlib.lines import Line2D

    mean, scale = log_coordinates(result)
    log_counts = np.log(counts)
    lower, upper = log_counts.min(axis=0) - .095, log_counts.max(axis=0) + .095
    slices = (years < KNOWN_BREAK, years >= KNOWN_BREAK)
    screen = np.linspace(lower[0], upper[0], 140), np.linspace(lower[1], upper[1], 140)
    x, y = np.meshgrid(*screen)
    query = np.column_stack((x.ravel(), y.ravel()))
    u, v = np.meshgrid(*(np.linspace(lo, hi, n) for lo, hi, n in zip(lower, upper, (18, 17))))
    arrows = np.column_stack((u.ravel(), v.ravel()))
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.6), sharex=True, sharey=True)
    diagnostics = {}
    for i, (name, title) in enumerate(MODELS):
        charts = result["models"][name]["regimes"]
        common = np.logical_and.reduce([trajectory_support(query, c, mean, scale) for c in charts])
        method_data = []
        for j, (keep, card) in enumerate(zip(slices, charts)):
            ax = axes[i, j]
            ax.set_title(f"{title} · {years[keep][0]}–{years[keep][-1]}", fontsize=10)
            spec = card["odes"]["sindy"]
            if spec is None:
                ax.text(.5, .5, "SINDy fit unavailable", ha="center", transform=ax.transAxes)
                method_data.append(None)
                continue
            supported = trajectory_support(query, card, mean, scale)
            ax.contourf(x, y, supported.reshape(x.shape), levels=[.5, 1.5], colors=["#e9f0f4"])
            velocity = predict_log(query, spec, mean, scale)
            for k, color in enumerate((MOOSERATE, WOLFRATE)):
                component = velocity[supported, k]
                if component.min() < 0 < component.max():
                    field = np.ma.masked_where(~supported.reshape(x.shape), velocity[:, k].reshape(x.shape))
                    ax.contour(x, y, field, levels=[0], colors=[color], linewidths=1.4,
                               linestyles="solid" if not k else "dashed")
            support_arrows = trajectory_support(arrows, card, mean, scale)
            a = arrows[support_arrows]
            da = predict_log(a, spec, mean, scale)
            da *= np.minimum(1., .55 / np.maximum(np.linalg.norm(da, axis=1), 1e-12))[:, None]
            ax.quiver(*a.T, *da.T, color="#374e66", alpha=.85, angles="xy", scale_units="xy", scale=3.6,
                      width=.004, zorder=3)
            path = log_counts[keep]
            ax.plot(*path.T, linewidth=.7, color="#858687", alpha=.65, zorder=3)
            ax.scatter(*path.T, s=9, facecolor="#fbfcfd", edgecolor="#44474b", linewidth=.55, zorder=4)
            axes_counts = ((400, 600, 1000, 1600, 2400), (2, 5, 10, 20, 50))
            ax.set_xticks(np.log(axes_counts[0]), [str(k) for k in axes_counts[0]])
            ax.set_yticks(np.log(axes_counts[1]), [str(k) for k in axes_counts[1]])
            ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
            if not j:
                ax.set_ylabel("Wolves (log scale)")
            if i:
                ax.set_xlabel("Moose (log scale)")
            ax.spines[["top", "right"]].set_visible(False)
            method_data.append({"years": [int(years[keep][0]), int(years[keep][-1])], "cross_response": {}})

        if all(m is not None for m in method_data):
            common_points = query[common]
            for k, direction in enumerate(("moose_to_wolves", "wolves_to_moose")):
                probes = [cross_response(common_points, c, c["odes"]["sindy"], mean, scale, k) for c in charts]
                comparable = probes[0][1] & probes[1][1]
                for entry, (values, _) in zip(method_data, probes):
                    effect = values[comparable]
                    entry["cross_response"][direction] = {
                        "median_change_log_rate_per_year": float(np.median(effect)) if len(effect) else None,
                        "fraction_negative": float(np.mean(effect < -1e-10)) if len(effect) else None,
                        "comparable_grid_points": len(effect)}
        diagnostics[name] = method_data

    legend = [Line2D([], [], color=MOOSERATE, label="Zero moose growth"),
              Line2D([], [], color=WOLFRATE, linestyle="--", label="Zero wolf growth"),
              Line2D([], [], color="#858687", marker="o", markerfacecolor="white", markersize=4, label="Annual censuses")]
    fig.legend(handles=legend, ncols=3, loc="upper center", frameon=False, fontsize=9)
    fig.text(.5, .02, "Arrows are shown near training states and capped in length for readability.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0., .045, 1., .94))
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return diagnostics


def forecast_figure(plt, years, counts, reports, horizon, destination):
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

    series = (("persistence", "Persistence", "#4e5456", "--", "v"),
              ("independent_ar", "Independent-species AR", "#ad5734", "--", "s"),
              ("bnomad_single", "Single BNOMAD / RTS + SINDy", "#817097", ":", "d"),
              ("historical_1981_refit", "Affine RTS + SINDy, 1981 split", "#28735d", "-.", "^"),
              ("bnomad_fixed_1981", "BNOMAD / RTS + SINDy, 1981 split", "#186d9b", "-", "o"))
    fig, axs = plt.subplots(2, len(reports), figsize=(12.4, 6.3), sharey="row", squeeze=False)
    handles = {}
    for i, report in enumerate(reports):
        tr = report["test_start"]
        observed = (years >= tr + horizon - 1) & (years < tr + 8)
        mean, scale = log_coordinates(report)
        for j, species in enumerate(("Moose", "Wolves")):
            ax = axs[j, i]
            ticks = ((250, 500, 1000, 2000, 4000), (2, 5, 10, 20, 50, 100))[j]
            low, high = (.92*ticks[0], ticks[-1]*1.08) if not j else (1., ticks[-1]*1.12)
            actual, = ax.plot(years[observed], counts[observed, j], "-o", markersize=4, color="#211f1f",
                              label="Census", linewidth=1.7, zorder=5)
            handles.setdefault("Census", actual)
            for key, label, color, style, marker in series:
                model = (report["baselines"].get(key) or
                         report["models"].get(key, {}).get("forecasts", {}).get("sindy"))
                if model is None:
                    continue
                f = model["forecast"][str(horizon)]
                z = np.asarray([state[j] if state is not None else np.nan for state in f["prediction_z"]])
                path = np.exp(z * scale[j] + mean[j])
                target_years = np.asarray(f["target_years"])
                visible = (path >= low) & (path <= high)
                line, = ax.plot(target_years, np.where(visible, path, np.nan), linestyle=style, color=color, marker=marker,
                                markersize=3.2, linewidth=1.15, markerfacecolor="white", label=label)
                for mask, edge, direction in ((path > high, .95*high, "^"), (path < low, 1.07*low, "v")):
                    if mask.any():
                        ax.scatter(target_years[mask], np.full(mask.sum(), edge), marker=direction, facecolor=color,
                                   edgecolor="white", linewidth=.4, s=45, zorder=6)
                handles.setdefault(label, line)
            if not j:
                ax.set_title(f"{tr}–{tr + 7}", fontsize=11)
            if not i:
                ax.set_ylabel(f"{species} count")
            if j:
                ax.set_xlabel("Forecast target year")
            ax.set_yscale("log")
            ax.set_ylim(low, high)
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FixedFormatter([str(x) for x in ticks]))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xticks(years[observed][::2])
            ax.grid(axis="y", alpha=.22)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{horizon}-year forecasts initialized from recorded populations", y=.98, fontsize=14)
    fig.legend(handles=list(handles.values()), loc="upper center", ncols=3, frameon=False,
               fontsize=8, bbox_to_anchor=(.5, .927))
    fig.text(.5, .018, "Each point is a separate forecast. Solid triangles at the edges mark off-scale estimates.\n"
             "The earliest fold has too few training years after 1981 for a split fit.", ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0., .072, 1., .84))
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=RESULTS / "ecosystem_regimes")
    parser.add_argument("--source", type=Path, default=RESULTS / "ecosystem_study" / "source" /
                        "WolvesMoose_IsleRoyale_June2019.csv")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reports = load(args.study / "shared_state.json")["forecasts_and_profiles"]
    years, counts, _ = load_counts(args.source)
    summary = field_figure(plt, years[:-1], counts[:-1], reports[-1], args.study / "sindy_regime_fields.png")
    for horizon in (1, 3):
        forecast_figure(plt, years, counts, reports[:-1], horizon, args.study / f"regime_forecasts_{horizon}_year.png")
    (args.study / "sindy_field_interactions.json").write_text(
        json.dumps({"support_radius": SUPPORT_RADIUS, "regime_models": summary}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
