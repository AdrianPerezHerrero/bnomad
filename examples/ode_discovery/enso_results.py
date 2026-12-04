"""Summarize the ENSO gap benchmark and replay the TAO coverage decline."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.io import netcdf_file
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from enso_benchmark import (CONDITIONS, FOLDS, HORIZONS, RESULTS, affine_smooth, brownian_smooth,
                            harmonics, read_records, state_and_season, temporal_labels, write_json)


METHODS = {
    "direct_gp": "Direct GP", "affine_gp": "Affine RTS + GP", "brownian_gp": "Brownian + GP",
    "sindy": "SINDy", "weak_sindy": "Weak SINDy", "affine_sindy": "Affine RTS + SINDy",
    "affine_weak_sindy": "Affine RTS + weak SINDy", "brownian_sindy": "Brownian + SINDy",
    "seasonal_ar": "Seasonal AR", "seasonal_recharge": "Seasonal recharge oscillator",
    "affine_only": "Affine only", "persistence": "Persistence",
    "affine_recharge": "Affine RTS + recharge oscillator", "affine_gp_visible": "Affine RTS + GP (visible labels)",
}
GAP_LABELS = {"affine_rts": "Affine RTS", "diagonal_rts": "Diagonal affine RTS",
              "brownian_rts": "Brownian RTS", "temporal_gp": "Temporal GP", "interpolation": "Linear interpolation"}
COLORS = dict(zip((*METHODS, *GAP_LABELS), (
    "#658439", "#075a8a", "#762e86", "#76797d", "#584555", "#8a1b4c", "#ad6d23",
    "#997a77", "#a34b33", "#20816e", "#292f34", "#848b8d",
    "#376b5f", "#376db3",
    "#075a8a", "#d98031", "#762e86", "#658439", "#858585",
)))
OUTAGE_START, OUTAGE_END = np.datetime64("2012-07"), np.datetime64("2014-11")
TAO_SITES = {147, 156, 165, 180, 190, 205, 220, 235, 250, 265}


def paired_groups(rows, metric):
    return np.stack([np.median(group, axis=0) for fold in sorted({row["fold"] for row in rows})
                     if (group := [result for row in rows if row["fold"] == fold and
                                   (result := metric(row)) is not None])])


def summary(rows):
    combined = {}
    grouped = {condition: [row for row in rows if row["condition"] == condition] for condition in CONDITIONS}
    grouped["masked"] = [row for row in rows if row["condition"] != "intact"]
    for condition, group in grouped.items():
        if not group:
            continue
        out = combined[condition] = {"cases": len(group), "gap_rmse": {}, "models": {}}
        if condition != "intact":
            for name in GAP_LABELS:
                errors = [row["gap_rmse_1e14_m3"][name] for row in group]
                per_fold = paired_groups(group, lambda row: row["gap_rmse_1e14_m3"][name])
                out["gap_rmse"][name] = {"median": float(np.median(errors)), "fold_medians": per_fold.tolist()}
            paired = np.array([[row["gap_rmse_1e14_m3"][other] - row["gap_rmse_1e14_m3"]["affine_rts"]
                                for other in GAP_LABELS if other != "affine_rts"] for row in group])
            out["affine_gap_wins"] = dict(zip((k for k in GAP_LABELS if k != "affine_rts"),
                                              (paired > 0).sum(axis=0).tolist()))
        for name in METHODS:
            models = [row["models"][name] for row in group]
            fields = [model["field"] for model in models if model["field"]]
            out["models"][name] = score = {"feedback": None, "forecast": {}}
            if fields:
                score["feedback"] = {
                    "both_median_signs": int(sum(f["median_heat_to_sst"] > 0 and f["median_sst_to_heat"] < 0 for f in fields)),
                    "fits_with_supported_states": len(fields),
                    "median_joint_sign_fraction": float(np.median([f["both_signs_fraction"] for f in fields])),
                    "median_heat_to_sst": float(np.median([f["median_heat_to_sst"] for f in fields])),
                    "median_sst_to_heat": float(np.median([f["median_sst_to_heat"] for f in fields])),
                    "median_supported_months": float(np.median([f["supported_months"] for f in fields])),
                    "median_seasonal_joint_sign_fraction": [float(np.median([f["seasonal_both_fraction"][str(q)]
                                                                            for f in fields if str(q) in f["seasonal_both_fraction"]]))
                                                          for q in range(4)],
                }
            for h in HORIZONS:
                h = str(h)
                metrics = [model["forecast"].get(h) for model in models]
                complete = [m for m in metrics if m and m["complete"] == m["n"]]
                entry = score["forecast"][h] = {"complete_cases": len(complete), "total_cases": len(group),
                                                "complete_forecasts": sum(m["complete"] for m in metrics if m),
                                                "total_forecasts": sum(m["n"] for m in metrics if m)}
                if complete:
                    def rmse(row):
                        trial = row["models"][name]["forecast"].get(h)
                        return trial["rmse"] if trial and trial["n"] == trial["complete"] else None

                    event_errors = paired_groups(group, rmse)
                    entry.update(median_rmse=np.median([m["rmse"] for m in complete], axis=0).tolist(),
                                 event_median_rmse=event_errors.tolist(),
                                 median_of_event_rmse=np.median(event_errors, axis=0).tolist(),
                                 heat_direction_fraction=float(sum(m["heat_direction_correct"] for m in complete) /
                                                               sum(m["n"] for m in complete)))
                    if h == "6":
                        entry["median_heat_extrema_month_error"] = np.median(
                            [m["heat_extrema_month_error"] for m in complete], axis=0).tolist()
        pairs = out["affine_gp_paired_6_month"] = {}
        for name in METHODS:
            if name == "affine_gp":
                continue

            def delta(row):
                a, b = (row["models"][label]["forecast"].get("6") for label in ("affine_gp", name))
                if a and b and a["complete"] == b["complete"] == a["n"]:
                    return np.asarray(b["rmse"]) - np.asarray(a["rmse"])

            paired = [d for row in group if (d := delta(row)) is not None]
            if paired:
                event_delta = paired_groups(group, delta)
                pairs[name] = {"cases": len(paired), "wins": (np.array(paired) > 0).sum(axis=0).tolist(),
                               "event_wins": (event_delta > 0).sum(axis=0).tolist(), "events": len(event_delta),
                               "median_improvement": np.median(paired, axis=0).tolist()}
    return combined


def read_coverage(data, dates):
    available = set()
    with (data / "tao_equator.csv").open(newline="", encoding="ascii") as stream:
        reader = csv.DictReader(stream)
        next(reader)  # ERDDAP units row
        for line in reader:
            lon = float(line["longitude"])
            if lon in TAO_SITES and float(line["QI_5006"]) in (1, 2, 3) and np.isfinite(float(line["ISO_6"])):
                available.add((line["time"][:10], lon))
    coverage = np.zeros(len(dates))
    index = {str(month): i for i, month in enumerate(dates)}
    for day, _ in available:
        coverage[index[day[:7]]] += 1
    days = ((dates + 1).astype("datetime64[D]") - dates.astype("datetime64[D]")).astype(int)
    return coverage / (days * len(TAO_SITES))


def satellite_proxy(data, dates, heat):
    with netcdf_file(data / "altimetry.nc", mmap=False) as archive:
        sat_dates = archive.variables["time"][:].astype("int64").astype("datetime64[s]").astype("datetime64[M]")
        lat, sla = archive.variables["latitude"][:], archive.variables["sla"][:]
        weight = np.cos(np.deg2rad(lat))[None, :, None]
        daily_mean = np.nansum(sla * weight, axis=(1, 2)) / np.sum(np.isfinite(sla) * weight, axis=(1, 2))
    sla_index = np.full(len(dates), np.nan)
    for month in np.unique(sat_dates):
        sla_index[dates == month] = np.mean(daily_mean[sat_dates == month])
    ticks = np.arange(len(dates))
    X = np.column_stack((np.ones(len(ticks)), sla_index, harmonics(ticks)))
    # Calibration affects the proxy's units only. The proxy is never passed to a reconstruction.
    usable = np.isfinite(sla_index)
    calibration = usable & (dates >= np.datetime64("2015-01"))
    coef = np.linalg.lstsq(X[calibration], heat[calibration], rcond=None)[0]
    return X @ coef, usable, calibration, coef


def outage(data, target, dates, records):
    path = (dates >= np.datetime64("2006-01")) & (dates < np.datetime64("2017-01"))
    window = (dates >= OUTAGE_START) & (dates < OUTAGE_END)
    coverage = read_coverage(data, dates)
    h = records[:, 1]
    proxy, usable, calibration, beta = satellite_proxy(data, dates, h)
    result = {"window": [str(OUTAGE_START), str(OUTAGE_END - 1)], "sites": sorted(TAO_SITES),
              "coverage_pre_2006_2011": float(np.mean(coverage[(dates >= np.datetime64("2006-01")) &
                                                               (dates < np.datetime64("2012-01"))])),
              "coverage_mean_in_window": float(np.mean(coverage[window])),
              "coverage_min_in_window": float(np.min(coverage[window])),
              "altimetry_proxy_calibration": [str(dates[calibration][0]), str(dates[calibration][-1])],
              "altimetry_coefficients_intercept_sla_sin_cos": beta.tolist(),
              "altimetry_proxy_calibration_correlation": float(np.corrcoef(proxy[calibration], h[calibration])[0, 1]),
              "altimetry_proxy_vs_godas_window": float(np.corrcoef(proxy[window], h[window])[0, 1]),
              "mask_replays": {}, "source_sha256": {name: sha256((data / name).read_bytes()).hexdigest()
                                                     for name in ("altimetry.nc", "tao_equator.csv")}}
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.8), sharex=True, layout="constrained")
    colours = ["#dcecf5", "#e6dbf5"]
    axes[0].plot(dates[path], 100*coverage[path], color="#393e53", lw=1.35)
    axes[0].axhline(60., color="#666666", linestyle="--", lw=.8)
    axes[0].set(ylabel="Valid site-days (%)", title="Daily thermocline observations at 10 equatorial TAO sites", ylim=(0, 106))
    for ax in axes:
        ax.axvspan(OUTAGE_START, OUTAGE_END, color="#eaedf0", zorder=0)
    for ax, colour, (name, hide) in zip(axes[1:], colours, (("full_window", window),
                                                              ("coverage_below_60_percent", window & (coverage < .6)))):
        seen = np.ones_like(records, dtype=bool)
        seen[hide, 1] = False
        # Retrospective interpolation uses both flanks and a continuously visible SST record.
        endpoints = dates < np.datetime64("2017-01")
        visible = seen[endpoints]
        x = records[endpoints]
        center = np.array([x[visible[:, j], j].mean() for j in range(2)])
        scale = np.array([x[visible[:, j], j].std() for j in range(2)])
        x = np.where(visible, (x - center)/scale, np.nan)
        t = np.arange(len(x))
        keep = visible[:, 1]
        reconstructed = {"affine_rts": affine_smooth(x, visible)[0][:, 1],
                         "diagonal_rts": affine_smooth(x, visible, structure="diagonal")[0][:, 1],
                         "brownian_rts": brownian_smooth(x, visible)[0][:, 1],
                         "temporal_gp": temporal_labels(x, visible, 4.)[0][:, 1],
                         "interpolation": np.interp(t, t[keep], x[keep, 1])}
        scores = {}
        for method, predicted in reconstructed.items():
            full = np.full(len(dates), np.nan)
            full[endpoints] = predicted*scale[1] + center[1]
            common = hide & usable
            scores[method] = {"rmse_vs_godas_1e14_m3": float(np.sqrt(np.mean((full[hide]-h[hide])**2))),
                              "rmse_vs_proxy_1e14_m3": float(np.sqrt(np.mean((full[common]-proxy[common])**2))),
                              "corr_with_proxy": float(np.corrcoef(full[common], proxy[common])[0, 1]),
                              "reconstruction": full[path].tolist()}
            if method in ("affine_rts", "diagonal_rts", "brownian_rts"):
                ax.plot(dates[path], full[path], label=GAP_LABELS[method], color=COLORS[method], lw=1.5, alpha=.92)
        result["mask_replays"][name] = {"n_masked": int(hide.sum()), "n_compared_to_proxy": int((hide & usable).sum()),
                                        "dates_masked": [str(date) for date in dates[hide]], "methods": scores}
        ax.plot(dates[path], h[path], color="#10151a", lw=1.4, linestyle="--", label="NOAA GODAS reference", alpha=.9)
        ax.plot(dates[path], proxy[path], color="#188467", lw=1.2, linestyle=":", label="Satellite sea-level proxy")
        for month in dates[hide]:
            ax.axvspan(month, month + 1, color=colour, alpha=.8, zorder=0)
        title = "Full-window replay" if name == "full_window" else "Mask applied in months below 60% TAO data return"
        ax.set(ylabel="WWV anomaly (10¹⁴ m³)", title=f"{title} · {hide.sum()} masked months")
        ax.grid(alpha=.18)
    axes[1].legend(loc="upper left", ncols=3, frameon=False, fontsize=8)
    axes[-1].set_xlim(np.datetime64("2010-01"), np.datetime64("2017-01"))
    fig.savefig(target / "tao_outage.png", dpi=160)
    plt.close(fig)
    result["figure_dates"] = dates[path].astype(str).tolist()
    result["figure_coverage"] = coverage[path].tolist()
    result["figure_heat_godas"] = h[path].tolist()
    result["figure_heat_altimetry_proxy"] = proxy[path].tolist()
    write_json(target / "outage.json", result)
    return result


def figures(target, scores, rows, dates, records):
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.4), layout="constrained")
    labels = ("short", "medium", "long")
    for method, label in GAP_LABELS.items():
        ax[0].plot(labels, [scores[k]["gap_rmse"][method]["median"] for k in labels], marker="o",
                   color=COLORS[method], label=label)
    ax[0].set(title="Reconstructing withheld warm-water volume", ylabel="Median RMSE (10¹⁴ m³)")
    ax[0].legend(loc="upper left", fontsize=8, frameon=False)
    ordered = sorted(METHODS, key=lambda k: scores["masked"]["models"][k]["forecast"]["6"]["median_of_event_rmse"][0])
    for index, name in enumerate(ordered[::-1]):
        model = scores["masked"]["models"][name]
        forecast = model["forecast"]["6"]
        ax[1].barh(index, forecast["median_of_event_rmse"][0], color=COLORS[name], alpha=.86)
        if model["feedback"]:
            ax[2].barh(index, model["feedback"]["median_joint_sign_fraction"], color=COLORS[name], alpha=.86)
        else:
            ax[2].text(.015, index, "N/A", va="center", color="#585e62", fontsize=8)
    ax[1].set(title="Six-month surface-temperature forecast", xlabel="Event-median RMSE (°C)",
              yticks=np.arange(len(ordered)), yticklabels=[METHODS[n] for n in ordered[::-1]])
    ax[2].set(title="Recovery of both feedback directions", xlabel="Median fraction of supported test months",
              xlim=(0, 1.), yticks=np.arange(len(ordered)), yticklabels=[])
    for i, axis in enumerate(ax):
        axis.grid(axis="y" if not i else "x", alpha=.22)
        axis.set_axisbelow(True)
    fig.savefig(target / "enso_benchmark.png", dpi=170)
    plt.close(fig)

    selected = (1997, 2020)
    models = ("direct_gp", "affine_gp", "affine_recharge")
    field_fig, field_axes = plt.subplots(2, 6, figsize=(19, 7), sharex=True, sharey=True, layout="constrained")
    forecast_fig, forecast_axes = plt.subplots(2, 2, figsize=(13, 6.2), sharex="row", layout="constrained")
    for field_row, forecast_row, fold in zip(field_axes, forecast_axes, selected):
        case = next(row for row in rows if row["fold"] == fold and row["condition"] == "medium" and row["seed"] == 0)
        visual = json.loads((target / "cases" / f"figure_{fold}_medium.json").read_text(encoding="utf-8"))
        held = (dates >= np.datetime64(case["test"][0])) & (dates <= np.datetime64(case["test"][1]))
        field_data = visual["fields"]
        training = np.asarray(field_data["training_states"])
        points = np.asarray(field_data["points"])
        in_training = dates <= np.datetime64(case["train"][-1])
        complete = in_training.copy()
        for start, end in case["gaps_h"]:
            complete &= (dates < np.datetime64(start)) | (dates > np.datetime64(end))
        center = np.array([records[in_training, 0].mean(), training[:, 1].mean()])
        scale = np.array([records[in_training, 0].std(), training[:, 1].std()])
        reference = state_and_season((training-center)/scale, np.flatnonzero(complete))
        reference[:, 2:] *= .5
        for i, (axis, (season, method)) in enumerate(zip(field_row, ((s, m) for s in ("3", "12") for m in models))):
            vx, vy = np.asarray(field_data[method][season]).T
            shape = (19, 19)
            gx, gy = (coord.reshape(shape) for coord in points.T)
            query = state_and_season((points-center)/scale, np.full(len(points), int(season)-1))
            query[:, 2:] *= .5
            nearest = cdist(query, reference).min(axis=1).reshape(shape)
            axis.contourf(gx, gy, nearest, levels=[0, .85], colors=["#e8eff2"], zorder=0)
            mag = np.hypot(vx / .8, vy / 1.5)
            axis.quiver(*points.T, vx/np.maximum(mag, 1e-7), vy/np.maximum(mag, 1e-7),
                        angles="xy", scale_units="xy", scale=7., color="#3d6076", alpha=.75, width=.003)
            for vector, color in ((vx, "#ae6565"), (vy, "#269178")):
                if vector.min() < 0 < vector.max():
                    axis.contour(gx, gy, vector.reshape(shape), levels=[0], colors=[color], linewidths=.9)
            axis.plot(*records[held].T, color="#211b1b", lw=1.35, zorder=3)
            month = dates[held].astype(int) % 12 + 1
            axis.scatter(*records[held][month == int(season)].T, marker="o", color="#f18946", edgecolor="white", s=38, zorder=4)
            axis.scatter(*records[held][0], marker="s", color="#10151a", edgecolor="white", s=29, zorder=4)
            axis.set_title(f"{'March' if i < 3 else 'December'} · {METHODS[method]}", fontsize=9)
            axis.set(xlim=(-2.5, 3.), ylim=(-5., 3.7))
            if i == 0:
                axis.set_ylabel(f"{fold} event window\nWWV (10¹⁴ m³)")
            if fold == selected[-1]:
                axis.set_xlabel("Niño 3.4 (°C)")
        for j, axis in enumerate(forecast_row):
            axis.plot(dates[held], records[held, j], color="#202125", label="Observed index", lw=2.)
            for method in (*models, "affine_only"):
                chart = visual["forecasts"][method]
                axis.plot(dates[chart["targets"]], np.array(chart["predictions"], dtype=float)[:, j],
                          color=COLORS[method], label=METHODS[method], linewidth=1.5)
            axis.axhline(0, color="#9b9b9b", linestyle="--", linewidth=.8)
            axis.set(ylabel=("Niño 3.4 (°C)", "WWV (10¹⁴ m³)")[j], title=f"{fold} event window")
            axis.grid(alpha=.18)
    field_fig.suptitle("Held-out ENSO trajectories on seasonal fields fitted with medium subsurface gaps", fontsize=15)
    field_fig.legend(handles=[Line2D([0], [0], color="#211b1b", label="Monthly observed trajectory"),
                             Line2D([0], [0], color="#211b1b", marker="s", lw=0, label="First month"),
                             Line2D([0], [0], color="#f18946", marker="o", lw=0, label="Field month"),
                             Line2D([0], [0], color="#ae6565", label="Zero SST tendency"),
                             Line2D([0], [0], color="#269178", label="Zero WWV tendency"),
                             Patch(facecolor="#e8eff2", label="Training support")],
                     loc="outside lower center", ncols=6, frameon=False)
    forecast_fig.suptitle("Rolling six-month forecasts from observed issue-month states", fontsize=14)
    forecast_axes[0, 0].legend(fontsize=8, frameon=False, ncols=2)
    field_fig.savefig(target / "seasonal_fields.png", dpi=165)
    forecast_fig.savefig(target / "event_forecasts.png", dpi=165)
    plt.close(field_fig)
    plt.close(forecast_fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "enso_study")
    args = parser.parse_args()
    directory = args.output / "data"
    dates, records = read_records(directory)
    raw = json.loads((args.output / "results.json").read_text(encoding="utf-8"))
    rows = raw["cases"]
    with threadpool_limits(1):
        primary = summary(rows)
        write_json(args.output / "summary.json", primary)
        outage(directory, args.output, dates, records)
        if {row["fold"] for row in rows} == set(FOLDS):
            figures(args.output, primary, rows, dates, records)


if __name__ == "__main__":
    main()
