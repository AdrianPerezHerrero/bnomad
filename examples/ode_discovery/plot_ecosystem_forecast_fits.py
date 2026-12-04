"""Recover and plot the lowest-error affine GP and ODE fits in the first Isle Royale benchmark."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from threadpoolctl import threadpool_limits

from ecosystem_benchmark import CONDITIONS, HORIZONS, METHODS, SUBSTEPS, affine_rts, annual_validation, fit_field_gp, load_counts
from ecosystem_lag_benchmark import SOURCE
from gp_reconstruction import rollout
from plot_ecosystem_equilibria import CENSUS, EQUILIBRIUM_STYLES, FIELD, draw_panel
from plot_ecosystem_regimes import MOOSERATE, WOLFRATE
from run_full_benchmark import RESULTS, configure_imports
from summarize_ecosystem_benchmark import forecast
from summarize_ecosystem_lags import characterize_ode
from summarize_gap_length_study import load


MAP_BASELINES = {"persistence", "independent_ar", "cross_species_ar", "winter_ar"}
LABELS = {"affine_weak": "Affine RTS + weak SINDy", "affine_gp": "Affine RTS + GP"}
FORECAST_STYLES = {1: ("--", "s", "#ad6b29"), 3: ("-", "D", "#2359a4")}


def best_case(cases, methods):
    ranked = []
    for path, bundle in cases:
        for condition in CONDITIONS[1:]:
            row = bundle["conditions"][condition]
            for method in methods:
                error = forecast(row, method, 3).get("rmse_training_sd")
                if error is not None:
                    ranked.append((error, path, condition, method, bundle["seed"], row))
    _, path, condition, method, seed, row = min(ranked, key=lambda candidate: candidate[:4])
    return path, condition, method, seed, row


def recover_fit(case, years, counts):
    from run import Coordinates
    from weak_baseline import SparsePolynomial

    path, condition, method, _, row = case
    if method not in LABELS:
        raise ValueError(f"Unsupported field type in the selected original fit: {method}")
    with np.load(path.with_name("masks.npz")) as archive:
        masks = archive["masks"]
    mask = masks[CONDITIONS.index(condition)]
    n = len(mask)
    logged = np.log(counts)
    coords = Coordinates.fit(logged[:n][masks.all(axis=0)])
    encoded = coords.encode(logged)
    A, smoothed = affine_rts(encoded[:n], mask, np.full(2, .20))
    np.testing.assert_allclose(A, row["affine_transition"], rtol=1e-10, atol=1e-10)
    archived = row["methods"][method]
    kind = method.removeprefix("affine_")
    if kind == "gp":
        val_stop = int(np.searchsorted(years, row["test_years"][0]))
        grid, valid_ticks, validation = annual_validation(encoded[n:val_stop])
        model, width, score = fit_field_gp(smoothed, np.ones_like(mask), np.full(2, .05),
                                           validation, grid, valid_ticks)
        np.testing.assert_allclose([width, score], [archived["temporal_length_years"], archived["validation_mse"]],
                                   rtol=1e-10, atol=1e-10)
        spec = {"centres": model.centres, "weights": model.weights, "offset": model.offset, "field_length": model.length}
    else:
        spec = archived
        model = SparsePolynomial(np.asarray(spec["powers"]), np.asarray(spec["coefficients"]))

    for h in HORIZONS:
        saved = forecast(row, method, h)
        starts = np.searchsorted(years, saved["target_years"]) - h
        time = np.arange(h * SUBSTEPS + 1) / SUBSTEPS
        ends = np.array([rollout(model.predict, encoded[i], time)[-1] for i in starts])
        np.testing.assert_allclose(coords.decode(ends), saved["prediction_log"], rtol=1e-10, atol=1e-10)

    card = {"smoothed_state_z": smoothed, "odes": {kind: spec}}
    coordinates = coords.mean, coords.scale
    equilibria = characterize_ode(spec, kind, smoothed, coordinates)
    return case, card, coordinates, equilibria, logged[:n][mask]


def plot_forecast(ax, row, method, species):
    years = np.arange(row["test_years"][0], row["test_years"][1] + 1)
    actual = np.asarray(row["test_counts"])[:, species]
    ax.plot(years, actual, "-o", color="#28343d", lw=1.65, markersize=5, zorder=4)
    for h in HORIZONS:
        data = forecast(row, method, h)
        predicted = np.exp(np.asarray(data["prediction_log"])[:, species])
        line, marker, color = FORECAST_STYLES[h]
        ax.plot(data["target_years"], predicted, color=color, linestyle=line, marker=marker,
                lw=1.4, markersize=4, markeredgecolor="white", markeredgewidth=.5)
    ax.set_title(f"{('Moose', 'Wolf')[species]} forecasts", loc="left", fontsize=11, pad=9)
    ax.set_xticks(years[::2])
    ax.set_xlabel("Target year", fontsize=9)
    ax.set_ylabel("Population count", fontsize=9)
    ax.tick_params(labelsize=8.5, length=3, color="#adb7bf")
    ax.grid(axis="y", color="#dce3e8", linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#adb7bf")


def plot(rows, destination):
    states = np.vstack([physical for _, _, _, _, physical in rows])
    bounds = states.min(axis=0) - .10, states.max(axis=0) + .10
    fig, axes = plt.subplots(len(rows), 3, figsize=(13.9, 8.8), squeeze=False,
                             gridspec_kw={"width_ratios": (1.16, 1, 1)})
    fig.subplots_adjust(left=.079, right=.979, top=.794, bottom=.118, hspace=.54, wspace=.32)
    fig.text(.079, .955, "Isle Royale forecasts from the original benchmark", fontsize=20,
             fontweight="bold", color="#20313d")
    spans = [tuple(case[-1][key] for key in ("train_years", "validation_years", "test_years")) for case, *_ in rows]
    shared = all(span == spans[0] for span in spans)
    subtitle = "Lowest three-year forecast errors in the masked log-count cases"
    if shared:
        subtitle = "   ·   ".join(f"{stage} {lo}–{hi}" for stage, (lo, hi) in zip(("Train", "Validate", "Forecast"), spans[0]))
    fig.text(.080, .919, subtitle, fontsize=11, color=FIELD)
    found = set()
    for (case, card, coords, equilibrium, census), fields in zip(rows, axes):
        _, _, method, seed, row = case
        field, moose, wolves = fields
        name = LABELS[method]
        n_gaps = row["gap_count"]
        errors = [forecast(row, method, h)["rmse_training_sd"] for h in HORIZONS]
        period = "" if shared else f" · {row['test_years'][0]}–{row['test_years'][1]}"
        field.set_title(f"{name} · seed {seed}{period}", loc="left", fontsize=11, fontweight="medium", pad=25)
        field.text(0, 1.022, f"{n_gaps} training gaps · RMSE {errors[0]:.3f} / {errors[1]:.3f} (1 / 3 yr)",
                   fontsize=8.5, transform=field.transAxes, color=FIELD)
        draw_panel(field, card, method.removeprefix("affine_"), equilibrium, census, bounds, coords,
                   count_ticks=((600, 1000, 1600, 2400), (12, 20, 30, 50)))
        field.set(xlabel="Moose", ylabel="Wolves")
        found.update(r["stability"] for r in equilibrium["equilibria"])
        for species, ax in enumerate((moose, wolves)):
            plot_forecast(ax, row, method, species)
    for column in (1, 2):
        limits = np.array([ax.get_ylim() for ax in axes[:, column]])
        for ax in axes[:, column]:
            ax.set_ylim(limits[:, 0].min(), limits[:, 1].max())

    legend = [Line2D([], [], color=MOOSERATE, label="Zero moose growth", lw=1.5),
              Line2D([], [], color=WOLFRATE, label="Zero wolf growth", lw=1.5, ls="--"),
              Line2D([], [], color=CENSUS, marker="o", markerfacecolor="white", linestyle="none",
                     markersize=4, label="Retained training census"),
              Line2D([], [], color="#28343d", marker="o", markersize=4, label="Held-out census")]
    legend += [Line2D([], [], linestyle=line, marker=marker, color=color, markersize=4, label=f"{h}-year forecast")
               for h, (line, marker, color) in FORECAST_STYLES.items()]
    legend += [Line2D([], [], linestyle="none", marker=marker, color=color, markersize=6, label=kind.capitalize())
               for kind, (marker, color) in EQUILIBRIUM_STYLES.items() if kind in found]
    fig.legend(handles=legend, ncols=4, loc="upper left", bbox_to_anchor=(.073, .900), frameon=False,
               fontsize=9, columnspacing=1.5)
    fig.text(.079, .035, "Fields use log axes and are shown near the smoothed training data. "
             "Forecasts restart at a recorded census for each target and horizon. RMSE uses training log-count SD units.",
             fontsize=8.7, color=FIELD)
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=RESULTS / "ecosystem_study")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--vendor", type=Path, default=RESULTS / "expanded_benchmark" / "vendor")
    args = parser.parse_args()
    configure_imports(args.vendor)
    paths = sorted((args.study / "cases" / "log").glob("*/*/metrics.json"))
    if not paths:
        parser.error(f"No archived log-coordinate cases in {args.study}")
    cases = [(p, load(p)) for p in paths]
    best_ode = best_case(cases, tuple(method for method in METHODS if method not in MAP_BASELINES))
    best_gp = best_case(cases, ("affine_gp",))
    selections = [best_ode] if best_gp == best_ode else [best_ode, best_gp]
    years, counts, _ = load_counts(args.source)
    with threadpool_limits(limits=1):
        recovered = [recover_fit(case, years, counts) for case in selections]
    destination = args.study / "original_benchmark_low_error_fields.png"
    plot(recovered, destination)
    print(f"Verified forecasts against both archived horizons and saved {destination}")
    for (_, condition, method, seed, row), _, _, equilibrium, _ in recovered:
        roots = [(point["stability"], point["counts_moose_wolves"]) for point in equilibrium["equilibria"]]
        print(f"{method}, seed {seed}, {condition}, test {row['test_years']}: {roots}")


if __name__ == "__main__":
    main()
