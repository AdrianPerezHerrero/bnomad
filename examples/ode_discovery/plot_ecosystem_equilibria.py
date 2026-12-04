"""Plot the archived Isle Royale vector fields fitted without a change point."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.spatial import Delaunay

from ecosystem_benchmark import load_counts
from ecosystem_lag_benchmark import SOURCE
from gp_reconstruction import VectorFieldGP
from plot_ecosystem_regimes import MOOSERATE, WOLFRATE, log_coordinates, predict_log, trajectory_support
from run_full_benchmark import RESULTS
from summarize_gap_length_study import load


SMOOTHERS = (("single", "Affine RTS"), ("bnomad_single", "BNOMAD / RTS"))
READOUTS = (("sindy", "SINDy"), ("weak", "Weak SINDy"), ("gp", "Vector-field GP"))
EQUILIBRIUM_STYLES = {
    "unstable focus": ("^", "#b5213c"),
    "stable focus": ("o", "#2359a4"),
    "saddle": ("D", "#614388"),
    "unstable node": ("v", "#b5213c"),
    "stable node": ("s", "#2359a4"),
    "nonhyperbolic": ("P", "#5e626a"),
}
SUPPORT = "#edf2f5"
FIELD = "#526777"
CENSUS = "#727a85"


def log_field(spec, method, mean, scale):
    if method == "gp":
        fitted = VectorFieldGP(*(np.asarray(spec[key]) for key in ("centres", "weights", "offset", "field_length")),
                               0., kernel=spec.get("kernel", "rbf"))

        def predict(points):
            return fitted.predict((points - mean) / scale) * scale

        return predict
    return lambda points: predict_log(points, spec, mean, scale)


def draw_panel(ax, card, method, record, log_census, bounds, coordinates,
               count_ticks=((400, 600, 1000, 1600, 2400), (2, 5, 10, 20, 50))):
    mean, scale = coordinates
    lower, upper = bounds
    hull = Delaunay(np.asarray(card["smoothed_state_z"]))
    predict = log_field(card["odes"][method], method, mean, scale)

    def supported(points):
        return (hull.find_simplex((points - mean) / scale) >= 0) & trajectory_support(points, card, mean, scale)

    x, y = np.meshgrid(*(np.linspace(lo, hi, 210) for lo, hi in zip(lower, upper)))
    grid = np.column_stack((x.ravel(), y.ravel()))
    keep = supported(grid).reshape(x.shape)
    ax.contourf(x, y, keep.astype(float), levels=[.5, 1.5], colors=[SUPPORT], zorder=0)

    x_arrows, y_arrows = np.meshgrid(*(np.linspace(lo, hi, n) for lo, hi, n in zip(lower, upper, (19, 19))))
    arrows = np.column_stack((x_arrows.ravel(), y_arrows.ravel()))
    arrows = arrows[supported(arrows)]
    rate = predict(arrows)
    span = upper - lower
    direction = .037 * rate / np.maximum(np.linalg.norm(rate / span, axis=1, keepdims=True), 1e-12)
    ax.quiver(*arrows.T, *direction.T, color=FIELD, alpha=.65, angles="xy", scale_units="xy", scale=1,
              pivot="mid", width=.0034, headwidth=3.9, zorder=2)

    ax.scatter(*log_census.T, s=9, facecolor="white", edgecolor=CENSUS, linewidth=.55, alpha=.75, zorder=2)
    velocities = predict(grid).reshape(*x.shape, 2)
    for species, color, line in ((0, MOOSERATE, "solid"), (1, WOLFRATE, "--")):
        field = np.ma.masked_where(~keep, velocities[..., species])
        if field.min() < 0 < field.max():
            ax.contour(x, y, field, levels=[0], colors=[color], linestyles=[line], linewidths=1.45, zorder=3)

    for root in record["equilibria"]:
        counts = np.asarray(root["counts_moose_wolves"])
        point = np.log(counts)
        if np.linalg.norm(predict(point[None, :])[0]) > 1e-8:
            raise ValueError(f"Archived equilibrium does not match the {method} field at {counts}")
        marker, color = EQUILIBRIUM_STYLES[root["stability"]]
        ax.scatter(*point, marker=marker, color=color, edgecolor="white", s=70, linewidth=1.15, zorder=5)
        if len(record["equilibria"]) == 1:
            ax.annotate(f"{counts[0]:,.0f} moose\n{counts[1]:.0f} wolves", point, xytext=(-16, 28),
                        textcoords="offset points", ha="right", va="center", fontsize=8.5, color="#263740",
                        bbox=dict(boxstyle="round,pad=.29", facecolor="white", edgecolor="none", alpha=.94),
                        arrowprops=dict(arrowstyle="-", linewidth=.75, color=FIELD, shrinkA=3, shrinkB=6), zorder=6)

    ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
    for axis, set_ticks, ticks in ((ax.xaxis, ax.set_xticks, count_ticks[0]),
                                   (ax.yaxis, ax.set_yticks, count_ticks[1])):
        set_ticks(np.log(ticks), [f"{tick:,}" for tick in ticks])
        axis.set_tick_params(length=3, labelsize=8.5, color="#adb7bf")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#adb7bf")


def plot(report, diagnostics, years, counts, destination):
    first, last = report["train_years"]
    log_census = np.log(counts[(years >= first) & (years <= last)])
    coordinates = log_coordinates(report)
    mean, scale = coordinates
    cards = [report["models"][name]["regimes"][0] for name, _ in SMOOTHERS]
    all_states = np.vstack((log_census, *(mean + scale * np.array(card["smoothed_state_z"]) for card in cards)))
    bounds = all_states.min(axis=0) - (.16, .16), all_states.max(axis=0) + (.10, .14)
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.083, right=.98, top=.817, bottom=.145, hspace=.30, wspace=.14)
    fig.text(.083, .958, "Isle Royale wolf-moose equilibria", fontsize=21, fontweight="bold", color="#20313d")
    fig.text(.084, .917, f"{first}-{last} census record · One dynamical regime per fit", fontsize=11, color=FIELD)
    found = set()
    for i, ((name, smoother), card) in enumerate(zip(SMOOTHERS, cards)):
        diagnosis, = diagnostics[name]
        if diagnosis["years"] != [first, last]:
            raise ValueError(f"Mismatched equilibrium archive for {name}")
        for j, (method, readout) in enumerate(READOUTS):
            ax = axes[i, j]
            ax.set_title(f"{smoother} + {readout}", loc="left", fontsize=11, fontweight="medium", pad=9)
            record = diagnosis["fields"][method]
            draw_panel(ax, card, method, record, log_census, bounds, coordinates)
            found.update(root["stability"] for root in record["equilibria"])
            if j == 0:
                ax.set_ylabel("Wolves", fontsize=10)
            if i == 1:
                ax.set_xlabel("Moose", fontsize=10)

    legend = [Line2D([], [], color=MOOSERATE, label="Zero moose growth", lw=1.6),
              Line2D([], [], color=WOLFRATE, label="Zero wolf growth", lw=1.6, ls="--"),
              Line2D([], [], ls="none", marker="o", markersize=4, markerfacecolor="white", markeredgecolor=CENSUS,
                     label="Annual census"), Patch(facecolor=SUPPORT, label="Field shown near smoothed data")]
    legend += [Line2D([], [], ls="none", marker=marker, markersize=7, markerfacecolor=color, markeredgecolor="white",
                      label=kind.capitalize()) for kind, (marker, color) in EQUILIBRIUM_STYLES.items() if kind in found]
    fig.legend(handles=legend, ncols=len(legend), loc="upper left", bbox_to_anchor=(.079, .889),
               frameon=False, fontsize=9, columnspacing=1.35)
    fig.text(.083, .061, "Both axes show counts on log scales. Arrows show the direction of change. "
             "Equilibrium markers sit where both species’ modeled growth rates are zero.", fontsize=9, color=FIELD)
    fig.savefig(destination.with_suffix(".png"), dpi=210)
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(destination.with_suffix(".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=RESULTS / "ecosystem_regimes" / "shared_state.json")
    parser.add_argument("--equilibria", type=Path, default=RESULTS / "ecosystem_lags" / "equilibria.json")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "ecosystem_lags")
    args = parser.parse_args()
    reports = load(args.study)["forecasts_and_profiles"]
    report = max(reports, key=lambda row: row["train_years"][-1])
    years, counts, _ = load_counts(args.source)
    args.out_dir.mkdir(exist_ok=True, parents=True)
    destination = args.out_dir / "single_regime_vector_fields"
    plot(report, load(args.equilibria), years, counts, destination)
    print(f"Saved {destination}.png and .pdf")


if __name__ == "__main__":
    main()
