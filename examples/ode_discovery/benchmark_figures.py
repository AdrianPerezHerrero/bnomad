"""Plot the five matched readouts on Van der Pol and measured pendulum trials."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from gp_reconstruction import rollout
from plots import missing_spans, plt
from run import Coordinates, load_array, nrmse
from weak_baseline import SparsePolynomial


METHODS = {
    "direct_temporal_gp": ("Direct temporal\nGP + field GP", "#a65326"),
    "cluster-clock": ("Cluster clock\n+ field GP", "#66758b"),
    "physical-clock": ("Physical clock\n+ field GP", "#1b5b9a"),
    "weak_sparse": ("Weak-form\nsparse", "#7958a3"),
    "bnomad_weak_sparse": ("Physical clock\n+ weak form", "#12795f"),
}
ASSIGNMENTS = ("inferred", "known")
LENGTH_IDS = (1, 4)
LENGTH_NAMES = ("0.236 m pendulum", "0.518 m pendulum")
VDP_NAMES = ("Oscillator 1", "Oscillator 2")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def trials(root):
    return sorted(root.glob("seed_*"), key=lambda path: int(path.name.split("_")[-1]))


def mean_error(rows, method, key):
    errors = [row[method].get(key) for row in rows]
    return mean(errors) if all(value is not None for value in errors) else np.nan


def vdp_scores(source, weak):
    scores = {arm: {method: [] for method in METHODS} for arm in ASSIGNMENTS}
    for trial in trials(weak):
        gp_metrics = read_json(source / trial.name / "reconstruction.json")
        sparse_metrics = read_json(trial / "metrics.json")
        for arm, key in (("inferred", "inferred"), ("known", "oracle")):
            for method in METHODS:
                if method in ("weak_sparse", "bnomad_weak_sparse"):
                    rows = sparse_metrics[key].values()
                    field_metric = "in_support_nrmse"
                else:
                    rows = gp_metrics[key]["processes"].values()
                    field_metric = "drift_in_support_nrmse"
                scores[arm][method].append((mean_error(rows, method, field_metric),
                                            mean_error(rows, method, "rollout_nrmse")))
    return scores


def real_scores(source):
    scores = {arm: {method: [] for method in METHODS} for arm in ASSIGNMENTS}
    for trial in trials(source):
        data = read_json(trial / "metrics.json")["reconstruction"]
        for arm in ASSIGNMENTS:
            rows = data[arm]["processes"].values()
            for method in METHODS:
                scores[arm][method].append((mean_error(rows, method, "test_rollout_nrmse"),))
    return scores


def error_figure(path, title, scores, metrics):
    figure, axes = plt.subplots(len(metrics), len(ASSIGNMENTS), squeeze=False, sharex="row", sharey=True,
                               figsize=(11.8, 3.25 * len(metrics) + 1.25), layout="constrained")
    for column, arm in enumerate(ASSIGNMENTS):
        axes[0, column].set_title(arm.capitalize() + " assignments", loc="left", fontweight="medium")
        for row, metric in enumerate(metrics):
            axis = axes[row, column]
            for i, (method, (_, color)) in enumerate(METHODS.items()):
                values = np.asarray(scores[arm][method])[:, row] * 100
                valid = np.isfinite(values)
                offsets = np.linspace(-0.13, 0.13, len(values))
                axis.scatter(values[valid], i + offsets[valid], color=color, alpha=0.40, s=26, zorder=2)
                if valid.any():
                    middle = median(values[valid])
                    axis.scatter(middle, i, marker="D", color=color, s=42, edgecolor="white", linewidth=0.7, zorder=3)
                    axis.annotate(f"{middle:.1f}%", (middle, i), xytext=(9, 0), textcoords="offset points",
                                  va="center", fontsize=9, color=color, zorder=4,
                                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.87, "pad": 1})
                if not valid.all():
                    axis.text(0.98, i, f"{valid.sum()}/{len(values)} scored", va="center", ha="right",
                              transform=axis.get_yaxis_transform(), fontsize=8)
            axis.set(yticks=range(len(METHODS)), ylim=(len(METHODS) - 0.5, -0.5), xlabel=metric)
            axis.set_yticklabels([label.replace("\n", " ") for label, _ in METHODS.values()], fontsize=9)
            if column:
                axis.tick_params(axis="y", labelleft=False)
            axis.grid(axis="x", color="#e1e5e9")
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.tick_params(axis="y", length=0)
            upper = max(np.nanmax(np.asarray(scores[group][method])[:, row]) * 100
                        for group in ASSIGNMENTS for method in METHODS)
            axis.set_xlim(0, upper * 1.20)
    legend = [Line2D([], [], marker="o", linestyle="none", color="0.6", label="One seed, averaged over both processes"),
              Line2D([], [], marker="D", linestyle="none", color="0.2", label="Median across seeds")]
    loc = "outside lower center"
    figure.legend(handles=legend, loc=loc, ncol=2, frameon=False, fontsize=9)
    figure.suptitle(title, fontweight="medium")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def load_vdp_rollouts(source, weak, seed, arm):
    key = "oracle" if arm == "known" else arm
    trial = source / f"seed_{seed}"
    weak_trial = weak / f"seed_{seed}"
    coords = Coordinates.fit(load_array(trial / "observed.npz")["train"])
    sparse_metrics = read_json(weak_trial / "metrics.json")[key]
    gp_metrics = read_json(trial / "reconstruction.json")[key]["processes"]
    rows = []
    for process in (0, 1):
        archive = load_array(trial / key / f"process_{process}_predictions.npz")
        duration = len(archive["physical-clock_rollout"])
        times, truth = archive["time"][:duration], archive["states"][:duration]
        sparse_paths = {}
        for method in ("weak_sparse", "bnomad_weak_sparse"):
            terms = load_array(weak_trial / f"{key}_process_{process}_{method}.npz")
            model = SparsePolynomial(terms["powers"], terms["coefficients"])
            standardize = lambda state: model.predict(coords.decode(state)) / coords.scale
            path = coords.decode(rollout(standardize, coords.encode(truth[0]), times))
            np.testing.assert_allclose(nrmse(path, truth), sparse_metrics[str(process)][method]["rollout_nrmse"],
                                       rtol=1e-9, atol=1e-9)
            sparse_paths[method] = path
        paths = {method: sparse_paths[method] if method in sparse_paths else archive[method + "_rollout"]
                 for method in METHODS}
        scores = {method: (sparse_metrics[str(process)][method] if method in sparse_paths else
                           gp_metrics[str(process)][method])["rollout_nrmse"] for method in METHODS}
        rows.append((truth, paths, scores))
    return rows


def load_real_rollouts(source, seed, arm):
    trial = source / f"seed_{seed}"
    metrics = read_json(trial / "metrics.json")["reconstruction"][arm]["processes"]
    rows = []
    for i, length in enumerate(LENGTH_IDS):
        archive = load_array(trial / arm / f"length_{length}_predictions.npz")
        paths = {method: archive[method + "_rollout"] for method in METHODS}
        truth = archive["measured"][:len(paths["physical-clock"])]
        scores = {method: metrics[str(i)][method]["test_rollout_nrmse"] for method in METHODS}
        rows.append((truth, paths, scores))
    return rows


def rollout_figure(path, title, rows, names, units, reference):
    figure, axes = plt.subplots(2, len(METHODS), figsize=(14, 6.4), sharex="row", sharey="row",
                               layout="constrained")
    for i, (axis_row, (truth, paths, scores)) in enumerate(zip(axes, rows)):
        for j, (axis, (method, (label, color))) in enumerate(zip(axis_row, METHODS.items())):
            estimate = paths[method]
            axis.plot(*truth.T, color="#676d75", linewidth=1.35, linestyle="--")
            axis.plot(*estimate.T, color=color, linewidth=1.7)
            axis.scatter(*truth[0], color="#20252b", s=13, zorder=3)
            axis.text(0.04, 0.04, f"NRMSE {100 * scores[method]:.1f}%", transform=axis.transAxes, fontsize=8,
                      color=color, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 2})
            if i == 0:
                axis.set_title(label, fontsize=10, color=color)
            if j == 0:
                axis.set_ylabel(names[i] + "\n" + units[1])
            axis.set_xlabel(units[0])
            axis.tick_params(labelbottom=True, labelsize=8)
            axis.grid(alpha=0.17)
    handles = [Line2D([], [], color="#676d75", linestyle="--", label=reference),
               Line2D([], [], color="#20252b", marker="o", linestyle="none", markersize=4, label="Initial state")]
    figure.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    figure.suptitle(title, fontweight="medium")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def pendulum_time_figure(path, title, rows, times):
    figure, axes = plt.subplots(2, len(METHODS), figsize=(14, 5.1), sharex=True, sharey="row",
                               layout="constrained")
    for i, (axis_row, (truth, paths, scores)) in enumerate(zip(axes, rows)):
        window = times[:len(truth)]
        for j, (axis, (method, (label, color))) in enumerate(zip(axis_row, METHODS.items())):
            axis.plot(window, truth[:, 0], color="#676d75", linewidth=1.4, linestyle="--")
            axis.plot(window, paths[method][:, 0], color=color, linewidth=1.7)
            axis.text(0.03, 0.04, f"State NRMSE {100 * scores[method]:.1f}%", transform=axis.transAxes,
                      fontsize=8, color=color, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2})
            axis.set(xlim=(window[0], window[-1]), xticks=(0., 0.5, 1., 1.5, 2.))
            axis.tick_params(labelsize=8)
            if i == 0:
                axis.set_title(label, fontsize=10, color=color)
            if j == 0:
                axis.set_ylabel(LENGTH_NAMES[i] + "\nAngle (rad)")
            if i == 1:
                axis.set_xlabel("Time (s)")
            axis.grid(alpha=0.17)
    handle = Line2D([], [], color="#676d75", linestyle="--", label="Held-out sensor angle")
    figure.legend(handles=[handle], loc="outside lower center", frameon=False, fontsize=9)
    figure.suptitle(title, fontweight="medium")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def measured_observation_figure(path, source, seed):
    trial = source / f"seed_{seed}"
    observations = load_array(trial / "observed.npz")
    labels = load_array(trial / "assignments.npz")["known_test"]
    visible = observations["visible_test"]
    times = observations["time"]
    figure, axes = plt.subplots(2, 2, figsize=(12, 6.2), sharex=True, layout="constrained")
    for i, length in enumerate(LENGTH_IDS):
        curves = load_array(trial / "known" / f"length_{length}_predictions.npz")
        for j, axis in enumerate(axes[i]):
            for start, stop in missing_spans(visible, times):
                axis.axvspan(start, stop, color="#e1e6ed", linewidth=0)
            axis.plot(times, curves["measured"][:, j], color="#2c323a", alpha=0.75, linewidth=0.9)
            for clock in ("cluster-clock", "physical-clock"):
                estimate = curves[clock + "_smoothed"][:, j]
                axis.plot(times, np.where(visible, np.nan, estimate), color=METHODS[clock][1], linewidth=1.4)
            axis.scatter(times[visible][labels == i], observations["test"][labels == i, j],
                         color="#2c323a", facecolors="white", linewidths=0.55, s=11, zorder=3)
            axis.set(ylabel=("Angle (rad)", "Angular velocity (rad/s)")[j], xlim=(times[0], times[-1]))
            if i == 0:
                axis.set_title(("Angle", "Angular velocity")[j])
            if i == 1:
                axis.set_xlabel("Recorded elapsed time (s)")
            axis.text(0.02, 0.95, LENGTH_NAMES[i], transform=axis.transAxes, va="top", fontsize=9,
                      bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 2})
            axis.grid(alpha=0.15)
    handles = [Line2D([], [], color="#2c323a", label="Complete measured reference"),
               Line2D([], [], color="#2c323a", marker="o", markerfacecolor="white", linestyle="none", markersize=4,
                      label="Visible test measurement"),
               Patch(facecolor="#e1e6ed", label="Both pendulums unobserved"),
               Line2D([], [], color=METHODS["physical-clock"][1], label="Physical-clock gap reconstruction"),
               Line2D([], [], color=METHODS["cluster-clock"][1], label="Cluster-clock gap reconstruction")]
    figure.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8.6)
    figure.suptitle(f"Measured pendulum test releases · known assignments · selector seed {seed}", fontweight="medium")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vdp", type=Path, required=True)
    parser.add_argument("--weak", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--vdp-seed", type=int, default=37)
    parser.add_argument("--real-seed", type=int, default=11)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=False)
    error_figure(out / "van_der_pol_method_errors.png", "Overlapping Van der Pol oscillators · five seeds",
                 vdp_scores(args.vdp, args.weak), ("In-support field NRMSE (%)", "Six-second rollout NRMSE (%)"))
    error_figure(out / "pendulum_method_errors.png", "Measured damped pendulums · three selector seeds",
                 real_scores(args.real), ("Two-second rollout NRMSE (%)",))
    measured_observation_figure(out / "pendulum_observations_and_gaps.png", args.real, args.real_seed)
    real_times = load_array(args.real / f"seed_{args.real_seed}" / "observed.npz")["time"]
    for arm in ASSIGNMENTS:
        rollout_figure(out / f"van_der_pol_rollouts_{arm}.png",
                       f"Van der Pol · six-second rollouts · {arm} assignments · seed {args.vdp_seed}",
                       load_vdp_rollouts(args.vdp, args.weak, args.vdp_seed, arm), VDP_NAMES,
                       ("Position", "Velocity"), "Exact simulated reference")
        rows = load_real_rollouts(args.real, args.real_seed, arm)
        measured_title = f"Measured pendulums · two-second rollouts · {arm} assignments · selector seed {args.real_seed}"
        rollout_figure(out / f"pendulum_rollouts_{arm}.png", measured_title, rows, LENGTH_NAMES,
                       ("Angle (rad)", "Angular velocity (rad/s)"), "Held-out sensor recording")
        pendulum_time_figure(out / f"pendulum_angles_{arm}.png", measured_title, rows, real_times)


if __name__ == "__main__":
    main()
