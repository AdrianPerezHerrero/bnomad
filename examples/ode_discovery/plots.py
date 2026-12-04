"""Scientific plots for the physical-clock and GP pilots."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from scipy.stats import chi2, norm


def missing_spans(observed, times):
    edges = np.flatnonzero(np.diff(np.r_[False, ~observed, False]))
    return [(times[start], times[end - 1] + (times[1] - times[0])) for start, end in edges.reshape(-1, 2)]


def derivative_plot(path, times, observed, mean, covariance, truth, labels, title):
    """Marginal 50/90% bands and joint 90% derivative ellipses at selected ticks."""
    figure = plt.figure(figsize=(11.5, 7), layout="constrained")
    grid = figure.add_gridspec(2, 3)
    axes = [figure.add_subplot(grid[row, :2]) for row in (0, 1)]
    joint = figure.add_subplot(grid[:, 2])
    middle = (times[1:] + times[:-1]) / 2
    standard = np.sqrt(np.maximum(np.diagonal(covariance, axis1=1, axis2=2), 0))
    for channel, axis in enumerate(axes):
        for start, end in missing_spans(observed, times):
            axis.axvspan(start, end, color="0.82", alpha=0.5, linewidth=0)
        for level, color in ((0.90, "#c2dbef"), (0.50, "#82b6d9")):
            radius = norm.ppf((1 + level) / 2) * standard[:, channel]
            axis.fill_between(middle, mean[:, channel] - radius, mean[:, channel] + radius,
                              color=color, label=f"{level:.0%} posterior interval", linewidth=0)
        axis.plot(middle, truth[:, channel], color="#a65a21", linewidth=1.4, label="True interval derivative")
        axis.plot(middle, mean[:, channel], color="#124569", linewidth=1.3, label="Posterior mean")
        axis.set(xlabel="Time (s)" if channel else None, ylabel=labels[channel])
        axis.grid(alpha=0.15)
    axes[0].legend(loc="best", fontsize=8, ncol=2)
    if np.any(~observed):
        axes[1].text(0.015, 0.04, "Gray shading · measurement unavailable to this component",
                     transform=axes[1].transAxes, fontsize=8, backgroundcolor="white")

    joint.plot(*mean.T, color="0.75", linewidth=0.85, label="Posterior means")
    selected = np.linspace(0, len(mean) - 1, 6, dtype=int)
    colors = plt.get_cmap("viridis")(np.linspace(0.12, 0.87, len(selected)))
    for tick, color in zip(selected, colors):
        eigenvalues, directions = np.linalg.eigh(covariance[tick])
        width, height = 2 * np.sqrt(np.maximum(eigenvalues, 0) * chi2.ppf(0.9, df=2))
        angle = np.degrees(np.arctan2(directions[1, 0], directions[0, 0]))
        joint.add_patch(Ellipse(mean[tick], width, height, angle=angle, alpha=0.20, color=color))
        joint.scatter(*mean[tick], c=[color], s=16, label=f"{middle[tick]:.1f} s")
        joint.scatter(*truth[tick], c=[color], s=27, marker="x")
    joint.autoscale_view()
    joint.set(xlabel=labels[0], ylabel=labels[1], title="Joint 90% posterior ellipses")
    joint.scatter([], [], color="0.35", marker="x", label="True interval values")
    joint.legend(loc="best", fontsize=7, ncol=2)
    joint.grid(alpha=0.15)
    figure.suptitle(title)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def reconstruction_plot(path, train, grid, support, true, predicted, held_out, title):
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.35), layout="constrained")
    zero = grid.reshape(-1, 2)
    supported = support.reshape(grid.shape[:2])
    max_error = max(float(np.quantile(np.linalg.norm(predicted[support] - true[support], axis=1), 0.95)), 1e-6)
    arrows = (slice(None, None, 5), slice(None, None, 5))
    shape = (*grid.shape[:-1], 2)
    for axis, values, label in zip(axes[:2], (true, predicted), ("Reference field", "BNOMAD + trajectory GP + field GP")):
        axis.contourf(*grid.transpose(2, 0, 1), supported, levels=[0.5, 1.5], colors=["#e0eef5"])
        dx, dy = values.reshape(shape)[arrows].transpose(2, 0, 1)
        axis.quiver(*grid[arrows].transpose(2, 0, 1), dx, dy, angles="xy", scale_units="xy", scale=10,
                    color="#124569", width=0.003)
        axis.plot(*train.T, color="0.3", alpha=0.58, linewidth=0.85, label="Training path")
        axis.set_title(label)
    axes[0].legend(loc="lower right", fontsize=8)
    error = np.linalg.norm(predicted - true, axis=1).reshape(supported.shape)
    error = np.ma.array(error, mask=~supported)
    image = axes[2].pcolormesh(*grid.transpose(2, 0, 1), error, shading="auto", cmap="magma_r", vmin=0, vmax=max_error)
    figure.colorbar(image, ax=axes[2], label="Drift error norm", extend="max", shrink=0.83)
    axes[2].set_title("Supported field error")
    for index, (reference, prediction) in enumerate(held_out):
        axes[1].plot(*reference.T, color="#a65a21", linewidth=1.15, alpha=0.75,
                     label="Reference rollout" if index == 0 else None)
        axes[1].plot(*prediction.T, color="#16826e", linestyle="--", linewidth=1.1,
                     label="Estimated rollout" if index == 0 else None)
    axes[1].legend(loc="lower right", fontsize=8)
    for axis in axes:
        axis.set(xlabel="Angle (rad)", ylabel="Angular velocity (rad/s)",
                 xlim=(zero[:, 0].min(), zero[:, 0].max()), ylim=(zero[:, 1].min(), zero[:, 1].max()))
        axis.set_aspect("equal")
    figure.suptitle(title)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def temporal_plot(path, times, truth_state, truth_derivative, state, drift, drift_sd, interval, title):
    figure, axes = plt.subplots(2, 2, figsize=(11, 5.8), sharex=True, layout="constrained")
    for channel in range(2):
        left, right = axes[channel]
        left.plot(times, truth_state[:, channel], color="#a65a21", label="Reference")
        left.plot(times, state[:, channel], color="#124569", linestyle="--", label="Trajectory GP mean")
        band = 1.645 * drift_sd[:, channel]
        right.fill_between(times, drift[:, channel] - band, drift[:, channel] + band,
                           color="#c2dbef", label="90% propagated interval")
        right.plot(times, truth_derivative[:, channel], color="#a65a21", label="True instantaneous derivative")
        right.plot(times, drift[:, channel], color="#124569", linestyle="--", label="Analytical GP derivative")
        middle = (times[:-1] + times[1:]) / 2
        right.plot(middle, interval[:, channel], color="0.45", alpha=0.58, linewidth=0.8, label="BNOMAD secant mean")
        left.set_ylabel(("Angle (rad)", "Angular velocity (rad/s)")[channel])
        right.set_ylabel(("Angular velocity (rad/s)", "Angular acceleration (rad/s²)")[channel])
        for axis in (left, right):
            axis.grid(alpha=0.15)
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].legend(fontsize=8, ncol=2)
    for axis in axes[-1]:
        axis.set_xlabel("Time (s)")
    figure.suptitle(title)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def paired_clock_plot(path, seeds, groups):
    """Paired test errors on a common scale across assignment sources."""
    figure, axes = plt.subplots(2, len(groups), sharey="row", sharex=True, squeeze=False,
                              figsize=(11, 5.6), layout="constrained")
    metrics = (lambda row: row["smooth"]["rmse"], lambda row: 100 * row["average_f_error"])
    labels = ("Smoothed gap RMSE\n(training SD units)", "Relative generator matrix error (%)")
    for column, (title, rows) in enumerate(groups.items()):
        axes[0, column].set_title(title)
        for row, metric in enumerate(metrics):
            axis = axes[row, column]
            for clock, color, marker in (("physical-clock", "#124569", "o"), ("cluster-clock", "#a65a21", "s")):
                values = [metric(data["clocks"][clock]) if data.get("status") == "ok" else np.nan for data in rows]
                axis.scatter(seeds, values, marker=marker, color=color, s=28, label=clock.replace("-", " "))
            axis.set_yscale("log")
            axis.set_xticks(seeds, labels=[str(seed) for seed in seeds])
            axis.grid(axis="y", alpha=0.2, which="both")
            if column == 0:
                axis.set_ylabel(labels[row])
        axes[-1, column].set_xlabel("Seed")
    axes[0, 0].legend(loc="best", fontsize=8)
    figure.suptitle("Parallel oscillators · paired clocks on identical blackouts at 5% noise")
    figure.savefig(path, dpi=170)
    plt.close(figure)


def overlap_assignment_plot(path, times, states, visible, observations, true_labels, assignments):
    """Show overlap, assigned observations and clock blackouts on the same axis."""
    figure, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 6.4), layout="constrained",
                               gridspec_kw={"height_ratios": [2.5, 1, 1]})
    colors = ("#124569", "#a65a21")
    for axis in axes:
        for start, stop in missing_spans(visible, times):
            axis.axvspan(start, stop, color="0.87", linewidth=0)
    for mode, color in enumerate(colors):
        axes[0].plot(times, states[:, mode, 0], color=color, label=f"Reference process {mode + 1}")
    axes[0].scatter(times[visible], observations[:, 0], color="0.3", s=6, label="Measured position")
    axes[0].set_ylabel("Position")
    axes[0].legend(loc="upper right", fontsize=8, ncol=3)
    for axis, (name, labels) in zip(axes[1:], assignments.items()):
        ticks = times[visible]
        wrong = labels != true_labels
        axis.scatter(ticks, labels + 1, c=np.asarray(colors)[labels], s=10)
        axis.scatter(ticks[wrong], labels[wrong] + 1, marker="x", color="#c23838", s=18,
                     linewidths=0.9, label="Assignment error")
        axis.set(yticks=(1, 2), ylim=(0.65, 2.35), ylabel="Process", title=name.replace("_", " ").capitalize())
        if wrong.any():
            axis.legend(loc="upper right", fontsize=7)
    axes[-1].set_xlabel("Time (s)")
    figure.suptitle("Overlapping Van der Pol oscillators · one measured process per tick")
    figure.savefig(path, dpi=165)
    plt.close(figure)


def overlap_reconstruction_plot(path, process_outputs):
    figure, axes = plt.subplots(2, 2, figsize=(11, 6.6), layout="constrained")
    styles = (("physical-clock", "#124569", "--", "Physical clock + GP"),
              ("affine-rts", "#96507e", "-", "Affine RTS + GP"),
              ("cluster-clock", "#16826e", "-.", "Cluster clock + GP"),
              ("direct_temporal_gp", "#a65a21", ":", "Direct temporal GP"))
    for row, values in enumerate(process_outputs):
        orbit, drift = axes[row]
        times = values["time"]
        period = len(values["direct_temporal_gp_rollout"])
        orbit.plot(*values["states"][:period].T, color="0.15", linewidth=1.8, label="Reference")
        drift.plot(times[:period], values["true_drift"][:period, 1], color="0.15", linewidth=1.8)
        for name, color, line, label in styles:
            if name + "_rollout" not in values:
                continue
            orbit.plot(*values[name + "_rollout"].T, color=color, linestyle=line, linewidth=1.4, label=label)
            drift.plot(times[:period], values[name + "_drift"][:period, 1], color=color, linestyle=line, linewidth=1.4)
        orbit.scatter(*values["states"][0], marker="o", color="0.15", s=18)
        orbit.set(xlabel="Position", ylabel="Velocity", title=f"Process {row + 1} · held-out rollout")
        drift.set(xlabel="Time (s)", ylabel="Acceleration", title=f"Process {row + 1} · drift along reference states")
        for axis in axes[row]:
            axis.grid(alpha=0.17)
    axes[0, 0].legend(loc="best", fontsize=8)
    figure.suptitle("Van der Pol ODE recovery · instantaneous drift and autonomous rollouts")
    figure.savefig(path, dpi=165)
    plt.close(figure)
