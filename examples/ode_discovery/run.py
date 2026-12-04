"""Run the P0-P3 ODE discovery pilots and export conditional posteriors and figures."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
import torch

from gp_reconstruction import (
    VectorFieldGP, affine_discrete, choose_field, direct_temporal, local_affine_maps,
    reconstruction, rollout, validation_score,
)
from linear_pilots import AFFINE, affine_path, filter_smooth, oracle_lds, oscillator, parallel_data
from pendulum import DT, TICKS, jacobian, vector_field, write_dataset
from physical_clock import (
    as_array, component_emission, extract_posterior, final_parameters, fit_bnomad, generator,
)
from plots import derivative_plot, reconstruction_plot, temporal_plot
from verify import analytical_checks


@dataclass(frozen=True)
class Coordinates:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values):
        return cls(values.mean(axis=0), values.std(axis=0))

    def encode(self, physical):
        return (physical - self.mean) / self.scale

    def decode(self, standardized):
        return standardized * self.scale + self.mean

    def covariance(self, standardized):
        return standardized * self.scale[:, None] * self.scale

    def jacobian(self, standardized):
        return standardized * self.scale[:, None] / self.scale


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def noisy(values, seed, fraction):
    sd = fraction * values.std(axis=0)
    return values + np.random.default_rng(seed).normal(scale=sd, size=values.shape), sd


def nrmse(values, reference):
    if not len(values) or not np.isfinite(values).all():
        return None
    return float(np.linalg.norm(values - reference) / max(np.linalg.norm(reference), 1e-12))


def state_rmse(values, reference, scale):
    return float(np.sqrt(np.mean(((values - reference) / scale)**2))) if len(values) else None


def derivative_scores(mean, covariance, true, selected):
    residual = (mean - true)[selected]
    sd = np.sqrt(np.maximum(np.diagonal(covariance[selected], axis1=1, axis2=2), 0))
    scores = {"count": int(selected.sum()), "nrmse": nrmse(mean[selected], true[selected])}
    if selected.any():
        for level in (50, 90, 95):
            z = norm.ppf((1 + level / 100) / 2)
            scores[f"coverage_{level}"] = float(np.mean(np.abs(residual) <= z * sd))
            scores[f"width_{level}_by_coordinate"] = (2 * z * sd.mean(axis=0)).tolist()
    return scores


def archive_history(output, emission, times, coordinates, truth, labels, component_name, assignment):
    posterior = extract_posterior(emission)
    finite = posterior.finite_difference(times)
    finite["state_mean"] = coordinates.decode(finite["state_mean"])
    finite["derivative_mean"] = finite["derivative_mean"] * coordinates.scale
    for name in ("state_covariance", "derivative_covariance", "lag_covariance_next_current",
                 "state_derivative_covariance"):
        finite[name] = coordinates.covariance(finite[name])
    exact = np.diff(truth, axis=0) / (times[1] - times[0])
    A, b, Q = final_parameters(emission)
    ends = np.flatnonzero(posterior.observed)
    supported = (np.arange(len(exact)) >= ends[0]) & (np.arange(len(exact)) < ends[-1])
    np.savez_compressed(
        output / f"{component_name}_posterior.npz", **finite, time=times,
        observed=posterior.observed, observation_weight=posterior.observation_weight,
        final_assignment=assignment, observed_support=supported,
        smoothed_mean=coordinates.decode(posterior.mean),
        smoothed_covariance=coordinates.covariance(posterior.covariance),
        historical_a=posterior.historical_a, historical_b=posterior.historical_b,
        historical_q=posterior.historical_q, final_a=A, final_b=b, final_q=Q,
        coordinate_mean=coordinates.mean, coordinate_scale=coordinates.scale,
        true_interval_derivative=exact,
    )
    plot_nodes = slice(ends[0], ends[-1] + 1) if ends[-1] > ends[0] else slice(None)
    plot_pairs = slice(ends[0], ends[-1]) if ends[-1] > ends[0] else slice(None)
    derivative_plot(output / f"{component_name}_finite_difference.png", times[plot_nodes],
                    posterior.observed[plot_nodes], finite["derivative_mean"][plot_pairs],
                    finite["derivative_covariance"][plot_pairs], exact[plot_pairs], labels,
                    component_name.replace("_", " ") + " · conditional finite-difference posterior")
    summary = {"retained_count": int(posterior.observed.sum()),
               "final_assignment_count": int(assignment.sum()),
               "max_historical_a_difference": float(np.max(np.linalg.norm(posterior.historical_a - A, axis=(1, 2))))}
    for name, selection in (("all_supported", supported), ("both_observed", supported & finite["both_observed"]),
                            ("touches_gap", supported & ~finite["both_observed"])):
        summary[name] = derivative_scores(finite["derivative_mean"], finite["derivative_covariance"], exact, selection)
    return posterior, finite, summary


def physical_generator(A, b, dt, coordinates):
    F, g, diag = generator(A, b, dt)
    if diag["valid"]:
        F = coordinates.jacobian(F)
        g = g * coordinates.scale - F @ coordinates.mean
        diag.update(F=F.tolist(), g=g.tolist())
    return F, g, diag


def generator_error(parameters, coordinates, dt, truth_f, truth_g):
    F, g, diagnostics = physical_generator(*parameters[:2], dt, coordinates)
    if F is not None:
        diagnostics["relative_f_error"] = nrmse(F, truth_f)
        scale = max(np.linalg.norm(truth_g), np.linalg.norm(truth_f @ coordinates.scale))
        diagnostics["scaled_g_error"] = float(np.linalg.norm(g - truth_g) / scale)
    return F, g, diagnostics


def run_affine(out, times, seed, fraction, system):
    dt = times[1] - times[0]
    F, g = AFFINE if system == "damped" else oscillator(1.3, 0.0, 0.0)
    truth = affine_path(F, g, (2.0, 0.4), times)
    values, sd = noisy(truth, seed, fraction)
    coordinates = Coordinates.fit(values)
    Z = coordinates.encode(values)
    noise_sd = np.maximum(sd / coordinates.scale, 0.001)
    np.savez_compressed(out / "observed.npz", time=times, observations=values[..., None])
    np.savez_compressed(out / "truth.npz", time=times, states=truth, drift=truth @ F.T + g,
                        F=F, g=g, interval_derivative=np.diff(truth, axis=0) / dt)
    metrics = {}
    methods = [("dmd", affine_discrete(Z))]
    for clock in ("physical-clock", "cluster-clock"):
        model = fit_bnomad(Z, noise_sd, seed, clock=clock)
        emission = component_emission(model, model.cluster_ids_[0])
        methods.append((clock, final_parameters(emission)))
        if clock == "physical-clock":
            labels = ("Velocity (units/s)", "Acceleration (units/s²)")
            posterior, _, summary = archive_history(out, emission, times, coordinates, truth, labels,
                                                    "P1_affine", model.labels_ == model.cluster_ids_[0])
            metrics["physical_clock_derivative"] = summary
            metrics["raw_secant_nrmse"] = nrmse(np.diff(values, axis=0), np.diff(truth, axis=0))
            # Compare a fresh, read-only fixed-parameter pass with the historical fit posterior.
            A, b, Q = final_parameters(emission)
            state = emission._sampling_trajectory
            *_, refiltered, _, _ = filter_smooth(Z, posterior.observed, A, b, Q, np.diag(noise_sd**2),
                                                  as_array(state.prior_mean).ravel(),
                                                  as_array(state.prior_covariance))
            metrics["historical_vs_final_refilter_rms_state"] = float(np.sqrt(np.mean((posterior.mean - refiltered)**2)))
    holdout_times = times[times <= 2 * np.pi / 1.3]
    for method, parameters in methods:
        estimated_f, estimated_g, diagnostics = generator_error(parameters, coordinates, dt, F, g)
        if estimated_f is not None:
            diagnostics["held_out_rollout_nrmse"] = [nrmse(
                affine_path(estimated_f, estimated_g, x, holdout_times), affine_path(F, g, x, holdout_times),
            ) for x in ((-1.0, 0.8), (0.4, -1.2), (1.1, 1.4))]
        metrics[method] = diagnostics
    return metrics


def evaluate_gaps(values, observed, parameters, noise_sd):
    A, b, Q = parameters
    first, last = np.flatnonzero(observed)[[0, -1]]
    # A cluster-clock map is learned per retained sample. Applying it once per
    # physical tick here is an explicit nominal-step conversion control.
    states, _, _, _, smoothed, _, _ = filter_smooth(values, observed, A, b, Q, np.diag(noise_sd**2),
                                                    values[first], np.eye(len(b)))
    ticks = np.arange(len(values))
    last_observed = np.maximum.accumulate(np.where(observed, ticks, -1))
    return {"smoothed": smoothed, "filtered": states, "distance": ticks - last_observed,
            "supported": (ticks >= first) & (ticks <= last), "observed": observed}


def gap_scores(paths, truth, selected, true_distance):
    result = {}
    for name, mask in (("all", selected), ("1_to_15_ticks", selected & (true_distance <= 15)),
                       ("16_or_more_ticks", selected & (true_distance > 15))):
        result[name] = {"count": int(mask.sum()),
                        "smooth_rmse": state_rmse(paths["smoothed"][mask], truth[mask], 1),
                        "causal_conditional_rmse": state_rmse(paths["filtered"][mask], truth[mask], 1)}
    return result


def run_parallel(out, times, seed, fraction, cap, blocks):
    dt = times[1] - times[0]
    selected, states, modes, systems = parallel_data(times, seed, blocks)
    values, sd = noisy(selected, seed, fraction)
    coordinates = Coordinates.fit(values)
    Z = coordinates.encode(values)
    noise_sd = np.maximum(sd / coordinates.scale, 0.001)
    np.savez_compressed(out / "observed.npz", time=times, observations=values[..., None])
    np.savez_compressed(out / "truth.npz", time=times, states=states, modes=modes,
                        F=np.stack([f for f, _ in systems]), g=np.stack([g for _, g in systems]),
                        interval_derivative=np.diff(states, axis=0) / dt)
    models = {clock: fit_bnomad(Z, noise_sd, seed, cap=cap, clock=clock)
              for clock in ("physical-clock", "cluster-clock")}
    metrics, gaps = {}, {}
    for clock, model in models.items():
        assigned = model.labels_
        ids = model.cluster_ids_
        counts = np.array([[np.sum((modes == k) & (assigned == c)) for c in ids] for k in range(2)])
        modes_matched, components_matched = linear_sum_assignment(-counts)
        pairs = {int(k): int(ids[i]) for k, i in zip(modes_matched, components_matched) if counts[k, i] > 0}
        method = {"adjusted_rand": float(adjusted_rand_score(modes, assigned)), "occupied": len(ids),
                  "cap_reached": len(ids) == cap, "contingency": counts.tolist(),
                  "matched_components": pairs, "components": {}, "unmatched_ids": sorted(set(map(int, ids)) - set(pairs.values()))}
        np.save(out / f"{clock}_assignments.npy", assigned)
        gaps[clock] = {}
        for mode, component in pairs.items():
            emission = component_emission(model, component)
            parameters = final_parameters(emission)
            _, _, error = generator_error(parameters, coordinates, dt, *systems[mode])
            supported = np.isin(np.arange(len(times)), emission.indexes)
            if clock == "physical-clock":
                _, _, derivative = archive_history(
                    out, emission, times, coordinates, states[:, mode], ("Velocity (units/s)", "Acceleration (units/s²)"),
                    f"P2_component_{component}_mode_{mode}", assigned == component,
                )
                method["components"][component] = {"generator": error, "derivative": derivative}
            else:
                method["components"][component] = {"nominal_step_generator": error}
            paths = evaluate_gaps(Z, supported, parameters, noise_sd)
            gaps[clock][mode] = paths
        metrics[clock] = method

    metrics["gap_evaluation"] = {}
    for mode, system in enumerate(systems):
        mask = modes == mode
        standard_truth = coordinates.encode(states[:, mode])
        parameters = oracle_lds(Z, mask, noise_sd)
        paths = {clock: rows[mode] for clock, rows in gaps.items() if mode in rows}
        paths["oracle_label_lds"] = evaluate_gaps(Z, mask, parameters, noise_sd)
        _, _, error = generator_error(parameters, coordinates, dt, *system)
        shared = ~mask & np.logical_and.reduce([p["supported"] for p in paths.values()])
        strict = shared & np.logical_and.reduce([~p["observed"] for p in paths.values()])
        distance = paths["oracle_label_lds"]["distance"]
        mode_metrics = {method: gap_scores(path, standard_truth, shared, distance)
                        for method, path in paths.items()}
        mode_metrics["jointly_unobserved"] = {method: gap_scores(path, standard_truth, strict, distance)
                                              for method, path in paths.items()}
        mode_metrics["oracle_generator"] = error
        mode_metrics["matched_across_clocks"] = all(mode in rows for rows in gaps.values())
        metrics["gap_evaluation"][mode] = mode_metrics
        np.savez_compressed(out / f"mode_{mode}_gap_predictions.npz", time=times, eligible=shared, jointly_unobserved=strict,
                            **{name + "_smoothed": coordinates.decode(path["smoothed"]) for name, path in paths.items()},
                            **{name + "_filtered": coordinates.decode(path["filtered"]) for name, path in paths.items()})
    return metrics


def load_array(path):
    with np.load(path) as data:
        return dict(data)


def field_metrics(predict, derivative, coordinates, train_tree, tests, grid, duration):
    rows, forecasts = {}, []
    grid_points = grid.reshape(-1, 2)
    for name, test in {**tests, "grid": {"states": grid_points, "drift": vector_field(grid_points),
                                       "jacobian": jacobian(grid_points)}}.items():
        truth = test["states"]
        states = coordinates.encode(truth)
        support = train_tree.query(states)[0] <= 0.25
        drift = predict(states) * coordinates.scale
        estimate = coordinates.jacobian(derivative(states))
        rows[name] = {"support_fraction": float(support.mean())}
        for label, mask in (("in_support", support), ("out_of_support", ~support)):
            rows[name][label] = {"drift_nrmse": nrmse(drift[mask], test["drift"][mask]),
                                 "acceleration_nrmse": nrmse(drift[mask, 1], test["drift"][mask, 1]),
                                 "jacobian_nrmse": nrmse(estimate[mask], test["jacobian"][mask])}
        if name != "grid":
            steps = test["time"] <= duration * 2 * np.pi
            prediction = coordinates.decode(rollout(predict, states[0], test["time"][steps]))
            short = test["time"][steps] <= 2 * np.pi
            rows[name]["rollout_1_period_nrmse"] = nrmse(prediction[short], truth[steps][short])
            if duration == 3:
                rows[name]["rollout_3_periods_nrmse"] = nrmse(prediction, truth[steps])
            forecasts.append((truth[steps][short], prediction[short]))
    return rows, forecasts


def pendulum_grid():
    return np.stack(np.meshgrid(np.linspace(-2.4, 2.4, 81), np.linspace(-1.9, 1.9, 81)), axis=-1)


def run_local_controls(out, metrics):
    """Matched local-transition refits on a common temporally denoised trajectory."""
    dataset = out / "dataset"
    recipe = json.loads((dataset / "recipe.json").read_text(encoding="utf-8"))
    train, validation = (load_array(dataset / split / "observed.npz") for split in ("train", "validation"))
    coordinates = Coordinates.fit(train["observations"][..., 0])
    train_z = coordinates.encode(train["observations"][..., 0])
    keep = validation["time"] <= 2 * np.pi
    val_z = coordinates.encode(validation["observations"][keep, :, 0])
    times = validation["time"][keep]
    noise_sd = np.maximum(np.asarray(recipe["noise_sd"]) / coordinates.scale, 0.001)
    length = metrics["methods"]["direct_temporal_gp"]["temporal_setting"]
    denoised, _ = direct_temporal(train["time"], train_z, length, noise_sd)
    adaptive = np.load(out / "adaptive_assignments.npy")
    assignments = {
        f"kmeans_{count}": KMeans(n_clusters=count, random_state=recipe["seed"], n_init=10).fit_predict(denoised)
        for count in sorted({1, 2, 4, 6, len(np.unique(adaptive))})
    }
    assignments["bnomad_assigned"] = adaptive
    held_out = {name: load_array(dataset / name / "truth.npz") for name in ("test_1", "test_2", "test_3")}
    tree = cKDTree(train_z)
    grid = pendulum_grid()
    duration = 3 if recipe["profile"] == "core" else 1
    results = {}
    for name, labels in assignments.items():
        maps, diagnostics = local_affine_maps(denoised, labels)
        centres, values = [], []
        for label, centre, A, b in maps:
            _, offset, diagnostic = generator(A, b, DT)
            diagnostics[label]["generator"] = diagnostic
            if offset is not None:
                centres.append(centre)
                values.append(offset)
        results[name] = {"eligible_centres": len(centres), "components": diagnostics}
        if len(centres) < 2:
            results[name]["status"] = "insufficient centres for a spatial GP"
            continue
        field, _, score = choose_field([(None, np.stack(centres), np.stack(values))], val_z, times)
        rows, _ = field_metrics(field.predict, field.jacobian, coordinates, tree, held_out, grid, duration)
        results[name].update(status="ok", validation_mse=score, test=rows, field_length=field.length.tolist(),
                             field_ridge=field.ridge)
    return results


def run_pendulum(out, profile, seed, fraction, cap):
    dataset = out / "dataset"
    write_dataset(dataset, profile, seed, fraction, False)
    train = load_array(dataset / "train" / "observed.npz")
    validation = load_array(dataset / "validation" / "observed.npz")
    times = train["time"]
    val_keep = validation["time"] <= 2 * np.pi
    val_times = validation["time"][val_keep]
    coordinates = Coordinates.fit(train["observations"][..., 0])
    Z = coordinates.encode(train["observations"][..., 0])
    val_z = coordinates.encode(validation["observations"][val_keep, :, 0])
    recipe = json.loads((dataset / "recipe.json").read_text(encoding="utf-8"))
    noise_sd = np.maximum(np.asarray(recipe["noise_sd"]) / coordinates.scale, 0.001)
    bnomad = fit_bnomad(Z, noise_sd, seed)
    adaptive = fit_bnomad(Z, noise_sd, seed, cap=cap)
    emission = component_emission(bnomad, bnomad.cluster_ids_[0])
    posterior = extract_posterior(emission)
    candidates, temporal = reconstruction(times, Z, noise_sd, posterior, val_z, val_times)
    reference = load_array(dataset / "train" / "truth.npz")
    labels = ("Angular velocity (rad/s)", "Angular acceleration (rad/s²)")
    _, finite, derivative = archive_history(out, emission, times, coordinates, reference["states"], labels,
                                           "P3_pendulum", np.ones(len(times), dtype=bool))
    metrics = {"finite_difference": derivative,
               "raw_secant_nrmse": nrmse(np.diff(Z, axis=0) * coordinates.scale, np.diff(reference["states"], axis=0)),
               "adaptive": {"occupied": adaptive.n_clusters_, "cap_reached": adaptive.n_clusters_ == cap,
                            "components": {}}, "methods": {}}
    for component in adaptive.cluster_ids_:
        gp = component_emission(adaptive, component)
        _, _, info = physical_generator(*final_parameters(gp)[:2], DT, coordinates)
        indices = np.asarray(gp.indexes)
        metrics["adaptive"]["components"][int(component)] = {
            "generator": info, "retained": len(indices), "consecutive_pairs": int(np.sum(np.diff(indices) == 1)),
            "median_radius": float(np.median(np.linalg.norm(Z[indices] - np.median(Z[indices], axis=0), axis=1))),
        }
    np.save(out / "adaptive_assignments.npy", adaptive.labels_)

    temporal_state, temporal_drift, state_variance, drift_variance, cross = temporal
    draws = posterior.sample_paths(np.random.default_rng(seed + 2000), 48)
    projected = temporal_state @ draws
    differentiated = temporal_drift @ draws
    latent = coordinates.decode(temporal_state @ posterior.mean)
    derivative_mean = (temporal_drift @ posterior.mean) * coordinates.scale
    derivative_sd = np.sqrt(differentiated.var(axis=0, ddof=1) + drift_variance[:, None]) * coordinates.scale
    metrics["temporal_derivative"] = {"instantaneous_nrmse": nrmse(derivative_mean, reference["drift"]),
                                     "raw_interval_vs_true_interval_nrmse": metrics["raw_secant_nrmse"],
                                     "nominal_90_coverage": float(np.mean(np.abs(derivative_mean - reference["drift"])
                                                                          <= norm.ppf(0.95) * derivative_sd))}
    temporal_plot(out / "P3_trajectory_derivative_gp.png", times, reference["states"], reference["drift"], latent,
                  derivative_mean, derivative_sd, finite["derivative_mean"], "Pendulum · temporal GP projection of BNOMAD paths")
    np.savez_compressed(out / "trajectory_gp.npz", time=times, state_mean=latent, derivative_mean=derivative_mean,
                        derivative_sd=derivative_sd, conditional_state_variance=state_variance[:, None] * coordinates.scale**2,
                        conditional_state_derivative_covariance=cross[:, None] * coordinates.scale**2,
                        state_draws=coordinates.decode(projected), derivative_draws=differentiated * coordinates.scale)

    held_out = {name: load_array(dataset / name / "truth.npz") for name in ("test_1", "test_2", "test_3")}
    grid = pendulum_grid()
    grid_flat = grid.reshape(-1, 2)
    tree = cKDTree(Z)
    grid_support = tree.query(coordinates.encode(grid_flat))[0] <= 0.25
    duration = 3 if profile == "core" else 1
    for method, (field, setting, score) in candidates.items():
        rows, forecasts = field_metrics(field.predict, field.jacobian, coordinates, tree, held_out, grid, duration)
        metrics["methods"][method] = {"validation_mse": score, "temporal_setting": setting,
                                      "field_length": field.length.tolist(), "field_ridge": field.ridge, "test": rows}
        if method == "bnomad_temporal_gp":
            gp_prediction = field.predict(coordinates.encode(grid_flat)) * coordinates.scale
            reconstruction_plot(out / "P3_vector_field.png", reference["states"], grid, grid_support,
                                vector_field(grid_flat), gp_prediction, forecasts, "Pendulum · learned autonomous ODE")
            # Refit the vector field to paired state/derivative projections of each coherent path.
            ensemble = [VectorFieldGP.fit(x, y, field.length, field.ridge) for x, y in zip(projected[:12], differentiated[:12])]
            grid_draws = np.stack([model.predict(coordinates.encode(grid_flat)) * coordinates.scale for model in ensemble])
            np.savez_compressed(out / "field_gp.npz", centres=field.centres, weights=field.weights, offset=field.offset,
                                length=field.length, ridge=field.ridge, coordinate_mean=coordinates.mean,
                                coordinate_scale=coordinates.scale, grid=grid_flat, support=grid_support,
                                drift=gp_prediction, drift_draws=grid_draws, reference=vector_field(grid_flat))
            np.savez_compressed(out / "held_out_rollouts.npz", **{
                name + suffix: values for name, pair in zip(held_out, forecasts) for suffix, values in zip(("_true", "_gp"), pair)
            })
    for method, parameters in (("dmd", affine_discrete(Z)), ("bnomad_global_affine", final_parameters(emission))):
        F, g, diag = generator(*parameters[:2], DT)
        if F is not None:
            predict = lambda x, F=F, g=g: np.atleast_2d(x) @ F.T + g
            derivative_at = lambda x, F=F: np.broadcast_to(F, (len(x), *F.shape))
            rows, _ = field_metrics(predict, derivative_at, coordinates, tree, held_out, grid, duration)
            metrics["methods"][method] = {"generator": diag, "test": rows,
                                          "validation_mse": validation_score(predict, val_z, val_times)}
    write_json(out / "local_controls.json", run_local_controls(out, metrics))
    return metrics


def repository_metadata():
    root = Path(__file__).resolve().parents[2]
    git = ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root)]
    try:
        commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output([*git, "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {"commit": commit, "dirty": dirty, "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "torch": str(torch.__version__)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", nargs="+", choices=("P0", "P1", "P2", "P3"), default=("P0", "P1", "P2", "P3"))
    parser.add_argument("--profile", choices=TICKS, default="smoke")
    parser.add_argument("--seeds", nargs="+", type=int, default=(11, 23))
    parser.add_argument("--noise", nargs="+", type=float, choices=(0., 0.02, 0.05, 0.10), default=(0., 0.05))
    parser.add_argument("--p2-blocks", nargs=2, type=int, default=(15, 45))
    parser.add_argument("--p1-system", choices=("damped", "undamped"), default="damped")
    parser.add_argument("--dt", type=float, choices=(0.025, 0.05, 0.1, 0.2), default=DT,
                        help="P1 step size, with the profile's physical duration fixed")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    if len(set(args.pilot)) != len(args.pilot) or len(set(args.seeds)) != len(args.seeds) or len(set(args.noise)) != len(args.noise):
        parser.error("Duplicate pilots, seeds and noise settings would reuse output directories")
    if any(seed < 0 for seed in args.seeds) or not 2 <= args.p2_blocks[0] <= args.p2_blocks[1]:
        parser.error("Seeds must be nonnegative and 2 <= minimum block size <= maximum block size")
    if args.out_dir.exists():
        parser.error("Use a new output directory")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    metadata = repository_metadata()
    cap = 4 if args.profile == "smoke" else 6
    with threadpool_limits(limits=1):
        for pilot in ("P0", "P1", "P2", "P3"):
            if pilot not in args.pilot:
                continue
            if pilot == "P0":
                write_json(args.out_dir / "P0.json", analytical_checks())
                print("P0 analytical checks passed", flush=True)
                continue
            for seed in args.seeds:
                for fraction in args.noise:
                    print(f"{pilot} seed={seed} noise={fraction:g}", flush=True)
                    start = perf_counter()
                    out = args.out_dir / pilot / f"seed_{seed}_noise_{fraction:g}"
                    out.mkdir(parents=True, exist_ok=False)
                    dt = args.dt if pilot == "P1" else DT
                    ticks = round((TICKS[args.profile] - 1) * DT / dt) + 1
                    times = dt * np.arange(ticks)
                    config = {**metadata, "pilot": pilot, "profile": args.profile, "dt": dt,
                              "seed": seed, "noise_fraction": fraction, "p1_system": args.p1_system,
                              "p2_blocks": args.p2_blocks,
                              "adaptive_cap": cap, "threads": 1, "offline_iterations": 3}
                    try:
                        if pilot == "P1":
                            scores = run_affine(out, times, seed, fraction, args.p1_system)
                        elif pilot == "P2":
                            scores = run_parallel(out, times, seed, fraction, cap, args.p2_blocks)
                        else:
                            scores = run_pendulum(out, args.profile, seed, fraction, cap)
                        write_json(out / "metrics.json", scores)
                        data = out / "dataset" / "train" / "observed.npz" if pilot == "P3" else out / "observed.npz"
                        config.update(status="ok", data_sha256=hashlib.sha256(data.read_bytes()).hexdigest())
                    except Exception as error:
                        config.update(status="failed", reason=str(error))
                        raise
                    finally:
                        write_json(out / "metadata.json", {**config, "runtime_s": perf_counter() - start})


if __name__ == "__main__":
    main()
