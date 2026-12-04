"""Dynamics-aware assignment and GP ODE recovery on overlapping Van der Pol pairs."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from dynamics_assignment import beam_assign, continuity_blocks, learn_motions
from gp_reconstruction import rollout
from linear_pilots import filter_smooth, selection_schedule
from paired_clock import BLACKOUTS, BLOCKS, CLOCKS, DT, mixture_labels, state_errors
from parallel_nonlinear import build_fields
from plots import overlap_assignment_plot, overlap_reconstruction_plot
from run import Coordinates, nrmse, repository_metadata, write_json
from weak_baseline import choose_weak, save_polynomial, weak_training_inputs


TICKS = 600
FREQUENCY = (1.0, 1.35)
MU = (0.8, 1.6)
CENTRE = (-0.15, 0.15)
HORIZON = 6.
LENGTHS = (0.25, 0.45, 0.75)
INITIAL = {
    "train": ((-2.45, 0.60), (1.15, -0.15)),
    "validation": ((0.95, 0.15), (-1.95, 0.75)),
    "test": ((1.50, -0.55), (-1.00, -1.25)),
}


def field(states, process):
    position, velocity = np.moveaxis(states, -1, 0)
    x = position - CENTRE[process]
    return np.stack((velocity, MU[process] * (1. - x**2) * velocity - FREQUENCY[process]**2 * x), axis=-1)


def simulate(out, seed):
    times = DT * np.arange(TICKS)
    states, labels = {}, {}
    for i, (split, initial) in enumerate(INITIAL.items()):
        paths = []
        for process, start in enumerate(initial):
            result = solve_ivp(lambda _, x: field(x, process), (0., times[-1]), start,
                               t_eval=times, method="DOP853", rtol=1e-10, atol=1e-12)
            if not result.success:
                raise RuntimeError(result.message)
            paths.append(result.y.T)
        states[split] = np.stack(paths, axis=1)
        labels[split] = selection_schedule(TICKS, seed + 10000 * i, BLOCKS)
    noiseless = {name: states[name][np.arange(TICKS), mode] for name, mode in labels.items()}
    noise_sd = 0.05 * noiseless["train"].std(axis=0)
    rngs = np.random.SeedSequence([seed, 5]).spawn(len(states))
    values = {split: signal + np.random.default_rng(rng).normal(scale=noise_sd, size=signal.shape)
              for (split, signal), rng in zip(noiseless.items(), rngs)}
    visible = np.ones(TICKS, dtype=bool)
    for start, end in BLACKOUTS:
        visible[start:end] = False
    values["test"] = values["test"][visible]
    labels["test"] = labels["test"][visible]
    np.savez_compressed(out / "observed.npz", times=times, visible_test=visible, noise_sd=noise_sd, **values)
    np.savez_compressed(out / "truth.npz", **states, **{split + "_observed_label": v for split, v in labels.items()})
    return times, states, values, labels, visible, noise_sd


def scores(estimated, truth):
    count = np.array([[np.sum((truth["train"] == a) & (estimated["train"] == b)) for b in (0, 1)] for a in (0, 1)])
    a, b = linear_sum_assignment(-count)
    mapping = np.empty(2, dtype=int)
    mapping[b] = a
    return {split: {"ari": float(adjusted_rand_score(truth[split], predicted)),
                    "accuracy_training_alignment": float(np.mean(truth[split] == mapping[predicted]))}
            for split, predicted in estimated.items()}, mapping


def predict_assignments(values, ticks, noise_sd, seed):
    train = values["train"]
    initialization = continuity_blocks(train, noise_sd, BLOCKS)
    naive = {"position_mixture": {}, "sticky_position_mixture": {}}
    for split, current in values.items():
        for name, (_, val) in mixture_labels(train, current, ticks[split], seed).items():
            naive[name][split] = val
    by_method = {"continuity_initialization": {"train": initialization}, **naive}
    for key, shared in (("shared_motion", True), ("separate_motion", False)):
        motions = learn_motions(train, initialization, DT, shared=shared)
        decoded = {split: beam_assign(value, ticks[split], DT, motions, noise_sd) for split, value in values.items()}
        by_method[key] = {split: path[0] for split, path in decoded.items()}
        by_method[key + "_causal"] = {split: path[1] for split, path in decoded.items()}
    return by_method


def reconstruct(out, times, values, labels, states, reference_labels, visible, coordinates, noise_sd, seed,
                *, clocks=CLOCKS, affine_em_iterations=0, include_weak=False):
    out.mkdir(exist_ok=False)
    measurement = np.diag(noise_sd**2)
    test = np.zeros_like(values["train"])
    test[visible] = values["test"]
    metrics = {"processes": {}}
    _, order = scores(labels, reference_labels)
    smooth = {clock: [None, None] for clock in clocks}
    if affine_em_iterations:
        smooth["affine-rts"] = [None, None]
    plot_data = [None, None]
    for local_process, process in enumerate(order):
        if min(np.sum(labels[split] == local_process) for split in labels) < 3:
            return {"status": "insufficient assigned samples"}
        members = labels["train"] == local_process
        validates = labels["validation"] == local_process
        settings, parameters = build_fields(times, values["train"], labels["train"], measurement,
                                            values["validation"], validates, local_process, seed,
                                            horizon=HORIZON, lengths=LENGTHS, clocks=clocks,
                                            affine_em_iterations=affine_em_iterations)
        reference = states["test"][:, process]
        scaled = coordinates.encode(reference)
        actual = field(reference, process)
        tree = cKDTree(values["train"][reference_labels["train"] == process])
        support = tree.query(scaled)[0] <= 0.25
        metrics["processes"][int(process)] = {"support_fraction": float(support.mean())}
        curves = {"time": times, "states": reference, "true_drift": actual, "in_support": support}
        test_mask = np.zeros(len(times), dtype=bool)
        test_mask[visible] = labels["test"] == local_process
        short = times <= HORIZON
        for clock, params in parameters.items():
            _, _, _, _, moments, _, _ = filter_smooth(test, test_mask, *params[:3], measurement, *params[3:])
            smooth[clock][process] = moments
        for name, (model, length, val_score) in settings.items():
            estimate = model.predict(scaled) * coordinates.scale
            path = coordinates.decode(rollout(model.predict, scaled[0], times[short]))
            metrics["processes"][int(process)][name] = {
                "drift_in_support_nrmse": nrmse(estimate[support], actual[support]),
                "drift_out_of_support_nrmse": nrmse(estimate[~support], actual[~support]),
                "rollout_nrmse": nrmse(path, reference[short]), "temporal_length": length,
                "validation_mse": val_score,
            }
            np.savez_compressed(out / f"process_{process}_{name}_field.npz", centres=model.centres,
                                weights=model.weights, offset=model.offset, length=model.length, ridge=model.ridge,
                                coordinate_mean=coordinates.mean, coordinate_scale=coordinates.scale)
            curves[name + "_drift"] = estimate
            curves[name + "_rollout"] = path
        if include_weak:
            start = np.flatnonzero(validates)[0]
            hold = slice(start, start + round(HORIZON / DT) + 1)
            for name, trajectory in weak_training_inputs(values["train"], members, measurement, parameters):
                try:
                    loss, model, options = choose_weak(trajectory, members, DT, values["validation"][hold],
                                                        times[hold], validates[hold])
                except ValueError as error:
                    metrics["processes"][int(process)][name] = {"status": "failed", "reason": str(error)}
                    continue
                estimate = model.predict(scaled) * coordinates.scale
                path = coordinates.decode(rollout(model.predict, scaled[0], times[short]))
                terms = save_polynomial(out / f"process_{process}_{name}.npz", model, coordinates)
                metrics["processes"][int(process)][name] = {
                    **options, "status": "ok", "rollout_nrmse": nrmse(path, reference[short]),
                    "drift_in_support_nrmse": nrmse(estimate[support], actual[support]),
                    "validation_mse": loss, "physical_equation": terms,
                }
                curves[name + "_drift"] = estimate
                curves[name + "_rollout"] = path
        np.savez_compressed(out / f"process_{process}_predictions.npz", **curves)
        plot_data[process] = curves
    metrics["smoothed_blackout"] = {clock: state_errors(np.stack(paths, axis=1), coordinates.encode(states["test"]), ~visible)
                                    for clock, paths in smooth.items()}
    overlap_reconstruction_plot(out / "reconstruction.png", plot_data)
    metrics["status"] = "ok"
    return metrics


def run_case(out, seed, *, assignment_only=False):
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    times, states, observed, truth, visible, noise_sd = simulate(out, seed)
    coordinates = Coordinates.fit(observed["train"])
    values = {split: coordinates.encode(x) for split, x in observed.items()}
    noise_sd = noise_sd / coordinates.scale
    ticks = {split: np.flatnonzero(visible) if split == "test" else np.arange(len(times)) for split in values}
    assignments = predict_assignments(values, ticks, noise_sd, seed)
    rows = {name: scores(labels, truth)[0] for name, labels in assignments.items()}
    write_json(out / "assignments.json", rows)
    np.savez_compressed(out / "inferred_labels.npz", **{f"{name}_{split}": labels for name, v in assignments.items()
                                                      for split, labels in v.items()})
    aligned = {name: scores(assignments[name], truth)[1][assignments[name]["test"]]
               for name in ("position_mixture", "separate_motion")}
    overlap_assignment_plot(out / "assignment.png", times, states["test"], visible, observed["test"], truth["test"], aligned)
    if not assignment_only:
        metrics = {}
        for name, labels in (("inferred", assignments["separate_motion"]), ("oracle", truth)):
            try:
                metrics[name] = reconstruct(out / name, times, values, labels, states, truth, visible,
                                            coordinates, noise_sd, seed)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                metrics[name] = {"status": "failed", "reason": str(error)}
        write_json(out / "reconstruction.json", metrics)
    write_json(out / "metadata.json", {**repository_metadata(), "seed": seed, "ticks": TICKS, "dt": DT,
               "mu": MU, "frequency": FREQUENCY, "centre": CENTRE, "blackouts": BLACKOUTS,
               "assignment_only": assignment_only, "elapsed_seconds": perf_counter() - start})
    print(f"Seed {seed} test ARI " + ", ".join(f"{k}={v['test']['ari']:.3f}" for k, v in rows.items() if "test" in v), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=(11, 23, 37, 53, 71))
    parser.add_argument("--assignment-only", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for seed in args.seeds:
            run_case(args.out_dir / f"seed_{seed}", seed, assignment_only=args.assignment_only)


if __name__ == "__main__":
    main()
