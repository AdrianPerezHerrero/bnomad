"""Weak-form sparse polynomial benchmarks on the saved Van der Pol trials."""

import argparse
from dataclasses import dataclass
from math import comb, prod
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import simpson
from sklearn.preprocessing import PolynomialFeatures
from threadpoolctl import threadpool_limits

from gp_reconstruction import rollout, validation_score
from linear_pilots import filter_smooth
from paired_clock import conditional_fit
from run import Coordinates, load_array, nrmse, repository_metadata, write_json


@dataclass(frozen=True)
class SparsePolynomial:
    powers: np.ndarray
    coefficients: np.ndarray

    def predict(self, state):
        x = np.atleast_2d(state)
        return np.prod(x[:, None, :]**self.powers, axis=-1) @ self.coefficients

    def in_physical_units(self, coordinates):
        """Change variables from standardized state and derivative to measured units."""
        terms = np.zeros_like(self.coefficients)
        for i, order in enumerate(self.powers):
            for j, power in enumerate(self.powers):
                if np.any(power > order):
                    continue
                expansion = prod(comb(int(a), int(b)) for a, b in zip(order, power))
                expansion *= np.prod((-coordinates.mean)**(order - power) / coordinates.scale**order)
                terms[j] += expansion * self.coefficients[i] * coordinates.scale
        return SparsePolynomial(self.powers, terms)


def weak_system(states, members, dt, window, *, feature_map=None):
    """Integrate smooth compact tests over runs of retained, consecutive ticks."""
    all_windows = np.lib.stride_tricks.sliding_window_view(members, window)
    starts = np.flatnonzero(all_windows.all(axis=1))
    index = starts[:, None] + np.arange(window)
    if feature_map is None:
        transform = PolynomialFeatures(3)
        design = transform.fit_transform(states)
        powers = transform.powers_
    else:
        design, powers = feature_map(states), None
    radius = dt * (window - 1) / 2
    s = np.linspace(-1., 1., window)
    phi = (1. - s**2)**3
    derivative = -6. * s * (1. - s**2)**2 / radius
    weak_x = simpson(design[index] * phi[None, :, None], dx=dt, axis=1)
    weak_y = -simpson(states[index] * derivative[None, :, None], dx=dt, axis=1)
    return weak_x, weak_y, powers


def sparse_regression(design, targets, threshold, ridge):
    """Sequential thresholded least squares in a column-normalized weak system."""
    scale = np.linalg.norm(design, axis=0).clip(1e-12)
    normalized = design / scale
    coefficients = np.zeros((design.shape[1], targets.shape[1]))
    for j, target in enumerate(targets.T):
        active = np.ones(design.shape[1], dtype=bool)
        limit = threshold * np.linalg.norm(target)
        for _ in range(len(active) + 1):
            if not active.any():
                break
            kept = normalized[:, active]
            regularized = kept.T @ kept + ridge * np.eye(kept.shape[1])
            fit = np.linalg.solve(regularized, kept.T @ target)
            keep = np.abs(fit) >= limit
            if keep.all():
                coefficients[active, j] = fit / scale[active]
                break
            active[active] = keep
    return coefficients


def choose_weak(states, members, dt, validation, validation_times, validation_mask, *, windows=(7, 9, 13, 19)):
    best = None
    for window in windows:
        design, target, powers = weak_system(states, members, dt, window)
        if len(design) < len(powers):
            continue
        for ridge in (1e-4, 0.003, 0.03):
            for threshold in (0., 0.02, 0.05, 0.1):
                model = SparsePolynomial(powers, sparse_regression(design, target, threshold, ridge))
                loss = validation_score(model.predict, validation, validation_times, validation_mask)
                if np.isfinite(loss) and (best is None or loss < best[0]):
                    best = loss, model, {"window_ticks": window, "threshold": threshold,
                                         "ridge": ridge, "weak_rows": len(design)}
    if best is None:
        raise ValueError("No admissible weak form candidate on consecutive observed windows")
    return best


def smoothed_training(states, members, measurement, seed):
    parameters = conditional_fit(states, members, np.sqrt(np.diag(measurement)), seed, "physical-clock")
    prior = states[members].mean(axis=0)
    covariance = np.eye(states.shape[1])
    *_, posterior, _, _ = filter_smooth(states, members, *parameters, measurement, prior, covariance)
    return posterior


def weak_training_inputs(states, members, measurement, parameters):
    """Yield raw and reconstructed trajectories for the same retained weak windows."""
    yield "weak_sparse", states
    for smoother, method in (("physical-clock", "bnomad_weak_sparse"), ("affine-rts", "affine_weak_sparse")):
        if smoother in parameters:
            A, b, Q, prior, covariance = parameters[smoother]
            *_, smooth, _, _ = filter_smooth(states, members, A, b, Q, measurement, prior, covariance)
            yield method, smooth


def save_polynomial(path, model, coordinates):
    physical = model.in_physical_units(coordinates)
    np.savez_compressed(path, powers=physical.powers, coefficients=physical.coefficients)
    return [{"powers": p.tolist(), "coefficient": c.tolist()} for p, c in zip(physical.powers, physical.coefficients)
            if np.any(np.abs(c) > 1e-10)]


def compare_trial(source, out):
    from overlap_vdp import HORIZON, scores

    began = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    observed = load_array(source / "observed.npz")
    truth = load_array(source / "truth.npz")
    inferred = load_array(source / "inferred_labels.npz")
    seed = int(source.name.split("_")[-1])
    coordinates = Coordinates.fit(observed["train"])
    values = {name: coordinates.encode(observed[name]) for name in ("train", "validation", "test")}
    reference_labels = {name: truth[name + "_observed_label"] for name in values}
    times = observed["times"]
    dt = times[1] - times[0]
    measurement = np.diag((observed["noise_sd"] / coordinates.scale)**2)
    outcomes = {}
    for arm in ("inferred", "oracle"):
        labels = ({name: inferred["separate_motion_" + name] for name in values}
                  if arm == "inferred" else reference_labels)
        _, order = scores(labels, reference_labels)
        results = {}
        for local, process in enumerate(order):
            members = labels["train"] == local
            validate = labels["validation"] == local
            start = np.flatnonzero(validate)[0]
            hold = slice(start, min(start + round(HORIZON / dt) + 1, len(times)))
            truth_data = load_array(source / arm / f"process_{process}_predictions.npz")
            reference = truth_data["states"]
            support = truth_data["in_support"]
            period = times <= HORIZON
            encoded = coordinates.encode(reference)
            smooth = smoothed_training(values["train"], members, measurement, seed)
            estimates = {}
            for name, trajectory in (("weak_sparse", values["train"]), ("bnomad_weak_sparse", smooth)):
                try:
                    loss, model, settings = choose_weak(trajectory, members, dt, values["validation"][hold],
                                                        times[hold], validate[hold])
                except ValueError as error:
                    estimates[name] = {"status": "failed", "reason": str(error)}
                    continue
                derivative = model.predict(encoded) * coordinates.scale
                forecast = coordinates.decode(rollout(model.predict, encoded[0], times[period]))
                terms = save_polynomial(out / f"{arm}_process_{process}_{name}.npz", model, coordinates)
                estimates[name] = {**settings, "status": "ok", "in_support_nrmse": nrmse(derivative[support], truth_data["true_drift"][support]),
                                   "rollout_nrmse": nrmse(forecast, reference[period]), "validation_mse": loss,
                                   "physical_equation": terms}
            results[int(process)] = estimates
        outcomes[arm] = results
    write_json(out / "metrics.json", outcomes)
    write_json(out / "metadata.json", {**repository_metadata(), "seed": seed, "dt": float(dt),
               "reference_trial": source.name, "elapsed_seconds": perf_counter() - began})
    print(f"Weak-form benchmark completed for seed {seed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 23, 37, 53, 71))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for seed in args.seeds:
            name = f"seed_{seed}"
            compare_trial(args.source / name, args.out_dir / name)


if __name__ == "__main__":
    main()
