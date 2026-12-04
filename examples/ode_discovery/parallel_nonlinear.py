"""Test whether the paired-clock advantage carries into nonlinear GP fields."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial import cKDTree
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from gp_reconstruction import choose_field, rollout, temporal_operator
from linear_pilots import filter_smooth, oracle_lds, selection_schedule
from paired_clock import (
    BLACKOUTS, BLOCKS, CLOCKS, DT, PASSES, TICKS, conditional_fit, fit_position_mixture,
    physical_step_parameters, state_errors,
)
from run import Coordinates, nrmse, repository_metadata, write_json


FREQUENCIES = (1.0, 1.8)
DAMPING = (0.02, 0.04)
EQUILIBRIA = (-1.0, 1.0)
CUBIC = 0.8
INITIAL = {
    "train": ((-0.46, 0.22), (0.44, 0.15)),
    "validation": ((-0.58, -0.31), (1.39, -0.45)),
    "test": ((-0.72, -0.37), (1.35, 0.47)),
}
LENGTHS = (0.45, 0.75, 1.05)


def drift(states, process):
    position, velocity = np.moveaxis(states, -1, 0)
    displacement = position - EQUILIBRIA[process]
    frequency = FREQUENCIES[process]
    acceleration = -frequency**2 * (displacement + CUBIC * displacement**3)
    acceleration -= 2 * DAMPING[process] * frequency * velocity
    return np.stack((velocity, acceleration), axis=-1)


def paths_at(times, starts):
    states = []
    for process, initial in enumerate(starts):
        result = solve_ivp(lambda _, x: drift(x, process), (0, times[-1]), initial, t_eval=times,
                           method="DOP853", rtol=1e-10, atol=1e-12)
        if not result.success:
            raise RuntimeError(result.message)
        states.append(result.y.T)
    return np.stack(states, axis=1)


def simulate(out, seed):
    ticks = np.arange(TICKS)
    times = ticks * DT
    truth = {split: paths_at(times, starts) for split, starts in INITIAL.items()}
    labels = {split: selection_schedule(TICKS, seed + 10_000 * i, BLOCKS)
              for i, split in enumerate(("train", "test", "validation"))}
    signals = {split: truth[split][ticks, labels[split]] for split in truth}
    noise_sd = 0.05 * signals["train"].std(axis=0)
    noise_seeds = np.random.SeedSequence([seed, 4]).spawn(len(signals))
    for (split, values), noise_seed in zip(signals.items(), noise_seeds):
        signals[split] = values + np.random.default_rng(noise_seed).normal(scale=noise_sd, size=values.shape)
    reveal = np.ones(TICKS, dtype=bool)
    for start, end in BLACKOUTS:
        reveal[start:end] = False
    signals["test"] = signals["test"][reveal]
    np.savez_compressed(out / "observed.npz", time=times, visible_test=reveal, noise_sd=noise_sd, **signals)
    np.savez_compressed(out / "truth.npz", **truth, **{split + "_label": value for split, value in labels.items()})
    return times, signals, truth, labels, noise_sd, reveal


def temporal_candidates(times, values, noise_sd, query, lengths=LENGTHS):
    for length in lengths:
        states, velocity = [], []
        for i, noise in enumerate(noise_sd):
            H, D, *_ = temporal_operator(times, length, noise**2, query=query)
            states.append(H @ values[:, i])
            velocity.append(D @ values[:, i])
        yield length, np.column_stack(states), np.column_stack(velocity)


def build_fields(times, values, labels, measurement, validation, validation_members, process, seed,
                 *, horizon=None, lengths=LENGTHS, clocks=CLOCKS, affine_em_iterations=0):
    members = labels == process
    indices = np.flatnonzero(members)
    keep = slice(indices[0], indices[-1] + 1)
    query = times[keep]
    noise_sd = np.sqrt(np.diag(measurement))
    prior = values[members].mean(axis=0)
    covariance = np.eye(len(prior))
    val_start = np.flatnonzero(validation_members)[0]
    horizon = 2 * np.pi / FREQUENCIES[process] if horizon is None else horizon
    val_end = min(val_start + round(horizon / DT) + 1, len(times))
    hold = slice(val_start, val_end)
    candidates = {"direct_temporal_gp": temporal_candidates(times[members], values[members], noise_sd, query, lengths)}
    latest = {}
    for clock in clocks:
        fit = conditional_fit(values, members, noise_sd, seed, clock)
        spacing = DT if clock == "physical-clock" else float(np.diff(times[members]).mean())
        latest[clock] = (*physical_step_parameters(fit, spacing), prior, covariance)
    if affine_em_iterations:
        fit = oracle_lds(values, members, noise_sd, iterations=affine_em_iterations)
        latest["affine-rts"] = (*fit, prior, covariance)
    for name, (A, b, Q, prior, covariance) in latest.items():
        _, _, _, _, smoothed, _, _ = filter_smooth(values[keep], members[keep], A, b, Q, measurement, prior, covariance)
        candidates[name] = temporal_candidates(query, smoothed, np.full(len(prior), 0.01), query, lengths)
    selected = {name: choose_field(options, validation[hold], times[hold], validation_mask=validation_members[hold])
                for name, options in candidates.items()}
    return selected, latest


def run_case(out, seed):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    times, signals, truth, true_labels, noise_sd, reveal = simulate(out, seed)
    coordinates = Coordinates.fit(signals["train"])
    values = {split: coordinates.encode(signal) for split, signal in signals.items()}
    # Fit one assignment model from training, then decode validation and test separately.
    mixture, order = fit_position_mixture(values["train"], seed)
    assignments, val_labels, test_labels = (
        np.argmax(mixture.predict_proba(values[split][:, :1])[:, order], axis=1)
        for split in ("train", "validation", "test")
    )
    np.savez_compressed(out / "assignments.npz", train=assignments, validation=val_labels, test=test_labels)
    np.savez_compressed(out / "coordinates.npz", mean=coordinates.mean, scale=coordinates.scale)
    test_observations = np.zeros_like(values["train"])
    test_observations[reveal] = values["test"]
    measurement = np.diag((noise_sd / coordinates.scale)**2)
    metrics = {"adjusted_rand": {
        split: float(adjusted_rand_score(true_labels[split] if split != "test" else true_labels[split][reveal], estimate))
        for split, estimate in (("train", assignments), ("validation", val_labels), ("test", test_labels))
    }, "processes": {}}
    estimates = {clock: [] for clock in CLOCKS}
    for process in (0, 1):
        fitted, parameters = build_fields(times, values["train"], assignments, measurement,
                                          values["validation"], val_labels == process, process, seed)
        reference = truth["test"][:, process]
        scaled = coordinates.encode(reference)
        target = drift(reference, process)
        support = cKDTree(values["train"][assignments == process]).query(scaled)[0] <= 0.25
        rows = {"test_support_fraction": float(support.mean())}
        curves = {"time": times, "states": reference, "true_drift": target, "in_support": support}
        has_test = np.zeros(TICKS, dtype=bool)
        has_test[reveal] = test_labels == process
        for clock, (A, b, Q, prior, covariance) in parameters.items():
            _, _, _, _, smooth, _, _ = filter_smooth(test_observations, has_test, A, b, Q,
                                                    measurement, prior, covariance)
            estimates[clock].append(smooth)
        for name, (field, length, val_score) in fitted.items():
            np.savez_compressed(out / f"process_{process}_{name}_field.npz", centres=field.centres,
                                weights=field.weights, offset=field.offset, length=field.length, ridge=field.ridge,
                                coordinate_mean=coordinates.mean, coordinate_scale=coordinates.scale)
            prediction = field.predict(scaled) * coordinates.scale
            period = times <= 2 * np.pi / FREQUENCIES[process]
            forecast = coordinates.decode(rollout(field.predict, scaled[0], times[period]))
            rows[name] = {"field_nrmse_in_support": nrmse(prediction[support], target[support]),
                          "field_nrmse_out_of_support": nrmse(prediction[~support], target[~support]),
                          "rollout_nrmse_1_period": nrmse(forecast, reference[period]),
                          "validation_mse": val_score, "time_length_seconds": length,
                          "field_length": field.length.tolist(), "field_ridge": field.ridge}
            curves[name + "_drift"] = prediction
            curves[name + "_rollout"] = forecast
        metrics["processes"][process] = rows
        np.savez_compressed(out / f"process_{process}_test_predictions.npz", **curves)
    standardized = coordinates.encode(truth["test"])
    metrics["smoothed_blackout"] = {clock: state_errors(np.stack(states, axis=1), standardized, ~reveal)
                                    for clock, states in estimates.items()}
    write_json(out / "metrics.json", metrics)
    write_json(out / "metadata.json", {**repository_metadata(), "seed": seed, "noise_fraction": 0.05, "ticks": TICKS,
               "dt": DT, "batch_passes": PASSES, "cubic": CUBIC, "FREQUENCIES": FREQUENCIES,
               "initial_states": INITIAL, "blackouts": BLACKOUTS, "elapsed_seconds": perf_counter() - start})
    print(f"Nonlinear seed {seed} finished", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=(11, 37, 71))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for seed in args.seeds:
            run_case(args.out_dir / f"seed_{seed}", seed)


if __name__ == "__main__":
    main()
