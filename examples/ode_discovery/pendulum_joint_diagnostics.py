"""Separate state labels, derivative labels, and mechanical kinematics in the pendulum benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter
from threadpoolctl import threadpool_limits

from expanded_benchmark_data import load_trial
from gap_length_benchmark import LEVELS, MEASURED_SEEDS
from gp_reconstruction import choose_field, rollout
from joint_velocity_benchmark import fit_integrated_chain, fit_joint
from kalman_sindy_reference import fit_brownian
from linear_pilots import filter_smooth
from run_full_benchmark import RESULTS, configure_imports


DT_CHAIN = np.array([[1., 1., 1 / 2], [0., 1., 1.], [0., 0., 1.]])
JERK_NOISE = np.array([[1 / 20, 1 / 8, 1 / 6], [1 / 8, 1 / 3, 1 / 2], [1 / 6, 1 / 2, 1.]])
FORMULAS = {
    "joint_direct": "Joint RTS states and direct derivatives",
    "temporal_states": "Temporal GP states and direct derivatives",
    "temporal_derivatives": "Joint RTS states and temporal GP derivatives",
    "joint_temporal": "Temporal GP states and derivatives",
    "joint_exact_field": "Joint RTS labels, exact angle equation in field",
    "kinematic_direct": "Kinematic RTS states and direct derivatives",
    "kinematic_exact_field": "Kinematic RTS labels, exact angle equation in field",
    "kinematic_temporal": "Kinematic RTS followed by a temporal GP",
}


def fit_kinematic(train, test, train_mask, test_mask, noise, brownian, slopes, coords, dt):
    """Observe angles and rates in the same chain and infer latent accelerations."""
    rate_scale = dt * coords.scale[2:] / coords.scale[:2]
    rate_offset = dt * coords.mean[2:] / coords.scale[:2]
    change = np.r_[np.ones(2), rate_scale]
    offset = np.r_[np.zeros(2), rate_offset]
    y = train * change + offset
    initial_acceleration = dt * rate_scale * slopes[:, 2:]
    initial = np.column_stack((brownian * change + offset, initial_acceleration))
    H = np.eye(6)[:4]
    R = np.diag((change * noise)**2)
    prior = np.r_[y[train_mask].mean(axis=0), np.zeros(2)]
    P = np.diag(np.maximum(initial.var(axis=0), np.r_[np.ones(2), np.full(2, 1e-4), np.full(2, 1e-8)]))
    fit = fit_integrated_chain(y, train_mask, R, H, initial, prior, P, DT_CHAIN, JERK_NOISE,
                               initial_ridge=1e-8, covariance_floor=1e-12)

    def reconstruct(values, keep):
        mean = filter_smooth(values * change + offset, keep, *fit, R, prior, P, H=H)[4]
        states = (mean[:, :4] - offset) / change
        derivatives = np.column_stack((mean[:, 2:4], mean[:, 4:] / rate_scale)) / dt
        return states, derivatives

    return reconstruct(train, train_mask), reconstruct(test, test_mask)


def evaluate(trial, coords, masks, noise, previous, save_predictions):
    from parallel_nonlinear import temporal_candidates
    from run import nrmse

    train, validation, test = map(coords.encode, trial.states)
    train_mask, test_mask = masks
    dt = trial.dt
    times = dt * np.arange(len(train))
    grid = dt * np.arange(round(trial.horizon / dt) + 1)
    starts = np.linspace(0, len(test) - len(grid), 3, dtype=int)
    R = np.diag(noise**2)
    brownian, slopes, _ = fit_brownian(train, train_mask, dt)
    fit, H, prior, P = fit_joint(train, train_mask, R, train[train_mask].mean(axis=0), brownian, slopes, dt)
    m, m_test = [filter_smooth(x, keep, *fit, R, prior, P, H=H)[4]
                 for x, keep in zip((train, test), masks)]
    state, derivative = m[:, :4], m[:, 4:] / dt
    test_state, test_derivative = m_test[:, :4], m_test[:, 4:] / dt
    kin_train, kin_test = fit_kinematic(train, test, *masks, noise, brownian, slopes, coords, dt)
    kin_state, kin_derivative = kin_train
    width = previous["joint_temporal_gp"]["gp"]["label_setting_seconds"]

    def temporal(values):
        return next(temporal_candidates(times, values, np.full(4, .01), times, (width,)))[1:]

    t_state, t_derivative = temporal(state)
    kt_state, kt_derivative = temporal(kin_state)

    def exact_angles(values):
        return (values[:, 2:] * coords.scale[2:] + coords.mean[2:]) / coords.scale[:2]

    def constrain_field(field):
        def predict(values):
            values = np.atleast_2d(values)
            return np.column_stack((exact_angles(values), field.predict(values)[:, 2:]))
        return predict

    candidates = {
        "joint_direct": (state, derivative),
        "temporal_states": (t_state, derivative),
        "temporal_derivatives": (state, t_derivative),
        "joint_temporal": (t_state, t_derivative),
        "joint_exact_field": (state, derivative),
        "kinematic_direct": (kin_state, kin_derivative),
        "kinematic_exact_field": (kin_state, kin_derivative),
        "kinematic_temporal": (kt_state, kt_derivative),
    }
    # The held-out acceleration reference is a numerical proxy from the
    # recorded rates. Restrict in-gap scoring to wholly withheld stencils.
    reference_accel = savgol_filter(test[:, 2:], 9, 3, deriv=1, delta=dt, axis=0)
    interiors = np.convolve(~test_mask, np.ones(9, dtype=int), mode="same") == 9
    assert interiors.any()
    gap = ~test_mask
    reconstruction = {}
    traces = {"test_state_reference": test, "test_visible": test_mask, "acceleration_proxy": reference_accel,
              "time": times, "rollout_times": grid, "rollout_reference": test[starts[0]:starts[0]+len(grid)]}
    for name, mean, vel in (("joint", test_state, test_derivative), ("kinematic", *kin_test)):
        reconstruction[name] = {
            "gap_state_rmse": float(np.sqrt(np.mean((mean[gap] - test[gap])**2))),
            "gap_angle_derivative_nrmse": nrmse(vel[gap, :2], exact_angles(test)[gap]),
            "gap_acceleration_proxy_nrmse": nrmse(vel[interiors, 2:], reference_accel[interiors]),
        }
        if save_predictions:
            traces[f"{name}_states"] = mean
            traces[f"{name}_derivatives"] = vel
    scores = {}
    for name, (x, v) in candidates.items():
        adapter = constrain_field if name.endswith("_exact_field") else None
        try:
            field, _, loss = choose_field([(width, x, v)], validation[:len(grid)], grid, prediction_map=adapter)
        except RuntimeError:
            scores[name] = {"status": "validation_failed", "rollout_nrmse": None}
            continue
        predict = field.predict if adapter is None else adapter(field)
        paths = [rollout(predict, test[start], grid) for start in starts]
        errors = [nrmse(path, test[start:start+len(grid)]) for start, path in zip(starts, paths)]
        complete = None not in errors
        slopes_at_test = predict(test)
        scores[name] = {
            "status": "ok" if complete else "rollout_failed", "rollout_nrmse": float(np.mean(errors)) if complete else None,
            "validation_mse": loss, "label_angle_mismatch": nrmse(v[:, :2], exact_angles(x)),
            "field_angle_nrmse": nrmse(slopes_at_test[:, :2], exact_angles(test)),
            "field_acceleration_proxy_nrmse": nrmse(slopes_at_test[4:-4, 2:], reference_accel[4:-4]),
            "field_ridge": field.ridge, "field_length": field.length.tolist(), "rollout_errors": errors,
        }
        if save_predictions:
            traces[f"rollout_{name}"] = paths[0]
    for name, archived in (("joint_direct", "joint_affine"), ("joint_temporal", "joint_temporal_gp")):
        np.testing.assert_allclose(scores[name]["rollout_nrmse"], previous[archived]["gp"]["rollout_nrmse"],
                                   rtol=1e-7, atol=1e-9)
    return {"reconstruction": reconstruction, "fields": scores,
            "original_rollout_nrmse": previous["affine_temporal_gp"]["gp"]["rollout_nrmse"]}, traces


def task(fold, seed, source, vendor, previous, out):
    configure_imports(vendor)
    from run import Coordinates, write_json

    folder = Path(f"fold_{fold}") / f"seed_{seed}"
    old = previous / "cases" / "double_pendulum" / folder
    baseline = json.loads((old / "metrics.json").read_text(encoding="utf-8"))["conditions"]
    trial = load_trial("double_pendulum", fold, source)
    target = out / "cases" / folder
    target.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1), np.load(old / "masks.npz") as data:
        training, test = data["train_masks"], data["test_masks"]
        coords = Coordinates.fit(trial.states[0][np.logical_and.reduce(training)])
        np.testing.assert_array_equal(data["training_scale"], coords.scale)
        conditions = {}
        for width, train_mask, test_mask in zip(LEVELS, training, test):
            save = seed == 0 and width == "long"
            conditions[width], traces = evaluate(trial, coords, (train_mask, test_mask), data["measurement_sd"],
                                                 baseline[width], save)
            if save:
                np.savez_compressed(target / "long_paths.npz", **traces)
        write_json(target / "metrics.json", {"fold": fold, "seed": seed, "source": trial.source,
                                            "conditions": conditions})
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--source", type=Path, default=RESULTS / "expanded_benchmark" / "source")
    parser.add_argument("--vendor", type=Path, default=RESULTS / "expanded_benchmark" / "vendor")
    parser.add_argument("--previous", type=Path, default=RESULTS / "joint_velocity")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "joint_velocity" / "pendulum_diagnostics")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(task, fold, seed, args.source, args.vendor, args.previous, args.out_dir)
                for fold, seed in product((1, 2, 3), MEASURED_SEEDS)]
        for job in jobs:
            print(job.result(), flush=True)


if __name__ == "__main__":
    main()
