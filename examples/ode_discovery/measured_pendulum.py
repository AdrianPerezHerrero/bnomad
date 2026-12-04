"""Controlled multiplexing pilot using public measured pendulum releases."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from gp_reconstruction import rollout
from linear_pilots import filter_smooth, selection_schedule
from overlap_vdp import predict_assignments, scores
from paired_clock import BLOCKS, CLOCKS, DT
from parallel_nonlinear import build_fields
from run import Coordinates, nrmse, repository_metadata, write_json
from weak_baseline import choose_weak, save_polynomial, weak_training_inputs


DATA_REPOSITORY = "https://github.com/EnzeXu/Damped_Pendulum_Dataset"
DATA_COMMIT = "cbf82673641ecd65e902ad5c38a048387649a2a0"
LENGTH_IDS = (1, 4)
LENGTH_METRES = (0.236, 0.518)
ATTEMPTS = {"train": 1, "validation": 2, "test": 3}
TICKS = 241
BLACKOUTS = ((60, 77), (140, 162), (207, 222))
HORIZON = 2.
TEMPORAL_LENGTHS = (0.12, 0.20, 0.35)


def load_recordings(source):
    records, hashes = {}, {}
    for split, attempt in ATTEMPTS.items():
        paths = []
        for length in LENGTH_IDS:
            name = f"len{length}_cond1_{attempt}.csv"
            path = source / name
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            data = np.genfromtxt(path, delimiter=",", names=True)
            if (len(data) < 5 * (TICKS - 1) + 1 or not np.allclose(np.diff(data["time"]), 0.01)
                    or not np.isclose(data["time"][0], 0.)):
                raise ValueError(f"Expected a 100 Hz source grid beginning at zero in {name}")
            take = (5 * np.arange(TICKS)).astype(int)
            array = np.column_stack((data["angle"][take], data["angular_velocity"][take]))
            if not np.isfinite(array).all():
                raise ValueError(f"Nonfinite sensor values in {name}")
            paths.append(array)
        records[split] = np.stack(paths, axis=1)
    return records, hashes


def multiplex(records, seed):
    labels = {split: selection_schedule(TICKS, seed + 10_000 * i, BLOCKS) for i, split in enumerate(ATTEMPTS)}
    currents = {name: records[name][np.arange(TICKS), selected] for name, selected in labels.items()}
    visible = np.ones(TICKS, dtype=bool)
    for start, stop in BLACKOUTS:
        visible[start:stop] = False
    currents["test"] = currents["test"][visible]
    labels["test"] = labels["test"][visible]
    return currents, labels, visible


def estimate_sensor_sd(values):
    second = np.diff(values, n=2, axis=0)
    mad = np.median(np.abs(second - np.median(second, axis=0)), axis=0)
    return (1.4826 * mad / np.sqrt(6)).clip(0.005)


def evaluate_arm(out, records, labels, reference_labels, values, coordinates, times, visible, measurement, seed,
                 *, clocks=CLOCKS, affine_em_iterations=0):
    out.mkdir(exist_ok=False)
    _, order = scores(labels, reference_labels)
    test = np.zeros_like(values["train"])
    test[visible] = values["test"]
    test_tick = times <= HORIZON
    diagnostics = {"processes": {}}
    gap_predictions = {clock: [None, None] for clock in clocks}
    if affine_em_iterations:
        gap_predictions["affine-rts"] = [None, None]
    for local, process in enumerate(order):
        if min(np.sum(labels[split] == local) for split in labels) < 3:
            return {"status": "insufficient assigned measurements"}
        train_mask = labels["train"] == local
        val_mask = labels["validation"] == local
        fields, params = build_fields(times, values["train"], labels["train"], measurement,
                                      values["validation"], val_mask, local, seed,
                                      horizon=HORIZON, lengths=TEMPORAL_LENGTHS, clocks=clocks,
                                      affine_em_iterations=affine_em_iterations)
        observed_test = np.zeros(TICKS, dtype=bool)
        observed_test[visible] = labels["test"] == local
        target = coordinates.encode(records["test"][:, process])
        predictions = {"time": times, "measured": records["test"][:, process], "blackout": ~visible}
        for clock, parameter in params.items():
            _, _, _, _, smooth, _, _ = filter_smooth(test, observed_test, *parameter[:3], measurement, *parameter[3:])
            gap_predictions[clock][process] = smooth
            predictions[clock + "_smoothed"] = coordinates.decode(smooth)
        row = {}
        for name, (field, length, loss) in fields.items():
            prediction = rollout(field.predict, target[0], times[test_tick])
            row[name] = {"test_rollout_nrmse": nrmse(prediction, target[test_tick]), "validation_mse": loss,
                         "temporal_length": length}
            predictions[name + "_rollout"] = coordinates.decode(prediction)
            np.savez_compressed(out / f"length_{LENGTH_IDS[process]}_{name}_field.npz", centres=field.centres,
                                weights=field.weights, offset=field.offset, length=field.length, ridge=field.ridge,
                                coordinate_mean=coordinates.mean, coordinate_scale=coordinates.scale)
        start = np.flatnonzero(val_mask)[0]
        validation = slice(start, min(start + round(HORIZON / DT) + 1, len(times)))
        for name, trajectory in weak_training_inputs(values["train"], train_mask, measurement, params):
            try:
                loss, model, options = choose_weak(trajectory, train_mask, DT, values["validation"][validation],
                                                    times[validation], val_mask[validation], windows=(7, 9, 13))
            except ValueError as error:
                row[name] = {"status": "failed", "reason": str(error)}
                continue
            prediction = rollout(model.predict, target[0], times[test_tick])
            terms = save_polynomial(out / f"length_{LENGTH_IDS[process]}_{name}.npz", model, coordinates)
            predictions[name + "_rollout"] = coordinates.decode(prediction)
            row[name] = {**options, "status": "ok", "test_rollout_nrmse": nrmse(prediction, target[test_tick]),
                         "validation_mse": loss, "physical_equation": terms}
        diagnostics["processes"][int(process)] = row
        np.savez_compressed(out / f"length_{LENGTH_IDS[process]}_predictions.npz", **predictions)

    target = coordinates.encode(records["test"])[~visible]
    diagnostics["gap_rmse_training_sd"] = {
        clock: float(np.sqrt(np.mean((np.stack(values, axis=1)[~visible] - target)**2)))
        for clock, values in gap_predictions.items()
    }
    diagnostics["status"] = "ok"
    return diagnostics


def run_case(out, records, hashes, seed):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    times = DT * np.arange(TICKS)
    observed, reference_labels, visible = multiplex(records, seed)
    coordinates = Coordinates.fit(observed["train"])
    values = {name: coordinates.encode(x) for name, x in observed.items()}
    sensor_sd = estimate_sensor_sd(values["train"])
    ticks = {split: np.flatnonzero(visible) if split == "test" else np.arange(TICKS) for split in values}
    assigned = predict_assignments(values, ticks, sensor_sd, seed)
    assignment_metrics = {name: scores(prediction, reference_labels)[0] for name, prediction in assigned.items()}
    comparison = {}
    for name, labels in (("known", reference_labels), ("inferred", assigned["separate_motion"])):
        try:
            comparison[name] = evaluate_arm(out / name, records, labels, reference_labels, values, coordinates,
                                            times, visible, np.diag(sensor_sd**2), seed)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            comparison[name] = {"status": "failed", "reason": str(error)}
    write_json(out / "metrics.json", {"assignment": assignment_metrics, "reconstruction": comparison})
    write_json(out / "metadata.json", {**repository_metadata(), "source_repository": DATA_REPOSITORY,
               "source_commit": DATA_COMMIT, "source_sha256": hashes, "seed": seed, "dt": DT,
               "ticks": TICKS, "rollout_seconds": HORIZON, "blackouts": BLACKOUTS,
               "length_metres": LENGTH_METRES, "attempts": ATTEMPTS, "noise_sd_standardized": sensor_sd.tolist(),
               "elapsed_seconds": perf_counter() - start})
    np.savez_compressed(out / "observed.npz", time=times, visible_test=visible, **observed)
    np.savez_compressed(out / "assignments.npz", **{f"known_{name}": v for name, v in reference_labels.items()},
                        **{f"inferred_{name}": v for name, v in assigned["separate_motion"].items()})
    print(f"Measured pendulum seed {seed}: " + ", ".join(f"{key} {v['status']}" for key, v in comparison.items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 37, 71))
    args = parser.parse_args()
    recordings, hashes = load_recordings(args.source)
    with threadpool_limits(limits=1):
        for seed in args.seeds:
            run_case(args.out_dir / f"seed_{seed}", recordings, hashes, seed)


if __name__ == "__main__":
    main()
