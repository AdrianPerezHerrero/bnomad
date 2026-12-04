"""Infer one-cycle energy dissipation from masked measured pendulum releases."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from scipy.signal import find_peaks, savgol_filter
from threadpoolctl import threadpool_limits

from gap_length_benchmark import MEASURED_SEEDS, fixed_gaps
from kalman_sindy_reference import fit_brownian
from run_full_benchmark import RESULTS, configure_imports


DT = .05
STRIDE = 5
SETTINGS = {"air": "len1_cond1", "baffle": "len1_cond3"}
AMPLITUDE_BAND = (.58, .65)


def recordings(setting, root):
    values, hashes = [], {}
    for attempt in (1, 2, 3):
        path = root / f"{SETTINGS[setting]}_{attempt}.csv"
        table = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")
        if len(table) != 6000 or not np.allclose(np.diff(table["time"]), .01):
            raise ValueError(f"Unexpected native clock in {path}")
        values.append(np.column_stack((table["angle"], table["angular_velocity"])))
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
    return values, hashes


def cycles(states):
    """Read loss between like-signed turning angles from the full reference."""
    theta = savgol_filter(states[:, 0], 9, 3)
    records = []
    for sign in (-1., 1.):
        oriented = sign * theta
        peaks = find_peaks(oriented, prominence=.025, distance=60, height=.1)[0]
        peaks = peaks[peaks >= 20]
        for first, second in zip(peaks[:-1], peaks[1:]):
            if 60 <= second - first <= 150 and oriented[first] >= .20:
                loss = 1. - (1. - np.cos(theta[second])) / (1. - np.cos(theta[first]))
                records.append((first, second, theta[first], loss))
    return np.asarray(sorted(records))


def cycle_prediction(predict, coords, angles):
    """Find the next same-side turn without assimilating any later observation."""
    step = .01
    states = coords.encode(np.column_stack((angles, np.zeros_like(angles))))
    sign = np.sign(angles)
    result = np.full(len(angles), np.nan)
    pending = np.ones(len(angles), dtype=bool)
    for tick in range(1, 151):
        active = np.flatnonzero(pending)
        if not len(active):
            break
        x = states[active]
        k1 = predict(x)
        k2 = predict(x + step * k1 / 2)
        k3 = predict(x + step * k2 / 2)
        k4 = predict(x + step * k3)
        new = x + step * (k1 + 2*k2 + 2*k3 + k4) / 6
        valid = np.isfinite(new).all(axis=1) & (np.abs(new).max(axis=1) <= 100.)
        pending[active[~valid]] = False
        if tick >= 60:
            prior, after = coords.decode(x), coords.decode(new)
            z = sign[active]
            turning = valid & (prior[:, 1]*z > 0) & (after[:, 1]*z <= 0) & (after[:, 0]*z > 0)
            indices = active[turning]
            frac = prior[turning, 1] / (prior[turning, 1] - after[turning, 1])
            peak = prior[turning, 0] + frac * (after[turning, 0] - prior[turning, 0])
            result[indices] = 1. - (1. - np.cos(peak)) / (1. - np.cos(angles[indices]))
            pending[indices] = False
        states[active] = new
    return result


def obey_kinematics(predict, coords):
    def wrapped(encoded):
        x = np.atleast_2d(encoded)
        return np.column_stack(((x[:, 1] * coords.scale[1] + coords.mean[1]) / coords.scale[0],
                                predict(x)[:, 1]))
    return wrapped


@dataclass(frozen=True)
class DragField:
    coords: object
    coefficients: np.ndarray

    def features(self, encoded):
        theta, speed = self.coords.decode(np.atleast_2d(encoded)).T
        columns = (-np.sin(theta), -speed, -np.abs(speed)*speed)[:len(self.coefficients)]
        return np.column_stack(columns) / self.coords.scale[1]

    def predict(self, encoded):
        values = np.atleast_2d(encoded)
        speed = values[:, 1] * self.coords.scale[1] + self.coords.mean[1]
        return np.column_stack((speed / self.coords.scale[0], self.features(values) @ self.coefficients))


def fit_drag(track, mask, coords, quadratic, validation, times):
    from gp_reconstruction import validation_score
    from weak_baseline import weak_system

    basis = DragField(coords, np.zeros(3 if quadratic else 2))
    best = None
    for width in (7, 11, 15, 21):
        design, target, _ = weak_system(track, mask, DT, width, feature_map=basis.features)
        if len(design) < design.shape[1]:
            continue
        estimate = lsq_linear(design, target[:, 1], bounds=(0., np.inf)).x
        field = DragField(coords, estimate)
        score = validation_score(field.predict, validation, times)
        if np.isfinite(score) and (best is None or score < best[0]):
            best = score, field.predict, {"weak_window": width, "coefficients": estimate.tolist()}
    return best


def evaluate(training, validation, test, seed, lengths=(1.5, 2.5, 4., 6.)):
    from expanded_benchmark import estimate_noise
    from gp_reconstruction import choose_field
    from linear_pilots import filter_smooth, oracle_lds
    from parallel_nonlinear import temporal_candidates
    from run import Coordinates

    train = training[::STRIDE]
    mask = fixed_gaps(len(train), 18, seed)
    ticks = DT * np.arange(len(train))
    coords = Coordinates.fit(train[mask])
    encoded = coords.encode(train)
    prefix = min(40, len(train)//9)
    sensor = estimate_noise(encoded[:prefix], np.ones(prefix, dtype=bool))
    brownian, _, _ = fit_brownian(encoded, mask, DT)
    fit = oracle_lds(encoded, mask, sensor, iterations=100)
    *_, affine, _, _ = filter_smooth(encoded, mask, *fit, np.diag(sensor**2), encoded[mask].mean(axis=0), np.eye(2))

    # Use complete independent validation windows across the free decay.
    validation_ds = coords.encode(validation[::STRIDE])
    times = DT * np.arange(23)
    windows = np.stack([validation_ds[i:i + len(times)]
                        for i in (9, 39, 115, 237, 443, 697)])
    methods = {}
    coords_map = lambda model: obey_kinematics(model.predict, coords)
    for key, track in {"direct": encoded, "brownian": brownian, "affine": affine}.items():
        observed = mask if key == "direct" else np.ones(len(mask), dtype=bool)
        noise = sensor if key == "direct" else np.full(2, .01)
        candidates = temporal_candidates(ticks[observed], track[observed], noise, ticks, DT * np.asarray(lengths))
        try:
            field, width, score = choose_field(candidates, windows, times, prediction_map=coords_map)
            methods[key + "_gp"] = score, coords_map(field), {"temporal_length": float(width)}
        except RuntimeError:
            methods[key + "_gp"] = None
    for name, track in (("raw", encoded), ("affine", affine)):
        for quadratic in (False, True):
            label = "quadratic" if quadratic else "linear"
            methods[name + "_" + label] = fit_drag(track, mask, coords, quadratic, windows, times)

    measured = cycles(test)
    if not len(measured):
        raise ValueError("No complete measured cycles")
    result = {}
    angles, loss = measured[:, 2:].T
    lo, hi = AMPLITUDE_BAND
    common = (np.abs(angles) >= lo) & (np.abs(angles) <= hi)
    amplitudes = np.linspace(.2, .95, 76)
    grid = np.r_[-amplitudes, amplitudes]
    for key, estimator in methods.items():
        if estimator is None:
            result[key] = None
            continue
        score, predict, settings = estimator
        estimate = cycle_prediction(predict, coords, np.r_[angles, grid])
        predictions, curve = estimate[:len(angles)], estimate[len(angles):]
        valid = np.isfinite(predictions)
        matched = valid & common
        both = np.isfinite(curve[:len(amplitudes)]) & np.isfinite(curve[len(amplitudes):])
        average = (curve[:len(amplitudes)] + curve[len(amplitudes):])/2
        result[key] = {
            **settings, "validation_mse": score,
            "cycles_completed": int(valid.sum()), "target_cycles": int(common.sum()),
            "target_cycles_completed": int(matched.sum()),
            "cycle_loss_prediction": [float(x) if np.isfinite(x) else None for x in predictions],
            "median_absolute_error": float(np.median(np.abs(predictions[valid] - loss[valid]))) if valid.any() else None,
            "band_absolute_error": float(np.median(np.abs(predictions[matched] - loss[matched]))) if matched.any() else None,
            "band_predicted_loss": float(np.median(predictions[matched])) if matched.any() else None,
            "band_observed_loss_same_cycles": float(np.median(loss[matched])) if matched.any() else None,
            "loss_curve": [float(x) if ok else None for x, ok in zip(average, both)],
        }
    starts = np.abs(cycles(training)[:, 2])
    return {"missing_train": int((~mask).sum()), "train_ticks": len(mask), "gap_seconds": float(DT*(~mask).sum()/18),
            "curve_amplitudes": amplitudes.tolist(), "training_amplitude_range": [float(starts.min()), float(starts.max())],
            "observed_cycles": measured.tolist(), "band_cycles": int(common.sum()),
            "band_observed_loss": float(np.median(loss[common])) if common.any() else None,
            "methods": result}, mask


def task(setting, release, seed, root, out, vendor):
    configure_imports(vendor)
    from run import write_json

    location = out / setting / f"release_{release}" / f"seed_{seed}" / "metrics.json"
    if location.exists():
        return location, "reused"
    with threadpool_limits(limits=1):
        attempts, hashes = recordings(setting, root)
        training, validation, test = (attempts[(release + offset) % 3] for offset in (0, 1, -1))
        report, mask = evaluate(training, validation, test, seed)
        location.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(location.with_name("mask.npz"), mask=mask)
        write_json(location, {"setting": setting, "test_release": release, "seed": seed, "source_sha256": hashes,
                              "amplitude_band": AMPLITUDE_BAND, **report})
    return location, "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", nargs="+", choices=SETTINGS, default=tuple(SETTINGS))
    parser.add_argument("--seeds", nargs="+", type=int, default=MEASURED_SEEDS)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--air", type=Path, default=RESULTS / "external_damped_pendulum" / "source")
    parser.add_argument("--baffle", type=Path, default=RESULTS / "real_gap_study" / "source")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "nonpolynomial_study" / "pendulum_energy")
    parser.add_argument("--vendor", type=Path, default=RESULTS / "expanded_benchmark" / "vendor")
    args = parser.parse_args()
    roots = {"air": args.air.resolve(), "baffle": args.baffle.resolve()}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = [pool.submit(task, setting, release, seed, roots[setting], args.out_dir.resolve(), args.vendor.resolve())
                for setting, release, seed in product(args.settings, (1, 2, 3), args.seeds)]
        for job in as_completed(runs):
            path, status = job.result()
            print(f"{path}: {status}", flush=True)


if __name__ == "__main__":
    main()
