"""Test polynomial-library omission and GP reconstruction on two reference ODEs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial import cKDTree
from sklearn.preprocessing import PolynomialFeatures
from threadpoolctl import threadpool_limits

from gap_length_benchmark import LEVELS, SYNTHETIC_SEEDS, fixed_gaps
from kalman_sindy_reference import fit_brownian
from run_full_benchmark import RESULTS, configure_imports


SYSTEMS = ("chua", "double_pendulum")
TICKS = 481


def chua_terms(states):
    return np.clip(np.atleast_2d(states)[:, :1], -1., 1.)


def chua(states):
    x, y, z = np.atleast_2d(states).T
    nonlinearity = -5. / 7 * x - 3. / 7 * chua_terms(states)[:, 0]
    return np.column_stack((15.6 * (y - x - nonlinearity), x - y + z, -28 * y))


def double_terms(states):
    q1, q2, w1, w2 = np.atleast_2d(states).T
    c, s = np.cos(q1 - q2), np.sin(q1 - q2)
    return np.column_stack((np.sin(q1), c * np.sin(q2), s * w2**2, s * c * w1**2,
                            np.sin(q2), c * np.sin(q1), s * w1**2, s * c * w2**2)) / (2. - c**2)[:, None]


def double_pendulum(states):
    terms = double_terms(states)
    a1 = terms[:, :4] @ np.array([-2., 1., -1., -1.])
    a2 = terms[:, 4:] @ np.array([-2., 2., 2., 1.])
    return np.column_stack((np.atleast_2d(states)[:, 2:], a1, a2))


@dataclass(frozen=True)
class Basis:
    powers: np.ndarray
    coords: object
    extra: object = None

    def features(self, states):
        states = np.atleast_2d(states)
        design = np.prod(states[:, None, :] ** self.powers, axis=-1)
        if self.extra is not None:
            design = np.column_stack((design, self.extra(self.coords.decode(states))))
        return design

    def with_coefficients(self, coefficients):
        return BasisField(self, coefficients)


@dataclass(frozen=True)
class BasisField:
    basis: Basis
    coefficients: np.ndarray

    def predict(self, states):
        return self.basis.features(states) @ self.coefficients


def simulate(system, seed):
    if system == "chua":
        field, extras = chua, chua_terms
        dt, horizon, burn = .055, 1.10, 15.
        centres = ((.25, .0, .0), (-.85, .03, .1), (.59, .01, -.1),
                   (-.46, .03, .1), (-.31, -.03, -.07), (.92, -.02, .06))
        lengths = (2, 4, 7)
    else:
        field, extras = double_pendulum, double_terms
        dt, horizon, burn = .045, 1.35, 0.
        centres = ((1.4, -.4, 0., .25), (-1.55, .9, .15, -.1),
                   (1.2, -1.1, .1, .3), (1.5, .3, .3, -.2),
                   (.9, 1.5, .1, -.4), (-1.4, .6, -.5, .1))
        lengths = (3, 6, 10)
    rng = np.random.default_rng([seed, 807])
    starts = np.asarray(centres) + rng.normal(0., .035, np.shape(centres))
    times = dt * np.arange(TICKS)
    records = []
    for start in starts:
        result = solve_ivp(lambda _, x: field(x)[0], (-burn, times[-1]), start, t_eval=times,
                           method="DOP853", rtol=2e-10, atol=2e-12)
        if not result.success:
            raise RuntimeError(result.message)
        records.append(result.y.T)
    clean = np.stack(records)
    noise_sd = .035 * clean[:2].reshape(-1, starts.shape[1]).std(axis=0)
    noisy = clean + rng.normal(0, noise_sd, clean.shape)
    return field, extras, clean, noisy, noise_sd, dt, horizon, lengths, starts


def windows(records, ticks, starts_per_record):
    return np.stack([record[start:start + ticks] for record in records
                     for start in np.linspace(0, len(record) - ticks, starts_per_record, dtype=int)])


def evaluate(clean, observed, noise, dt, horizon, lengths, masks, coords, field, extras):
    from expanded_benchmark import tune_sparse
    from gp_reconstruction import choose_field, rollout
    from linear_pilots import filter_smooth, oracle_lds
    from parallel_nonlinear import temporal_candidates
    from run import nrmse
    from weak_baseline import weak_system

    scaled = coords.encode(observed)
    reference = coords.encode(clean[4:])
    times = dt * np.arange(TICKS)
    grid = dt * np.arange(round(horizon / dt) + 1)
    validation = windows(scaled[2:4], len(grid), 3)
    tests = windows(reference, len(grid), 6)
    sensor = noise / coords.scale
    R, prior_cov = np.diag(sensor**2), np.eye(len(sensor))
    training = scaled[:2]
    smoothed = {key: [] for key in ("brownian", "affine")}
    for track, members in zip(training, masks):
        brownian, _, _ = fit_brownian(track, members, dt)
        affine = oracle_lds(track, members, sensor, iterations=100)
        *_, means, _, _ = filter_smooth(track, members, *affine, R, track[members].mean(axis=0), prior_cov)
        smoothed["brownian"].append(brownian)
        smoothed["affine"].append(means)
    gap_rmse = {}
    for key, records in smoothed.items():
        errors = np.concatenate([(est - coords.encode(x))[~m] for est, x, m in zip(records, clean, masks)])
        gap_rmse[key] = float(np.sqrt(np.mean(errors**2)))

    powers = PolynomialFeatures(3).fit(training[0]).powers_
    bases = {"cubic": Basis(powers, coords), "informed": Basis(powers, coords, extras)}
    all_visible = np.ones(TICKS, dtype=bool)
    pseudo_sd = np.full(len(sensor), .01)
    target = reference.reshape(-1, len(sensor))
    truth = field(clean[4:].reshape(target.shape)) / coords.scale
    nearest = cKDTree(np.concatenate([track[m] for track, m in zip(training, masks)])).query(target)[0]
    near = nearest <= .65
    metrics = {}
    for key, tracks in {"direct": training, **smoothed}.items():
        fit_masks = masks if key == "direct" else (all_visible, all_visible)
        fit_noise = sensor if key == "direct" else pseudo_sd
        temporal = [temporal_candidates(times[m], track[m], fit_noise, times, dt * np.asarray(lengths))
                    for track, m in zip(tracks, fit_masks)]
        trim = slice(4, -4)
        labels = [(a[0], np.concatenate((a[1][trim], b[1][trim])), np.concatenate((a[2][trim], b[2][trim])))
                  for a, b in zip(*temporal)]
        fitted = {}
        try:
            model, width, val = choose_field(labels, validation, grid)
            fitted["gp"] = val, model, {"temporal_length": float(width)}
        except RuntimeError:
            fitted["gp"] = None
        for name, basis in bases.items():
            strong = [(width, basis.features(states), slopes) for width, states, slopes in labels]
            fitted[name + "_sindy"] = tune_sparse(strong, None, validation, grid,
                                                  model_factory=basis.with_coefficients)
            weak = []
            for width in (7, 11, 17):
                mats = [weak_system(track, m, dt, width, feature_map=basis.features)[:2]
                        for track, m in zip(tracks, masks)]
                weak.append((width, np.concatenate([a for a, _ in mats]), np.concatenate([b for _, b in mats])))
            fitted[name + "_weak"] = tune_sparse(weak, None, validation, grid,
                                                 model_factory=basis.with_coefficients)
        for name, fit in fitted.items():
            if fit is None:
                metrics[key + "_" + name] = {"status": "validation_failed", "rollout_nrmse": None}
                continue
            val, model, settings = fit
            errors = [nrmse(rollout(model.predict, x[0], grid), x) for x in tests]
            predicted = model.predict(target)
            complete = None not in errors
            metrics[key + "_" + name] = {"status": "ok" if complete else "rollout_failed",
                "rollout_nrmse": float(np.mean(errors)) if complete else None, "rollout_errors": errors,
                "field_nrmse": nrmse(predicted, truth), "near_field_nrmse": nrmse(predicted[near], truth[near]),
                "far_field_nrmse": nrmse(predicted[~near], truth[~near]), "validation_mse": val, **settings}
    return {"methods": metrics, "training_gap_rmse": gap_rmse, "near_fraction": float(np.mean(near))}


def capacity(clean, coords, field, extras):
    from run import nrmse

    dimension = clean.shape[-1]
    train, target = (coords.encode(group.reshape(-1, dimension)) for group in (clean[:2], clean[4:]))
    powers = PolynomialFeatures(3).fit(train).powers_
    training_field = field(coords.decode(train)) / coords.scale
    truth = field(coords.decode(target)) / coords.scale
    scores = {}
    for name, extra in (("cubic", None), ("informed", extras)):
        basis = Basis(powers, coords, extra)
        coeff = np.linalg.lstsq(basis.features(train), training_field, rcond=1e-10)[0]
        scores[name] = nrmse(basis.with_coefficients(coeff).predict(target), truth)
    return scores


def task(system, seed, out, vendor):
    configure_imports(vendor)
    from run import Coordinates, write_json

    location = out / system / f"seed_{seed}" / "metrics.json"
    if location.exists():
        return location, "reused"
    with threadpool_limits(limits=1):
        field, extras, clean, noisy, noise, dt, horizon, lengths, starts = simulate(system, seed)
        masks = [[fixed_gaps(TICKS, count, seed + 300 * index) for index in range(2)] for count in (12, 6, 3)]
        common = np.logical_and.reduce(np.asarray(masks), axis=0)
        coords = Coordinates.fit(noisy[:2][common])
        capability = capacity(clean, coords, field, extras)
        conditions = {width: evaluate(clean, noisy, noise, dt, horizon, lengths, split,
                                      coords, field, extras)
                      for width, split in zip(LEVELS, masks)}
        location.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(location.with_name("masks.npz"), train_masks=np.asarray(masks))
        write_json(location, {"system": system, "seed": seed, "dt": dt, "rollout_horizon": horizon,
                              "initial_conditions": starts.tolist(), "noise_fraction": .035,
                              "capacity_field_nrmse": capability, "conditions": conditions})
    return location, "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SYNTHETIC_SEEDS)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--vendor", type=Path, default=RESULTS / "expanded_benchmark" / "vendor")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "nonpolynomial_study" / "synthetic")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = [pool.submit(task, system, seed, args.out_dir.resolve(), args.vendor.resolve())
                for system, seed in product(args.systems, args.seeds)]
        for result in as_completed(runs):
            path, status = result.result()
            print(f"{path}: {status}", flush=True)


if __name__ == "__main__":
    main()
