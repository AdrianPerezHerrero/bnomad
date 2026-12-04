"""Compare sensor-space and latent affine smoothing on matched synthetic gaps."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from coupling_factorial import (
    CORRELATIONS, DT, EM_STEPS, SENSOR_SD, TEMPORAL_LENGTHS, TRAIN_STARTS,
    gp_readout, integrate, masks_for, positive_covariance, rmse, simulate,
    temporal_labels, transition_moments,
)
from enso_benchmark import write_json
from run_full_benchmark import RESULTS, configure_imports


PROTOCOL = 1
COUPLING = 2.
SYSTEMS = ("rotational", "driven")
SENSORS = ("direct", "warped")
METHODS = ("identity", "bnomad_pca", "nonlinear", "oracle")
LINEAR_SENSOR = np.array([[1., 0.], [0., 1.], [.6, -.85], [.75, .65]])


def sensor_map(states, warped):
    direct = states @ LINEAR_SENSOR.T
    if not warped:
        return direct
    x, y = np.moveaxis(states, -1, 0)
    return direct + np.stack((1.3*x**3 + .8*y**2, 1.2*y**3 - .7*x**2,
                              .9*x*y + .8*x**2, .65*x**2 - .9*y**2), axis=-1)


def sensor_jacobian(states, warped):
    linear = np.broadcast_to(LINEAR_SENSOR, (*states.shape[:-1], 4, 2))
    if not warped:
        return linear
    x, y = np.moveaxis(states, -1, 0)
    dx = np.stack((3.9*x**2, -1.4*x, .9*y + 1.6*x, 1.3*x), axis=-1)
    dy = np.stack((1.6*y, 3.6*y**2, .9*x, -1.8*y), axis=-1)
    return linear + np.stack((dx, dy), axis=-1)


def features(states, gradient=False):
    bounded = np.tanh(states)
    x, y = np.moveaxis(bounded, -1, 0)
    values = np.stack((x*x, x*y, y*y, x*x*x, x*x*y, x*y*y, y*y*y), axis=-1)
    if not gradient:
        return values
    zero = np.zeros_like(x)
    dx = np.stack((2*x, y, zero, 3*x*x, 2*x*y, y*y, zero), axis=-1)
    dy = np.stack((zero, x, 2*y, zero, x*x, 2*x*y, 3*y*y), axis=-1)
    return values, np.stack((dx, dy), axis=-1) * (1 - bounded**2)[..., None, :]


@dataclass(frozen=True)
class Decoder:
    matrix: np.ndarray
    offset: np.ndarray
    correction: np.ndarray | None = None
    # The known warped map evaluates in physical coordinates and returns scaled measurements.
    oracle_scales: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    @property
    def nonlinear(self):
        return self.correction is not None or self.oracle_scales is not None

    def evaluate(self, states, gradient=False):
        if self.oracle_scales is not None:
            mean, scale, sensor_mean, sensor_scale = self.oracle_scales
            physical = states * scale + mean
            value = (sensor_map(physical, True) - sensor_mean) / sensor_scale
            if gradient:
                return value, sensor_jacobian(physical, True) * scale / sensor_scale[:, None]
            return value
        value = states @ self.matrix.T + self.offset
        jacobian = self.matrix
        if self.correction is not None:
            if gradient:
                design, derivative = features(states, gradient=True)
                jacobian = jacobian + self.correction.T @ derivative
            else:
                design = features(states)
            value = value + design @ self.correction
        return (value, jacobian) if gradient else value

    def encode(self, observed, noise_sd):
        """Invert complete sensor readings. Nonlinear inversion uses damped least squares."""
        whitened = self.matrix / noise_sd[:, None]
        code = ((observed - self.offset) / noise_sd) @ np.linalg.pinv(whitened).T
        if not self.nonlinear:
            return code
        if self.oracle_scales is not None:
            mean, scale, sensor_mean, sensor_scale = self.oracle_scales
            code = (observed[..., :2] * sensor_scale[:2] + sensor_mean[:2] - mean) / scale
        for _ in range(12):
            estimate, derivative = self.evaluate(code, gradient=True)
            residual = (observed - estimate) / noise_sd
            derivative = derivative / noise_sd[:, None]
            transpose = np.swapaxes(derivative, -1, -2)
            step = np.linalg.solve(transpose @ derivative + 1e-8*np.eye(code.shape[-1]),
                                   transpose @ residual[..., None])[..., 0]
            error = np.sum(residual**2, axis=-1)
            for shrink in (1., .5, .25, .125):
                proposed = code + shrink * step
                trial = np.sum(((observed - self.evaluate(proposed)) / noise_sd)**2, axis=-1)
                improved = (trial < error)[..., None]
                code = np.where(improved, proposed, code)
                step = np.where(improved, 0., step)
            if np.max(np.abs(step)) < 1e-8 and np.max(np.abs(residual)) < 1e-8:
                break
        return code


def oracle_decoder(mean, scale, sensor_mean, sensor_scale, warped):
    matrix = LINEAR_SENSOR * scale / sensor_scale[:, None]
    offset = (sensor_map(mean, warped) - sensor_mean) / sensor_scale
    return Decoder(matrix, offset, oracle_scales=(mean, scale, sensor_mean, sensor_scale) if warped else None)


def fit_decoders(complete, noise_sd, sensor_mean, sensor_scale, warped):
    from hdpgpc.emissions import estimate_pca_observation

    observed_dim = complete.shape[1]
    fit = estimate_pca_observation(complete, np.arange(observed_dim), components=2)
    scale = np.sqrt(fit.latent_variances)
    linear = Decoder(fit.components * scale, fit.mean)
    codes = (complete - fit.mean) @ fit.components / scale
    residual = complete - linear.evaluate(codes)
    design = features(codes)
    penalty = .003 * len(design) * np.eye(design.shape[1])
    correction = np.linalg.solve(design.T @ design + penalty, design.T @ residual)
    oracle = oracle_decoder(np.zeros(2), np.ones(2), sensor_mean, sensor_scale, warped)
    physical = oracle.encode(complete, noise_sd)
    return {
        "identity": Decoder(np.eye(observed_dim), np.zeros(observed_dim)),
        "bnomad_pca": linear,
        "nonlinear": Decoder(linear.matrix, linear.offset, correction),
        "oracle": oracle_decoder(physical.mean(axis=0), physical.std(axis=0), sensor_mean, sensor_scale, warped),
    }


def smooth(values, visible, decoder, noise_sd, A, b, Q):
    """Masked EKF with a Joseph covariance update and an affine RTS backward pass."""
    n = len(values)
    identity = np.eye(len(b))
    prior = np.zeros_like(b)
    prior_cov = identity
    predicted, filtered = np.empty((n, len(b))), np.empty((n, len(b)))
    pred_cov, filt_cov = np.empty((n, len(b), len(b))), np.empty((n, len(b), len(b)))
    patterns = {mask.tobytes(): np.diag(noise_sd[mask]**2) for mask in np.unique(visible, axis=0)}
    for t, mask in enumerate(visible):
        R = patterns[mask.tobytes()]
        measured, jacobian = decoder.evaluate(prior, gradient=True)
        H = jacobian[mask]
        cross = prior_cov @ H.T
        gain = np.linalg.solve(H @ cross + R, cross.T).T
        state = prior + gain @ (values[t, mask] - measured[mask])
        correction = identity - gain @ H
        covariance = correction @ prior_cov @ correction.T + gain @ R @ gain.T
        predicted[t], filtered[t] = prior, state
        pred_cov[t], filt_cov[t] = prior_cov, covariance
        prior = A @ state + b
        prior_cov = A @ covariance @ A.T + Q

    means = filtered.copy()
    covariances = filt_cov.copy()
    lag = np.empty_like(filt_cov[1:])
    for t in range(n - 2, -1, -1):
        gain = np.linalg.solve(pred_cov[t + 1], A @ filt_cov[t]).T
        means[t] += gain @ (means[t + 1] - predicted[t + 1])
        covariances[t] += gain @ (covariances[t + 1] - pred_cov[t + 1]) @ gain.T
        lag[t] = covariances[t + 1] @ gain.T
    return means, covariances, lag


def fit_transition(values, visible, decoder, noise_sd):
    complete = visible.all(axis=1)
    states = decoder.encode(values[complete], noise_sd)
    increments = np.diff(states, axis=0)[np.diff(np.flatnonzero(complete)) == 1]
    dimension = states.shape[1]
    A, b = .92 * np.eye(dimension), np.zeros(dimension)
    Q = np.diag(np.maximum(increments.var(axis=0), 1e-5))
    target = np.column_stack((np.eye(dimension), np.zeros(dimension)))
    penalty = .01 * (len(values) - 1) * np.eye(dimension + 1)
    for _ in range(EM_STEPS):
        means, covariances, lags = smooth(values, visible, decoder, noise_sd, A, b, Q)
        xx, yx = transition_moments(means, covariances, lags)
        yy = means[1:].T @ means[1:] + covariances[1:].sum(axis=0)
        fitted = np.linalg.solve(xx + penalty, (yx + target @ penalty).T).T
        residual_cov = yy - fitted @ yx.T - yx @ fitted.T + fitted @ xx @ fitted.T
        Q = positive_covariance(residual_cov / (len(values) - 1), 1e-5)
        A, b = fitted[:, :-1], fitted[:, -1]
    return A, b, Q


def sensor_trajectories(predict, issue, reference, decode):
    states, complete = integrate(predict, issue, reference.shape[1] - 1)
    return decode(states), int(complete.sum())


def fit_gp_path(states, validation, issue, decode, cache):
    complete = np.ones_like(states, dtype=bool)
    sd = np.full(states.shape[1], .02)
    candidates = [(length, *temporal_labels(states, complete, sd, length, cache))
                  for length in TEMPORAL_LENGTHS]

    def validate(predict):
        forecasts, done = sensor_trajectories(predict, issue, validation, decode)
        return np.mean((forecasts[:, 1:] - validation[:, 1:])**2) if done == len(validation) else np.inf

    return gp_readout(candidates, rollout_score=validate)


def identity(values):
    return values


def score_drift(predict, decoder, noise_sd, physical, sensor_mean, sensor_scale, warped):
    observable = (sensor_map(physical, warped) - sensor_mean) / sensor_scale
    codes = decoder.encode(observable, noise_sd)
    _, estimate_jacobian = decoder.evaluate(codes, gradient=True)
    observed = (estimate_jacobian @ predict(codes)[..., None])[..., 0]
    true_jacobian = sensor_jacobian(physical, warped) / sensor_scale[:, None]
    # The simulator Jacobian maps predictions to common physical coordinates for scoring only.
    pullback = (np.linalg.pinv(true_jacobian) @ observed[..., None])[..., 0]
    return observed, pullback


def score_gp_path(field, reference, issue, decode, observe_drift, truth):
    metrics = {"physical_drift_rmse": None, "sensor_drift_rmse": None,
               "rollout_rmse": None, "rollout_completed": 0}
    if field is None:
        return metrics, None
    loss, predict, settings = field
    observed_drift, physical_drift = observe_drift(predict)
    field_truth, sensor_truth = truth
    forecasts, done = sensor_trajectories(predict, issue, reference, decode)
    metrics.update(settings, validation_mse=float(loss), rollout_completed=done,
                   physical_drift_rmse=rmse(physical_drift, field_truth),
                   sensor_drift_rmse=rmse(observed_drift, sensor_truth),
                   rollout_rmse=rmse(forecasts[:, 1:], reference[:, 1:]) if done == len(reference) else None)
    return metrics, (forecasts, observed_drift, physical_drift)


def compare_decoded_path(decoder, train_states, validation, valid_issue, reference, issue, evaluation,
                         truth, cache):
    """Differentiate the decoded path and fit the field in standardized sensor coordinates."""
    projected, true_jacobian = evaluation
    pullback = np.linalg.pinv(true_jacobian)

    def observe_drift(predict):
        observed = predict(projected)
        return observed, (pullback @ observed[..., None])[..., 0]

    field = fit_gp_path(decoder.evaluate(train_states), validation, decoder.evaluate(valid_issue), identity, cache)
    metrics, scored = score_gp_path(field, reference, decoder.evaluate(issue), identity, observe_drift, truth)
    metrics.update(raw_issue_rollout_rmse=None, raw_issue_rollout_completed=0, normal_drift_rmse=None)
    if scored is not None:
        _, observed, physical = scored
        metrics["normal_drift_rmse"] = rmse(observed, (true_jacobian @ physical[..., None])[..., 0])
        forecasts, done = sensor_trajectories(field[1], reference[:, 0], reference, identity)
        metrics["raw_issue_rollout_completed"] = done
        if done == len(reference):
            metrics["raw_issue_rollout_rmse"] = rmse(forecasts[:, 1:], reference[:, 1:])
    return metrics, field


def evaluate(system, rho, seed, sensor, *, compare_readout=False):
    physical, previous_measurements, _, true_drift = simulate(system, COUPLING, rho, seed)
    warped = sensor == "warped"
    clean = sensor_map(physical, warped)
    rng = np.random.default_rng([seed, 4957])
    added_noise = rng.normal(0., SENSOR_SD, size=physical.shape)
    noisy = clean + np.concatenate((previous_measurements - physical, added_noise), axis=-1)
    hidden = seed % 2
    train_masks, test_masks = masks_for(seed, hidden)
    common = np.logical_and.reduce(list(train_masks.values()))[:, hidden]
    scale_members = np.ones_like(noisy[0], dtype=bool)
    scale_members[:, hidden] = common
    sensor_mean = np.nanmean(np.where(scale_members, noisy[0], np.nan), axis=0)
    sensor_scale = np.nanstd(np.where(scale_members, noisy[0], np.nan), axis=0)
    noise_sd = SENSOR_SD / sensor_scale
    train, _, test = (noisy - sensor_mean) / sensor_scale
    truth = (clean[2] - sensor_mean) / sensor_scale
    valid, _ = integrate(true_drift, physical[1, list(TRAIN_STARTS)], 13)
    future, _ = integrate(true_drift, physical[2, list(TRAIN_STARTS)], 26)
    validation = (sensor_map(valid, warped) - sensor_mean) / sensor_scale
    reference = (sensor_map(future, warped) - sensor_mean) / sensor_scale
    field_truth = true_drift(physical[2])
    sensor_drift = sensor_jacobian(physical[2], warped) / sensor_scale[:, None]
    sensor_truth = (sensor_drift @ field_truth[..., None])[..., 0]
    cases = {}
    example = None
    cache = {}
    for width, earlier in train_masks.items():
        later = test_masks[width]
        earlier = np.column_stack((earlier, np.ones_like(earlier)))
        later = np.column_stack((later, np.ones_like(later)))
        conditions = {}
        decoded_first = {}
        decoders = fit_decoders(train[earlier.all(axis=1)], noise_sd, sensor_mean, sensor_scale, warped)
        if system == "rotational" and rho == .7 and seed == 0 and sensor == "warped" and width == "long":
            grid = np.column_stack([axis.ravel() for axis in np.meshgrid(*[
                np.linspace(low, high, 17)
                for low, high in zip(physical[2].min(axis=0), physical[2].max(axis=0))
            ])])
            example = {"mask": later[:, hidden].tolist(), "observed": test[:, hidden].tolist(),
                       "truth": truth[:, hidden].tolist(), "physical": physical[2].tolist(),
                       "grid": grid.tolist(), "field": true_drift(grid).tolist(),
                       "reference": reference[:, :, hidden].tolist(), "methods": {}}
        save_example = example is not None and width == "long"
        for method, decoder in decoders.items():
            transition = fit_transition(train, earlier, decoder, noise_sd)
            train_states = smooth(train, earlier, decoder, noise_sd, *transition)[0]
            test_states = smooth(test, later, decoder, noise_sd, *transition)[0]
            smoothed = decoder.evaluate(test_states)
            valid_issue = decoder.encode(validation[:, 0], noise_sd)
            issue = decoder.encode(reference[:, 0], noise_sd)

            def observe_drift(predict):
                return score_drift(predict, decoder, noise_sd, physical[2], sensor_mean, sensor_scale, warped)

            field = fit_gp_path(train_states, validation, valid_issue, decoder.evaluate, cache)
            field_targets = (field_truth, sensor_truth)
            metrics, scored = score_gp_path(field, reference, issue, decoder.evaluate, observe_drift, field_targets)
            missing = ~later
            metrics.update(gap_rmse=rmse(smoothed[missing], truth[missing]),
                           transition_spectral_radius=float(max(abs(np.linalg.eigvals(transition[0])))))
            if save_example and scored is not None:
                _, vectors = score_drift(field[1], decoder, noise_sd, grid, sensor_mean, sensor_scale, warped)
                example["methods"][method] = {"gap": smoothed[:, hidden].tolist(),
                                              "field": vectors.tolist(),
                                              "rollout": scored[0][:, :, hidden].tolist()}
            if compare_readout:
                projected = decoder.evaluate(decoder.encode(truth, noise_sd))
                readout, decoded_field = compare_decoded_path(
                    decoder, train_states, validation, valid_issue, reference, issue,
                    (projected, sensor_drift), field_targets, cache
                )
                readout["latent_first_normal_drift_rmse"] = None
                if scored is not None:
                    _, sensor_velocity, physical_velocity = scored
                    tangent = (sensor_drift @ physical_velocity[..., None])[..., 0]
                    readout["latent_first_normal_drift_rmse"] = rmse(sensor_velocity, tangent)
                decoded_first[method] = readout
                if save_example and decoded_field is not None:
                    clean_grid = (sensor_map(grid, warped) - sensor_mean) / sensor_scale
                    mapped_grid = decoder.evaluate(decoder.encode(clean_grid, noise_sd))
                    grid_jacobian = sensor_jacobian(grid, warped) / sensor_scale[:, None]
                    sensor_vectors = decoded_field[1](mapped_grid)
                    vectors = (np.linalg.pinv(grid_jacobian) @ sensor_vectors[..., None])[..., 0]
                    forecasts, _ = sensor_trajectories(decoded_field[1], decoder.evaluate(issue), reference, identity)
                    example.setdefault("decode_first", {})[method] = {
                        "field": vectors.tolist(), "rollout": forecasts[:, :, hidden].tolist()
                    }
            conditions[method] = metrics
        cases[width] = {"mask_sha256": sha256(earlier.tobytes() + later.tobytes()).hexdigest(),
                        "methods": conditions}
        if compare_readout:
            cases[width]["decode_first"] = decoded_first
    return {"protocol": PROTOCOL, "system": system, "coupling": COUPLING, "rho": rho, "seed": seed,
            "sensor": sensor, "hidden_channel": hidden, "conditions": cases, "example": example}


def run_case(system, rho, seed, sensor, directory, compare_readout):
    configure_imports(RESULTS / "expanded_benchmark" / "vendor")
    target = directory / "cases" / system / f"rho_{rho:g}" / sensor / f"seed_{seed}.json"
    if target.is_file():
        prior = json.loads(target.read_text(encoding="utf-8"))
        if prior["protocol"] == PROTOCOL:
            has_comparison = all("decode_first" in case for case in prior["conditions"].values())
            if has_comparison != compare_readout:
                raise ValueError(f"{target} uses a different readout mode. Choose a separate output directory.")
            return target, "reused"
    with threadpool_limits(limits=1):
        result = evaluate(system, rho, seed, sensor, compare_readout=compare_readout)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.with_suffix(".tmp")
    write_json(stage, result)
    stage.replace(target)
    return target, "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--seeds", nargs="+", type=int, default=tuple(range(12)))
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--sensors", nargs="+", choices=SENSORS, default=SENSORS)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--compare-readout", action="store_true", help="Also fit the GP after decoding the same path.")
    args = parser.parse_args()
    directory = args.out_dir or RESULTS / "emission_pilot"
    if args.compare_readout and args.out_dir is None:
        directory /= "readout_order"
    cases = product(dict.fromkeys(args.systems), CORRELATIONS, sorted(set(args.seeds)), dict.fromkeys(args.sensors))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(run_case, *case, directory, args.compare_readout) for case in cases]
        for job in as_completed(jobs):
            path, status = job.result()
            print(f"{path.relative_to(directory).as_posix()} {status}", flush=True)


if __name__ == "__main__":
    main()
