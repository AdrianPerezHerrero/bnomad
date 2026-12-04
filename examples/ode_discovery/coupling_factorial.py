"""Vary lagged drift, innovation correlation, and gap duration independently."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from itertools import product
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from threadpoolctl import threadpool_limits

from enso_benchmark import masked_rts, write_json
from gap_length_benchmark import fixed_gaps
from gp_reconstruction import VectorFieldGP, space_filling, temporal_operator
from kalman_sindy_reference import fit_brownian, solve_brownian
from run_full_benchmark import RESULTS, configure_imports


VERSION = 1
DT = .075
TICKS = 240
GAPS = {"short": 24, "medium": 6, "long": 2}
COUPLINGS = (0., .75, 2.)
CORRELATIONS = (0., .7)
SYSTEMS = ("rotational", "driven", "random_walk")
METHODS = ("identity_diagq", "diagonal_diagq", "full_diagq",
           "identity_fullq", "diagonal_fullq", "full_fullq", "brownian_velocity", "direct_gp")
TEMPORAL_LENGTHS = (.15, .30, .60)
INNOVATION_SD = .42 * np.sqrt(DT)
SENSOR_SD = .055
EM_STEPS = 24
NOISE_EM_STEPS = 160
TRAIN_STARTS = (40, 100, 160, 220)


def drift(states, system, coupling):
    a, b = states.T
    if system == "random_walk":
        return np.zeros_like(states)
    if system == "rotational":
        return np.column_stack((-a - 1.4 * a**3 - coupling * b, -b - 1.4 * b**3 + coupling * a))
    return np.column_stack((-a - 1.4 * a**3 + coupling * b, -.75 * b - .9 * b**3))


def rk4(predict, states):
    k1 = predict(states)
    k2 = predict(states + .5 * DT * k1)
    k3 = predict(states + .5 * DT * k2)
    k4 = predict(states + DT * k3)
    return states + (DT / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate(predict, initial, steps):
    states = np.empty((len(initial), steps + 1, initial.shape[1]))
    states[:, 0] = initial
    active = np.ones(len(initial), dtype=bool)
    for k in range(steps):
        x = rk4(predict, states[active, k])
        states[:, k + 1] = np.nan
        states[active, k + 1] = x
        active &= np.isfinite(states[:, k + 1]).all(axis=1) & (np.max(np.abs(states[:, k + 1]), axis=1) < 50)
        states[~active, k + 1] = np.nan
    return states, active


def simulate(system, coupling, rho, seed):
    rng = np.random.default_rng([seed, 9138])
    burn = 120 if system != "random_walk" else 0
    innovations = rng.normal(size=(TICKS + burn - 1, 3, 2))
    innovations[..., 1] = rho * innovations[..., 0] + np.sqrt(1 - rho**2) * innovations[..., 1]
    innovations *= INNOVATION_SD
    values = np.empty((TICKS + burn, 3, 2))
    values[0] = .25 * rng.normal(size=(3, 2))
    f = partial(drift, system=system, coupling=coupling)
    for k, shock in enumerate(innovations):
        values[k + 1] = rk4(f, values[k]) + shock
    latent = np.transpose(values[burn:], (1, 0, 2))
    observed = latent + SENSOR_SD * rng.normal(size=latent.shape)
    noise = INNOVATION_SD**2 * np.array([[1., rho], [rho, 1.]])
    return latent, observed, noise, f


def transition_moments(means, covariance, cross):
    design = np.column_stack((means[:-1], np.ones(len(means) - 1)))
    xx, yx = design.T @ design, means[1:].T @ design
    xx[:-1, :-1] += covariance[:-1].sum(axis=0)
    yx[:, :-1] += cross.sum(axis=0)
    return xx, yx


def positive_covariance(matrix, floor):
    eigenvalues, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    return (vectors * np.maximum(eigenvalues, floor)) @ vectors.T


def estimate_training_covariances(values, mask, *, max_steps=NOISE_EM_STEPS):
    """Estimate common full Q and diagonal R with a training-only reference LDS."""
    masked = np.where(mask, values, np.nan)
    complete = mask.all(axis=1)
    pairs = complete[:-1] & complete[1:]
    design = np.column_stack((masked[:-1][pairs], np.ones(pairs.sum())))
    targets = masked[1:][pairs]
    coefficients = np.linalg.lstsq(design, targets, rcond=None)[0].T
    residuals = targets - design @ coefficients.T
    residual_cov = residuals.T @ residuals / len(residuals)
    # For an affine model with independent measurement errors, adjacent
    # one-step residuals have cross covariance -A R. Initialize from complete
    # triples and let EM refine the estimate using all visible channels.
    adjacent = np.diff(np.flatnonzero(pairs)) == 1
    adjacent_product = np.mean(residuals[1:][adjacent] * residuals[:-1][adjacent], axis=0)
    A = coefficients[:, :-1]
    floor = max(1e-7, 1e-5 * np.min(np.diag(residual_cov)))
    marginal = np.diag(residual_cov)
    r = np.clip(-adjacent_product / np.maximum(np.diag(A), .25), .025 * marginal, .40 * marginal)
    Q = positive_covariance(residual_cov - np.diag(r) - (A * r) @ A.T, floor)
    for iteration in range(max_steps):
        mean, covariance, lag, _ = masked_rts(masked, mask, coefficients[:, :-1], coefficients[:, -1],
                                           Q, np.diag(r))
        xx, yx = transition_moments(mean, covariance, lag)
        yy = mean[1:].T @ mean[1:] + covariance[1:].sum(axis=0)
        updated = np.linalg.solve(xx, yx.T).T
        process = positive_covariance((yy - updated @ yx.T) / (len(mean) - 1), floor)
        error = np.where(mask, masked - mean, 0.)
        sensor_moments = error**2 + np.diagonal(covariance, axis1=1, axis2=2)
        sensor = np.maximum(np.sum(sensor_moments * mask, axis=0) / mask.sum(axis=0), floor)
        change = max(np.linalg.norm(process - Q) / np.linalg.norm(Q),
                     np.max(np.abs(sensor - r) / np.maximum(r, floor)),
                     np.max(np.abs(updated - coefficients)))
        Q, r, coefficients = process, sensor, updated
        if change < 2e-4:
            break
    return Q, np.diag(r), {"noise_iterations": iteration + 1, "last_relative_update": float(change),
                            "noise_variance_floor": float(floor), "reference_A": coefficients[:, :-1].tolist()}


def fitted_transition(values, mask, Q, R, structure):
    """Masked EM with fixed Q and the constrained Gaussian M-step."""
    dimension = values.shape[1]
    if structure == "identity":
        return np.eye(dimension), np.zeros(dimension), 0
    A = .92 * np.eye(dimension)
    b = np.zeros(dimension)
    precision = np.linalg.inv(Q)
    free = np.flatnonzero(np.column_stack((np.eye(dimension, dtype=bool), np.ones(dimension, bool))).ravel())
    for iteration in range(EM_STEPS):
        means, cov, cross, _ = masked_rts(values, mask, A, b, Q, R)
        xx, yx = transition_moments(means, cov, cross)
        if structure == "full":
            coeff = np.linalg.solve(xx, yx.T).T
        else:
            normal = np.kron(precision, xx)
            rhs = (precision @ yx).ravel()
            coeff = np.zeros(dimension * (dimension + 1))
            coeff[free] = np.linalg.solve(normal[np.ix_(free, free)], rhs[free])
            coeff = coeff.reshape(dimension, dimension + 1)
        shift = np.max(np.abs(coeff - np.column_stack((A, b))))
        A, b = coeff[:, :-1], coeff[:, -1]
        if shift < 2e-6:
            break
    return A, b, iteration + 1


def smoothing_paths(train, test, members, reveal, Q, R):
    # Hidden values are replaced before fitting, while downstream test
    # references remain separate from any reconstruction inputs.
    masked_train, masked_test = np.where(members, train, np.nan), np.where(reveal, test, np.nan)
    covariances = {"diagq": np.diag(np.diag(Q)), "fullq": Q}
    paths = {}
    for key, covariance in covariances.items():
        for structure in ("identity", "diagonal", "full"):
            method = f"{structure}_{key}"
            if key == "fullq" and np.array_equal(covariances["diagq"], covariance):
                paths[method] = paths[f"{structure}_diagq"]
                continue
            A, b, iterations = fitted_transition(masked_train, members, covariance, R, structure)
            reconstruct = [masked_rts(values, mask, A, b, covariance, R)[0]
                           for values, mask in ((masked_train, members), (masked_test, reveal))]
            paths[method] = (*reconstruct, {"A": A.tolist(), "b": b.tolist(), "em_iterations": iterations})
    tracks = [fit_brownian(masked_train[:, [j]], members[:, j], DT) for j in range(2)]
    train_state, train_slope, alpha = map(np.column_stack, zip(*tracks))
    test_solutions = [solve_brownian(masked_test[:, [j]], reveal[:, j], alpha[0, j]) for j in range(2)]
    test_state, test_velocity = map(np.column_stack, zip(*test_solutions))
    paths["brownian_velocity"] = (train_state, test_state, {"alpha": alpha.ravel().tolist()})
    paths["direct_gp"] = (masked_train, masked_test, {})
    return paths, (train_state, train_slope, test_velocity / DT)


def temporal_labels(values, mask, sd, width, cache):
    times = DT * np.arange(len(values))
    series = []
    for j in range(values.shape[1]):
        kept = mask[:, j]
        key = kept.tobytes(), float(sd[j]), width
        if key not in cache:
            cache[key] = temporal_operator(times[kept], width, sd[j]**2, query=times)[:2]
        series.append([operator @ values[kept, j] for operator in cache[key]])
    return tuple(np.column_stack(columns) for columns in zip(*series))


def gp_readout(candidates, validation=None, *, rollout_score=None):
    if rollout_score is None:
        rollout_score = lambda predict: validation_loss(predict, validation)
    best = None
    for width, states, slopes in candidates:
        indices = space_filling(states, 75)
        for length, ridge in product((.65, 1.3, 2.6), (.01, .10)):
            field = VectorFieldGP.fit(
                states, slopes, np.full(states.shape[1], length), ridge, indices, kernel="matern32"
            )
            score = rollout_score(field.predict)
            if np.isfinite(score) and (best is None or score < best[0]):
                best = score, field.predict, {"temporal_length": width, "field_length": length, "ridge": ridge}
    return best


def sindy_readout(candidates, validation):
    from weak_baseline import SparsePolynomial, sparse_regression

    library = PolynomialFeatures(3).fit(candidates[0][1])
    best = None
    for width, states, slopes in candidates:
        design = library.transform(states)
        for threshold, ridge in product((.03, .12, .28), (.001, .03)):
            weights = sparse_regression(design, slopes, threshold, ridge)
            field = SparsePolynomial(library.powers_, weights)
            score = validation_loss(field.predict, validation)
            if np.isfinite(score) and (best is None or score < best[0]):
                best = score, field.predict, {"temporal_length": width, "threshold": threshold, "ridge": ridge}
    return best


def validation_loss(predict, reference):
    trajectories, complete = integrate(predict, reference[:, 0], reference.shape[1] - 1)
    if not complete.all():
        return np.inf
    return float(np.mean((trajectories[:, 1:] - reference[:, 1:])**2))


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b)**2)))


def score_field(fit, field_states, true_field, reference):
    if fit is None:
        return {"completed": 0, "total": len(reference), "field_rmse": None, "rollout_rmse": None}
    loss, predict, settings = fit
    estimated = predict(field_states)
    trajectories, complete = integrate(predict, reference[:, 0], reference.shape[1] - 1)
    return {**settings, "validation_mse": loss,
            "field_rmse": rmse(estimated, true_field) if np.isfinite(estimated).all() else None,
            "rollout_rmse": rmse(trajectories[:, 1:], reference[:, 1:]) if complete.all() else None,
            "completed": int(complete.sum()), "total": len(reference)}


def masks_for(seed, hidden_channel):
    train_masks = {}
    test_masks = {}
    for name, count in GAPS.items():
        for masks, offset in ((train_masks, 1800), (test_masks, 6400)):
            mask = np.ones((TICKS, 2), dtype=bool)
            mask[:, hidden_channel] = fixed_gaps(TICKS, count, seed + offset)
            masks[name] = mask
    return train_masks, test_masks


def evaluate(system, coupling, rho, seed, hidden, noise_source="known"):
    latent, measurements, Q, f = simulate(system, coupling, rho, seed)
    training, test = masks_for(seed, hidden)
    common = np.logical_and.reduce(list(training.values()))
    center = np.array([measurements[0, common[:, j], j].mean() for j in range(2)])
    scale = np.array([measurements[0, common[:, j], j].std() for j in range(2)])
    train, _, noisy_test = (measurements - center) / scale
    _, valid_latent, test_latent = (latent - center) / scale
    if noise_source == "known":
        q_known, r_known = Q / np.outer(scale, scale), np.diag((SENSOR_SD / scale)**2)
    def standardized(x):
        return f(x * scale + center) / scale

    # Use separate simulation trajectories, with process shocks stopped at
    # the issue state, to evaluate recovery of the deterministic ODE.
    validation, _ = integrate(standardized, valid_latent[list(TRAIN_STARTS)], 13)
    reference, _ = integrate(standardized, test_latent[list(TRAIN_STARTS)], 26)
    true_field = standardized(test_latent)
    complete_mask = np.ones((TICKS, 2), dtype=bool)
    cache = {}
    conditions = {}
    for level, members in training.items():
        reveal = test[level]
        missing = ~reveal[:, hidden]
        if noise_source == "estimated":
            q, r, noise_info = estimate_training_covariances(train, members)
            noise_info.update(Q=q.tolist(), R=r.tolist())
        else:
            q, r, noise_info = q_known, r_known, None
        paths, brownian = smoothing_paths(train, noisy_test, members, reveal, q, r)
        observation_sd = SENSOR_SD / scale if noise_source == "known" else np.sqrt(np.diag(r))
        rows = {}
        for method in METHODS:
            if method.endswith("_fullq") and np.array_equal(q, np.diag(np.diag(q))):
                rows[method] = rows[method.replace("_fullq", "_diagq")]
                continue
            track, estimated, settings = paths[method]
            use_direct = method == "direct_gp"
            mask = members if use_direct else complete_mask
            sd = observation_sd if use_direct else np.full(2, .02)
            candidates = [(width, *temporal_labels(track, mask, sd, width, cache)) for width in TEMPORAL_LENGTHS]
            gp = gp_readout(candidates, validation)
            sparse = sindy_readout(candidates, validation)
            order = gp[2]["temporal_length"] if gp else TEMPORAL_LENGTHS[1]
            test_track, slopes = temporal_labels(estimated, reveal if use_direct else complete_mask, sd, order, cache)
            if use_direct:
                estimated = test_track
            rows[method] = {**settings, "gap_state_rmse": rmse(estimated[missing, hidden], test_latent[missing, hidden]),
                            "gap_drift_rmse": rmse(slopes[missing, hidden], true_field[missing, hidden]),
                            "gp": score_field(gp, test_latent, true_field, reference),
                            "sindy": score_field(sparse, test_latent, true_field, reference)}
        brownian_fit = sindy_readout([(None, brownian[0], brownian[1])], validation)
        rows["brownian_velocity"]["direct_sindy"] = score_field(brownian_fit, test_latent, true_field, reference)
        rows["brownian_velocity"]["direct_gap_drift_rmse"] = rmse(brownian[2][missing, hidden], true_field[missing, hidden])
        conditions[level] = {"methods": rows, "train_hidden": np.flatnonzero(~members[:, hidden]).tolist(),
                             "test_hidden": np.flatnonzero(missing).tolist(),
                             "duration": DT * np.sum(missing) / GAPS[level]}
        if noise_info is not None:
            conditions[level]["noise_estimation"] = noise_info
    return {"protocol": VERSION, "system": system, "coupling": coupling, "rho": rho, "seed": seed,
            "hidden_channel": hidden, "scale": scale.tolist(), "noise_source": noise_source, "conditions": conditions}


def task(system, coupling, rho, seed, hidden, directory, noise_source):
    configure_imports(RESULTS / "expanded_benchmark" / "vendor")
    target = directory / "cases" / system / f"c_{coupling:g}_rho_{rho:g}" / f"seed_{seed}.json"
    if target.is_file():
        prior = json.loads(target.read_text(encoding="utf-8"))
        if (prior["protocol"] == VERSION and prior["hidden_channel"] == hidden
                and prior.get("noise_source", "known") == noise_source):
            return target, "reused"
    with threadpool_limits(limits=1):
        result = evaluate(system, coupling, rho, seed, hidden, noise_source)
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
    parser.add_argument("--couplings", nargs="+", type=float, choices=COUPLINGS, default=COUPLINGS)
    parser.add_argument("--swap-hidden", action="store_true", help="Hide the opposite channel on each seed.")
    parser.add_argument("--noise", choices=("known", "estimated"), default="known")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    default_dir = RESULTS / "coupling_factorial"
    if args.noise == "estimated":
        default_dir /= "estimated_noise"
    if args.swap_hidden:
        default_dir /= "target_swap"
    directory = args.out_dir or default_dir
    cases = [(system, level, rho, seed, (seed + int(args.swap_hidden)) % 2, directory, args.noise)
             for system, level, rho, seed in product(args.systems, set(args.couplings), CORRELATIONS, set(args.seeds))
             if system != "random_walk" or level == 0.]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(task, *case) for case in cases]
        for job in as_completed(jobs):
            path, status = job.result()
            print(f"{path.parent.parent.name}/{path.parent.name}/{path.name} {status}", flush=True)


if __name__ == "__main__":
    main()
