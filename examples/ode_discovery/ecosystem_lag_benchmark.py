"""Test one extra year of species memory in autoregressions and affine-smoothed fields."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from threadpoolctl import threadpool_limits

from ecosystem_benchmark import CONDITIONS, DEFAULT_SEEDS, HORIZONS, SUBSTEPS, YEARS, load_counts, weak_quadrature
from gap_length_benchmark import fixed_gaps
from run_full_benchmark import RESULTS, configure_imports


AR_FEATURES = {
    "independent_ar": ("own",),
    "independent_ar2": ("own", "own_memory"),
    "var1": ("own", "cross"),
    "var1_own_memory": ("own", "cross", "own_memory"),
    "var1_cross_memory": ("own", "cross", "cross_memory"),
    "var2": ("own", "cross", "own_memory", "cross_memory"),
}
SOURCE = RESULTS / "ecosystem_study" / "source" / "WolvesMoose_IsleRoyale_June2019.csv"


def integrate(field, previous, current):
    """Method of steps with a one-year delay on the annual census clock."""
    step = 1 / SUBSTEPS
    count = SUBSTEPS * max(HORIZONS)
    path = np.empty((SUBSTEPS + count + 1, *current.shape))
    fractions = np.linspace(0., 1., SUBSTEPS + 1)[:, None, None]
    path[:SUBSTEPS + 1] = previous + fractions * (current - previous)
    for i in range(count):
        t = i + SUBSTEPS
        x = path[t]
        lag, lag_end = path[i], path[i + 1]
        lag_mid = (lag + lag_end) / 2
        k1 = field(x, lag)
        k2 = field(x + step*k1/2, lag_mid)
        k3 = field(x + step*k2/2, lag_mid)
        k4 = field(x + step*k3, lag_end)
        update = x + step*(k1 + 2*k2 + 2*k3 + k4)/6
        valid = np.isfinite(update).all(axis=1) & (np.abs(update).max(axis=1) < 100)
        path[t+1] = np.where(valid[:, None], update, np.nan)
    return path[SUBSTEPS*2::SUBSTEPS]


def score(prediction, origins, observations, stop):
    records = {}
    for horizon in HORIZONS:
        targets = origins + horizon
        eligible = targets < stop
        defined = prediction[horizon - 1][eligible]
        valid = np.isfinite(defined).all(axis=1)
        error = defined - observations[targets[eligible]]
        records[str(horizon)] = {"rmse": float(np.sqrt(np.mean(error**2))) if valid.all() else None,
                                 "complete": int(valid.sum()), "total": int(eligible.sum())}
    return records


def choose(candidates, simulate, data, validation_start, validation_stop, test_stop):
    validation_origins = np.arange(validation_start + 1, validation_stop - 1)
    best = None
    for predict, info in candidates:
        forecast = simulate(predict, data[validation_origins-1], data[validation_origins])
        scores = score(forecast, validation_origins, data, validation_stop)
        values = [v["rmse"] for v in scores.values()]
        if None not in values:
            loss = float(np.mean(np.square(values)))
            if best is None or loss < best[0]:
                best = loss, predict, info
    if best is None:
        return None
    loss, predict, info = best
    origins = np.arange(validation_stop - 1, test_stop - 1)
    paths = simulate(predict, data[origins - 1], data[origins])
    return {"validation_mse": loss, **info, "forecast": score(paths, origins, data, test_stop)}


def autoregress(step, previous, current):
    steps = []
    for _ in range(max(HORIZONS)):
        previous, current = current, step(current, previous)
        steps.append(current)
    return np.stack(steps)


def ar_features(now, past, target, names):
    current = {"own": now[:, target], "cross": now[:, 1-target],
               "own_memory": (past - now)[:, target], "cross_memory": (past - now)[:, 1-target]}
    return np.column_stack((np.ones(len(now)), *(current[name] for name in names)))


def ar_candidates(data, mask, terms):
    # All AR controls use the same complete triples, including the no-memory model.
    indices = np.flatnonzero(mask[:-2] & mask[1:-1] & mask[2:]) + 1
    if not len(indices):
        return
    now, past, change = data[indices], data[indices-1], data[indices+1] - data[indices]
    features = [ar_features(now, past, k, terms) for k in range(2)]
    for penalty in (.03, .3, 1., 3.):
        ridge = np.diag([0.] + [penalty] * len(terms))
        coefficients = [np.linalg.solve(x.T@x + ridge, x.T@change[:, k]) for k, x in enumerate(features)]

        def step(now, past, fitted=coefficients):
            growth = np.column_stack([ar_features(now, past, k, terms) @ weights for k, weights in enumerate(fitted)])
            return now + growth

        yield step, {"ridge": penalty, "rows": len(indices), "growth_coefficients": np.stack(coefficients).tolist()}


def designs(library, now, delay, target, lagged):
    features = library.transform(now)
    return np.column_stack((features, delay[:, 1-target])) if lagged else features


def sparse_candidates(path, mask, method, lagged):
    from weak_baseline import sparse_regression

    centres = np.flatnonzero(mask[:-2] & mask[1:-1] & mask[2:]) + 1
    if not len(centres):
        return
    for degree in (1, 2):
        library = PolynomialFeatures(degree).fit(path)
        for width in ((3,) if method == "sindy" else (3, 5)):
            if method == "sindy":
                now = path[centres]
                prior = path[centres-1] - now
                target = (path[centres+1] - path[centres-1])/2
                design = [designs(library, now, prior, j, lagged) for j in range(2)]
            else:
                observed = np.lib.stride_tricks.sliding_window_view(mask, width + 1).all(axis=1)
                starts = np.flatnonzero(observed) + 1
                indices = starts[:, None] + np.arange(width-1)
                frac, weight, derivative = weak_quadrature(width)
                x = path[indices, None] + frac[None, None, :, None] * (path[indices+1, None] - path[indices, None])
                previous = path[indices-1, None] + frac[None, None, :, None] * (path[indices, None] - path[indices-1, None])
                target = np.einsum("ij,nijk->nk", derivative, x)
                now, prior = x.reshape(-1, 2), (previous - x).reshape(-1, 2)
                design = [np.einsum("ij,nijk->nk", weight, designs(library, now, prior, j, lagged)
                                    .reshape((*x.shape[:-1], -1))) for j in range(2)] if len(starts) else []
            if not design or len(target) <= design[0].shape[1]:
                continue
            for threshold, ridge in product((.01, .06, .15), (.003, .05)):
                coefficients = [sparse_regression(x, target[:, [j]], threshold, ridge)[:, 0]
                                for j, x in enumerate(design)]

                def predict(now, past, lib=library, fitted=coefficients):
                    # Finite placeholders keep sklearn's transform usable after a failed path.
                    valid = np.isfinite(now).all(axis=1) & np.isfinite(past).all(axis=1)
                    result = np.full_like(now, np.nan)
                    if valid.any():
                        changes = past[valid] - now[valid]
                        result[valid] = np.column_stack([designs(lib, now[valid], changes, j, lagged) @ w
                                                         for j, w in enumerate(fitted)])
                    return result

                yield predict, {"degree": degree, "width": width, "ridge": ridge, "threshold": threshold,
                                "coefficient": [v.tolist() for v in coefficients], "rows": len(target)}


def gp_candidates(lagged, temporal_labels):
    from gp_reconstruction import VectorFieldGP

    def inputs(x, past, target):
        return np.column_stack((x, (past - x)[:, 1-target])) if lagged else x

    for time_width, states, derivatives in temporal_labels:
        current, prior = states[1:-1], states[:-2]
        query = [inputs(current, prior, j) for j in range(2)]
        for width, ridge in product((.75, 1.5, 3.), (.03, .15, .5)):
            dimension = query[0].shape[1]
            length = np.full(dimension, width)
            models = [VectorFieldGP.fit(x, derivatives[1:-1, [j]], length, ridge)
                      for j, x in enumerate(query)]

            def predict(now, past, fields=models):
                return np.column_stack([field.predict(inputs(now, past, j))[:, 0]
                                        for j, field in enumerate(fields)])

            yield predict, {"time_width": float(time_width), "field_length": width, "ridge": ridge,
                            "rows": len(current)}


def evaluate(values, mask, split, stop):
    from linear_pilots import filter_smooth, oracle_lds
    from parallel_nonlinear import temporal_candidates

    n = split - 6
    train = values[:n]
    sensor = np.full(2, .20)
    A, b, Q = oracle_lds(train, mask, sensor, iterations=100)
    *_, smoothed, _, _ = filter_smooth(train, mask, A, b, Q, np.diag(sensor**2),
                                     train[mask].mean(axis=0), np.eye(2))
    ticks = np.arange(n)
    temporal = list(temporal_candidates(ticks, smoothed, np.full(2, .05), ticks, (1., 2., 4., 6.)))
    methods = {key: choose(ar_candidates(train, mask, terms), autoregress, values, n, split, stop)
               for key, terms in AR_FEATURES.items()}
    for lagged in (False, True):
        suffix = "_cross_delay" if lagged else ""
        for name in ("sindy", "weak", "gp"):
            candidates = gp_candidates(lagged, temporal) if name == "gp" else sparse_candidates(
                smoothed, mask, name, lagged)
            methods["affine_" + name + suffix] = choose(candidates, integrate, values, n, split, stop)
    origins = np.arange(split - 1, stop - 1)
    future = np.repeat(values[origins][None, ...], 3, axis=0)
    methods["persistence"] = {"forecast": score(future, origins, values, stop)}
    return methods


def task(source, fold, seed, out, vendor):
    configure_imports(vendor)
    from run import Coordinates, write_json

    path = out / str(fold) / f"seed_{seed}.json"
    if path.is_file():
        return path, "reused"
    with threadpool_limits(limits=1):
        years, counts, _ = load_counts(source)
        start = int(np.searchsorted(years, fold))
        n = start - 6
        masks = [np.ones(n, dtype=bool), *(fixed_gaps(n, k, seed) for k in (3, 2, 1))]
        common = np.logical_and.reduce(masks)
        domain = np.log(counts)
        coords = Coordinates.fit(domain[:n][common])
        values = coords.encode(domain)
        cases = {name: evaluate(values, mask, start, start + 8) for name, mask in zip(CONDITIONS, masks)}
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {"fold": fold, "seed": seed, "train_years": years[:n].tolist(),
                          "retained_masks": {name: m.tolist() for name, m in zip(CONDITIONS, masks)},
                          "conditions": cases})
    return path, "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "ecosystem_lags" / "cases")
    parser.add_argument("--vendor", type=Path, default=RESULTS / "expanded_benchmark" / "vendor")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(task, args.source.resolve(), fold, seed, args.out_dir.resolve(), args.vendor.resolve())
                for fold, seed in product(YEARS, args.seeds)]
        for job in as_completed(jobs):
            path, status = job.result()
            print(f"{path}: {status}", flush=True)


if __name__ == "__main__":
    main()
