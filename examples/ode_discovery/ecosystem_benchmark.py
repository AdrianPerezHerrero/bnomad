"""Forecast held-out Isle Royale census years from masked training counts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from functools import lru_cache
from hashlib import sha1
from itertools import product
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from sklearn.preprocessing import PolynomialFeatures
from threadpoolctl import threadpool_limits

from gap_length_benchmark import fixed_gaps
from kalman_sindy_reference import fit_brownian
from run_full_benchmark import RESULTS, configure_imports


SOURCE_BLOB = "1ad0c96e87541fe08d7f4eb1b672fec2fb6a3fa0"
YEARS = (1995, 2003, 2011)
DEFAULT_SEEDS = (0, 3, 7, 11, 17, 23)
SUBSTEPS = 8
METHODS = ("sindy", "weak", "gp", "affine_gp", "affine_sindy", "affine_weak", "brownian_sindy",
           "ensemble_sindy", "persistence", "independent_ar", "cross_species_ar", "winter_ar")
CONDITIONS = ("intact", "short", "medium", "long")
HORIZONS = (1, 3)


def load_counts(path):
    raw = path.read_bytes()
    blob = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if blob != SOURCE_BLOB:
        raise ValueError(f"Unexpected source blob {blob}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    years = np.array([int(row["year"]) for row in rows])
    counts = np.array([[int(row["moose"]), int(row["wolves"])] for row in rows], dtype=float)
    winter = np.array([float(row["Jan-Feb (temp, F)"]) for row in rows])
    if not np.array_equal(years, np.arange(1959, 2020)) or not (counts > 0).all():
        raise ValueError("Unexpected census periods or counts")
    return years, counts, winter


def annual_validation(values):
    """Use substeps for integration and score only observed annual ticks."""
    grid = np.arange(SUBSTEPS * 3 + 1) / SUBSTEPS
    select = np.isclose(grid, grid.round())
    validation = np.zeros((len(values) - 3, len(grid), values.shape[1]))
    for i, window in enumerate(validation):
        window[select] = values[i:i + 4]
    return grid, select, validation


def derivative_data(track, members, slopes=None):
    tick = np.flatnonzero(members[:-2] & members[1:-1] & members[2:]) + 1
    derivative = (track[tick + 1] - track[tick - 1]) / 2 if slopes is None else slopes[tick]
    yield 3, track[tick], derivative
    tick = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(members, 5).all(axis=1)) + 2
    if len(tick):
        derivative = ((track[tick - 2] - 8 * track[tick - 1] + 8 * track[tick + 1] - track[tick + 2]) / 12
                      if slopes is None else slopes[tick])
        yield 5, track[tick], derivative


@lru_cache(maxsize=4)
def weak_quadrature(width):
    nodes, weights = leggauss(6)
    fraction = (nodes + 1) / 2
    radius = (width - 1) / 2
    scaled = (np.arange(width - 1)[:, None] + fraction) / radius - 1
    phi = (1 - scaled**2)**3
    dphi = -6 * scaled * (1 - scaled**2)**2 / radius
    return fraction, phi * weights / 2, -dphi * weights / 2


def weak_data(track, members, library):
    for width in (3, 5, 7):
        starts = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(members, width).all(axis=1))
        if not len(starts):
            continue
        left = starts[:, None] + np.arange(width - 1)
        fraction, weights, derivatives = weak_quadrature(width)
        points = track[left, None] + fraction[None, None, :, None] * (track[left + 1, None] - track[left, None])
        features = library.transform(points.reshape(-1, 2)).reshape(*points.shape[:-1], -1)
        yield width, np.einsum("ij,nijk->nk", weights, features), np.einsum("ij,nijk->nk", derivatives, points)


def fit_sparse(track, members, validation, grid, valid_ticks, *, weak=False, slopes=None, ensemble_seed=None):
    from expanded_benchmark import tune_sparse

    best = None
    for degree in (1, 2, 3):
        library = PolynomialFeatures(degree).fit(track[members])
        if weak:
            candidates = weak_data(track, members, library)
        else:
            candidates = ((width, library.transform(x), y) for width, x, y in derivative_data(track, members, slopes)
                          if len(x))
        fit = tune_sparse(candidates, library.powers_, validation, grid, ensemble_seed=ensemble_seed,
                          validation_mask=valid_ticks)
        if fit is not None and (best is None or fit[0] < best[0]):
            loss, model, metadata = fit
            best = (loss, model.predict, {**metadata, "degree": degree, "coefficients": model.coefficients.tolist(),
                                         "powers": model.powers.tolist()})
    return best


def map_predict(track, mask, validation, met, val_met, method):
    """Select a regularized annual growth map for each species jointly."""
    seen = mask[:-1] & mask[1:]
    weather = method == "winter_ar"
    independently = method == "independent_ar"
    center, scale = met[mask].mean(), met[mask].std()

    def design(states, temperature):
        parts = (states, (temperature - center) / scale) if weather else (states,)
        return np.column_stack((np.ones(len(states)), *parts))

    starts, diff = track[:-1][seen], np.diff(track, axis=0)[seen]
    X = design(starts, met[:-1][seen])
    best = None
    for ridge in (.03, .3, 1.):
        coef = np.zeros((X.shape[1], 2))
        for j in range(2):
            columns = [0, j + 1] if independently else list(range(X.shape[1]))
            block = X[:, columns]
            penalty = np.diag([0.] + [ridge] * (len(columns) - 1))
            coef[columns, j] = np.linalg.solve(block.T @ block + penalty, block.T @ diff[:, j])
        candidate = validation[:-1].copy()
        losses = []
        for horizon in range(1, 2 if weather else 4):
            candidate = candidate[:len(validation) - horizon]
            candidate = candidate + design(candidate, val_met[:len(candidate)]) @ coef
            losses.append(np.mean((candidate - validation[horizon:])**2))
        score = np.mean(losses)
        if best is None or score < best[0]:
            best = score, ridge, coef
    score, ridge, coef = best

    def next_state(state, temperature):
        return state + design(np.atleast_2d(state), np.asarray([temperature]))[0] @ coef

    return next_state, {"validation_mse": float(score), "ridge": ridge, "growth_coefficients": coef.tolist()}


def affine_rts(train, mask, sensor):
    from linear_pilots import filter_smooth, oracle_lds

    A, b, Q = oracle_lds(train, mask, sensor, iterations=100)
    *_, smoothed, _, _ = filter_smooth(train, mask, A, b, Q, np.diag(sensor**2), train[mask].mean(axis=0), np.eye(2))
    return A, smoothed


def fit_field_gp(track, seen, noise, validation, grid, valid_ticks):
    from gp_reconstruction import choose_field
    from parallel_nonlinear import temporal_candidates

    ticks = np.arange(len(track))
    labels = temporal_candidates(ticks[seen], track[seen], noise, ticks, (1., 2., 4., 6.))
    return choose_field(labels, validation, grid, validation_mask=valid_ticks)


def evaluate(years, counts, winter, end_training, test_start, test_stop, mask, coords_mode, seed, coordinate_fit=None):
    from gp_reconstruction import rollout
    from run import Coordinates

    log_counts = np.log(counts)
    domain = log_counts if coords_mode == "log" else counts
    fit_mask = mask if coordinate_fit is None else coordinate_fit
    coords = Coordinates.fit(domain[:end_training][fit_mask])
    log_scale = log_counts[:end_training][fit_mask].std(axis=0)
    train, val = coords.encode(domain[:end_training]), coords.encode(domain[end_training:test_start])
    grid, valid_ticks, val_windows = annual_validation(val)
    sensor = np.full(2, .20)
    brownian, slopes, alpha = fit_brownian(train, mask, 1.)
    A, affine = affine_rts(train, mask, sensor)
    initial_models = {
        "sindy": fit_sparse(train, mask, val_windows, grid, valid_ticks),
        "weak": fit_sparse(train, mask, val_windows, grid, valid_ticks, weak=True),
        "affine_sindy": fit_sparse(affine, mask, val_windows, grid, valid_ticks),
        "affine_weak": fit_sparse(affine, mask, val_windows, grid, valid_ticks, weak=True),
        "brownian_sindy": fit_sparse(brownian, mask, val_windows, grid, valid_ticks, slopes=slopes),
        "ensemble_sindy": fit_sparse(train, mask, val_windows, grid, valid_ticks, ensemble_seed=seed),
    }
    for key, track, seen, n in (("gp", train, mask, sensor), ("affine_gp", affine, np.ones_like(mask), np.full(2, .05))):
        try:
            model, width, score = fit_field_gp(track, seen, n, val_windows, grid, valid_ticks)
            initial_models[key] = (score, model.predict, {"temporal_length_years": float(width)})
        except RuntimeError:
            initial_models[key] = None

    def to_log(encoded):
        physical = coords.decode(encoded)
        if coords_mode == "log":
            return physical
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(physical > 0, np.log(physical), np.nan)

    def field_forecast(predict, start, horizon):
        time = np.arange(horizon * SUBSTEPS + 1) / SUBSTEPS
        trajectory = rollout(predict, coords.encode(domain[start]), time)
        return trajectory[-1] if np.isfinite(to_log(trajectory)).all() else np.full(2, np.nan)

    def forecast_scores(step, horizons=HORIZONS):
        forecasts = {}
        for horizon in horizons:
            targets = np.arange(test_start, test_stop)
            begins = targets - horizon
            # Start all trajectories in the test era or at its immediately preceding observation.
            eligible = begins >= test_start - 1
            begins, targets = begins[eligible], targets[eligible]
            estimates = to_log(np.array([step(a, horizon) for a in begins]))
            actual = log_counts[targets]
            valid = np.isfinite(estimates).all(axis=1)
            scaled_error = (estimates[valid] - actual[valid]) / log_scale
            complete = valid.all()
            forecasts[str(horizon)] = {
                "rmse_training_sd": float(np.sqrt(np.mean(scaled_error**2))) if complete else None,
                "species_rmse_log": np.sqrt(np.mean((estimates - actual)**2, axis=0)).tolist() if complete else None,
                "completed": int(valid.sum()), "possible": len(targets),
                "target_years": years[targets].tolist(),
                "prediction_log": [x.tolist() if ok else None for x, ok in zip(estimates, valid)],
            }
        return forecasts

    def sensitivity(predict):
        z = domain[:end_training][mask]
        derivatives = []
        for target, source in ((0, 1), (1, 0)):
            plus, minus = z.copy(), z.copy()
            if coords_mode == "log":
                plus[:, source] += np.log(1.10)
                minus[:, source] -= np.log(1.10)
                magnitude = 1.
            else:
                plus[:, source] *= 1.10
                minus[:, source] /= 1.10
                magnitude = z[:, target]
            up, down = (predict(coords.encode(state))[:, target] for state in (plus, minus))
            effects = (up - down) * coords.scale[target] / (2 * magnitude)
            derivatives.append({"median_delta_log_growth": float(np.median(effects)),
                                "fraction_negative": float(np.mean(effects < -1e-8)),
                                "fraction_positive": float(np.mean(effects > 1e-8))})
        return {"wolves_to_moose": derivatives[0], "moose_to_wolves": derivatives[1]}

    scores = {}
    for key, fit in initial_models.items():
        if fit is None:
            scores[key] = {"status": "validation_failed"}
            continue
        value, predict, metadata = fit
        scores[key] = {"status": "fit", "validation_mse": value, **metadata,
                       "forecast": forecast_scores(lambda start, h: field_forecast(predict, start, h)),
                       "interaction": sensitivity(predict)}
    scores["persistence"] = {"status": "fit",
                             "forecast": forecast_scores(lambda start, _: coords.encode(domain[start]))}
    for key in ("independent_ar", "cross_species_ar", "winter_ar"):
        step, details = map_predict(train, mask, val, winter[:end_training], winter[end_training:test_start], key)

        def path(start, horizon):
            x = coords.encode(domain[start])
            for k in range(horizon):
                x = step(x, winter[start + k])
            return x

        scores[key] = {"status": "fit", **details,
                       "forecast": forecast_scores(path, (1,) if key == "winter_ar" else HORIZONS)}
    if (~mask).any():
        train_times = np.arange(len(train))
        seen = np.flatnonzero(mask)
        linear = np.column_stack([np.interp(train_times, seen, col[seen]) for col in train.T])
        gaps = {key: float(np.sqrt(np.mean(((to_log(series[~mask]) - log_counts[:end_training][~mask]) / log_scale)**2)))
                if np.isfinite(to_log(series[~mask])).all() else None
                for key, series in (("linear", linear), ("brownian", brownian), ("affine", affine))}
    else:
        gaps = {}
    return {"train_years": [int(years[0]), int(years[end_training - 1])],
            "validation_years": [int(years[end_training]), int(years[test_start - 1])],
            "test_years": [int(years[test_start]), int(years[test_stop - 1])],
            "missing": int((~mask).sum()), "train_rows": len(mask), "gap_rmse": gaps,
            "brownian_alpha": alpha.tolist(), "affine_transition": A.tolist(),
            "test_counts": counts[test_start:test_stop].tolist(), "methods": scores}


def task(source, fold, seed, coords_mode, out, vendor):
    configure_imports(vendor)
    from run import write_json

    path = out / coords_mode / str(fold) / f"seed_{seed}" / "metrics.json"
    if path.is_file():
        return path, "reused"
    with threadpool_limits(limits=1):
        years, counts, winter = load_counts(source)
        test_start = int(np.searchsorted(years, fold))
        end_training, test_stop = test_start - 6, test_start + 8
        masks = [np.ones(end_training, dtype=bool), *(fixed_gaps(end_training, count, seed) for count in (3, 2, 1))]
        common = np.logical_and.reduce(masks)
        conditions = {}
        for level, mask in zip(CONDITIONS, masks):
            row = evaluate(years, counts, winter, end_training, test_start, test_stop, mask, coords_mode, seed, common)
            conditions[level] = {**row, "gap_count": int(np.sum(mask[:-1] & ~mask[1:]))}
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_name("masks.npz"), masks=masks)
        write_json(path, {"coordinates": coords_mode, "seed": seed, "test_start": fold,
                          "source_blob": SOURCE_BLOB, "conditions": conditions})
    return path, "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinates", nargs="+", choices=("log", "count"), default=("log", "count"))
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--source", type=Path, default=RESULTS / "ecosystem_study" / "source" /
                        "WolvesMoose_IsleRoyale_June2019.csv")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "ecosystem_study" / "cases")
    parser.add_argument("--vendor", type=Path, default=RESULTS / "expanded_benchmark" / "vendor")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = [pool.submit(task, args.source.resolve(), fold, seed, mode, args.out_dir.resolve(), args.vendor.resolve())
                for mode, fold, seed in product(args.coordinates, YEARS, args.seeds)]
        for done in as_completed(runs):
            path, status = done.result()
            print(f"{path}: {status}", flush=True)


if __name__ == "__main__":
    main()
