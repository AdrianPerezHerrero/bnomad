"""Test ODE reconstruction on ENSO with partially observed physical-clock states."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import json
import warnings
from hashlib import sha256

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.preprocessing import PolynomialFeatures
from threadpoolctl import threadpool_limits

from ecosystem_benchmark import weak_quadrature
from gap_length_benchmark import fixed_gaps
from gp_reconstruction import VectorFieldGP, field_covariance, space_filling, temporal_operator
from kalman_sindy_reference import fit_brownian
from run_full_benchmark import RESULTS, configure_imports


FOLDS = (1997, 2002, 2009, 2014, 2020, 2023)
TEST_START = {1997: "1996-06", 2002: "2001-06", 2009: "2008-06", 2014: "2014-06",
              2020: "2019-06", 2023: "2022-06"}
SEEDS = (0, 3, 7, 11, 17, 23)
HORIZONS = (3, 6, 12)
GAPS = {"short": 12, "medium": 6, "long": 3}
CONDITIONS = ("intact", *GAPS)
SST_NAME = "ersst5.nino.mth.91-20.ascii"
WWV_NAME = "wwv.dat"
OMEGA = 2 * np.pi / 12
END = np.datetime64("2026-01", "M")


def read_records(directory):
    sst, wwv = {}, {}
    for line in (directory / SST_NAME).read_text(encoding="ascii").splitlines():
        cells = line.split()
        if len(cells) == 10 and cells[0].isdigit():
            date = np.datetime64(f"{int(cells[0]):04d}-{int(cells[1]):02d}", "M")
            sst[date] = float(cells[-1])
    for line in (directory / WWV_NAME).read_text(encoding="ascii").splitlines():
        cells = line.split()
        if len(cells) == 3 and len(cells[0]) == 6 and cells[0].isdigit():
            date = np.datetime64(cells[0][:4] + "-" + cells[0][4:], "M")
            wwv[date] = float(cells[-1]) / 1e14
    dates = np.arange(np.datetime64("1980-01", "M"), END, dtype="datetime64[M]")
    states = np.array([(sst[date], wwv[date]) for date in dates])
    if not np.isfinite(states).all() or np.max(np.abs(states)) > 20:
        raise ValueError("Invalid NOAA indices or missing-value sentinel")
    return dates, states


def harmonics(t):
    return np.column_stack((np.sin(OMEGA * t), np.cos(OMEGA * t)))


def state_and_season(x, t):
    return np.column_stack((x, harmonics(t)))


def masked_rts(values, seen, A, b, Q, R):
    """Filter and smooth a fixed affine model with channel-specific observation masks."""
    dimension = values.shape[1]
    identity = np.eye(dimension)
    prior = np.array([values[seen[:, j], j][0] for j in range(dimension)])
    predicted, filtered = np.empty_like(values), np.empty_like(values)
    P, P_pred = np.empty((len(values), dimension, dimension)), np.empty((len(values), dimension, dimension))
    for t, mask in enumerate(seen):
        predicted[t] = A @ filtered[t - 1] + b if t else prior
        P_pred[t] = A @ P[t - 1] @ A.T + Q if t else identity
        cross = P_pred[t][:, mask]
        noise = R[np.ix_(mask, mask)]
        gain = np.linalg.solve(P_pred[t][np.ix_(mask, mask)] + noise, cross.T).T
        filtered[t] = predicted[t] + gain @ (values[t, mask] - predicted[t, mask])
        projection = identity.copy()
        projection[:, mask] -= gain
        P[t] = projection @ P_pred[t] @ projection.T + gain @ noise @ gain.T
    state, covariance = filtered.copy(), P.copy()
    lags = np.empty_like(P[1:])
    for t in range(len(values) - 2, -1, -1):
        gain = np.linalg.solve(P_pred[t + 1], A @ P[t]).T
        state[t] += gain @ (state[t + 1] - predicted[t + 1])
        covariance[t] += gain @ (covariance[t + 1] - P_pred[t + 1]) @ gain.T
        lags[t] = covariance[t + 1] @ gain.T
    return state, covariance, lags, P_pred


def affine_smooth(values, seen, *, structure="coupled", iterations=18, diagnostics=False, observation_sd=.07):
    """Masked-observation RTS and EM with diagonal process and observation covariance."""
    dimension = values.shape[1]
    complete = seen.all(axis=1)
    consecutive = complete[:-1] & complete[1:]
    design = np.column_stack((values[:-1][consecutive], np.ones(consecutive.sum())))
    columns = [np.arange(dimension + 1) if structure == "coupled" else [j, dimension]
               for j in range(dimension)]
    coefs = np.zeros((dimension, dimension + 1))
    for j, subset in enumerate(columns):
        coefs[j, subset] = np.linalg.lstsq(design[:, subset], values[1:][consecutive, j], rcond=None)[0]
    Q = np.diag(np.maximum((values[1:][consecutive] - design @ coefs.T).var(axis=0), 1e-6))
    R = np.eye(dimension) * observation_sd**2
    for step in range(iterations + 1):
        A, b = coefs[:, :-1], coefs[:, -1]
        state, covariance, lags, prediction_covariance = masked_rts(values, seen, A, b, Q, R)
        if step == iterations:
            if diagnostics:
                return state, A, b, {"Q": Q, "R": R, "smoothed_covariance": covariance,
                                     "prediction_covariance": prediction_covariance}
            return state, A, b
        design = np.column_stack((state[:-1], np.ones(len(state) - 1)))
        xx, yx, yy = design.T @ design, state[1:].T @ design, state[1:].T @ state[1:]
        xx[:-1, :-1] += covariance[:-1].sum(axis=0)
        yx[:, :-1] += lags.sum(axis=0)
        yy += covariance[1:].sum(axis=0)
        for j, subset in enumerate(columns):
            coefs[j, subset] = np.linalg.solve(xx[np.ix_(subset, subset)], yx[j, subset])
        Q = np.diag(np.maximum(np.diag(yy - coefs @ yx.T) / len(design), 1e-6))


def brownian_smooth(x, seen):
    return tuple(np.column_stack(parts) for parts in zip(*[
        fit_brownian(x[:, j:j+1], seen[:, j], 1)[:2] for j in range(x.shape[1])
    ]))


def temporal_labels(x, seen, width):
    t = np.arange(len(x), dtype=float)
    states, slopes = np.empty_like(x), np.empty_like(x)
    for j in range(x.shape[1]):
        visible = seen[:, j]
        loc, velocity, *_ = temporal_operator(t[visible], width, .07**2, query=t)
        states[:, j] = loc @ x[visible, j]
        slopes[:, j] = velocity @ x[visible, j]
    return states, slopes


def likelihood_field(x, slopes):
    selected = space_filling(x / [1., 1., 2., 2.], 120)
    centres, targets = x[selected], slopes[selected]
    residual = targets - targets.mean(axis=0)

    def objective(log_params):
        a, b, seasonal, ridge = np.exp(log_params)
        K = field_covariance(centres, centres, [a, b, seasonal, seasonal], "matern32")
        K.flat[::len(K) + 1] += ridge
        factor = cho_factor(K, lower=True)
        variance = np.maximum(np.mean(residual * cho_solve(factor, residual), axis=0), 1e-16)
        return np.log(factor[0].diagonal()).sum() * 4 + len(K) * np.log(variance).sum()

    bounds = np.log([[.25, 12.], [.25, 12.], [.5, 16.], [.0001, 1.]])
    fit = minimize(objective, np.log([2., 2., 3., .04]), method="L-BFGS-B", bounds=bounds)
    a, b, seasonal, ridge = np.exp(fit.x)
    model = VectorFieldGP.fit(x, slopes, [a, b, seasonal, seasonal], ridge, selected, kernel="matern32")
    return model, {"length": model.length.tolist(), "ridge": float(ridge), "converged": bool(fit.success)}


def ode_step(rhs, x, t):
    for delta in (0., .5):
        a = rhs(x, t + delta)
        b = rhs(x + .25 * a, t + delta + .25)
        c = rhs(x + .25 * b, t + delta + .25)
        d = rhs(x + .5 * c, t + delta + .5)
        x = x + (a + 2*b + 2*c + d) / 12
    return x


def rolling(step, data, first, last, *, score_start=None):
    """Use the same measured issue state and valid target months at each lead."""
    start = first if score_start is None else score_start
    ticks = np.arange(first - 1, last - min(HORIZONS))
    predicted = data[ticks].copy()
    result = {}
    for h in range(1, max(HORIZONS) + 1):
        live = np.isfinite(predicted).all(axis=1)
        with np.errstate(over="ignore", invalid="ignore"):
            if live.any():
                predicted[live] = step(predicted[live], ticks[live] + h - 1)
        predicted[~np.isfinite(predicted).all(axis=1) | (np.abs(predicted).max(axis=1) > 30)] = np.nan
        if h in HORIZONS:
            target = ticks + h
            eligible = (target >= max(start, first + max(HORIZONS) - 1)) & (target < last)
            result[h] = target[eligible], predicted[eligible]
    return result


def score_rolling(predictions, values):
    errors = [np.mean((pred - values[ticks])**2) for ticks, pred in predictions.values()]
    return float(np.mean(errors)) if np.isfinite(errors).all() else 1e6


def choose_gp(x, seen, standard, train_end, test_start, *, label_members=None):
    t = np.arange(len(x))
    members = seen.all(axis=1) if label_members is None else label_members
    best = None
    for width in (1.5, 2.5, 4.):
        states, slopes = temporal_labels(x, seen, width)
        field, card = likelihood_field(state_and_season(states[members], t[members]), slopes[members])

        def rhs(x, t, field=field):
            return field.predict(state_and_season(x, t))

        def step(x, t, rhs=rhs):
            return ode_step(rhs, x, t)

        val = score_rolling(rolling(step, standard, train_end, test_start), standard)
        if best is None or val < best[0]:
            best = val, step, rhs, {**card, "temporal_width": width, "validation_mse": val}, states
    return best[1:]


def seasonal_library(library, x, t):
    return np.einsum("ni,nj->nij", library.transform(x), np.column_stack((np.ones(len(t)), harmonics(t)))) \
        .reshape(len(t), -1)


def sparse_candidates(x, seen, library, *, weak=False, slopes=None):
    if weak:
        for width in (5, 9):
            start = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(seen, width).all(axis=1))
            if not len(start):
                continue
            left = start[:, None] + np.arange(width - 1)
            fraction, weights, derivatives = weak_quadrature(width)
            ticks = left[..., None] + fraction
            points = x[left, None] + fraction[None, None, :, None] * (x[left + 1, None] - x[left, None])
            features = seasonal_library(library, points.reshape(-1, 2), ticks.ravel())
            yield width, np.einsum("ij,nijk->nk", weights, features.reshape(*ticks.shape, -1)), \
                np.einsum("ij,nijk->nk", derivatives, points)
    else:
        for width in ((3, 5) if slopes is None else (3,)):
            radius = width // 2
            ticks = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(seen, width).all(axis=1)) + radius
            if not len(ticks):
                continue
            if slopes is not None:
                derivative = slopes[ticks]
            elif width == 3:
                derivative = (x[ticks + 1] - x[ticks - 1]) / 2
            else:
                derivative = (x[ticks - 2] - 8*x[ticks - 1] + 8*x[ticks + 1] - x[ticks + 2]) / 12
            yield width, seasonal_library(library, x[ticks], ticks), derivative


def choose_sindy(x, seen, values, train_end, test_start, ps, *, weak=False, slopes=None):
    best = None
    for degree in (2, 3):
        library = PolynomialFeatures(degree).fit(x[seen])
        for width, design, targets in sparse_candidates(x, seen, library, weak=weak, slopes=slopes):
            if len(design) < design.shape[1]:
                continue
            for threshold in (.1, .3, .6):
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Sparsity parameter is too big.*")
                    optimizer = ps.STLSQ(threshold=threshold, alpha=.03, normalize_columns=True).fit(design, targets)
                coefficients = optimizer.coef_.T

                def rhs(x, t, library=library, coefficients=coefficients):
                    return seasonal_library(library, np.clip(x, -50, 50), t) @ coefficients

                def step(x, t, rhs=rhs):
                    return ode_step(rhs, x, t)

                loss = score_rolling(rolling(step, values, train_end, test_start), values)
                if best is None or loss < best[0]:
                    best = loss, step, rhs, {"degree": degree, "width": width, "threshold": threshold,
                                             "coefficients": coefficients.tolist(), "validation_mse": loss}
    return best[1:] if best is not None else (None, None, {})


def choose_linear(x, seen, values, train_end, test_start, *, continuous):
    t = np.flatnonzero(seen[:-1] & seen[1:])
    library = PolynomialFeatures(1).fit(x[seen])
    design = (seasonal_library(library, (x[t] + x[t+1]) / 2, t + .5) if continuous else
              np.column_stack((np.ones(len(t)), state_and_season(x[t], t))))
    targets = x[t+1] - x[t]
    best = None
    for ridge in (.01, .3, 3.):
        beta = np.linalg.solve(design.T @ design + ridge*np.eye(design.shape[1]), design.T @ targets)
        if continuous:
            def rhs(x, t, beta=beta):
                return seasonal_library(library, np.clip(x, -50, 50), t) @ beta

            def step(x, t, rhs=rhs):
                return ode_step(rhs, x, t)
        else:
            rhs = None

            def step(x, t, beta=beta):
                return x + np.column_stack((np.ones(len(t)), state_and_season(x, t))) @ beta

        loss = score_rolling(rolling(step, values, train_end, test_start), values)
        if best is None or loss < best[0]:
            best = loss, step, rhs, {"coefficients": beta.tolist(), "ridge": ridge, "validation_mse": loss}
    return best[1:]


def field_metrics(rhs, states, ticks, scale):
    if rhs is None or not len(states):
        return None
    effects = []
    for channel, output in ((1, 0), (0, 1)):
        delta = np.eye(2)[channel] * .1
        estimate = (rhs(states + delta, ticks) - rhs(states - delta, ticks))[:, output] / .2
        effects.append(estimate * scale[output] / scale[channel])
    return {"median_heat_to_sst": float(np.median(effects[0])),
            "median_sst_to_heat": float(np.median(effects[1])),
            "both_signs_fraction": float(np.mean((effects[0] > 0) & (effects[1] < 0))),
            "supported_months": len(ticks),
            "seasonal_both_fraction": {str(q): float(np.mean((effects[0][which] > 0) & (effects[1][which] < 0)))
                                       for q in range(4) if (which := ticks % 12 // 3 == q).any()}}


def case(task):
    from benchmark_dependencies import load_pysindy

    source, vendor, out, fold, condition, seed = task
    configure_imports(vendor)
    ps, _ = load_pysindy()
    with threadpool_limits(1):
        return fit_case(source, out, fold, condition, seed, ps)


def fit_case(source, out, fold, condition, seed, ps):
    dates, physical = read_records(source)
    first = int(np.searchsorted(dates, np.datetime64(TEST_START[fold])))
    last, end = min(first + 36, len(dates)), first - 24
    t = np.arange(end)
    seen = np.ones((end, 2), dtype=bool)
    if condition != "intact":
        seen[:, 1] = fixed_gaps(end, GAPS[condition], seed)
    center = np.array([physical[:end][seen[:, j], j].mean() for j in range(2)])
    scale = np.array([physical[:end][seen[:, j], j].std() for j in range(2)])
    values = (physical - center) / scale
    x = np.where(seen, values[:end], np.nan)
    complete, all_ticks = seen.all(axis=1), np.ones(end, dtype=bool)
    affine, A, b = affine_smooth(x, seen)
    diagonal, *_ = affine_smooth(x, seen, structure="diagonal")
    brownian, brownian_slopes = brownian_smooth(x, seen)
    models, reconstructions = {}, {"affine_rts": affine, "diagonal_rts": diagonal, "brownian_rts": brownian}
    for name, track, available in (("direct_gp", x, seen), ("affine_gp", affine, np.ones_like(seen)),
                                   ("brownian_gp", brownian, np.ones_like(seen))):
        step, rhs, card, path = choose_gp(track, available, values, end, first)
        models[name] = step, rhs, card
        if name == "direct_gp":
            reconstructions["temporal_gp"] = path
    if complete.all():
        models["affine_gp_visible"] = models["affine_gp"]
    else:
        step, rhs, card, _ = choose_gp(affine, np.ones_like(seen), values, end, first, label_members=complete)
        models["affine_gp_visible"] = step, rhs, card
    reconstructions["interpolation"] = x.copy()
    reconstructions["interpolation"][:, 1] = np.interp(t, t[complete], x[complete, 1])
    for name, track, available, weak, slopes in (
        ("sindy", x, complete, False, None), ("weak_sindy", x, complete, True, None),
        ("affine_sindy", affine, all_ticks, False, None), ("affine_weak_sindy", affine, all_ticks, True, None),
        ("brownian_sindy", brownian, all_ticks, False, brownian_slopes),
    ):
        models[name] = choose_sindy(track, available, values, end, first, ps, weak=weak, slopes=slopes)
    for name, continuous in (("seasonal_ar", False), ("seasonal_recharge", True)):
        models[name] = choose_linear(x, complete, values, end, first, continuous=continuous)
    models["affine_recharge"] = choose_linear(affine, all_ticks, values, end, first, continuous=True)
    models["affine_only"] = lambda x, _: x @ A.T + b, None, {"A": A.tolist(), "b": b.tolist()}
    models["persistence"] = lambda x, _: x, None, {}
    held_out = np.arange(first, last)
    weights = [1., 1., .5, .5]
    supported = cdist(state_and_season(values[held_out], held_out) * weights,
                      state_and_season(x[complete], t[complete]) * weights).min(axis=1) <= .85
    probe_t = held_out[supported]
    row = {"fold": fold, "condition": condition, "seed": seed, "models": {},
           "train": [str(dates[0]), str(dates[end-1])], "validation": [str(dates[end]), str(dates[first-1])],
           "test": [str(dates[first]), str(dates[last-1])], "held_out_h": int((~complete).sum()),
           "gaps_h": [(str(dates[a]), str(dates[b-1])) for a, b in
                      np.flatnonzero(np.diff(np.r_[False, ~complete, False])).reshape(-1, 2)]}
    if not complete.all():
        row["gap_rmse_1e14_m3"] = {name: float(np.sqrt(np.mean((path[~complete, 1] - values[:end][~complete, 1])**2))*scale[1])
                                   for name, path in reconstructions.items()}

    fields, charts = {}, {}
    for name, (step, rhs, cfg) in models.items():
        results = {"fit": cfg, "field": field_metrics(rhs, values[probe_t], probe_t, scale), "forecast": {}}
        row["models"][name] = results
        if step is None:
            continue
        for h, (target, pred) in rolling(step, values, first, last).items():
            valid = np.isfinite(pred).all(axis=1)
            values_h = {"n": len(target), "complete": int(valid.sum())}
            if valid.any():
                error = pred[valid] - values[target[valid]]
                values_h["rmse"] = (np.sqrt(np.mean(error**2, axis=0)) * scale).tolist()
                values_h["sse"] = (np.sum(error**2, axis=0) * scale**2).tolist()
                values_h["joint_standardized_rmse"] = float(np.sqrt(np.mean(error**2)))
                origin = values[target[valid] - h, 1]
                values_h["heat_direction_correct"] = int(np.sum((pred[valid, 1] > origin) == (values[target[valid], 1] > origin)))
            if h == 6 and valid.all():
                actual_heat = np.convolve(values[target, 1], np.ones(3)/3, "valid")
                model_heat = np.convolve(pred[:, 1], np.ones(3)/3, "valid")
                values_h["heat_extrema_month_error"] = [int(abs(f(actual_heat) - f(model_heat))) for f in (np.argmax, np.argmin)]
            results["forecast"][h] = values_h
            if h == 6:
                charts[name] = {"targets": target.tolist(), "predictions": (pred*scale + center).tolist()}
        if condition in ("intact", "medium") and seed in (None, SEEDS[0]) and rhs is not None:
            sst, heat = np.meshgrid(np.linspace(-2.4, 2.9, 19), np.linspace(-4.9, 3.5, 19))
            points = np.column_stack((sst.ravel(), heat.ravel()))
            field_coordinates = (points - center) / scale
            fields[name] = {str(month+1): (rhs(field_coordinates, np.full(len(points), month))*scale).tolist()
                            for month in (2, 5, 8, 11)}
            fields["points"] = points.tolist()
            fields["training_states"] = physical[:end][complete].tolist()

    write_json(out / f"{fold}_{condition}_{seed}.json", row)
    if fields:
        write_json(out / f"figure_{fold}_{condition}.json", {"fields": fields, "forecasts": charts,
                                                            "reconstructed_training_heat": {k: (v[:, 1]*scale[1]+center[1]).tolist()
                                                                                            for k, v in reconstructions.items()}})
    return row


def write_json(path, data):
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return None if isinstance(value, float) and not np.isfinite(value) else value

    path.write_text(json.dumps(clean(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=RESULTS / "enso_study" / "data")
    parser.add_argument("--output", type=Path, default=RESULTS / "enso_study")
    parser.add_argument("--vendor", type=Path, default=RESULTS / "expanded_benchmark" / "vendor")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=FOLDS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    cases = args.output / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    tasks = [(args.data, args.vendor, cases, year, condition, seed) for year in args.folds
             for condition, seed in [("intact", None), *product(GAPS, args.seeds)]]
    with ProcessPoolExecutor(max_workers=args.workers) as runner:
        rows = []
        for row in runner.map(case, tasks):
            print(row["fold"], row["condition"], row["seed"], flush=True)
            rows.append(row)
    hashes = {name: sha256((args.data / name).read_bytes()).hexdigest() for name in (SST_NAME, WWV_NAME)}
    write_json(args.output / "results.json", {"source_sha256": hashes, "cases": rows})


if __name__ == "__main__":
    main()
