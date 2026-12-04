"""Compare published XRO and DESN against numerical ODE discovery on shared ORAS5 inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys
import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.preprocessing import PolynomialFeatures
from threadpoolctl import threadpool_limits

from enso_benchmark import (FOLDS, GAPS, OMEGA, SEEDS, TEST_START, affine_smooth, brownian_smooth,
                            ode_step, temporal_labels, weak_quadrature, write_json)
from gap_length_benchmark import fixed_gaps
from gp_reconstruction import VectorFieldGP, field_covariance, space_filling
from run_full_benchmark import RESULTS, configure_imports


ROOT = RESULTS / "enso_xro_comparison"
MODES = ("Nino34", "WWV", "NPMM", "SPMM", "IOB", "IOD", "SIOD", "TNA", "ATL3", "SASD")
INPUT = "oras5_indices_1958-2025.nc"
LEADS = (1, 3, 6, 9, 12, 15, 18)
SELECT_LEADS = (3, 6, 12)
PLOT_FOLDS = (1997, 2014, 2020)


def read_inputs(root):
    import xarray as xr

    with xr.open_dataset(root / "data" / INPUT) as data:
        dates = data.time.values.astype("datetime64[M]")
        observed = np.column_stack([data[name].values for name in MODES])
    keep = (dates >= np.datetime64("1980-01")) & (dates <= np.datetime64("2025-05"))
    dates, observed = dates[keep], observed[keep]
    expected = np.arange(np.datetime64("1980-01"), np.datetime64("2025-06"), dtype="datetime64[M]")
    if not np.array_equal(dates, expected) or not np.isfinite(observed).all():
        raise ValueError("Expected a complete monthly ORAS5 record for the six test blocks")
    return dates, observed


def seasonal(t):
    phase = np.asarray(t)[:, None] * OMEGA * np.arange(1, 3)
    return np.column_stack((np.sin(phase), np.cos(phase)))


def design(x, t):
    return np.column_stack((x, seasonal(t)))


def integrate(step, initial, t, horizon, *, state_limit=30.):
    predictions = np.full((len(initial), horizon + 1, initial.shape[1]), np.nan)
    predictions[:, 0] = initial
    for k in range(horizon):
        state = predictions[:, k]
        live = np.isfinite(state).all(axis=1)
        if not live.any():
            break
        with np.errstate(over="ignore", invalid="ignore"):
            out = step(state[live], t[live] + k)
        out[~np.isfinite(out).all(axis=1) | (np.abs(out).max(axis=1) > state_limit)] = np.nan
        predictions[live, k+1] = out
    return predictions


def validation_score(forecast, values, first, last):
    origin = np.arange(first - 1, last - 1)
    p = forecast(values[origin], origin, max(SELECT_LEADS))
    errors = []
    for h in SELECT_LEADS:
        valid = origin + h < last
        error = p[valid, h, :2] - values[origin[valid] + h, :2]
        if not np.isfinite(error).all():
            return 1e6
        errors.append(np.mean(error**2))
    return float(np.mean(errors))


def fit_field(x, y):
    # Shared peripheral-mode and calendar scales keep evidence per hyperparameter comparable.
    d = y.shape[1]
    weights = np.r_[1., 1., np.repeat(np.sqrt(max(d - 2, 1)), d - 2), np.repeat(2., 4)]
    members = space_filling(x / weights, 150)
    centres, targets = x[members], y[members]
    residual = targets - targets.mean(axis=0)

    def lengths(params):
        ts, heat, remote, calendar, ridge = np.exp(params)
        return np.r_[ts, heat, np.repeat(remote, d-2), np.repeat(calendar, 4)], ridge

    def objective(params):
        widths, ridge = lengths(params)
        K = field_covariance(centres, centres, widths, "matern32")
        K.flat[::len(K)+1] += ridge
        factor = cho_factor(K, lower=True)
        variances = np.mean(residual * cho_solve(factor, residual), axis=0).clip(1e-16, None)
        return float(2*d*np.log(factor[0].diagonal()).sum() + len(K)*np.log(variances).sum())

    bounds = np.log([[.25, 20.], [.25, 20.], [.5, 30.], [.5, 30.], [1e-4, 1.]])
    opt = minimize(objective, np.log([2., 2., 3., 4., .04]), method="L-BFGS-B", bounds=bounds)
    widths, ridge = lengths(opt.x)
    gp = VectorFieldGP.fit(x, y, widths, ridge, members, kernel="matern32")
    return gp, {"lengths": widths.tolist(), "ridge": float(ridge), "likelihood_converged": bool(opt.success)}


def choose_gp(x, seen, values, end, first):
    complete = seen.all(axis=1)
    tick = np.arange(end)
    best = None
    for width in (1.5, 2.5, 4.):
        smooth, slopes = temporal_labels(x, seen, width)
        gp, params = fit_field(design(smooth[complete], tick[complete]), slopes[complete])

        def rhs(x, t, gp=gp):
            return gp.predict(design(x, t))

        def forecast(x, t, h, rhs=rhs):
            return integrate(lambda z, s: ode_step(rhs, z, s), x, t, h)

        loss = validation_score(forecast, values, end, first)
        if best is None or loss < best[0]:
            best = loss, forecast, rhs, {**params, "temporal_bandwidth": width, "validation_mse": loss}, smooth
    return best[1:]


def xro_fit(x, seen, center, scale):
    """Fit the archived XRO code at its published annual-plus-semiannual configuration."""
    from XRO import XRO

    offset = center / scale
    z = np.where(seen.all(axis=1)[:, None], x + offset, np.nan)
    names = list(MODES[:x.shape[1]])
    model = XRO(ncycle=12, ac_order=2)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered in log")
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered in power",
                                module="xarray.core.computation")
        fit = model.fit_matrix(z.T, var_names=names, maskb=[name for name in ("Nino34", "IOD") if name in names], n_th=1)
    L, _, _, square, cross_t, cross_h = model._retrieve_fit_parameters(fit)
    if not np.isfinite(L).all():
        raise ValueError("Non-finite reference XRO coefficients")

    def core(x, t):
        endpoint, average = np.empty_like(x), np.empty_like(x)
        months = t % 12
        for j in np.unique(months):
            member = months == j
            z = (x[member] + offset).T.copy()
            a, b = model._integration_core(z, L[:, :, j], square[:, j], cross_t[:, j], cross_h[:, j],
                                           np.zeros_like(z), 1./120., 10)
            endpoint[member], average[member] = a.T - offset, b.T - offset
        return endpoint, average

    def forecast(initial, t, horizon):
        predictions = np.full((len(initial), horizon + 1, initial.shape[1]), np.nan)
        current = initial.copy()
        predictions[:, 0] = initial
        for k in range(horizon):
            live = np.isfinite(current).all(axis=1)
            if not live.any():
                break
            with np.errstate(over="ignore", invalid="ignore"):
                end_state, average = core(current[live], t[live] + k)
            bad = (~np.isfinite(end_state).all(axis=1) | (np.abs(end_state).max(axis=1) > 30.))
            end_state[bad], average[bad] = np.nan, np.nan
            predictions[live, k+1], current[live] = average, end_state
        return predictions

    def rhs(x, t):
        z = x + offset
        j = np.floor(t).astype(int) % 12
        drift = np.einsum("abn,nb->na", L[:, :, j], z)
        drift += square[:, j].T * z**2 + cross_t[:, j].T * z * z[:, 1:2] + cross_h[:, j].T * z * z[:, :1]
        return drift / 12

    def step(x, t):
        return core(x, t)[0]

    return forecast, rhs, step, model, fit


def xro_smooth(x, seen, step):
    """Approximate Gaussian smoothing using the refitted nonlinear XRO monthly map."""
    n, d = x.shape
    eye = np.eye(d)
    complete = seen.all(axis=1)
    j = np.flatnonzero(complete[:-1] & complete[1:])
    residuals = x[j+1] - step(x[j], j)
    Q = np.diag(residuals.var(axis=0).clip(1e-5, None))
    R = eye * .07**2
    m, m_prior = np.empty_like(x), np.empty_like(x)
    P, P_prior, J = (np.empty((n, d, d)) for _ in range(3))
    m_prior[0], P_prior[0] = x[0], eye
    epsilon = 1e-4
    for t, channels in enumerate(seen):
        if t:
            prior = m[t-1]
            query = np.vstack((prior, prior + epsilon*eye, prior - epsilon*eye))
            with np.errstate(over="ignore", invalid="ignore"):
                mapped = step(query, np.full(len(query), t-1))
            if not np.isfinite(mapped).all():
                return np.full_like(x, np.nan)
            m_prior[t] = mapped[0]
            J[t] = (mapped[1:d+1] - mapped[d+1:]).T / (2*epsilon)
            P_prior[t] = J[t] @ P[t-1] @ J[t].T + Q
        cross = P_prior[t][:, channels]
        noise = R[np.ix_(channels, channels)]
        gain = np.linalg.solve(P_prior[t][np.ix_(channels, channels)] + noise, cross.T).T
        m[t] = m_prior[t] + gain @ (x[t, channels] - m_prior[t, channels])
        projection = eye.copy()
        projection[:, channels] -= gain
        P[t] = projection @ P_prior[t] @ projection.T + gain @ noise @ gain.T
    for t in range(n-2, -1, -1):
        gain = np.linalg.solve(P_prior[t+1], J[t+1] @ P[t]).T
        m[t] += gain @ (m[t+1] - m_prior[t+1])
    return m


def linear_var(x, seen, reference, end, first):
    available = seen.all(axis=1)
    t = np.flatnonzero(available[:-1] & available[1:])
    X = np.column_stack((np.ones(len(t)), design(x[t], t)))
    best = None
    for ridge in (.01, .3, 3.):
        coef = np.linalg.solve(X.T @ X + ridge*np.eye(X.shape[1]), X.T @ (x[t+1] - x[t]))

        def forecast(x, t, h, coef=coef):
            def step(z, s):
                return z + np.column_stack((np.ones(len(s)), design(z, s))) @ coef
            return integrate(step, x, t, h)

        loss = validation_score(forecast, reference, end, first)
        if best is None or loss < best[0]:
            best = loss, forecast, {"ridge": ridge, "validation_mse": loss}
    return best[1:]


def sindy(x, seen, reference, end, first, weak):
    from benchmark_dependencies import load_pysindy
    ps, _ = load_pysindy()

    members = seen.all(axis=1)
    library = PolynomialFeatures(2).fit(x[members])

    def features(z, s):
        return np.column_stack((library.transform(np.clip(z, -50, 50)), seasonal(s)))

    best = None
    for width in ((5, 9) if weak else (3, 5)):
        t = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(members, width).all(axis=1))
        if not len(t):
            continue
        if weak:
            fraction, weights, derivatives = weak_quadrature(width)
            left = t[:, None] + np.arange(width - 1)
            points = x[left, None] + fraction[None, None, :, None] * (x[left+1, None] - x[left, None])
            stamps = left[..., None] + fraction
            terms = features(points.reshape(-1, x.shape[1]), stamps.ravel()).reshape(*stamps.shape, -1)
            X = np.einsum("ij,nijk->nk", weights, terms)
            Y = np.einsum("ij,nijk->nk", derivatives, points)
        else:
            t += width // 2
            X = features(x[t], t)
            Y = ((x[t+1] - x[t-1])/2 if width == 3 else
                 (x[t-2] - 8*x[t-1] + 8*x[t+1] - x[t+2])/12)
        for threshold in (.15, .4, .8):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Sparsity parameter is too big.*")
                opt = ps.STLSQ(threshold=threshold, alpha=.12, normalize_columns=True).fit(X, Y)

            def rhs(z, s, coefficient=opt.coef_.T):
                return features(z, s) @ coefficient

            def forecast(x, t, h, rhs=rhs):
                return integrate(lambda z, s: ode_step(rhs, z, s), x, t, h)

            loss = validation_score(forecast, reference, end, first)
            if best is None or loss < best[0]:
                best = loss, forecast, rhs, {"window": width, "threshold": threshold, "validation_mse": loss}
    return best[1:]


def score_predictions(p, origins, latest, values, scale, center):
    scores = {}
    for h in LEADS:
        keep = origins+h < latest
        actual = values[origins[keep]+h, :2]
        pred = p[keep, h, :2]
        valid = np.isfinite(pred).all(axis=1)
        entry = {"n": len(actual), "complete": int(valid.sum())}
        if valid.any():
            error = (pred[valid] - actual[valid]) * scale[:2]
            entry.update(rmse=np.sqrt(np.mean(error**2, axis=0)).tolist(),
                         target=(origins[keep]+h).tolist(), prediction=(pred * scale[:2] + center[:2]).tolist())
        scores[str(h)] = entry
    return scores


def feedback(rhs, values, x, seen, first, last, scale):
    test = np.arange(first, last)
    train = np.flatnonzero(seen.all(axis=1))
    weights = np.r_[1., 1., np.repeat(.25, values.shape[1]-2), np.repeat(.35, 4)]
    supported = cdist(design(values[test], test)*weights, design(x[train], train)*weights).min(axis=1) <= 1.1
    t = test[supported]
    if not len(t):
        return None
    perturbation = np.eye(values.shape[1]) * .1
    cross = [(rhs(values[t]+perturbation[j], t) - rhs(values[t]-perturbation[j], t))[:, k] / .2
             for j, k in ((1, 0), (0, 1))]
    return {"months": len(t), "heat_to_sst": float(np.median(cross[0])*scale[0]/scale[1]),
            "sst_to_heat": float(np.median(cross[1])*scale[1]/scale[0]),
            "both_directions": float(np.mean((cross[0] > 0) & (cross[1] < 0)))}


def figure_fields(rhs, reference, origins, scale, center, month):
    xx, yy = np.meshgrid(np.linspace(-2.6, 2.9, 25), np.linspace(-28., 19., 25))
    points = np.column_stack((xx.ravel(), yy.ravel()))
    median = np.median(reference[origins[origins % 12 == month]], axis=0)
    z = np.tile(median, (len(points), 1))
    z[:, :2] = (points - center[:2]) / scale[:2]
    out = rhs(z, np.full(len(points), month))[:, :2] * scale[:2]
    return {"points": points.tolist(), "velocity": out.tolist(), "fixed_modes": (median*scale + center)[2:].tolist()}


def configure(root):
    sys.path[:0] = [str(p.resolve()) for p in (root / "deps", root / "data" / "XRO" / "code", root / "data")]
    configure_imports(RESULTS / "expanded_benchmark" / "vendor")


def run_case(task):
    root, fold, condition, seed = task
    configure(root)
    with threadpool_limits(1):
        dates, physical = read_inputs(root)
        first = int(np.searchsorted(dates, np.datetime64(TEST_START[fold])))
        end, last = first - 24, first + 36
        keep = np.ones((end, len(MODES)), dtype=bool)
        if seed is not None:
            keep[:, 1] = fixed_gaps(end, GAPS[condition], seed)
        center = np.array([physical[:end][keep[:, j], j].mean() for j in range(len(MODES))])
        scale = np.array([physical[:end][keep[:, j], j].std() for j in range(len(MODES))])
        values = (physical-center)/scale
        x = np.where(keep, values[:end], np.nan)
        case = {"fold": fold, "condition": condition, "seed": seed, "train_end": str(dates[end-1]),
                "validation": dates[[end, first-1]].astype(str).tolist(), "test": dates[[first,last-1]].astype(str).tolist(),
                "masked_months": np.flatnonzero(~keep[:, 1]).tolist(), "forecasts": {}, "gap": {}, "figure": {}}
        origin = np.arange(first-1, last-1)
        affine, A, b = affine_smooth(x, keep)
        all_seen = np.ones_like(keep)
        brownian, _ = brownian_smooth(x, keep)
        forecasts = {}
        gap_paths = {"affine_rts": affine[:, 1], "brownian": brownian[:, 1]}
        for name, z, available in (("direct_gp", x, keep), ("affine_gp", affine, all_seen),
                                   ("brownian_gp", brownian, all_seen)):
            forecast, rhs, cfg, track = choose_gp(z, available, values, end, first)
            forecasts[name] = forecast, rhs, cfg
            if name == "direct_gp":
                gap_paths["temporal_gp"] = track[:, 1]
        for name, z, available in (("xro", x, keep), ("affine_xro", affine, all_seen),
                                   ("xro_two_state", x[:, :2], keep[:, :2])):
            p = z.shape[1]
            forecast, rhs, step, _, _ = xro_fit(z, available, center[:p], scale[:p])
            forecasts[name] = forecast, rhs, {"modes": list(MODES[:p]), "seasonal_harmonics": 2}
            if name == "xro" and seed is not None:
                gap_paths["xro_ek_rts"] = xro_smooth(x, keep, step)[:, 1]
        forecasts["sindy"] = sindy(x, keep, values, end, first, weak=False)
        forecasts["affine_weak_sindy"] = sindy(affine, all_seen, values, end, first, weak=True)
        var, cfg = linear_var(x, keep, values, end, first)
        forecasts["seasonal_var"] = var, None, cfg
        forecasts["affine_only"] = lambda z, t, h: integrate(lambda y, _: y @ A.T + b, z, t, h), None, {}
        forecasts["persistence"] = lambda z, t, h: np.repeat(z[:, None], h+1, axis=1), None, {}
        if seed is not None:
            gap_paths["diagonal_rts"] = affine_smooth(x, keep, structure="diagonal")[0][:, 1]
            tick = np.arange(end)
            gap_paths["interpolation"] = np.interp(tick, tick[keep[:, 1]], x[keep[:, 1], 1])
            for name, path in gap_paths.items():
                error = (path[~keep[:, 1]] - values[:end][~keep[:, 1], 1]) * scale[1]
                case["gap"][name] = float(np.sqrt(np.mean(error**2)))
            if fold in PLOT_FOLDS and condition == "long" and seed == SEEDS[0]:
                case["figure"]["gap_paths"] = {name: (path*scale[1] + center[1]).tolist() for name, path in gap_paths.items()}
        for name, (forecast, rhs, cfg) in forecasts.items():
            d = 2 if name == "xro_two_state" else len(MODES)
            predictions = forecast(values[origin, :d], origin, max(LEADS))
            feedback_scope = (values[:, :d], x[:, :d], keep[:, :d])
            case["forecasts"][name] = {"lead": score_predictions(predictions, origin, last, values, scale, center),
                                        "feedback": feedback(rhs, *feedback_scope, first, last, scale) if rhs else None,
                                        "fit": cfg}
            if (fold in PLOT_FOLDS and condition == "long" and seed == SEEDS[0]
                    and name in ("direct_gp", "affine_gp", "xro", "affine_xro")):
                case["figure"][name] = {str(month): figure_fields(rhs, values, np.arange(first,last), scale, center, month)
                                         for month in (2, 11)}
        write_json(root / "cases" / f"{fold}_{condition}_{seed}.json", case)
        return fold, condition, seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=FOLDS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    (args.root / "cases").mkdir(parents=True, exist_ok=True)
    tasks = [(args.root, year, condition, seed) for year in args.folds
             for condition, seed in [("intact", None), *product(GAPS, args.seeds)]]
    with ProcessPoolExecutor(max_workers=args.workers) as runner:
        for outcome in runner.map(run_case, tasks):
            print(*outcome, flush=True)
    metadata = {"modes": list(MODES), "source_sha256": {name: sha256((args.root / "data" / name).read_bytes()).hexdigest()
                for name in (INPUT, "XRO_2024.zip", "RCENSO.py", "SAITS/modeling/saits.py")}}
    write_json(args.root / "provenance.json", metadata)


if __name__ == "__main__":
    main()
