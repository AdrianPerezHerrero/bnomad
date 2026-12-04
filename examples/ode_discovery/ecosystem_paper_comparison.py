"""Run the Singh–Kumari SINDy protocol and matched Isle Royale forecasts."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json

import numpy as np
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits

from ecosystem_acceleration_benchmark import ACCELERATION_NOISE, fit_field as fit_acceleration
from ecosystem_benchmark import CONDITIONS, HORIZONS, SUBSTEPS, affine_rts, load_counts
from ecosystem_gp_mean_benchmark import OUT as GP_RESULTS, ROOT
from ecosystem_higher_derivative_benchmark import temporal_labels
from ecosystem_kernel_benchmark import LENGTHS, RIDGES, TEMPORAL_LENGTHS, profile_log_likelihood
from ecosystem_lag_benchmark import SOURCE
from ecosystem_rbf_derivative_benchmark import fit as fit_rbf_derivatives
from gp_reconstruction import VectorFieldGP, rollout
from run_full_benchmark import RESULTS
from summarize_gap_length_study import compare, load, quartiles


DEST = RESULTS / "ecosystem_paper_comparison"
THRESHOLDS = (.0001, .0003, .0005, .0007, .0009, .001, .003, .005, .007, .009, .01, .03, .05)
ALPHAS = (.001, .01, .1, 1.)
POWERS = np.array([(1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (1, 2), (2, 1), (3, 0), (0, 3)])
PUBLISHED = {
    "published_m1": [[.139, 0], [0, -.217], [-.058, .103], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]],
    "published_m2": [[-1.102, 0], [.953, -.217], [.695, .103], [.320, 0], [-.694, 0], [0, 0], [-.189, 0], [0, 0], [.084, 0]],
    "published_m3": [[0, -.040], [.374, -.234], [.119, .127], [0, 0], [-.279, 0], [-.057, 0], [0, 0], [0, 0], [.055, 0]],
    "published_m4": [[.027, -.044], [.682, -.169], [-.030, .075], [.003, 0], [-.417, 0], [0, 0], [0, .010], [0, 0], [.059, 0]],
}
PAPER_METHODS = ("paper_sindy", "paper_esindy_median", "paper_esindy_mean")
CONTROLS = ("sindy", "weak", "ensemble_sindy", "brownian_sindy", "affine_sindy", "affine_weak", "independent_ar", "cross_species_ar", "persistence")
PAPER_SSE = dict(published_m1=250.388, published_m2=74.099, published_m3=77.725, published_m4=79.199)
SPARSE_SUBSTEPS = 32


def features(x, powers=POWERS):
    return np.prod(x[..., None, :] ** powers, axis=-1)


def differences(track, mask):
    """Fourth-order interior and cubic endpoint stencils, confined to observed runs."""
    observed = np.flatnonzero(mask)
    runs = np.split(observed, np.flatnonzero(np.diff(observed) > 1) + 1)
    rows, derivatives = [], []
    for run in runs:
        if len(run) < 4:
            continue
        for k, index in enumerate(run):
            if k < 2:
                left = min(k, len(run) - 4)
                stencil = run[left:left+4]
            elif k >= len(run)-2:
                right = max(k+1, 4)
                stencil = run[right-4:right]
            else:
                stencil = run[k-2:k+3]
            offsets = stencil-index
            rhs = np.zeros(len(offsets))
            rhs[1] = 1
            weights = np.linalg.solve(offsets[None, :] ** np.arange(len(offsets))[:, None], rhs)
            rows.append(index)
            derivatives.append(weights @ track[stencil])
    return track[rows], np.asarray(derivatives)


def stlsq(design, labels, alpha, threshold):
    """Batched STLSQ with PySINDy's unscaled threshold and final least-squares refit."""
    XT = design.transpose(0, 2, 1)
    penalty = np.eye(design.shape[-1])
    gram = (XT @ design)[:, None, :, :] + alpha * penalty
    cross = (XT @ labels).transpose(0, 2, 1)
    active = np.ones_like(cross, dtype=bool)
    for _ in range(20):
        restricted = gram * active[..., :, None] * active[..., None, :] + penalty * (~active[..., None, :])
        coefficients = np.linalg.solve(restricted, (cross * active)[..., None])[..., 0]
        kept = active & (np.abs(coefficients) >= threshold)
        if np.array_equal(active, kept):
            break
        active = kept
    unregularized = design[:, None, :, :] * active[..., None, :]
    coefficients = np.linalg.pinv(unregularized, rcond=1e-12) @ labels.transpose(0, 2, 1)[..., None]
    return (coefficients[..., 0] * active).transpose(0, 2, 1)


def candidates(track, mask, seed):
    states, slopes = differences(track, mask)
    full = features(states)
    rng = np.random.default_rng(seed)
    bags = rng.integers(len(states), size=(100, max(1, int(.70 * len(states)))))
    result = {key: [] for key in PAPER_METHODS}
    for degree, width, alphas in ((2, 5, ALPHAS[:3]), (3, 9, ALPHAS)):
        for alpha, threshold in product(alphas, THRESHOLDS):
            coef = stlsq(full[None, :, :width], slopes[None, :, :], alpha, threshold)[0]
            settings = {"degree": degree, "alpha": alpha, "threshold": threshold, "derivative_rows": len(states)}
            result["paper_sindy"].append((np.pad(coef, ((0, 9-width), (0, 0))), settings))
            if degree == 3 and threshold < .05:
                ensemble = stlsq(full[bags], slopes[bags], alpha, threshold)
                result["paper_esindy_median"].append((np.median(ensemble, axis=0), settings))
                result["paper_esindy_mean"].append((np.mean(ensemble, axis=0), settings))
    return result


def sparse_paths(coefficients, starts, length):
    """Integrate many candidate equations and starting censuses together."""
    state = np.repeat(starts[None], len(coefficients), axis=0)
    out = [state]
    dt = 1 / SPARSE_SUBSTEPS

    def rhs(values):
        admissible = ((values > 0) & (values < 100)).all(axis=-1, keepdims=True)
        return np.einsum("bni,bio->bno", features(np.where(admissible, values, np.nan)), coefficients)

    for tick in range(length * SPARSE_SUBSTEPS):
        a = rhs(state)
        b = rhs(state + dt * a/2)
        c = rhs(state + dt * b/2)
        d = rhs(state + dt * c)
        end = state + dt/6 * (a + 2*b + 2*c + d)
        good = np.isfinite(end).all(axis=-1) & (np.abs(end).max(axis=-1) < 100) & (end > 0).all(axis=-1)
        state = np.where(good[..., None], end, np.nan)
        if (tick+1) % SPARSE_SUBSTEPS == 0:
            out.append(state)
    return np.stack(out, axis=2)


def forward(archive, masks, years, counts, gp, acceleration):
    n = masks.shape[1]
    fold, seed = archive["test_start"], archive["seed"]
    start = int(np.searchsorted(years, fold))
    common = masks.all(axis=0)
    logged = np.log(counts)
    log_mean, log_sd = logged[:n][common].mean(axis=0), logged[:n][common].std(axis=0)
    encoded = (logged - log_mean) / log_sd
    ticks = np.arange(n)
    count_sd = counts[:n][common].std(axis=0)
    records = []
    for condition, mask in zip(CONDITIONS, masks):
        scale = counts[:n][mask].std(axis=0)
        scaled = counts / scale
        validation = np.lib.stride_tricks.sliding_window_view(scaled[n:start], 4, axis=0).transpose(0, 2, 1)
        models = {}
        for name, options in candidates(scaled[:n], mask, seed).items():
            coefs = np.stack([v[0] for v in options])
            paths = sparse_paths(coefs, validation[:, 0, :], 3)
            with np.errstate(invalid="ignore", divide="ignore"):
                validation_error = np.mean(((np.log(paths[:, :, 1:]) - np.log(validation[:, 1:])) / log_sd)**2, axis=(1, 2, 3))
            if not np.isfinite(validation_error).any():
                models[name] = {}
                continue
            i = int(np.nanargmin(validation_error))
            forecasts = {}
            for h in HORIZONS:
                targets = np.arange(start+h-1, start+8)
                trajectories = [historical_path(lambda x: features(x) @ coefs[i], initial, h+1, positive=True)
                                for initial in scaled[targets-h]]
                ends = np.array([path[-1] if path is not None else np.full(2, np.nan) for path in trajectories]) * scale
                forecasts[str(h)] = ends
            models[name] = {"fit": options[i][1], "coefficients": coefs[i].tolist(), "paths": forecasts}

        _, smoothed = affine_rts(encoded[:n], mask, np.full(2, .20))
        for pipeline in ("direct", "affine"):
            saved = gp[condition][f"{pipeline}/matern32/likelihood/empirical"]["forecast"]
            models[pipeline+"_gp"] = {"paths": {str(h): decode(saved[str(h)]["prediction_log"]) for h in HORIZONS}}
            card = acceleration[condition][("gp" if pipeline == "direct" else "affine_gp")+"_acceleration"]
            settings = card["settings"]
            track, visible, noise = (encoded[:n], mask, .20) if pipeline == "direct" else (smoothed, np.ones(n, bool), .05)
            labels = temporal_labels(ticks[visible], track[visible], ticks, settings["temporal_length_years"], noise)
            model, _ = fit_acceleration(*labels[:3], np.asarray(settings["field_length"]), settings["velocity_ridge"],
                                        settings["acceleration_ridge"])
            paths = {}
            for h in HORIZONS:
                targets = np.arange(start+h-1, start+8)
                clock = np.arange(h*SUBSTEPS+1)/SUBSTEPS
                ends = np.array([rollout(model.predict, encoded[t-h], clock)[-1] for t in targets])
                np.testing.assert_allclose(np.sqrt(np.mean((ends-encoded[targets])**2)), card["forecast"][str(h)], atol=1e-10)
                paths[str(h)] = np.exp(log_mean + ends*log_sd)
            models[pipeline+"_gp_acceleration"] = {"paths": paths}
        for method in CONTROLS:
            saved = archive["conditions"][condition]["methods"][method].get("forecast", {})
            paths = {h: decode(card["prediction_log"]) for h, card in saved.items()}
            models[method] = {"paths": paths}

        for model in models.values():
            model["forecast"] = {}
            for h in HORIZONS:
                key = str(h)
                pred = model.get("paths", {}).get(key)
                rmse_log = rmse_counts = None
                if pred is not None and np.isfinite(pred).all():
                    truth = counts[start+h-1:start+8]
                    rmse_log = float(np.sqrt(np.mean(((np.log(pred) - np.log(truth)) / log_sd)**2)))
                    rmse_counts = float(np.sqrt(np.mean(((pred - truth) / count_sd)**2)))
                model["forecast"][key] = {"log_rmse": rmse_log, "count_rmse": rmse_counts}
            model.pop("paths", None)
        records.append({"fold": fold, "seed": seed, "condition": condition, "methods": models})
    return records


def decode(path):
    return np.exp([x if x is not None else [np.nan, np.nan] for x in path])


def historical_path(predict, initial, duration, *, positive=False, rtol=1e-8):
    def terminal(_, x):
        return 100 - np.max(np.abs(x))

    terminal.terminal = True
    def extinction(_, x):
        return np.min(x)

    extinction.terminal = True
    result = solve_ivp(lambda t, x: predict(np.atleast_2d(x))[0], (0., duration-1), initial,
                       t_eval=np.arange(duration), events=(terminal, extinction) if positive else terminal,
                       rtol=rtol, atol=rtol/100, max_step=.25 if positive else np.inf)
    output = result.y.T
    if len(output) < duration or not np.isfinite(output).all() or (positive and not (output > 0).all()):
        return None
    return output


def historical_score(prediction, normalized):
    if prediction is None or not np.isfinite(prediction).all():
        return {"sse": None}
    sse = ((prediction - normalized)**2).sum(axis=0)
    return {"sse": float(sse.sum()), "species_sse": sse.tolist(), "prediction": prediction.tolist()}


def historical_gp(counts, pipeline, domain, kernel, order):
    normalized = counts / counts.std(axis=0)
    values = np.log(counts) if domain == "log" else counts
    center, scale = values.mean(axis=0), values.std(axis=0)
    z = (values - center) / scale
    seen = np.ones(len(z), bool)
    if pipeline == "affine":
        _, track = affine_rts(z, seen, np.full(2, .20))
        noise = .05
    else:
        track, noise = z, .20
    times = np.arange(len(z))
    output = []
    for width in TEMPORAL_LENGTHS:
        labels = temporal_labels(times, track, times, width, noise)
        for acceleration in ((None,) if order == 1 else ACCELERATION_NOISE):
            spatial = []
            for length, ridge in product(LENGTHS, RIDGES):
                spacing = np.asarray(length)
                if order == 1:
                    indices = np.arange(len(z))
                    field = VectorFieldGP.fit(*labels[:2], spacing, ridge, indices, kernel=kernel)
                    likelihood, _ = profile_log_likelihood(field, labels[1])
                elif kernel == "matern32":
                    field, likelihood = fit_acceleration(*labels[:3], spacing, ridge, acceleration)
                else:
                    field, likelihood = fit_rbf_derivatives(labels, spacing, [ridge, acceleration])
                spatial.append((likelihood, field, length, ridge))
            _, field, length, ridge = max(spatial, key=lambda item: item[0])
            path = historical_path(field.predict, z[0], len(z))
            if path is None:
                continue
            physical = center + path*scale
            recovered = np.exp(physical) if domain == "log" else physical
            if (recovered <= 0).any():
                continue
            score = historical_score(recovered / counts.std(axis=0), normalized)
            if score["sse"] is not None:
                output.append({**score, "settings": {"temporal_length": width, "field_length": length,
                                                       "ridge": ridge, "acceleration_noise": acceleration}})
    return min(output, key=lambda row: row["sse"]) if output else {"sse": None}


def historical(counts):
    normalized = counts / counts.std(axis=0)
    scores = {}
    for name, coefficients in PUBLISHED.items():
        rhs = lambda x: features(x) @ np.asarray(coefficients)
        path = historical_path(rhs, normalized[0], len(normalized), positive=True)
        scores[name] = {**historical_score(path, normalized), "paper_reported_sse": PAPER_SSE[name]}
    for pipeline, domain, kernel, order in product(("direct", "affine"), ("log", "count"), ("matern32", "rbf"), (1, 2)):
        scores[f"{pipeline}/{domain}/{kernel}/order{order}"] = historical_gp(counts, pipeline, domain, kernel, order)
    return {"sd": counts.std(axis=0).tolist(), "initial": normalized[0].tolist(), "models": scores}


def summarize(rows):
    indices = tuple(rows[0]["methods"])
    scores = {}
    for method in indices:
        scores[method] = {str(h): {key: quartiles([r["methods"][method]["forecast"][str(h)][key] for r in rows])
                                    for key in ("log_rmse", "count_rmse")} for h in HORIZONS}
    paired = {base: {gp: {str(h): compare([r["methods"][gp]["forecast"][str(h)]["log_rmse"] for r in rows],
                                           [r["methods"][base]["forecast"][str(h)]["log_rmse"] for r in rows], False)
                         for h in HORIZONS} for gp in ("direct_gp", "affine_gp", "affine_gp_acceleration")} for base in PAPER_METHODS}
    return {"models": scores, "paired_gp_vs_paper_log_rmse": paired}


def plot(years, counts, report):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    fig.subplots_adjust(left=.08, right=.98, top=.84, bottom=.13, wspace=.30, hspace=.40)
    chart = (("paper_sindy", "Paper-style SINDy", "#9a522d"),
             ("paper_esindy_median", "Paper-style E-SINDy (median)", "#8c69a1"),
             ("paper_esindy_mean", "Paper-style E-SINDy (mean)", "#8f7750"),
             ("direct_gp", "Direct GP", "#2a9b8a"), ("affine_gp_acceleration", "Affine RTS + GP + acceleration", "#245a9b"),
             ("independent_ar", "Independent AR", "#485565"))
    folds = report["intact_by_fold"]
    for j, h in enumerate(HORIZONS):
        ax = axes[0, j]
        for key, label, color in chart:
            cells = [d["models"][key][str(h)]["log_rmse"] for d in folds.values()]
            values = [q["q25_median_q75"][1] if q["available"] else np.nan for q in cells]
            ax.plot(range(3), values, "-o", color=color, lw=1.2, markersize=4, label=label)
            for i, cell in enumerate(cells):
                if 0 < cell["available"] < cell["total"]:
                    ax.scatter(i, values[i], s=30, facecolor="white", edgecolor=color, zorder=4)
        ax.set_xticks(range(3), [f"{year}–{int(year)+7}" for year in folds])
        ax.set(ylabel="RMSE (training log-count SD)", title=f"{h}-year forecasts · intact folds")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, loc="upper center", bbox_to_anchor=(.5, .931), fontsize=8, frameon=False)
    historical = report["historical"]["models"]
    retrospective = (("published_m2", "Printed SINDy M2", "#9a522d"),
                     ("published_m4", "Printed E-SINDy M4", "#8c69a1"),
                     ("direct/log/matern32/order1", "Direct GP", "#2a9b8a"),
                     ("affine/count/matern32/order2", "Affine RTS + GP + acceleration", "#245a9b"))
    scales = np.array(report["historical"]["sd"])
    for j, animal in enumerate(("Moose", "Wolves")):
        ax = axes[1, j]
        ax.plot(years, counts[:, j], color="#292e33", marker=".", markersize=3, lw=1.15, label="Census")
        for key, label, color in retrospective:
            data = historical[key]
            ax.plot(years, np.array(data["prediction"])[:, j]*scales[j], color=color, lw=1.05, label=label)
        ax.set(title=f"1959–2019 historical simulation · {animal.lower()}", ylabel=animal, xlabel="Year")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=5, loc="lower center", bbox_to_anchor=(.5, .045), fontsize=8, frameon=False)
    for ax in axes.flat:
        ax.grid(axis="y", color="#e2e9ed", linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Isle Royale comparison with Singh and Kumari", y=.983, fontsize=16)
    fig.text(.5, .018, "Open markers summarize incomplete groups. Historical simulations start once in 1959.",
             ha="center", color="#4c5b65", fontsize=8)
    fig.savefig(DEST / "two_way_comparison.png", dpi=175)
    plt.close(fig)


def main():
    years, counts, _ = load_counts(SOURCE)
    gp = {(r["fold"], r["seed"]): r["conditions"] for r in load(GP_RESULTS / "cases.json")}
    acceleration = {}
    for r in load(RESULTS / "ecosystem_acceleration" / "cases.json"):
        acceleration.setdefault((r["fold"], r["seed"]), {})[r["condition"]] = r["methods"]
    DEST.mkdir(exist_ok=True, parents=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6, initializer=limit_threads) as pool:
        hindsight = pool.submit(historical, counts)
        tasks = []
        for path in sorted(ROOT.glob("*/*/metrics.json")):
            archive = load(path)
            key = archive["test_start"], archive["seed"]
            with np.load(path.with_name("masks.npz")) as data:
                tasks.append(pool.submit(forward, archive, data["masks"], years, counts, gp[key], acceleration[key]))
        for task in as_completed(tasks):
            result = task.result()
            rows.extend(result)
            print(f"Scored fold {result[0]['fold']}, seed {result[0]['seed']}", flush=True)
        historical_results = hindsight.result()
    rows.sort(key=lambda r: (r["fold"], r["seed"], CONDITIONS.index(r["condition"])))
    report = {"intact_by_fold": {str(f): summarize([r for r in rows if r["condition"] == "intact" and r["fold"] == f])
                                 for f in sorted({r["fold"] for r in rows})},
              "by_condition": {k: summarize([r for r in rows if r["condition"] == k]) for k in CONDITIONS},
              "masked": summarize([r for r in rows if r["condition"] != "intact"]), "historical": historical_results}
    for filename, data in (("summary.json", report), ("forward_cases.json", rows)):
        (DEST / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot(years, counts, report)
    print("Saved held-out forecasts and 1959–2019 historical SSE", flush=True)


def limit_threads():
    threadpool_limits(limits=1)


if __name__ == "__main__":
    main()
