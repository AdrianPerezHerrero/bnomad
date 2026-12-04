"""Fit and score a shared-state model conditional on proposed regime boundaries."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ecosystem_benchmark import SUBSTEPS, YEARS, annual_validation, load_counts, map_predict
from ecosystem_regimes import KNOWN_BREAK, MIN_REGIME, SEEDS, SIGMA, native_fit
from run_full_benchmark import RESULTS, configure_imports
from summarize_gap_length_study import load


def shared_smooth(values, fits, split=None, *, moments=False):
    """Run a single continuous state through the selected transition schedule."""
    identity = np.eye(values.shape[1])
    R = SIGMA * identity
    mean, prior = np.empty_like(values), np.empty_like(values)
    cov = np.empty((len(values), *identity.shape))
    predicted_cov, transition = np.empty_like(cov), np.empty_like(cov)
    nll = 0.
    for t, value in enumerate(values):
        A, b, Q = fits[int(split is not None and t >= split)]
        transition[t] = A
        prior[t] = A @ mean[t - 1] + b if t else np.zeros(len(value))
        predicted_cov[t] = A @ cov[t - 1] @ A.T + Q if t else identity
        S = predicted_cov[t] + R
        gain = np.linalg.solve(S, predicted_cov[t]).T
        innovation = value - prior[t]
        mean[t] = prior[t] + gain @ innovation
        projection = identity - gain
        cov[t] = projection @ predicted_cov[t] @ projection.T + gain @ R @ gain.T
        if t:
            nll += .5 * (np.linalg.slogdet(S)[1] + innovation @ np.linalg.solve(S, innovation)
                          + len(value) * np.log(2 * np.pi))
    cross = np.empty_like(cov[:-1]) if moments else None
    for t in range(len(values) - 2, -1, -1):
        gain = np.linalg.solve(predicted_cov[t + 1], transition[t + 1] @ cov[t]).T
        mean[t] += gain @ (mean[t + 1] - prior[t + 1])
        if moments:
            cov[t] += gain @ (cov[t + 1] - predicted_cov[t + 1]) @ gain.T
            cross[t] = cov[t + 1] @ gain.T
    if moments:
        return mean, cov, cross
    return mean, float(nll)


def free_fit(values, iterations=40):
    from linear_pilots import oracle_lds

    return oracle_lds(values, np.ones(len(values), dtype=bool), np.full(values.shape[1], np.sqrt(SIGMA)),
                      iterations=iterations, structure="diagonal_process")


def changepoint_profile(values, years):
    stationary = [free_fit(values)]
    stationary_path, nll = shared_smooth(values, stationary)
    dimensions = values.shape[1]
    per_regime = dimensions**2 + 2 * dimensions
    n = len(values) - 1
    base = {"year": None, "bic": float(2*nll + per_regime*np.log(n)), "nll": nll}
    profile, candidates = [], {}
    for split in range(MIN_REGIME, len(values) - MIN_REGIME + 1):
        fit = [free_fit(part) for part in (values[:split], values[split:])]
        _, nll = shared_smooth(values, fit, split)
        candidates[int(years[split])] = fit
        profile.append({"year": int(years[split]), "bic": float(2*nll + (2*per_regime+1)*np.log(n)), "nll": nll})
    return stationary, stationary_path, base, profile, candidates


def conditional_regimes(values, initial, split, *, common_drift, iterations=50):
    """Refine a fixed boundary with shared or separate affine drift coefficients."""
    fits = initial
    n, d = values.shape
    parts = (slice(0, split - 1), slice(split - 1, n - 1))
    for _ in range(iterations):
        mean, cov, lag = shared_smooth(values, fits, split, moments=True)
        stats = []
        for part in parts:
            x, y = mean[:-1][part], mean[1:][part]
            design = np.column_stack((x, np.ones(len(x))))
            xx, yx = design.T @ design, y.T @ design
            xx[:d, :d] += cov[:-1][part].sum(axis=0)
            yx[:, :d] += lag[part].sum(axis=0)
            yy = np.sum(y**2, axis=0) + np.diagonal(cov[1:][part], axis1=1, axis2=2).sum(axis=0)
            stats.append((xx, yx, yy, len(x)))
        if common_drift:
            rows = []
            for j in range(d):
                weights = [1 / Q[j, j] for _, _, Q in fits]
                xx = sum(w * s[0] for w, s in zip(weights, stats))
                yx = sum(w * s[1][j] for w, s in zip(weights, stats))
                rows.append(np.linalg.solve(xx, yx))
            coefficients = [np.stack(rows)] * len(stats)
        else:
            coefficients = [np.linalg.solve(xx, yx.T).T for xx, yx, _, _ in stats]
        fits = [(coefficient[:, :-1], coefficient[:, -1], np.diag(np.maximum(
            (yy - 2 * np.sum(coefficient * yx, axis=1) + np.einsum("ki,ij,kj->k", coefficient, xx, coefficient)) / count,
            1e-8))) for coefficient, (xx, yx, yy, count) in zip(coefficients, stats)]
    _, nll = shared_smooth(values, fits, split)
    bic = 2*nll + ((d*d + d) * (1 if common_drift else 2) + 2*d + 1)*np.log(n - 1)
    return {"bic": float(bic), "nll": nll, "A": [a.tolist() for a, _, _ in fits],
            "b": [b.tolist() for _, b, _ in fits],
            "Q_diagonal": [np.diag(Q).tolist() for _, _, Q in fits]}


def readouts(train, reference):
    from ecosystem_benchmark import fit_sparse
    from gp_reconstruction import choose_field
    from parallel_nonlinear import temporal_candidates

    mask = np.ones(len(train), dtype=bool)
    grid, valid_ticks, validation = annual_validation(reference)
    fits = {"sindy": fit_sparse(train, mask, validation, grid, valid_ticks),
            "weak": fit_sparse(train, mask, validation, grid, valid_ticks, weak=True)}
    times = np.arange(len(train))
    labels = temporal_candidates(times, train, np.full(2, .05), times, (1., 2., 4., 6.))
    try:
        field, width, score = choose_field(labels, validation, grid, validation_mask=valid_ticks)
        meta = {"temporal_length_years": float(width), "centres": field.centres.tolist(),
                "weights": field.weights.tolist(), "offset": field.offset.tolist(), "field_length": field.length.tolist()}
        fits["gp"] = score, field.predict, meta
    except RuntimeError:
        fits["gp"] = None
    return fits


def score_paths(predict, actual, years, split, stop):
    forecasts = {}
    for horizon in (1, 3):
        starts = np.arange(split - 1, stop - horizon)
        targets = starts + horizon
        predicted = np.array([predict(i, horizon) for i in starts])
        observed = actual[targets]
        valid = np.isfinite(predicted).all(axis=1)
        forecasts[str(horizon)] = {
            "complete": int(valid.sum()), "total": len(valid),
            "rmse_log_training_sd": float(np.sqrt(np.mean((predicted - observed)**2))) if valid.all() else None,
            "target_years": years[targets].tolist(),
            "prediction_z": [state.tolist() if ok else None for state, ok in zip(predicted, valid)],
        }
    return forecasts


def forecasts(fits, actual, years, split, stop):
    from gp_reconstruction import rollout

    scores = {}
    for name, fit in fits.items():
        if fit is None:
            scores[name] = None
            continue
        score, predict, options = fit
        def advance(start, horizon):
            times = np.arange(horizon*SUBSTEPS+1)/SUBSTEPS
            return rollout(predict, actual[start], times)[-1]

        scores[name] = {"validation_mse": score, **options,
                        "forecast": score_paths(advance, actual, years, split, stop)}
    return scores


def baseline_forecasts(actual, years, winter, n, test_start, test_stop):
    step, options = map_predict(actual[:n], np.ones(n, dtype=bool), actual[n:test_start],
                                winter[:n], winter[n:test_start], "independent_ar")

    def autoregress(start, horizon):
        value = actual[start]
        for _ in range(horizon):
            value = step(value, winter[start])  # Independent AR ignores the climate argument.
        return value

    return {
        "persistence": {"forecast": score_paths(lambda i, _: actual[i], actual, years, test_start, test_stop)},
        "independent_ar": {**options, "forecast": score_paths(autoregress, actual, years, test_start, test_stop)},
    }


def descriptions(path, values, year, coords, index, fits):
    from physical_clock import generator

    states = (path,) if index is None else (path[:index], path[index:])
    raw = (values,) if index is None else (values[:index], values[index:])
    output = []
    for learned, track, reference in zip(fits, states, raw):
        A, b, Q = learned
        F, g, checks = generator(A, b, 1.)
        methods = readouts(track, reference[-6:])
        def card(fit):
            if fit is None:
                return None
            _, predict, meta = fit
            return {**meta, "growth_at_regime_median": (predict(np.median(track, axis=0))[0]*coords.scale).tolist()}
        output.append({"n_years": len(track), "smoothed_state_z": track.tolist(),
                       "A": A.tolist(), "b": b.tolist(), "Q": Q.tolist(),
                       "F": None if F is None else F.tolist(), "g": None if g is None else g.tolist(),
                       "generator_checks": checks, "odes": {key: card(fit) for key, fit in methods.items()}})
    return {"year": year, "regimes": output}


def fit_parameters(entry):
    return tuple(np.asarray(entry[k]) for k in ("A", "b", "Gamma"))


def published_and_native_candidates(values, years, subset, fits):
    choices = {}
    if KNOWN_BREAK in fits:
        choices["historical_1981_refit"] = KNOWN_BREAK, fits[KNOWN_BREAK]
        cut = int(np.searchsorted(years, KNOWN_BREAK))
        pair = []
        for block in (values[:cut], values[cut:]):
            _, entries = native_fit(block, SEEDS[0], "ordered", cap=1)
            pair.append(fit_parameters(next(iter(entries.values()))))
        choices["bnomad_fixed_1981"] = KNOWN_BREAK, pair
    for row in subset:
        boundary = row["persistent_boundary"]
        if boundary is None:
            if row["scenario"] == "ordered" and row["seed"] == SEEDS[0] and row["occupied"] == 1:
                choices["bnomad_single"] = None, [fit_parameters(next(iter(row["parameters"].values())))]
            continue
        year = boundary["year"]
        key = f"native_{row['scenario']}_{row['seed']}"
        pair = [row["parameters"][str(boundary[field])] for field in ("left_component", "right_component")]
        choices[key] = year, [fit_parameters(entry) for entry in pair]
        if year in fits:
            choices[f"native_boundary_refit_{year}"] = year, fits[year]
    return choices


def evaluate(source, archive):
    from run import Coordinates

    data_years, counts, winter = load_counts(source)
    log_counts = np.log(counts)
    reports = []
    for start in (*YEARS, 2019):
        rows = [row for row in archive if row["dataset"] == start]
        test_start = int(np.searchsorted(data_years, start))
        n = test_start - 6 if start != 2019 else test_start
        years = data_years[:n]
        training = log_counts[:n]
        coords = Coordinates.fit(training)
        values = coords.encode(training)
        full_data = coords.encode(log_counts)
        stationary, stationary_path, base, profile, candidates = changepoint_profile(values, years)
        best = min(profile, key=lambda r: r["bic"])
        choices = {"single": (None, stationary), "best_unforced_split": (best["year"], candidates[best["year"]]),
                   **published_and_native_candidates(values, years, rows, candidates)}
        result = {"test_start": start, "train_years": [int(years[0]), int(years[-1])],
                  "single_bic": base["bic"], "best_split": best,
                  "bic_prefers_split": best["bic"] < base["bic"], "profile": profile,
                  "coordinates": {"log_mean": coords.mean.tolist(), "log_scale": coords.scale.tolist()}, "models": {}}
        dates = sorted({best["year"], KNOWN_BREAK} & candidates.keys())
        result["variance_only"] = {str(year): conditional_regimes(
            values, stationary * 2, int(np.searchsorted(years, year)), common_drift=True) for year in dates}
        result["refined_split"] = {str(year): conditional_regimes(
            values, candidates[year], int(np.searchsorted(years, year)), common_drift=False) for year in dates}
        for key, (year, fits) in choices.items():
            cut = None if year is None else int(np.searchsorted(years, year))
            path, loss = (stationary_path, base["nll"]) if key == "single" else shared_smooth(values, fits, cut)
            if start == 2019:
                model = descriptions(path, values, year, coords, cut, fits)
            else:
                current = path if cut is None else path[cut:]
                predictions = readouts(current, full_data[n:test_start])
                model = {"year": year, "regime_train_years": len(current), "forecasts": forecasts(
                    predictions, full_data, data_years, test_start, test_start + 8)}
            result["models"][key] = {**model, "training_nll": loss}
        if start != 2019:
            controls = baseline_forecasts(full_data, data_years, winter, n, test_start, test_start + 8)
            result["baselines"] = controls
            result["persistence"] = {h: r["rmse_log_training_sd"]
                                     for h, r in controls["persistence"]["forecast"].items()}
        reports.append(result)
    return reports


def plot(archive, results, source, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    years, counts, _ = load_counts(source)
    cases = [r for r in archive if r["dataset"] == 2019]
    fig, axs = plt.subplots(3, 1, figsize=(10.5, 7.3), gridspec_kw={"height_ratios": (1.15, 1.12, 1.)}, sharex=True)
    paired = axs[0].twinx()
    axs[0].plot(years[:-1], counts[:-1,0], color="#2b7372", label="Moose")
    paired.plot(years[:-1], counts[:-1,1], color="#aa5730", label="Wolves")
    axs[0].set_ylabel("Moose", color="#2b7372")
    paired.set_ylabel("Wolves", color="#aa5730")
    colors = ("#597b92", "#eed3a2", "#8f798f")
    scenarios = {"ordered": "Ordered, one initial cluster",
                 "ordered_higher_gamma": "Ordered, higher Gamma prior",
                 "ordered_two_initial": "Ordered, two initial clusters",
                 "ergodic": "Ergodic, one initial cluster"}
    unique = {}
    for case in cases:
        key = case["scenario"]
        unique.setdefault(key, [])
        if case["labels"] not in unique[key]:
            unique[key].append(case["labels"])
    groups, names = [], []
    for key, recovered in unique.items():
        for index, labels in enumerate(recovered):
            rank = {label: i for i, label in enumerate(dict.fromkeys(labels))}
            groups.append(np.array([rank[k] for k in labels]))
            names.append(scenarios[key] if len(recovered) == 1 else f"{scenarios[key]} · path {index + 1}")
    if groups:
        from matplotlib.colors import ListedColormap
        axs[1].imshow(np.asarray(groups), aspect="auto", cmap=ListedColormap(colors), vmin=0, vmax=2,
                      interpolation="nearest", extent=(1958.5, 2018.5, len(groups)-.5, -.5))
        axs[1].set_yticks(range(len(groups)), names, fontsize=8)
    axs[1].set_title("Distinct native BNOMAD assignment paths", fontsize=10)
    full = results[-1]
    xs = [row["year"] for row in full["profile"]]
    delta = [row["bic"]-full["single_bic"] for row in full["profile"]]
    axs[2].plot(xs, delta, color="#446279", lw=1.5, label="Split profile")
    refined = full["refined_split"]
    axs[2].scatter([int(k) for k in refined], [m["bic"]-full["single_bic"] for m in refined.values()],
                   marker="o", color="#446279", s=22, label="Refined drift and variance")
    variances = full["variance_only"]
    axs[2].scatter([int(k) for k in variances], [m["bic"]-full["single_bic"] for m in variances.values()],
                   marker="D", color="#a75536", s=20, label="Variance can change")
    axs[2].legend(frameon=False, fontsize=8)
    axs[2].axhline(0, color="#545454", lw=.9, linestyle=":")
    axs[2].set_ylabel("Split BIC − single BIC")
    axs[2].set_xlabel("First year of candidate later regime")
    for ax in axs:
        ax.axvspan(1980, 1982, color="#333333", alpha=.13)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
    axs[0].text(1981.2, .92, "Documented wolf crash", fontsize=8, transform=axs[0].get_xaxis_transform())
    axs[0].set_xlim(1958.5, 2018.5)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RESULTS / "ecosystem_study" / "source" /
                        "WolvesMoose_IsleRoyale_June2019.csv")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "ecosystem_regimes")
    parser.add_argument("--vendor", type=Path, default=RESULTS / "expanded_benchmark" / "vendor")
    args = parser.parse_args()
    configure_imports(args.vendor)
    from run import write_json

    archive = [load(p) for p in sorted((args.out_dir / "native").glob("*/*/*.json"))]
    with threadpool_limits(limits=1):
        results = evaluate(args.source, archive)
    write_json(args.out_dir / "shared_state.json", {"native_runs": len(archive), "forecasts_and_profiles": results})
    plot(archive, results, args.source, args.out_dir / "regime_comparison.png")
    print(f"Evaluated shared-state models using {len(archive)} native runs")


if __name__ == "__main__":
    main()
