"""Compare census forecast residuals with field measurements and test forward corrections."""

from collections import defaultdict
import csv
import json

import numpy as np

from ecosystem_benchmark import CONDITIONS, YEARS, load_counts
from ecosystem_gp_mean_benchmark import ROOT, OUT as GP_RESULTS
from ecosystem_interaction_benchmark import LABELS
from ecosystem_lag_benchmark import SOURCE
from run_full_benchmark import RESULTS
from summarize_gap_length_study import compare, load


DEST = RESULTS / "ecosystem_processes"
COLUMNS = {"snow": "snow.depth (cm)", "predation": "predation rate",
           "recruitment": "recruitment rate, moose (aerial surveys)"}
RIDGES = (1., 4., 8.)


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def full_record():
    years, counts, _ = load_counts(SOURCE)
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        table = np.array([[number(row[col]) for col in COLUMNS.values()] for row in csv.DictReader(stream)])
    return years, np.log(counts), table


def measurements():
    years, logs, table = full_record()
    first = int(np.searchsorted(years, YEARS[0]))
    target = years[first:-1]
    current = logs[first-1:-2]
    return target, logs[first:-1], current, current - logs[first-2:-3], table[first-1:-2], table[first:-1]


def forecasts():
    gp_archive = {(r["fold"], r["seed"]): r["conditions"] for r in load(GP_RESULTS / "cases.json")}
    entries = defaultdict(dict)
    for path in sorted(ROOT.glob("*/*/metrics.json")):
        case = load(path)
        fold, seed = case["test_start"], case["seed"]
        for condition in CONDITIONS:
            card = case["conditions"][condition]["methods"]
            saved = gp_archive[fold, seed][condition]
            forecasts = {method: card[method].get("forecast", {}).get("1", {}).get("prediction_log") for method in LABELS}
            for pipeline, method in (("direct", "gp"), ("affine", "affine_gp")):
                forecasts[method] = saved[f"{pipeline}/matern32/likelihood/empirical"]["forecast"]["1"]["prediction_log"]
            entries[seed, condition][fold] = forecasts

    def as_array(pred):
        return np.asarray([v if v is not None else [np.nan, np.nan] for v in (pred or [None] * 8)])

    return {key: {method: np.vstack([as_array(folds[f][method]) for f in YEARS]) for method in LABELS}
            for key, folds in entries.items()}


def partial_corr(residuals, state, variables, fold, included):
    included = included & np.isfinite(residuals).all(axis=1) & np.isfinite(variables).all(axis=1)
    obs = np.column_stack((residuals, variables))[included]
    dummies = np.column_stack([fold == f for f in np.unique(fold[included])])[included]
    controls = np.column_stack((dummies, state[included]))
    if len(obs) <= controls.shape[1] + 2:
        return None
    adjusted = obs - controls @ np.linalg.lstsq(controls, obs, rcond=None)[0]
    corr = np.corrcoef(adjusted.T)[:2, 2:]
    return {"years": len(obs), "correlations": corr.tolist()}


def diagnostics(errors, current, origin, realized, fold):
    result = {}
    for method in LABELS:
        values = np.stack([models[method] for (_, condition), models in errors.items() if condition != "intact"])
        typical = np.full_like(values[0], np.nan)
        for i in range(len(current)):
            ok = np.isfinite(values[:, i]).all(axis=1)
            if ok.any():
                typical[i] = np.median(values[ok, i], axis=0)
        by_timing = {}
        for name, features in (("origin_year", origin), ("target_year", realized)):
            all_years = partial_corr(typical, current, features, fold, np.ones(len(current), dtype=bool))
            leave_out = {str(f): partial_corr(typical, current, features, fold, fold != f) for f in YEARS}
            by_timing[name] = {"pooled": all_years, "omit_fold": leave_out}
        result[method] = by_timing
    return result


def ridge_predict(features, errors, train, test, ridge):
    mean = features[train].mean(axis=0)
    scale = np.maximum(features[train].std(axis=0), 1e-8)
    x = (features - mean) / scale
    y = errors[train].mean(axis=0)
    estimate = np.linalg.solve(x[train].T @ x[train] + ridge * np.eye(x.shape[1]), x[train].T @ (errors[train] - y))
    return y + x[test] @ estimate


def forward(errors, current, previous_change, ecology, target, fold):
    complete = np.isfinite(ecology).all(axis=1)
    options = {"counts": current, "lagged": np.column_stack((current, previous_change)),
               "ecology": np.column_stack((current, ecology))}
    options.update({key: np.column_stack((current, ecology[:, i])) for i, key in enumerate(COLUMNS)})
    records = []
    train_years = {str(f): target[complete & (fold < f)].tolist() for f in YEARS[1:]}
    test_years = {str(f): target[complete & (fold == f)].tolist() for f in YEARS[1:]}
    for (seed, condition), models in errors.items():
        for name, values in models.items():
            if not np.isfinite(values[complete]).all():
                continue
            record = {"seed": seed, "condition": condition, "model": name, "blocks": {}}
            for f in YEARS[1:]:
                train, test = complete & (fold < f), complete & (fold == f)
                corrections = {str(ridge): {key: (values[test] - ridge_predict(x, values, train, test, ridge)).tolist()
                                            for key, x in options.items()} for ridge in RIDGES}
                record["blocks"][str(f)] = {"raw": values[test].tolist(), "residuals": corrections}
            records.append(record)
    return {"train_years": train_years, "test_years": test_years, "records": records}


def summarize(records, blocks):
    summary = {}
    for method in LABELS:
        complete = [r for r in records if r["model"] == method]
        if not complete:
            continue
        output = {}
        for ridge in map(str, RIDGES):
            keys = next(iter(complete[0]["blocks"].values()))["residuals"][ridge]
            scores = defaultdict(list)
            for case in complete:
                selected = [case["blocks"][str(f)] for f in blocks]
                models = {key: [b["residuals"][ridge][key] for b in selected] for key in keys}
                if "raw" in selected[0]:
                    models["raw"] = [b["raw"] for b in selected]
                for key, residuals in models.items():
                    scores[key].append(100 * np.sqrt(np.mean(np.vstack(residuals)**2, axis=0)))
            output[ridge] = {key: {"median_species_rmse_pp": np.median(values, axis=0).tolist(),
                                  "paired_vs_counts": [compare(np.array(values)[:, i].tolist(), np.array(scores["counts"])[:, i].tolist(), False)
                                                       for i in range(2)]} for key, values in scores.items()}
        summary[method] = {"complete_groups": len(complete), "ridge": output}
    return summary


def direct_autoregression(evaluation_years):
    """Fit annual growth maps on matching observed training triples, without residual calibration."""
    years, logged, table = full_record()
    origins = logged[1:-1]
    history = origins - logged[:-2]
    growth = logged[2:] - origins
    variables = table[1:-1]
    options = {"counts": origins, "lagged": np.column_stack((origins, history)),
               "ecology": np.column_stack((origins, variables))}
    options.update({key: np.column_stack((origins, variables[:, i])) for i, key in enumerate(COLUMNS)})
    records = {}
    for path in sorted(ROOT.glob("*/*/metrics.json")):
        case = load(path)
        f, seed = case["test_start"], case["seed"]
        if str(f) not in evaluation_years:
            continue
        indices = np.searchsorted(years[2:], evaluation_years[str(f)])
        with np.load(path.with_name("masks.npz")) as data:
            masks = data["masks"]
        for condition, mask in zip(CONDITIONS, masks):
            eligible = np.flatnonzero(mask[:-2] & mask[1:-1] & mask[2:])
            train = eligible[np.isfinite(variables[eligible]).all(axis=1)]
            if len(train) < 6:
                continue
            key = seed, condition
            row = records.setdefault(key, {"seed": seed, "condition": condition, "model": "cross_species_ar", "blocks": {}})
            row["blocks"][str(f)] = {"train_years": years[2:][train].tolist(), "residuals": {
                                         str(ridge): {name: (growth[indices] - ridge_predict(x, growth, train, indices, ridge)).tolist()
                                                      for name, x in options.items()} for ridge in RIDGES}}
    return [r for r in records.values() if len(r["blocks"]) == len(evaluation_years)]


def plot(associations, summary):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 5.5), layout="constrained")
    names = list(summary)
    y = np.arange(len(names))
    data = np.array([associations[m]["target_year"]["pooled"]["correlations"][0] for m in names])
    heat = left.imshow(data, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    left.set_xticks(np.arange(3), ["Snow depth", "Predation", "Recruitment"])
    left.set_yticks(y, [LABELS[m] for m in names])
    for i, row in enumerate(data):
        for j, value in enumerate(row):
            left.text(j, i, f"{value:+.2f}", ha="center", va="center", color="white" if abs(value) > .60 else "#22252a")
    fig.colorbar(heat, ax=left, shrink=.8, label="Partial correlation")
    left.set_title("Same-year moose growth residuals")
    for option, offset, color, label in (("raw", -.23, "#60666b", "Original forecast"),
                                         ("lagged", -.075, "#4c778b", "Previous census"),
                                         ("predation", .075, "#945529", "Predation"),
                                         ("ecology", .23, "#a93755", "All three measurements")):
        delta = [summary[m]["ridge"]["4.0"][option]["paired_vs_counts"][0]["q25_median_q75"][1] for m in names]
        right.scatter(delta, y + offset, color=color, s=25, label=label)
    right.axvline(0, color="#a3adb4", linestyle="--", lw=1)
    right.set_yticks(y, ["" for _ in y])
    right.set_ylim(left.get_ylim())
    right.set_xlabel("Paired change in moose RMSE (log growth pp)")
    right.set_title("Forecast change vs. count-only correction")
    right.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0., -.13), ncol=2, frameon=False)
    right.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle("Isle Royale forecast residuals and measured ecological processes")
    fig.savefig(DEST / "ecological_agreement.png", dpi=175)
    plt.close(fig)


def main():
    target, actual, current, history, origin, realized = measurements()
    fold = np.asarray(YEARS)[np.searchsorted(YEARS, target, side="right") - 1]
    error = {key: {name: actual - forecast for name, forecast in methods.items()}
             for key, methods in forecasts().items()}
    associations = diagnostics(error, current, origin, realized, fold)
    evaluated = forward(error, current, history, origin, target, fold)
    direct = direct_autoregression(evaluated["test_years"])
    masked = [r for r in evaluated["records"] if r["condition"] != "intact"]
    intact = [r for r in evaluated["records"] if r["condition"] == "intact"]
    summary = {"associations": associations, "masked": summarize(masked, YEARS[1:]),
               "intact": summarize(intact, YEARS[1:]), "by_fold": {str(f): summarize(masked, (f,)) for f in YEARS[1:]},
               "calibration_years": evaluated["train_years"], "evaluation_years": evaluated["test_years"],
               "direct_autoregression": {k: summarize([r for r in direct if (r["condition"] == "intact") == (k == "intact")],
                                                        YEARS[1:])["cross_species_ar"] for k in ("masked", "intact")}}
    evaluated["direct_autoregression"] = direct
    DEST.mkdir(parents=True, exist_ok=True)
    for name, data in (("summary.json", summary), ("forward_residuals.json", evaluated)):
        (DEST / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    plot(associations, summary["masked"])
    print(f"Scored {sum(map(len, evaluated['test_years'].values()))} shared target years and {len(masked)} complete masked model groups")


if __name__ == "__main__":
    main()
