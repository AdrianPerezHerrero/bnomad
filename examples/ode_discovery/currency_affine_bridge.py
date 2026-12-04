"""Compare random-walk and identity-shrunk affine bridges with common covariances."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from currency_pilot import CURRENCIES, FOLDS, GAPS, HOME, OBS_SD, SEEDS, TARGETS, TEST, TRAIN, VALIDATE, read_data
from enso_benchmark import affine_smooth, masked_rts, write_json
from gap_length_benchmark import fixed_gaps


PENALTIES = (10., 1., .3, .1, .03, .01, .003, .001, 0.)
PLAN = {"short": (6, 4, 9), "medium": (18, 2, 3), "long": (48, 1, 1)}
ARMS = {
    "walk_full": "Random walk, full Q",
    "affine_full": "Unshrunk affine, full Q",
    "selected_full": "Validation-selected, full Q",
    "walk_diag": "Random walk, diagonal Q",
    "affine_diag": "Unshrunk affine, diagonal Q",
    "affine_legacy": "Original affine, re-estimated diagonal Q",
}


def block_mask(length, width, count, seed):
    rng = np.random.default_rng(seed)
    padding = 3
    available = length - count * width - (count + 1) * padding
    spaces = padding + rng.multinomial(available, rng.dirichlet(np.full(count + 1, 2.)))
    hidden = np.zeros(length, dtype=bool)
    start = spaces[0]
    for following in spaces[1:]:
        hidden[start:start + width] = True
        start += width + following
    return hidden


def model_path(train, visible, Q, R, penalties, *, max_iterations=32):
    """Fit a MAP path with fixed covariance, starting at the random-walk limit."""
    dimension = train.shape[1]
    target = np.column_stack((np.eye(dimension), np.zeros(dimension)))
    ridge = np.eye(dimension + 1)
    fits = {"identity": target.copy()}
    coefficients = target.copy()
    for penalty in penalties:
        strength = penalty * (len(train) - 1)
        for _ in range(max_iterations):
            A, b = coefficients[:, :-1], coefficients[:, -1]
            state, covariance, lags, _ = masked_rts(train, visible, A, b, Q, R)
            design = np.column_stack((state[:-1], np.ones(len(state) - 1)))
            xx, yx = design.T @ design, state[1:].T @ design
            xx[:-1, :-1] += covariance[:-1].sum(axis=0)
            yx[:, :-1] += lags.sum(axis=0)
            update = np.linalg.solve(xx + strength * ridge, (yx + strength * target).T).T
            change = np.max(np.abs(update - coefficients))
            coefficients = update
            if change < 2e-6:
                break
        fits[f"{penalty:g}"] = coefficients.copy()
    return fits


def measure(values, hidden, target, coefficients, Q, R, scale):
    visible = np.ones_like(values, dtype=bool)
    visible[hidden, target] = False
    observed = np.where(visible, values, np.nan)
    A, b = coefficients[:, :-1], coefficients[:, -1]
    result = masked_rts(observed, visible, A, b, Q, R)[0][:, target]
    residual = result - values[:, target]
    interior = hidden[:-2] & hidden[1:-1] & hidden[2:]
    def rmse(error):
        return float(scale * np.sqrt(np.mean(error**2)))

    return {"state_rmse": rmse(residual[hidden]),
            "tendency_rmse": rmse(((residual[2:] - residual[:-2]) / 2)[interior])}, result


def run_case(root, fold, target, condition, seed):
    with threadpool_limits(1):
        raw = read_data(root)[fold - VALIDATE - TRAIN:fold + TEST]
        visible = np.ones((TRAIN, raw.shape[1]), dtype=bool)
        visible[:, target] = fixed_gaps(TRAIN, GAPS[condition], seed)
        seen = np.where(visible, raw[:TRAIN], np.nan)
        center = np.nanmean(seen, axis=0)
        scale = np.nanstd(seen, axis=0)
        train, valid, test = np.split((raw - center) / scale, (TRAIN, TRAIN + VALIDATE))
        dimension = train.shape[1]
        R = np.eye(dimension) * OBS_SD**2
        complete = visible.all(axis=1)
        Q = np.cov(np.diff(train, axis=0)[complete[:-1] & complete[1:]].T) + 1e-7 * np.eye(dimension)
        diagonal = np.diag(np.diag(Q))
        observed = np.where(visible, train, np.nan)
        fits = model_path(observed, visible, Q, R, PENALTIES)
        diagonal_fits = model_path(observed, visible, diagonal, R, (0.,))
        _, legacy_A, legacy_b, legacy = affine_smooth(observed, visible, iterations=12, diagnostics=True,
                                                     observation_sd=OBS_SD)
        width, validation_count, test_count = PLAN[condition]
        validation_masks = [block_mask(VALIDATE, width, validation_count, draw + 820) for draw in SEEDS]
        test_hidden = block_mask(TEST, width, test_count, seed + 1600)
        unit = 100 * scale[target]
        validation = {key: float(np.sqrt(np.mean([
            measure(valid, mask, target, fit, Q, R, unit)[0]["state_rmse"]**2 for mask in validation_masks
        ]))) for key, fit in fits.items()}
        selected = min(validation, key=validation.get)
        options = {
            "walk_full": (fits["identity"], Q),
            "affine_full": (fits["0"], Q),
            "selected_full": (fits[selected], Q),
            "walk_diag": (diagonal_fits["identity"], diagonal),
            "affine_diag": (diagonal_fits["0"], diagonal),
            "affine_legacy": (np.column_stack((legacy_A, legacy_b)), legacy["Q"]),
        }
        train_scores, test_scores, paths = {}, {}, {}
        for name, (fit, noise) in options.items():
            train_scores[name], _ = measure(train, ~visible[:, target], target, fit, noise, R, unit)
            test_scores[name], path = measure(test, test_hidden, target, fit, noise, R, unit)
            if condition == "long" and seed == SEEDS[0]:
                paths[name] = (100 * (scale[target] * path + center[target] - raw[-TEST, target])).tolist()
        return {
            "fold": fold, "target": CURRENCIES[target], "condition": condition, "seed": seed,
            "validation": validation, "selected_penalty": selected,
            "selected_distance_from_identity": float(np.linalg.norm(fits[selected][:, :-1] - np.eye(dimension))),
            "training": train_scores, "test": test_scores, "test_hidden": np.flatnonzero(test_hidden).tolist(),
            "example_paths": paths,
            "example_reference": (100 * (raw[-TEST:, target] - raw[-TEST, target])).tolist() if paths else [],
        }


def summarize(rows, split):
    groups = {}
    for width in ("all", *PLAN):
        selected = [row for row in rows if width == "all" or row["condition"] == width]
        bridge = np.array([row[split]["walk_full"]["state_rmse"] for row in selected])
        medians = {}
        for name in ARMS:
            values = np.array([row[split][name]["state_rmse"] for row in selected])
            medians[name] = {
                "median_rmse": float(np.median(values)),
                "median_tendency_rmse": float(np.median([row[split][name]["tendency_rmse"] for row in selected])),
                "wins_vs_bridge": int(np.count_nonzero(values < bridge - 1e-12)),
                "ties_vs_bridge": int(np.count_nonzero(np.isclose(values, bridge, rtol=0, atol=1e-12))),
                "median_paired_difference": float(np.median(values - bridge)),
            }
        groups[width] = {"cases": len(selected), "methods": medians,
                         "penalty_counts": {key: sum(row["selected_penalty"] == key for row in selected)
                                            for key in ("identity", *(f"{value:g}" for value in PENALTIES))}}
    return groups


def plot(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True, layout="constrained")
    options = ("walk_full", "affine_full", "selected_full", "walk_diag", "affine_diag", "affine_legacy")
    colors = ("#265f84", "#b1512b", "#287258", "#8298ae", "#bb8b6c", "#565959")
    for ax, split, title in zip(axes, ("training", "test"), ("Original training gaps", "New held-out test gaps")):
        for name, color in zip(options, colors):
            scores = [summary[split][width]["methods"][name]["median_rmse"] for width in PLAN]
            ax.plot((6, 18, 48), scores, marker="o", label=ARMS[name], color=color)
        ax.set(title=title, xlabel="Gap length (observations)", xticks=(6, 18, 48))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Median RMSE (log percentage points)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    fig.savefig(output / "currency_bridge_comparison.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--source", type=Path, default=HOME)
    parser.add_argument("--out-dir", type=Path, default=HOME / "affine_bridge")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = product((args.source,), FOLDS, TARGETS, GAPS, SEEDS)
    if args.workers == 1:
        rows = [run_case(*task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(run_case, *task) for task in tasks]
            rows = []
            for job in jobs:
                row = job.result()
                rows.append(row)
                print(f"{row['fold']} {row['target']} {row['condition']} seed {row['seed']}", flush=True)
    previous = json.loads((args.source / "results.json").read_text(encoding="utf-8"))
    prior_rows = {(row["fold"], row["target"], row["condition"], row["seed"]): row for row in previous["rows"]}
    for row in rows:
        old = prior_rows[tuple(row[field] for field in ("fold", "target", "condition", "seed"))]
        for name, archived in (("walk_full", "random_walk_bridge"), ("affine_legacy", "coupled")):
            np.testing.assert_allclose(row["training"][name]["state_rmse"], old["gap_rmse"][archived], atol=1e-10)
    summary = {split: summarize(rows, split) for split in ("training", "test")}
    write_json(args.out_dir / "results.json", {"summary": summary, "rows": rows})
    plot(summary, args.out_dir)


if __name__ == "__main__":
    main()
