"""Compare GP prior means on the original Isle Royale benchmark."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from threadpoolctl import threadpool_limits

from ecosystem_kernel_benchmark import (
    KERNELS, SOURCE, TEMPORAL_LENGTHS, annual_validation, field_results, select_fields, space_filling,
)
from ecosystem_benchmark import CONDITIONS, affine_rts, load_counts
from run_full_benchmark import RESULTS, configure_imports
from summarize_gap_length_study import compare, load

ROOT = RESULTS / "ecosystem_study" / "cases" / "log"
OUT = RESULTS / "ecosystem_gp_means"


def run_case(path):
    configure_imports(RESULTS / "expanded_benchmark" / "vendor")
    from parallel_nonlinear import temporal_candidates
    from run import Coordinates

    archive = load(path)
    with np.load(path.with_name("masks.npz")) as source:
        masks = source["masks"]
    years, counts, _ = load_counts(SOURCE)
    start = int(np.searchsorted(years, archive["test_start"]))
    n = start - 6
    logged = np.log(counts)
    coords = Coordinates.fit(logged[:n][masks.all(axis=0)])
    values = coords.encode(logged)
    grid, valid, windows = annual_validation(values[n:start])
    ticks = np.arange(n)
    results = {}
    with threadpool_limits(limits=1):
        for condition, mask in zip(CONDITIONS, masks):
            _, smoothed = affine_rts(values[:n], mask, np.full(2, .20))
            methods = {}
            for pipeline, track, visible, noise in (
                ("direct", values[:n], mask, .20),
                ("affine", smoothed, np.ones(n, dtype=bool), .05),
            ):
                candidates = temporal_candidates(ticks[visible], track[visible], np.full(2, noise), ticks, TEMPORAL_LENGTHS)
                temporal = [(w, x, y, space_filling(x, 150)) for w, x, y in candidates]
                for kernel in KERNELS:
                    for mean in ("zero", "empirical"):
                        for rule, choice in select_fields(kernel, temporal, windows, grid, valid, mean=mean).items():
                            result = field_results(choice, values, coords, smoothed, mask, start, start+8,
                                                   find_equilibria=False)
                            result.pop("equilibria")
                            field = choice["field"]
                            result["prior_log_growth"] = (field.offset * coords.scale).tolist()
                            edge = field.centres.max(axis=0) + 4 * field.length
                            result["distant_log_growth"] = (field.predict(edge)[0] * coords.scale).tolist()
                            methods[f"{pipeline}/{kernel}/{rule}/{mean}"] = result
                for h in ("1","3"):
                    baseline = methods[f"{pipeline}/rbf/validation/empirical"]["forecast"][h]["prediction_log"]
                    expected = archive["conditions"][condition]["methods"]["gp" if pipeline=="direct" else "affine_gp"]["forecast"][h]["prediction_log"]
                    np.testing.assert_allclose(baseline, expected, rtol=1e-10, atol=1e-10)
            results[condition] = methods
    print(f"Completed {archive['test_start']} seed {archive['seed']}", flush=True)
    return dict(fold=archive["test_start"], seed=archive["seed"], conditions=results)


def summarize(rows):
    summary = {}
    for key in rows[0]:
        if not key.endswith("/empirical"):
            continue
        zero_key = key.removesuffix("/empirical") + "/zero"
        metrics = {}
        for horizon in ("1", "3"):
            empirical, zero = ([r[k]["forecast"][horizon]["rmse"] for r in rows] for k in (key,zero_key))
            metrics[horizon] = dict(empirical=float(np.median(empirical)), zero=float(np.median(zero)),
                                    paired=compare(empirical, zero, False))
        prior = np.array([r[key]["prior_log_growth"] for r in rows])
        distant = np.array([r[key]["distant_log_growth"] for r in rows])
        summary[key.removesuffix("/empirical")] = dict(metrics=metrics, median_offset=np.median(prior,axis=0).tolist(),
                                                        max_distant_offset_error=float(np.abs(prior-distant).max()))
    return summary


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        cases = list(pool.map(run_case, sorted(ROOT.glob("*/*/metrics.json"))))
    groups = {"intact": [c["conditions"]["intact"] for c in cases],
              "masked": [c["conditions"][k] for c in cases for k in CONDITIONS[1:]]}
    for fold in sorted({c["fold"] for c in cases}):
        groups[str(fold)] = [c["conditions"][k] for c in cases if c["fold"]==fold for k in CONDITIONS[1:]]
    (OUT/"cases.json").write_text(json.dumps(cases, indent=2, allow_nan=False),encoding="utf8")
    (OUT/"summary.json").write_text(json.dumps({k:summarize(v) for k,v in groups.items()}, indent=2, allow_nan=False),
                                   encoding="utf8")
