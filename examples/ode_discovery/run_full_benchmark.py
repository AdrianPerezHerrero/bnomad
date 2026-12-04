"""Run the data-driven ODE benchmark over any list of seeds."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from shutil import rmtree
import sys
from uuid import uuid4


REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO.parent / "ode_results"
DATASETS = ("duffing", "lorenz", "double_pendulum", "flexural")
METHODS = ("sindy", "ensemble_sindy", "weak_sindy", "affine_rts_weak", "bnomad_weak",
           "direct_gp", "affine_rts_gp", "bnomad_gp")
MEASURED = ("double_pendulum", "flexural")
PROTOCOL = 1


@dataclass(frozen=True)
class Case:
    dataset: str
    seed: int
    fold: int

    @property
    def path(self):
        return Path(self.dataset) / f"seed_{self.seed}" / f"fold_{self.fold}"


def configure_imports(vendor):
    sys.path.insert(0, str(REPO / "hdpgpc"))
    if vendor.is_dir():
        sys.path.insert(0, str(vendor))


def read_case(path, case):
    data = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    identity = data.get("runner_protocol"), data.get("dataset"), data.get("seed"), data.get("repeat")
    if identity != (PROTOCOL, case.dataset, case.seed, case.fold) or set(data["methods"]) != set(METHODS):
        raise ValueError(f"Incompatible archived results in {path}. Use a new output directory.")
    if not (path / "test_paths.npz").is_file():
        raise ValueError(f"Missing saved trajectories in {path}. Use a new output directory.")
    return data


def run_case(case, source, out, vendor):
    from threadpoolctl import threadpool_limits

    configure_imports(vendor)
    from expanded_benchmark import run_trial

    target = out / case.path
    if target.exists():
        read_case(target, case)
        return "reused"

    target.parent.mkdir(parents=True, exist_ok=True)
    # Stage beside the output so the completed case inherits the workspace ACL on Windows.
    staged = target.with_name(f".fitting-{uuid4().hex}")
    try:
        with threadpool_limits(limits=1):
            run_trial(case.dataset, case.fold, source, staged, seed=case.seed, include_ensemble=True)
        metrics = staged / "metrics.json"
        data = json.loads(metrics.read_text(encoding="utf-8"))
        data["runner_protocol"] = PROTOCOL
        metrics.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        read_case(staged, case)
        try:
            staged.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            read_case(target, case)
            return "reused"
    finally:
        if staged.exists() and staged.resolve().parent == target.parent.resolve():
            rmtree(staged)
    return "completed"


def results_table(cases, metrics):
    import numpy as np

    groups = {}
    for case in cases:
        groups.setdefault((case.dataset, "all"), []).append(case)
        if case.dataset in MEASURED:
            groups.setdefault((case.dataset, str(case.fold)), []).append(case)

    rows, panels = [], {}
    for (dataset, fold), selected in groups.items():
        plotted = {}
        for method in METHODS:
            outcomes = [metrics[case]["methods"][method] if case in metrics else {"status": "run_error"}
                        for case in selected]
            counts = Counter(result["status"] for result in outcomes)
            scores = [result.get("rollout_nrmse") for result in outcomes]
            finite = [100 * score for score in scores if score is not None]
            quartiles = np.percentile(finite, (25, 50, 75)).tolist() if finite else [None] * 3
            rows.append({"dataset": dataset, "fold": fold, "method": method, "trials": len(selected),
                         "completed": counts["ok"], "validation_failed": counts["validation_failed"],
                         "rollout_failed": counts["rollout_failed"], "run_error": counts["run_error"],
                         "q25_rollout_nrmse_pct": quartiles[0], "median_rollout_nrmse_pct": quartiles[1],
                         "q75_rollout_nrmse_pct": quartiles[2]})
            plotted[method] = scores
        if fold == "all":
            panels[dataset] = plotted
    return rows, panels


def save_plot(out, panels):
    from expanded_benchmark_figure import DATASETS as TITLES, plot_panel, plt

    columns = min(2, len(panels))
    rows = (len(panels) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(6.6 * columns, 4.4 * rows), layout="constrained", squeeze=False)
    for axis, (dataset, scores) in zip(axes.flat, panels.items()):
        plot_panel(axis, TITLES[dataset], scores)
    for axis in list(axes.flat)[len(panels):]:
        axis.set_visible(False)
    figure.suptitle("Held-out rollout error across seeds\n"
                    "Dots show completed trials. Diamonds show medians.", fontsize=15)
    figure.savefig(out / "benchmark.png", dpi=165)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    draw = parser.add_mutually_exclusive_group()
    draw.add_argument("--seeds", nargs="+", type=int, help="Explicit nonnegative seeds (default: 11 37 71)")
    draw.add_argument("--n-seeds", type=int, help="Run this many sequential seeds starting at 0")
    parser.add_argument("--jobs", type=int, default=1, help="Number of independent worker processes")
    parser.add_argument("--source", type=Path, default=RESULTS / "expanded_benchmark" / "source")
    parser.add_argument("--vendor", type=Path, default=RESULTS / "expanded_benchmark" / "vendor")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "expanded_benchmark_robustness")
    args = parser.parse_args()
    if args.n_seeds is not None and not 1 <= args.n_seeds <= 2**32:
        parser.error("--n-seeds must be between 1 and 2**32")
    seeds = list(range(args.n_seeds)) if args.n_seeds is not None else (args.seeds or [11, 37, 71])
    if any(seed < 0 or seed >= 2**32 for seed in seeds) or len(set(seeds)) != len(seeds):
        parser.error("Seeds must be unique nonnegative integers below 2**32")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    source, out, vendor = (path.resolve() for path in (args.source, args.out_dir, args.vendor))
    configure_imports(vendor)
    from benchmark_dependencies import load_pysindy

    try:
        load_pysindy()
    except (ImportError, RuntimeError) as exc:
        parser.error(f"{exc} See the benchmark dependency setup in README.md.")
    required = {"double_pendulum": [source / "double_pendulum" / f"DoubleDataFreeSwing_{i}_Dt_0_001.mat"
                                    for i in range(1, 5)],
                "flexural": [source / "flexural" / "Time_Data_Free_decay.xlsx"]}
    datasets = list(dict.fromkeys(args.datasets))
    for dataset in datasets:
        for path in required.get(dataset, ()):
            if not path.is_file():
                parser.error(f"Missing source file: {path}")
    cases = [Case(dataset, seed, fold) for dataset in datasets for seed in seeds
             for fold in (range(1, 4) if dataset in MEASURED else (1,))]

    def report(case, operation):
        try:
            status = operation()
            data[case] = read_case(out / case.path, case)
        except Exception as exc:
            errors[str(case.path)] = f"{type(exc).__name__}: {exc}"
            status = errors[str(case.path)]
        print(f"{case.path}: {status}", flush=True)

    data, errors = {}, {}
    if args.jobs == 1:
        for case in cases:
            report(case, lambda: run_case(case, source, out, vendor))
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(cases))) as pool:
            pending = {pool.submit(run_case, case, source, out, vendor): case for case in cases}
            for future in as_completed(pending):
                report(pending[future], future.result)

    rows, panels = results_table(cases, data)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"runner_protocol": PROTOCOL, "seeds": seeds, "datasets": datasets, "trials": len(cases),
               "complete_result_bundles": len(data), "run_errors": errors,
               "measured_protocol": "Seeds vary masks and randomized fits within fixed releases or specimens.",
               "rollout_summary": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save_plot(out, panels)
    print(f"Summary: {out / 'summary.csv'}", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
