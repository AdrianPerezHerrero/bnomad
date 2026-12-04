"""Native BNOMAD diagnostics for temporal regimes on the Isle Royale record."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from dataclasses import replace
import io
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from ecosystem_benchmark import YEARS, load_counts
from run_full_benchmark import RESULTS, configure_imports


SIGMA = .01
MIN_REGIME = 9
SEEDS = (11, 37, 71)
SETTINGS = {
    "ordered": ("left_to_right", 1, .003),
    "ordered_higher_gamma": ("left_to_right", 1, .05),
    "ordered_two_initial": ("left_to_right", 2, .003),
    "ergodic": ("ergodic", 1, .003),
}
CONTROL_END = 60
KNOWN_BREAK = 1981


def load_ecosystem(source, stop):
    years, counts, _ = load_counts(source)
    first_test = int(np.searchsorted(years, stop))
    n = first_test - 6 if stop != 2019 else first_test
    return years[:n], np.log(counts[:n])


def synthetic(control, seed):
    rng = np.random.default_rng(seed)
    first = np.array([[.91, -.20], [.20, .91]])
    second = np.array([[.91, .20], [-.20, .91]])
    values = np.zeros((CONTROL_END, 2))
    labels = np.zeros(CONTROL_END, dtype=int)
    if control == "switching":
        labels[30:] = 1
    for i in range(1, len(values)):
        transition = first if labels[i] == 0 else second
        values[i] = transition @ values[i-1] + rng.normal(0, .23, 2)
    noise = rng.normal(0, np.sqrt(SIGMA), values.shape) * values.std(axis=0)
    return np.arange(len(values)), values + noise, labels


def candidate_boundary(labels):
    """Find a persistent binary split in the native labels, if one exists."""
    labels = np.asarray(labels)
    ids, ranked = np.unique(labels, return_inverse=True)
    total = np.bincount(ranked, minlength=len(ids))
    default_errors = len(labels) - total.max()
    best = None
    left = np.zeros_like(total)
    edges = set(np.flatnonzero(labels[1:] != labels[:-1]) + 1)
    for i, k in enumerate(ranked[:-1], 1):
        left[k] += 1
        if i not in edges or min(i, len(labels) - i) < MIN_REGIME:
            continue
        right = total - left
        a, b = left.argmax(), right.argmax()
        errors = len(labels) - left[a] - right[b]
        if a == b or errors >= default_errors:
            continue
        if best is None or errors < best["mismatches"]:
            best = {"index": i, "left_component": int(ids[a]), "right_component": int(ids[b]),
                    "mismatches": int(errors), "unsegmented_mismatches": int(default_errors)}
    return best


def native_fit(values, seed, scenario, *, cap=3):
    from hdpgpc import HDPGPC
    from hdpgpc.config import NoisePolicyConfig
    from physical_clock import as_array, component_emission, final_parameters, fixed_decoder_config, generator
    import torch

    topology, initial, gamma = SETTINGS[scenario]
    config = fixed_decoder_config(np.full(values.shape[1], np.sqrt(SIGMA)), seed, cap, "physical-clock")
    config = replace(
        config,
        hdp=replace(config.hdp, transition_topology=topology, M=initial),
        inference=replace(config.inference, it_limit=5, n_explore_steps=3),
        emission=replace(config.emission, kernels=config.emission.kernels * initial),
        dynamics=replace(config.dynamics, ini_gamma=gamma, Gamma_policy=NoisePolicyConfig(mode="cluster_diagonal")),
    )
    with torch.no_grad(), redirect_stdout(io.StringIO()):
        model = HDPGPC(config).fit(values[..., None], grid=config.observation.fixed_grid)
    labels = model.labels_
    parameters = {}
    for k in model.cluster_ids_:
        emission = component_emission(model, int(k))
        A, b, Q = final_parameters(emission)
        sigma = as_array(emission.Sigma[-1])
        np.testing.assert_allclose(sigma, SIGMA * np.eye(values.shape[1]))
        for update in emission.Gamma:
            w = as_array(update)
            np.testing.assert_allclose(w, np.diag(np.diag(w)), atol=1e-10)
        F, g, diagnostics = generator(A, b, 1.)
        parameters[int(k)] = {"A": A.tolist(), "b": b.tolist(), "Gamma": Q.tolist(), "Sigma": sigma.tolist(),
                              "generator": F.tolist() if F is not None else None,
                              "generator_offset": g.tolist() if g is not None else None, "checks": diagnostics}
    return labels, parameters


def task(source, dataset, scenario, seed, out, vendor):
    configure_imports(vendor)
    from run import Coordinates, write_json
    from sklearn.metrics import adjusted_rand_score

    target = out / str(dataset) / scenario / f"seed_{seed}.json"
    if target.is_file():
        return target, "reused"
    with threadpool_limits(limits=1):
        start = perf_counter()
        if isinstance(dataset, int):
            years, data = load_ecosystem(source, dataset)
            truth = None
        else:
            years, data, truth = synthetic(dataset, seed)
        coords = Coordinates.fit(data)
        labels, parameters = native_fit(coords.encode(data), seed, scenario)
        boundary = candidate_boundary(labels)
        switches = np.flatnonzero(labels[:-1] != labels[1:]) + 1
        if boundary:
            boundary["year"] = int(years[boundary["index"]])
        result = {"dataset": dataset, "scenario": scenario, "seed": seed, "elapsed_seconds": perf_counter() - start,
                  "years": years.tolist(), "means": coords.mean.tolist(), "scale": coords.scale.tolist(),
                  "labels": labels.tolist(), "occupied": len(parameters), "native_boundaries": years[switches].tolist(),
                  "persistent_boundary": boundary, "parameters": parameters, "fixed_observation_variance": SIGMA}
        if truth is not None:
            result["control_ari"] = float(adjusted_rand_score(truth, labels))
            result["known_boundary"] = 30 if dataset == "switching" else None
        target.parent.mkdir(parents=True, exist_ok=True)
        write_json(target, result)
    return target, "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--source", type=Path, default=RESULTS / "ecosystem_study" / "source" /
                        "WolvesMoose_IsleRoyale_June2019.csv")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "ecosystem_regimes" / "native")
    parser.add_argument("--vendor", type=Path, default=RESULTS / "expanded_benchmark" / "vendor")
    args = parser.parse_args()
    real = product((2019, *YEARS), args.settings, args.seeds)
    controls = product(("switching", "stationary"),
                       [s for s in args.settings if s in ("ordered", "ordered_two_initial")], args.seeds)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = [pool.submit(task, args.source.resolve(), dataset, scenario, seed,
                            args.out_dir.resolve(), args.vendor.resolve())
                for dataset, scenario, seed in (*real, *controls)]
        for job in as_completed(runs):
            path, status = job.result()
            print(f"{path}: {status}", flush=True)


if __name__ == "__main__":
    main()
