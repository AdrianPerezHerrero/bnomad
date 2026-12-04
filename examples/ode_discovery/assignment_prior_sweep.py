"""Screen physical-clock BNOMAD noise priors on the multiplexed assignment tasks."""

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import io
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
import torch

from hdpgpc import HDPGPC
from physical_clock import as_array, component_emission, final_parameters, fixed_decoder_config
from run import Coordinates, load_array, repository_metadata, write_json
from tracking_benchmark import DATASETS, read_json


SIGMAS = (0.1, 1., 10., 100.)
GAMMAS = (0.00003, 0.0003, 0.003, 0.03, 0.1)
ANCHOR = (1., 0.003)
SEEDS = {"measured": (11, 37, 71), "van_der_pol": (11, 23, 37, 53, 71)}
CAP = 3


def frozen_decode(model, values, ticks):
    """Decode a fresh trajectory using the fitted LDSs and HDP transition counts."""
    ids, assigned = model.cluster_ids_, model.labels_
    emissions = [component_emission(model, k) for k in ids]
    A, b, Q = map(np.stack, zip(*(final_parameters(emission) for emission in emissions)))
    R = np.stack([as_array(emission.Sigma[-1]) for emission in emissions])
    transition = as_array(model._backend.transTheta)[np.ix_(ids, ids)]
    transition /= transition.sum(axis=1, keepdims=True)
    weights = (ids[:, None] == assigned).mean(axis=1)
    dimension = values.shape[1]
    identity = np.eye(dimension)
    P = np.stack([emission.fixed_observation_model.latent_covariance for emission in emissions])
    means = np.zeros((len(ids), dimension))
    decoded = np.empty(len(values), dtype=int)
    losses = np.empty(len(values))
    for i, (value, tick) in enumerate(zip(values, ticks)):
        elapsed = int(tick - ticks[i - 1]) if i else int(tick)
        if elapsed:
            weights = weights @ np.linalg.matrix_power(transition, elapsed)
            for _ in range(elapsed):
                means = (A @ means[..., None])[..., 0] + b
                P = A @ P @ A.swapaxes(-1, -2) + Q
        residual = value - means
        S = P + R
        solved = np.linalg.solve(S, residual[..., None])[..., 0]
        sign, logdet = np.linalg.slogdet(S)
        if np.any(sign != 1):
            raise ValueError("Nonpositive predictive covariance")
        joint = np.log(weights) - 0.5 * (np.sum(residual * solved, axis=1) + logdet
                                          + dimension * np.log(2 * np.pi))
        losses[i] = -logsumexp(joint) / dimension
        selected = np.argmax(joint)
        decoded[i] = ids[selected]
        gain = np.linalg.solve(S[selected], P[selected]).T
        means[selected] += gain @ residual[selected]
        residual_map = identity - gain
        P[selected] = residual_map @ P[selected] @ residual_map.T + gain @ R[selected] @ gain.T
        weights = np.eye(len(ids))[selected]
    if not np.isfinite(losses).all():
        raise ValueError("Nonfinite predictive density")
    return decoded, float(losses.mean())


def label_alignment(assigned, truth):
    ids, targets = np.unique(assigned), np.unique(truth)
    count = np.array([[np.sum((assigned == k) & (truth == t)) for k in ids] for t in targets])
    rows, cols = linear_sum_assignment(-count)
    return {int(ids[c]): int(targets[r]) for r, c in zip(rows, cols) if count[r, c]}


def label_scores(assigned, truth, mapping):
    aligned = [mapping.get(int(k), -1) for k in assigned]
    return {"ari": float(adjusted_rand_score(truth, assigned)),
            "accuracy_training_alignment": float(np.mean(truth == aligned)),
            "counts": {int(k): int(np.sum(assigned == k)) for k in np.unique(assigned)}}


def run_fit(trial, destination, dataset, seed, sigma, gamma, *, test, hdp_preset="balanced"):
    start = perf_counter()
    observed = load_array(trial / "observed.npz")
    coordinates = Coordinates.fit(observed["train"])
    train, validation = (coordinates.encode(observed[split]) for split in ("train", "validation"))
    if dataset == "measured":
        noise = np.array(read_json(trial / "metadata.json")["noise_sd_standardized"])
    else:
        noise = observed["noise_sd"] / coordinates.scale
    config = fixed_decoder_config(np.sqrt(sigma) * noise, seed, CAP, "physical-clock")
    config = replace(config, dynamics=replace(config.dynamics, ini_gamma=gamma),
                     hdp=replace(config.hdp, hdp_hyp=hdp_preset))
    model = HDPGPC(config)
    result = {"dataset": dataset, "seed": seed, "sigma_multiplier": sigma,
              "sigma_diagonal": (sigma * noise**2).tolist(), "gamma_prior": gamma, "cap": CAP,
              "hdp_preset": hdp_preset}
    output = io.StringIO()
    try:
        with redirect_stdout(output):
            model.fit(train[..., None])
        backend = model._backend
        result["hdp_parameters"] = {"gamma": float(backend.gamma), "trans_alpha": float(backend.transAlpha),
                                    "start_alpha": float(backend.startAlpha), "kappa": float(backend.kappa)}
        estimates = {"train": model.labels_}
        emissions = [component_emission(model, k) for k in model.cluster_ids_]
        for emission in emissions:
            np.testing.assert_allclose(np.diag(as_array(emission.Sigma[-1])), sigma * noise**2)
        result.update(occupied=int(model.n_clusters_), cap_hit=bool(model.n_clusters_ == CAP),
                      fitted_gamma_diagonals=[np.diag(final_parameters(emission)[2]).tolist()
                                             for emission in emissions])
        estimates["validation"], result["validation_nll"] = frozen_decode(model, validation, np.arange(len(validation)))
        if test:
            test_values = coordinates.encode(observed["test"])
            estimates["test"], result["test_nll"] = frozen_decode(model, test_values, np.flatnonzero(observed["visible_test"]))
        if dataset == "measured":
            archive = load_array(trial / "assignments.npz")
            truth = {split: archive[f"known_{split}"] for split in estimates}
        else:
            archive = load_array(trial / "truth.npz")
            truth = {split: archive[f"{split}_observed_label"] for split in estimates}
        mapping = label_alignment(estimates["train"], truth["train"])
        result["assignment"] = {split: label_scores(labels, truth[split], mapping)
                                for split, labels in estimates.items()}
        result["status"] = "ok"
        np.savez_compressed(destination.with_suffix(".npz"), **estimates)
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
        result.update(status="failed", reason=str(error))
        destination.with_suffix(".log").write_text(output.getvalue(), encoding="utf-8")
    result["elapsed_seconds"] = perf_counter() - start
    write_json(destination, result)
    print(f"{dataset} seed {seed} sigma={sigma:g} gamma={gamma:g} hdp={hdp_preset} "
          f"components={result.get('occupied', '-')} {result['status']} ({result['elapsed_seconds']:.1f}s)", flush=True)
    return result


def choices(directory):
    files = sorted(directory.glob("sigma_*.json"))
    rows = [read_json(path) for path in files]
    expected = set(product(SIGMAS, GAMMAS))
    if {(r["sigma_multiplier"], r["gamma_prior"]) for r in rows} != expected:
        raise ValueError(f"Wait for all {len(expected)} screen fits in {directory}")
    valid = [r for r in rows if r["status"] == "ok"]
    ranked = sorted(valid, key=lambda r: r["validation_nll"])
    if not ranked:
        raise ValueError("No usable prior pair")
    selected = {"previous": ANCHOR, "predictive": (ranked[0]["sigma_multiplier"], ranked[0]["gamma_prior"])}
    two = next((r for r in ranked if r["occupied"] == 2), None)
    if two is not None:
        selected["predictive_two_components"] = (two["sigma_multiplier"], two["gamma_prior"])
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("screen", "select", "confirm"), required=True)
    parser.add_argument("--sigma", choices=SIGMAS, type=float, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--pair", type=float, nargs=2, metavar=("SIGMA_MULTIPLIER", "GAMMA_PRIOR"),
                        help="Confirm one explicit pair in a separate output directory")
    args = parser.parse_args()
    if args.pair is not None and (args.phase != "confirm" or
                                  any(not np.isfinite(x) or x <= 0 for x in args.pair)):
        parser.error("--pair requires confirmation mode and two positive finite variances")
    screen = args.out_dir / "screen_seed_11"
    with torch.no_grad(), threadpool_limits(limits=1):
        if args.phase == "screen":
            screen.mkdir(parents=True, exist_ok=True)
            for sigma, gamma in product(args.sigma or SIGMAS, GAMMAS):
                name = f"sigma_{sigma:g}_gamma_{gamma:g}.json"
                run_fit(args.source / "seed_11", screen / name, args.dataset, 11, sigma, gamma, test=False)
        else:
            selection = args.out_dir / "selection.json"
            if args.pair is not None:
                selected = {"explicit_pair": args.pair}
            else:
                if args.phase == "select" or not selection.exists():
                    selected = choices(screen)
                    write_json(selection, {**repository_metadata(), "screen_seed": 11, "pairs": selected})
                if args.phase == "select":
                    return
                selected = read_json(selection)["pairs"]
            for seed in args.seeds or SEEDS[args.dataset]:
                out = args.out_dir / f"seed_{seed}"
                out.mkdir(parents=True, exist_ok=True)
                for sigma, gamma in dict.fromkeys(map(tuple, selected.values())):
                    name = f"sigma_{sigma:g}_gamma_{gamma:g}.json"
                    run_fit(args.source / f"seed_{seed}", out / name, args.dataset, seed, sigma, gamma, test=True)


if __name__ == "__main__":
    main()
