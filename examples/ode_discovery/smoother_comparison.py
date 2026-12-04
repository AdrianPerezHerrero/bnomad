"""Compare standard affine EM and BNOMAD parameter fits with assignments held fixed."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from measured_pendulum import evaluate_arm, load_recordings
from overlap_vdp import reconstruct
from run import Coordinates, load_array, repository_metadata, write_json
from tracking_benchmark import DATASETS, SPLITS, read_json


TRACKERS = ("affine_particle", "cubic_beam")


def check_replay(result, archived, dataset):
    """Confirm that the original readouts replay on the archived assignments."""
    measured = dataset == "measured"
    score = "test_rollout_nrmse" if measured else "rollout_nrmse"
    methods = ("physical-clock", "direct_temporal_gp")
    if measured:
        methods += ("weak_sparse", "bnomad_weak_sparse")
    for process, row in result["processes"].items():
        for method in methods:
            actual, expected = row[method][score], archived["processes"][str(process)][method][score]
            np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)
    if measured:
        current = result["gap_rmse_training_sd"]["physical-clock"]
        baseline = archived["gap_rmse_training_sd"]["physical-clock"]
    else:
        current = result["smoothed_blackout"]["physical-clock"]["rmse"]
        baseline = archived["smoothed_blackout"]["physical-clock"]["rmse"]
    np.testing.assert_allclose(current, baseline, rtol=1e-8, atol=1e-10)


def run_case(args, seed, recordings, hashes):
    started = perf_counter()
    name = f"seed_{seed}"
    source = args.source / name
    assignment = args.assignments / name
    out = args.out_dir / args.dataset / args.tracker / name
    out.parent.mkdir(parents=True, exist_ok=True)
    observed = load_array(source / "observed.npz")
    archive = load_array(assignment / f"{args.tracker}_assignments.npz")
    labels = {split: archive[split] for split in SPLITS}
    visible = observed["visible_test"]
    coordinates = Coordinates.fit(observed["train"])
    values = {split: coordinates.encode(observed[split]) for split in SPLITS}
    for split in SPLITS:
        np.testing.assert_equal(labels[split].shape, (len(values[split]),))
    common = {"clocks": ("physical-clock",), "affine_em_iterations": args.em_iterations}
    if args.dataset == "measured":
        provenance = read_json(source / "metadata.json")
        if provenance["source_sha256"] != hashes:
            raise ValueError("Measured recordings differ from the original pilot")
        truth = load_array(source / "assignments.npz")
        reference = {split: truth[f"known_{split}"] for split in SPLITS}
        noise = np.asarray(provenance["noise_sd_standardized"])
        result = evaluate_arm(out, recordings, labels, reference, values, coordinates, observed["time"],
                              visible, np.diag(noise**2), seed, **common)
    else:
        states = load_array(source / "truth.npz")
        reference = {split: states[f"{split}_observed_label"] for split in SPLITS}
        noise = observed["noise_sd"] / coordinates.scale
        result = reconstruct(out, observed["times"], values, labels, states, reference, visible, coordinates,
                             noise, seed, include_weak=True, **common)
    if result["status"] != "ok":
        raise RuntimeError(f"Comparison did not complete for {args.dataset} {args.tracker} seed {seed}: {result}")
    previous = read_json(assignment / "metrics.json")["arms"][args.tracker]["reconstruction"]
    check_replay(result, previous, args.dataset)
    write_json(out / "metrics.json", result)
    write_json(out / "metadata.json", {**repository_metadata(), "dataset": args.dataset, "seed": seed,
               "tracker": args.tracker, "affine_em_iterations": args.em_iterations,
               "scored_blackout_ticks": int((~visible).sum()), "elapsed_seconds": perf_counter() - started})
    print(f"{args.dataset} {args.tracker} seed {seed} completed in {perf_counter() - started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--recordings", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tracker", choices=TRACKERS, default="affine_particle")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--em-iterations", type=int, default=50)
    args = parser.parse_args()
    if args.em_iterations < 1:
        parser.error("--em-iterations must be positive")
    measured = args.dataset == "measured"
    if measured and args.recordings is None:
        parser.error("The measured comparison requires --recordings")
    recordings, hashes = load_recordings(args.recordings) if measured else (None, None)
    defaults = (11, 37, 71) if measured else (11, 23, 37, 53, 71)
    with threadpool_limits(limits=1):
        for seed in args.seeds or defaults:
            run_case(args, seed, recordings, hashes)


if __name__ == "__main__":
    main()
