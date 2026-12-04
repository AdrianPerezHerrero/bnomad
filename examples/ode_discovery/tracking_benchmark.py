"""Compare independent source inference and ODE readouts on the saved masked trials."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from dynamics_assignment import beam_assign, continuity_blocks, learn_motions
from gp_reconstruction import rollout
from measured_pendulum import HORIZON as REAL_HORIZON, evaluate_arm, load_recordings
from overlap_vdp import HORIZON as VDP_HORIZON, reconstruct, scores
from paired_clock import BLOCKS
from particle_assignment import AffineTrack, fit_particle_tracker
from run import Coordinates, load_array, nrmse, repository_metadata, write_json


DATASETS = ("measured", "van_der_pol")
SPLITS = ("train", "validation", "test")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def decode_beam(values, ticks, dt, noise_sd, initialization):
    tracks = learn_motions(values["train"], initialization, dt)
    predicted = {split: beam_assign(values[split], ticks[split], dt, tracks, noise_sd) for split in SPLITS}
    return tracks, {split: r[0] for split, r in predicted.items()}, {split: r[1] for split, r in predicted.items()}


def label_scores(offline, causal, truth):
    metrics, order = scores(offline, truth)
    for split, labels in causal.items():
        metrics[split]["causal_ari"] = float(adjusted_rand_score(truth[split], labels))
        metrics[split]["causal_accuracy_training_alignment"] = float(np.mean(truth[split] == order[labels]))
    return metrics, order


def learned_motion_rollout(track, values, times):
    if not isinstance(track, AffineTrack):
        return rollout(lambda x: np.atleast_2d(track.velocity_and_jacobian(x)[0]), values[0], times)
    path = np.empty_like(values)
    path[0] = values[0]
    for i in range(1, len(path)):
        path[i] = track.A @ path[i - 1] + track.b
        if not np.isfinite(path[i]).all() or np.max(np.abs(path[i])) > 100:
            path[i:] = np.nan
            break
    return path


def tracker_rollout(tracks, order, coordinates, reference, times, *, standardized):
    out = {}
    for k, process in enumerate(order):
        physical = reference[:, process]
        values = coordinates.encode(physical)
        prediction = learned_motion_rollout(tracks[k], values, times)
        if standardized:
            out[int(process)] = nrmse(prediction, values)
        else:
            out[int(process)] = nrmse(coordinates.decode(prediction), physical)
    return out


def run_trial(out, source, dataset, seed, particles, recordings, source_hashes):
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    trial = source / f"seed_{seed}"
    observed = load_array(trial / "observed.npz")
    coords = Coordinates.fit(observed["train"])
    values = {split: coords.encode(observed[split]) for split in SPLITS}
    visible = observed["visible_test"]
    if dataset == "van_der_pol":
        times = observed["times"]
        noise_sd = observed["noise_sd"] / coords.scale
        horizon = VDP_HORIZON
    else:
        times = observed["time"]
        provenance = read_json(trial / "metadata.json")
        if provenance["source_sha256"] != source_hashes:
            raise ValueError("Measured reference files differ from the archived pilot inputs")
        noise_sd = np.asarray(provenance["noise_sd_standardized"])
        horizon = REAL_HORIZON
    dt = float(times[1] - times[0])
    ticks = {split: np.flatnonzero(visible) if split == "test" else np.arange(len(times)) for split in SPLITS}
    initialization = continuity_blocks(values["train"], noise_sd, BLOCKS)
    variants = {}
    tracks, offline, causal = decode_beam(values, ticks, dt, noise_sd, initialization)
    variants["cubic_beam"] = (tracks, offline, causal, {})
    failures = {}
    for model in ("affine", "cubic"):
        name = f"{model}_particle"
        try:
            models, decoded, fit = fit_particle_tracker(values, ticks, dt, noise_sd, initialization, model, seed,
                                                        particles=particles)
        except (ValueError, np.linalg.LinAlgError) as error:
            failures[name] = {"status": "failed", "reason": str(error)}
            continue
        fit["filter"] = {
            split: {"log_density": r.average_log_density, "resampling_fraction": r.resampling_fraction,
                    "first_tick_ancestry_fraction": r.final_ancestry_fraction}
            for split, r in decoded.items()
        }
        variants[name] = (models, {split: r.offline for split, r in decoded.items()},
                          {split: r.causal for split, r in decoded.items()}, fit)

    # Reference labels and withheld states are opened only after fitting and decoding.
    if dataset == "van_der_pol":
        records = load_array(trial / "truth.npz")
        reference = {split: records[split + "_observed_label"] for split in SPLITS}
        archive = load_array(trial / "inferred_labels.npz")
        original = {split: archive["separate_motion_" + split] for split in SPLITS}
        original_readout = read_json(trial / "reconstruction.json")["inferred"]
    else:
        records = recordings
        archive = load_array(trial / "assignments.npz")
        reference = {split: archive["known_" + split] for split in SPLITS}
        original = {split: archive["inferred_" + split] for split in SPLITS}
        original_readout = read_json(trial / "metrics.json")["reconstruction"]["inferred"]
    for split in SPLITS:
        np.testing.assert_array_equal(variants["cubic_beam"][1][split], original[split])

    results = {"dataset": dataset, "seed": seed, "arms": failures}
    for name, (models, offline, causal, training) in variants.items():
        assessment, order = label_scores(offline, causal, reference)
        np.savez_compressed(out / (name + "_assignments.npz"), **offline,
                            **{f"causal_{split}": values for split, values in causal.items()})
        short = times <= horizon
        motion = tracker_rollout(models, order, coords, records["test"][short], times[short],
                                 standardized=(dataset == "measured"))
        if name == "cubic_beam":
            readout = original_readout
        else:
            try:
                if dataset == "van_der_pol":
                    readout = reconstruct(out / name, times, values, offline, records, reference,
                                          visible, coords, noise_sd, seed, clocks=("physical-clock",))
                else:
                    readout = evaluate_arm(out / name, records, offline, reference, values, coords,
                                           times, visible, np.diag(noise_sd**2), seed, clocks=("physical-clock",))
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                readout = {"status": "failed", "reason": str(error)}
        results["arms"][name] = {"status": "ok", "assignment": assessment, "native_rollout_nrmse": motion,
                                 "training": training, "reconstruction": readout}
    write_json(out / "metrics.json", results)
    write_json(out / "metadata.json", {**repository_metadata(), "dataset": dataset, "seed": seed,
               "source_trial": str(trial), "particles": particles, "source_count": 2, "dwell_range_ticks": BLOCKS,
               "dt": dt, "scored_blackout_ticks": int((~visible).sum()), "rollout_seconds": horizon,
               "elapsed_seconds": perf_counter() - start})
    print(f"{dataset} seed {seed}: " + ", ".join(
        f"{name} ARI={v['assignment']['test']['ari']:.3f}" if v["status"] == "ok" else f"{name} failed"
        for name, v in results["arms"].items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--recordings", type=Path, help="Directory containing the six pinned measured CSVs")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--particles", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.dataset == "measured" and args.recordings is None:
        parser.error("The measured benchmark requires --recordings")
    recordings, hashes = load_recordings(args.recordings) if args.dataset == "measured" else (None, None)
    defaults = (11, 37, 71) if args.dataset == "measured" else (11, 23, 37, 53, 71)
    with threadpool_limits(limits=1):
        for seed in args.seeds or defaults:
            run_trial(args.out_dir / f"seed_{seed}", args.source, args.dataset, seed, args.particles, recordings, hashes)


if __name__ == "__main__":
    main()
