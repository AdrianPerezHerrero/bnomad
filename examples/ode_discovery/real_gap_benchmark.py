"""Compare cross-channel affine smoothing on measured pendulum and laser records."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha1
from itertools import product
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from expanded_benchmark_data import Trial
from gap_length_benchmark import LEVELS, MEASURED_SEEDS, fixed_gaps, evaluate_condition
from run_full_benchmark import RESULTS, configure_imports


SETTINGS = ("pendulum_short_air", "pendulum_long_air", "pendulum_short_baffle", "santafe_laser")
PENDULUM_FILES = {"pendulum_short_air": "len1_cond1", "pendulum_long_air": "len4_cond1",
                  "pendulum_short_baffle": "len1_cond3"}
PENDULUM_COMMIT = "cbf82673641ecd65e902ad5c38a048387649a2a0"
LASER_BLOB = "e1495a099a62d78da8be5c7223ecee8ecb7cd101"
N_TICKS = 481


def git_blob(path):
    contents = path.read_bytes()
    return sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest()


def load_recordings(setting, fold, source, air_source):
    if setting == "santafe_laser":
        path = source / "SF_Acont.dat"
        blob = git_blob(path)
        if blob != LASER_BLOB:
            raise ValueError(f"Unexpected Santa Fe input hash {blob}")
        intensity = np.fromstring(path.read_text(encoding="utf-8"), sep=",")
        if len(intensity) != 9093 or not np.isfinite(intensity).all():
            raise ValueError("Unexpected Santa Fe samples")
        # Use separated regimes of acquisition time, all from one physical run.
        # Each raw split has its own lag prefix and no raw samples cross splits.
        begins = 2700 * (fold - 1) + 500 * np.arange(3)
        windows = [intensity[a:a + N_TICKS + 2] for a in begins]
        states = tuple(np.column_stack((v[2:], v[1:-1], v[:-2])) for v in windows)
        source_info = {"recording": "Santa Fe A continuation", "test_block": fold,
                       "raw_split_offsets": begins.tolist(), "delay_samples": [0, 1, 2], "blob": blob,
                       "time_unit": "samples"}
        return Trial(states, 1., 8., source_info, delay=2)

    prefix = PENDULUM_FILES[setting]
    root = source if setting == "pendulum_short_baffle" else air_source
    attempts = ((2, 3, 1), (3, 1, 2), (1, 2, 3))[fold - 1]
    paths = [root / f"{prefix}_{index}.csv" for index in attempts]
    states = []
    for path in paths:
        data = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")[:N_TICKS * 2:2]
        if len(data) != N_TICKS or not np.allclose(np.diff(data["time"]), .02):
            raise ValueError(f"Unexpected pendulum clock in {path}")
        states.append(np.column_stack((data["angle"], data["angular_velocity"])))
    source_info = {"train_validation_test_attempts": attempts, "release": attempts[-1], "commit": PENDULUM_COMMIT,
                   "files": {path.name: git_blob(path) for path in paths}, "time_unit": "seconds"}
    return Trial(tuple(states), .02, 1., source_info)


def task(setting, fold, seed, source, air_source, out, vendor):
    configure_imports(vendor)
    from expanded_benchmark import estimate_noise
    from run import Coordinates, write_json

    target = out / setting / f"fold_{fold}" / f"seed_{seed}"
    if (target / "metrics.json").is_file():
        return target, "reused"
    with threadpool_limits(limits=1):
        trial = load_recordings(setting, fold, source, air_source)
        train, validation, test = trial.states
        counts = (24, 12, 6) if trial.delay else (12, 6, 3)
        length_grid = (1, 2, 3, 4) if trial.delay else (4, 8, 16, 24)
        train_masks = [fixed_gaps(len(train), count, seed, trial.delay) for count in counts]
        test_masks = [fixed_gaps(len(test), count, seed + 600, trial.delay) for count in counts]
        for masks in (train_masks, test_masks):
            if any((~mask).sum() != round(.3 * len(mask)) for mask in masks):
                raise ValueError("Missing fraction changed between conditions")
        common = np.logical_and.reduce(train_masks)
        coords = Coordinates.fit(train[common])
        prefix = min(40, len(train) // 9)
        sensor = estimate_noise(coords.encode(train[:prefix]), np.ones(prefix, dtype=bool))
        conditions = {}
        target.mkdir(parents=True, exist_ok=True)
        for level, members, visible, count in zip(LEVELS, train_masks, test_masks, counts):
            paths = {} if seed == 0 else None
            row = evaluate_condition(setting, trial, seed, members, visible, train, validation, test, sensor, coords,
                                     coupling_ablation=True, include_bnomad=False, paths=paths,
                                     temporal_lengths_ticks=length_grid)
            if paths is not None:
                np.savez_compressed(target / f"{level}_paths.npz", **paths)
            conditions[level] = {**row, "gaps": count, "mean_train_gap": row["train_missing"] * trial.dt / count}
        np.savez_compressed(target / "masks.npz", train_masks=train_masks, test_masks=test_masks,
                            training_scale=coords.scale, measurement_sd=sensor)
        write_json(target / "metrics.json", {"dataset": setting, "fold": fold, "seed": seed, "source": trial.source,
                   "step": trial.dt, "conditions": conditions})
    return target, "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", nargs="+", choices=SETTINGS, default=SETTINGS)
    parser.add_argument("--seeds", nargs="+", type=int, default=MEASURED_SEEDS)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--source", type=Path, default=RESULTS / "real_gap_study" / "source")
    parser.add_argument("--air-source", type=Path, default=RESULTS / "external_damped_pendulum" / "source")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "real_gap_study" / "cases")
    parser.add_argument("--vendor", type=Path, default=RESULTS / "expanded_benchmark" / "vendor")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(task, setting, fold, seed, args.source.resolve(), args.air_source.resolve(),
                            args.out_dir.resolve(), args.vendor.resolve())
                for setting, fold, seed in product(args.settings, range(1, 4), args.seeds)]
        for job in as_completed(jobs):
            path, status = job.result()
            print(f"{path}: {status}", flush=True)


if __name__ == "__main__":
    main()
