"""Generate the damped-pendulum benchmark for BNOMAD vector-field reconstruction."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


DT = 0.05
DAMPING = 0.1
SUPPORT_RADIUS = 0.25
TICKS = {"smoke": 300, "core": 600}
INITIAL_STATES = {
    "train": (2.4, 0.0),
    "validation": (1.45, -0.45),
    "test_1": (1.8, 0.35),
    "test_2": (-1.25, 0.75),
    "test_3": (-2.4, 0.0),
}


def vector_field(states):
    """Return instantaneous derivatives with the same shape as the states (..., 2)."""
    theta, omega = np.moveaxis(states, -1, 0)
    return np.stack((omega, -np.sin(theta) - DAMPING * omega), axis=-1)


def jacobian(states):
    """Return the analytical Jacobian with shape (..., 2, 2)."""
    matrices = np.empty((*states.shape[:-1], 2, 2))
    matrices[..., 0, :] = (0.0, 1.0)
    matrices[..., 1, 0] = -np.cos(states[..., 0])
    matrices[..., 1, 1] = -DAMPING
    return matrices


def solve(initial_state, times):
    result = solve_ivp(
        lambda _, state: vector_field(state),
        (times[0], times[-1]),
        initial_state,
        t_eval=times,
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.y.T.copy()


def oracle_diagnostics(trajectories):
    """Compare clean-state affine and GP fits to check nonlinear headroom."""
    train = trajectories["train"]
    mean, scale = train.mean(axis=0), train.std(axis=0)
    standardized_train = (train - mean) / scale
    tree = cKDTree(standardized_train)
    indices = np.linspace(0, len(train) - 1, 150, dtype=int)
    centres = standardized_train[indices]
    targets = vector_field(train[indices])
    design = np.column_stack((centres, np.ones(len(centres))))
    affine = np.linalg.lstsq(design, targets, rcond=None)[0]
    kernel = np.exp(-0.5 * cdist(centres, centres, "sqeuclidean"))
    kernel.flat[:: len(centres) + 1] += 1e-6
    coefficients = cho_solve(cho_factor(kernel, lower=True), targets)

    diagnostics = {}
    for split, states in trajectories.items():
        if split == "train":
            continue
        points = (states - mean) / scale
        in_support = tree.query(points)[0] <= SUPPORT_RADIUS
        truth = vector_field(states)
        predictions = {
            "affine": np.column_stack((points, np.ones(len(points)))) @ affine,
            "rbf_gp": np.exp(-0.5 * cdist(points, centres, "sqeuclidean")) @ coefficients,
        }
        scores = {}
        for region, mask in (("in_support", in_support), ("out_of_support", ~in_support)):
            denominator = np.linalg.norm(truth[mask])
            scores[region] = {
                name: float(np.linalg.norm((values - truth)[mask]) / denominator)
                if denominator > 0 else None
                for name, values in predictions.items()
            }
        diagnostics[split] = {"support_fraction": float(in_support.mean()), "drift_nrmse": scores}
    return diagnostics


def write_dataset(output, profile, seed, noise_fraction, oracle_check):
    output.mkdir(parents=True, exist_ok=False)
    times = DT * np.arange(TICKS[profile], dtype=np.float64)
    trajectories = {split: solve(state, times) for split, state in INITIAL_STATES.items()}
    noise_sd = noise_fraction * trajectories["train"].std(axis=0)
    generators = np.random.SeedSequence(seed).spawn(len(trajectories))

    for (split, states), noise_seed in zip(trajectories.items(), generators, strict=True):
        directory = output / split
        directory.mkdir()
        noise = np.random.default_rng(noise_seed).normal(scale=noise_sd, size=states.shape)
        np.savez_compressed(
            directory / "observed.npz",
            time=times,
            observations=(states + noise)[..., None],
            observed_mask=np.ones(len(times), dtype=bool),
        )
        np.savez_compressed(
            directory / "truth.npz",
            time=times,
            states=states,
            drift=vector_field(states),
            jacobian=jacobian(states),
            interval_derivative=np.diff(states, axis=0) / DT,
        )

    recipe = {
        "system": "damped_nonlinear_pendulum",
        "profile": profile,
        "seed": seed,
        "dt": DT,
        "ticks": len(times),
        "noise_fraction": noise_fraction,
        "noise_sd": noise_sd.tolist(),
    }
    (output / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    truth_metadata = {"damping": DAMPING, "initial_states": INITIAL_STATES}
    (output / "truth.json").write_text(json.dumps(truth_metadata, indent=2) + "\n", encoding="utf-8")
    if oracle_check:
        diagnostic = oracle_diagnostics(trajectories)
        (output / "oracle_diagnostics.json").write_text(
            json.dumps(diagnostic, indent=2) + "\n", encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=TICKS, default="smoke")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--noise-fraction", type=float, choices=(0.0, 0.02, 0.05, 0.10), default=0.05)
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for the dataset")
    parser.add_argument("--oracle-check", action="store_true", help="Run clean-state diagnostic fits")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.out_dir.exists():
        parser.error(f"output directory already exists: {args.out_dir}")
    write_dataset(args.out_dir, args.profile, args.seed, args.noise_fraction, args.oracle_check)


if __name__ == "__main__":
    main()
