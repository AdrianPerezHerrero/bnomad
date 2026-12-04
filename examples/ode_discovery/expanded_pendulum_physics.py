"""Fit the mounted double-pendulum equations to the same observed training runs."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from threadpoolctl import threadpool_limits

from expanded_benchmark import masks, runs, score_rollout
from expanded_benchmark_data import load_trial
from gp_reconstruction import validation_score
from run import Coordinates, write_json


class MountedPendulum:
    def __init__(self, parameters, coordinates):
        self.parameters, self.coordinates = parameters, coordinates

    @staticmethod
    def acceleration(states, parameters):
        inertia, coupling_ratio, gravity1, gravity2, friction1, friction2 = parameters
        coupling = coupling_ratio * np.sqrt(inertia)
        q1, q2, w1, w2 = states.T
        off_diagonal = coupling * np.cos(q1 - q2)
        cross = coupling * np.sin(q1 - q2)
        torque1 = -gravity1 * np.sin(q1) - friction1 * w1 - friction2 * (w1 - w2) - cross * w2**2
        torque2 = -gravity2 * np.sin(q2) + friction2 * (w1 - w2) + cross * w1**2
        determinant = inertia - off_diagonal**2
        return np.column_stack((inertia * torque1 - off_diagonal * torque2,
                                torque2 - off_diagonal * torque1)) / determinant[:, None]

    def predict(self, encoded):
        states = self.coordinates.decode(np.atleast_2d(encoded))
        rhs = np.column_stack((states[:, 2:], self.acceleration(states, self.parameters)))
        return rhs / self.coordinates.scale


def fit_physics(train, members, validation, t, coordinates):
    best = None
    for window in (5, 9, 13):
        blocks = [train[block] for block in runs(members) if block.stop - block.start >= window + 2]
        interior = slice(window // 2, -(window // 2))
        dt = t[1] - t[0]
        states = np.concatenate([savgol_filter(block, window, 3, axis=0)[interior] for block in blocks])
        desired = np.concatenate([savgol_filter(block[:, 2:], window, 3, deriv=1, delta=dt, axis=0)[interior]
                                  for block in blocks])
        scale = np.maximum(np.std(desired, axis=0), 1e-6)
        fit = least_squares(lambda p: ((MountedPendulum.acceleration(states, p) - desired) / scale).ravel(),
                            [.4, .5, 25., 12., .08, .04],
                            bounds=([.03, .001, 0., 0., 0., 0.], [5., .95, 200., 200., 25., 25.]),
                            loss="soft_l1", f_scale=.5)
        model = MountedPendulum(fit.x, coordinates)
        score = validation_score(model.predict, coordinates.encode(validation[:len(t)]), t)
        if np.isfinite(score) and (best is None or score < best[0]):
            best = score, model, window
    if best is None:
        raise ValueError("All physical fits failed validation")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for repeat, seed in enumerate((11, 37, 71), start=1):
            trial = load_trial("double_pendulum", repeat, args.source)
            train, validation, test = trial.states
            members, _ = masks(len(train), seed, trial.delay)
            coords = Coordinates.fit(train[members])
            t = trial.dt * np.arange(round(trial.horizon / trial.dt) + 1)
            loss, model, window = fit_physics(train, members, validation, t, coords)
            starts = np.linspace(0, len(test) - len(t), 3, dtype=int)
            paths, scores = score_rollout(model, coords.encode(test), t, starts)
            ok = all(x is not None for x in scores)
            out = args.out_dir / "double_pendulum" / f"repeat_{repeat}"
            out.mkdir(parents=True, exist_ok=False)
            np.savez_compressed(out / "test_paths.npz", test_starts=starts, horizon=t, physics=paths)
            write_json(out / "metrics.json", {"dataset": "double_pendulum", "repeat": repeat, "source": trial.source,
                       "methods": {"physics": {"status": "ok" if ok else "rollout_failed",
                       "rollout_nrmse": float(np.mean(scores)) if ok else None, "rollout_window_nrmse": scores,
                       "validation_mse": loss, "window_ticks": window, "parameters": model.parameters.tolist()}}})
            print(f"Mounted pendulum repeat {repeat}: {scores}", flush=True)


if __name__ == "__main__":
    main()
