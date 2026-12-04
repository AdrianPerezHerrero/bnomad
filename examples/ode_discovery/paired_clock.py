"""Isolate clock and assignment effects using the same held-out oscillator gaps."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import expm
from scipy.special import logsumexp
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
import torch

from linear_pilots import filter_smooth, parallel_data
from physical_clock import final_parameters, fit_bnomad, fixed_decoder_config, generator
from plots import paired_clock_plot
from run import Coordinates, generator_error, load_array, repository_metadata, write_json


DT = 0.05
CLOCKS = ("physical-clock", "cluster-clock")
BLACKOUTS = ((90, 120), (210, 250), (360, 410))
BLOCKS = (15, 45)
TICKS = 450
PASSES = 6


def make_data(out, seed, noise, separation=1.0):
    times = np.arange(TICKS) * DT
    shift = 1.0 - separation
    train, train_states, train_labels, systems = parallel_data(
        times, seed, BLOCKS, initial=((-0.46 + shift, 0.22), (0.44 - shift, 0.15)),
        separation=separation,
    )
    test, test_states, test_labels, _ = parallel_data(
        times, seed + 10_000, BLOCKS, initial=((-0.72 + shift, -0.37), (1.35 - shift, 0.47)),
        separation=separation,
    )
    sd = train.std(axis=0) * noise
    noise_train, noise_test = np.random.SeedSequence([seed, 3]).spawn(2)
    train += np.random.default_rng(noise_train).normal(scale=sd, size=train.shape)
    test += np.random.default_rng(noise_test).normal(scale=sd, size=test.shape)
    visible = np.ones(len(times), dtype=bool)
    for start, end in BLACKOUTS:
        visible[start:end] = False
    np.savez_compressed(out / "observed.npz", train=train, test=test[visible],
                        time=times, test_visible=visible, noise_sd=sd)
    np.savez_compressed(out / "truth.npz", train_states=train_states, test_states=test_states,
                        train_labels=train_labels, test_labels=test_labels,
                        F=np.stack([F for F, _ in systems]), g=np.stack([g for _, g in systems]))


def conditional_fit(values, members, noise_sd, seed, clock):
    """Use BNOMAD's native weighted E/M pass with externally pinned hard assignments."""
    positions = np.flatnonzero(members)
    if len(positions) < 3:
        raise ValueError("A fixed-assignment fit needs at least three retained observations")
    keep = slice(positions[0], positions[-1] + 1)
    config = fixed_decoder_config(noise_sd, seed, 1, clock)
    emission = config.build_model().gpmodels[0][0]
    observations = torch.as_tensor(values[keep, :, None])
    grid = emission.direct_observation_grid[None].expand(len(observations), -1, -1)
    weights = torch.as_tensor(members[keep], dtype=torch.float64)
    with torch.no_grad():
        for step in range(PASSES):
            if step:
                emission.reinit_LDS(warm_start=True)
                emission.reinit_GP()
            emission.full_pass_weighted(grid, observations, weights)
            np.testing.assert_array_equal(emission.indexes, positions - positions[0])
    return final_parameters(emission)


def position_order(labels, values):
    ids = sorted(np.unique(labels), key=lambda label: values[labels == label, 0].mean())
    rank = {label: index for index, label in enumerate(ids)}
    return np.array([rank[label] for label in labels], dtype=int)


def predict_native_labels(training, assignments, test):
    """Decode a new record with Gaussian class densities learned from native labels."""
    logs = []
    for label in (0, 1):
        subset = training[assignments == label]
        difference = test - subset.mean(axis=0)
        covariance = np.cov(subset.T) + np.eye(training.shape[1]) * 1e-3
        distances = np.einsum("ij,ji->i", difference, np.linalg.solve(covariance, difference.T))
        logs.append(-0.5 * (distances + np.linalg.slogdet(covariance)[1]) + np.log(len(subset) / len(training)))
    return np.argmax(logs, axis=0)


def sticky_labels(emissions, ticks, prior, *, causal):
    """Decode a two-state Markov model on observed ticks, marginalizing gaps."""
    switch = 1 / np.mean(BLOCKS)
    transition = np.array([[1 - switch, switch], [switch, 1 - switch]])
    scores = np.log(prior) + emissions[0]
    labels = np.empty(len(ticks), dtype=int)
    parents = np.empty((len(ticks), len(prior)), dtype=int)
    labels[0] = np.argmax(scores)
    for i, elapsed in enumerate(np.diff(ticks), start=1):
        candidate = scores[:, None] + np.log(np.linalg.matrix_power(transition, int(elapsed)))
        parents[i] = np.argmax(candidate, axis=0)
        scores = emissions[i] + (logsumexp(candidate, axis=0) if causal else np.max(candidate, axis=0))
        scores -= scores.max()
        labels[i] = np.argmax(scores)
    if not causal:
        for i in range(len(ticks) - 1, 0, -1):
            labels[i - 1] = parents[i, labels[i]]
    return labels


def fit_position_mixture(train, seed):
    mixture = GaussianMixture(n_components=2, n_init=8, random_state=seed, reg_covar=1e-4)
    mixture.fit(train[:, :1])
    order = np.argsort(mixture.means_[:, 0])
    return mixture, order


def mixture_labels(train, test, test_ticks, seed):
    """Use a fixed-K position mixture, with and without a persistence prior."""
    mixture, order = fit_position_mixture(train, seed)
    weights = mixture.weights_[order]
    train_probs = mixture.predict_proba(train[:, :1])[:, order]
    test_probs = mixture.predict_proba(test[:, :1])[:, order]
    train_lik = np.log(np.maximum(train_probs, 1e-300)) - np.log(weights)
    test_lik = np.log(np.maximum(test_probs, 1e-300)) - np.log(weights)
    return {
        "position_mixture": (np.argmax(train_probs, axis=1), np.argmax(test_probs, axis=1)),
        "sticky_position_mixture": (
            sticky_labels(train_lik, np.arange(len(train)), weights, causal=False),
            sticky_labels(test_lik, test_ticks, weights, causal=True),
        ),
    }


def state_errors(prediction, truth, mask):
    residual = prediction[mask] - truth[mask]
    return {"rmse": float(np.sqrt(np.mean(residual**2))),
            "rmse_by_process": np.sqrt(np.mean(residual**2, axis=(0, 2))).tolist(),
            "rmse_by_blackout": [float(np.sqrt(np.mean((prediction[start:end] - truth[start:end])**2)))
                                 for start, end in BLACKOUTS]}


def physical_step_parameters(parameters, spacing):
    if np.isclose(spacing, DT, rtol=0, atol=1e-12):
        return parameters
    A, b, Q = parameters
    F, g, diagnostic = generator(A, b, spacing)
    if not diagnostic["valid"]:
        raise ValueError("The retained-index transition has no admissible real principal generator")
    continuous = np.zeros((len(b) + 1, len(b) + 1))
    continuous[:-1, :-1], continuous[:-1, -1] = F, g
    discrete = expm(continuous * DT)
    return discrete[:-1, :-1], discrete[:-1, -1], Q * DT / spacing


def fit_pair(out, name, observed, truth, coordinates, fitted, train_labels, test_labels, *, oracle_test=False):
    train, test = coordinates.encode(observed["train"]), coordinates.encode(observed["test"])
    visible, times = observed["test_visible"], observed["time"]
    noise_sd = np.maximum(observed["noise_sd"] / coordinates.scale, 0.001)
    test_truth = coordinates.encode(truth["test_states"])
    full_test = np.zeros((len(times), train.shape[1]))
    full_test[visible] = test
    results, arrays = {}, {}
    for clock in CLOCKS:
        means, filtered, estimates, uncertainty, ordinal = [], [], [], [], []
        for process in (0, 1):
            members = train_labels == process
            parameters = fitted[clock][process]
            indices = np.flatnonzero(members)
            spacing = DT if clock == "physical-clock" else float(np.diff(times[indices]).mean())
            F, g, diagnostics = generator_error(parameters, coordinates, spacing, truth["F"][process], truth["g"][process])
            diagnostics["transition_seconds"] = spacing
            estimates.append(diagnostics)
            if F is None:
                return {"status": f"invalid generator for {clock} process {process}", "partial": results}
            A, b, Q = parameters
            test_mask = np.zeros(len(times), dtype=bool)
            test_mask[visible] = test_labels == process
            measurement = np.diag(noise_sd**2)
            prior = train[members].mean(axis=0)
            covariance = np.eye(train.shape[1])
            if clock == "cluster-clock":
                # The native ordinal smoother can be interpolated between its retained states.
                retained = np.flatnonzero(test_mask)
                _, _, _, _, event_means, _, _ = filter_smooth(full_test[test_mask], np.ones(len(retained), dtype=bool),
                                                              A, b, Q, measurement, prior, covariance)
                ordinal.append(np.column_stack([np.interp(times, times[retained], y) for y in event_means.T]))
                # Physical-time evaluation uses a fractional augmented map with
                # the training mean inter-arrival duration and linear Q scaling.
                A, b, Q = physical_step_parameters(parameters, spacing)
            causal, _, _, _, smoothed, posterior_cov, _ = filter_smooth(full_test, test_mask, A, b, Q,
                                                                         measurement, prior, covariance)
            means.append(smoothed)
            filtered.append(causal)
            uncertainty.append(posterior_cov)
        means, filtered = np.stack(means, axis=1), np.stack(filtered, axis=1)
        results[clock] = {"smooth": state_errors(means, test_truth, ~visible),
                          "filter": state_errors(filtered, test_truth, ~visible),
                          "average_f_error": float(np.mean([p["relative_f_error"] for p in estimates])),
                          "average_g_error": float(np.mean([p["scaled_g_error"] for p in estimates])),
                          "generators": estimates}
        if ordinal:
            ordinal_values = np.stack(ordinal, axis=1)
            results[clock]["ordinal_interpolation"] = state_errors(ordinal_values, test_truth, ~visible)
            arrays["cluster_ordinal_interpolation"] = coordinates.decode(ordinal_values)
        arrays.update({clock + "_smooth": coordinates.decode(means), clock + "_filtered": coordinates.decode(filtered),
                       clock + "_smoothed_cov": coordinates.covariance(np.stack(uncertainty, axis=1))})
    np.savez_compressed(out / (name + "_predictions.npz"), time=times, blackout=~visible,
                        train_assignment=train_labels, retained_test_assignment=test_labels, **arrays)
    relative = lambda physical, cluster: float(1 - physical / cluster)
    p, c = (results[key] for key in CLOCKS)
    return {"status": "ok", "known_test_assignments": oracle_test,
            "train_ari": float(adjusted_rand_score(truth["train_labels"], train_labels)),
            "test_retained_ari": float(adjusted_rand_score(truth["test_labels"][visible], test_labels)),
            "clocks": results,
            "smooth_gain": relative(p["smooth"]["rmse"], c["smooth"]["rmse"]),
            "smooth_gain_vs_ordinal_interpolation": relative(p["smooth"]["rmse"], c["ordinal_interpolation"]["rmse"]),
            "filter_gain": relative(p["filter"]["rmse"], c["filter"]["rmse"]),
            "generator_gain": relative(p["average_f_error"], c["average_f_error"])}


def run_case(out, seed, noise, phase):
    start = perf_counter()
    if phase in ("compare", "stress"):
        out.mkdir(parents=True, exist_ok=False)
        make_data(out, seed, noise, separation=0.45 if phase == "stress" else 1.0)
    observed = load_array(out / "observed.npz")
    truth = load_array(out / "truth.npz")
    coords = Coordinates.fit(observed["train"])
    train, test = coords.encode(observed["train"]), coords.encode(observed["test"])
    noise_sd = np.maximum(observed["noise_sd"] / coords.scale, 0.001)
    test_known = truth["test_labels"][observed["test_visible"]]
    fitted_assignments = {}

    def score(name, train_labels, test_labels, *, known=False):
        for label in (0, 1):
            if np.sum(train_labels == label) < 3 or not np.any(test_labels == label):
                return {"status": f"insufficient assignments for process {label}"}
        key = train_labels.astype(np.uint8).tobytes()
        if key not in fitted_assignments:
            fitted_assignments[key] = {
                clock: [conditional_fit(train, train_labels == label, noise_sd, seed, clock) for label in (0, 1)]
                for clock in CLOCKS
            }
        return fit_pair(out, name, observed, truth, coords, fitted_assignments[key], train_labels,
                        test_labels, oracle_test=known)

    if phase == "compare":
        results = {"oracle": score("oracle", truth["train_labels"], test_known, known=True)}
        for clock in CLOCKS:
            adaptive = fit_bnomad(train, noise_sd, seed, cap=2, clock=clock)
            raw_labels = adaptive.labels_
            np.save(out / (clock + "_native_labels.npy"), raw_labels)
            name = "native_" + clock
            counts = np.unique(raw_labels, return_counts=True)[1]
            if len(counts) != 2 or np.min(counts) < 3:
                results[name] = {"status": "two occupied components required", "counts": counts.tolist(),
                                 "train_ari": float(adjusted_rand_score(truth["train_labels"], raw_labels))}
                continue
            assignments = position_order(raw_labels, train)
            results[name + "_known_test"] = score(name + "_known_test", assignments, test_known, known=True)
            inferred = predict_native_labels(train, assignments, test)
            results[name] = score(name, assignments, inferred)
            results[name]["counts"] = np.bincount(assignments).tolist()
        write_json(out / "comparison.json", results)
    else:
        if phase == "improve" and (not (out / "comparison.json").exists() or (out / "improvement.json").exists()):
            raise ValueError("Improvement requires a completed comparison and fresh output")
        labels = mixture_labels(train, test, np.flatnonzero(observed["test_visible"]), seed)
        results = {name: score(name, assignments, inferred) for name, (assignments, inferred) in labels.items()}
        if phase == "stress":
            results["oracle"] = score("oracle", truth["train_labels"], test_known, known=True)
        write_json(out / ("improvement.json" if phase == "improve" else "stress.json"), results)
    write_json(out / (phase + "_metadata.json"), {**repository_metadata(), "seed": seed, "noise": noise,
               "dt": DT, "ticks": TICKS, "batch_passes": PASSES, "selector_blocks": BLOCKS,
               "test_blackouts": BLACKOUTS, "equilibrium_half_distance": 0.45 if phase == "stress" else 1.0,
               "elapsed_seconds": perf_counter() - start})
    print(f"{phase} seed={seed}, noise={noise:g}: " + ", ".join(f"{k} {v['status']}" for k, v in results.items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=(11, 23, 37, 53, 71))
    parser.add_argument("--noise", type=float, choices=(0.0, 0.05), default=0.05)
    parser.add_argument("--phase", choices=("compare", "improve", "stress", "plot"), default="compare")
    args = parser.parse_args()
    if args.phase == "plot":
        groups = {"Known assignments": [], "Native physical-clock assignments": [], "Position mixture assignments": []}
        for seed in args.seeds:
            out = args.out_dir / f"seed_{seed}_noise_{args.noise:g}"
            comparison = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
            improvement = json.loads((out / "improvement.json").read_text(encoding="utf-8"))
            groups["Known assignments"].append(comparison["oracle"])
            groups["Native physical-clock assignments"].append(comparison["native_physical-clock"])
            groups["Position mixture assignments"].append(improvement["position_mixture"])
        plot = args.out_dir / "paired_clock.png"
        if plot.exists():
            parser.error(f"Plot already exists at {plot}")
        paired_clock_plot(plot, args.seeds, groups)
        return
    with threadpool_limits(limits=1):
        for seed in args.seeds:
            run_case(args.out_dir / f"seed_{seed}_noise_{args.noise:g}", seed, args.noise, args.phase)


if __name__ == "__main__":
    main()
