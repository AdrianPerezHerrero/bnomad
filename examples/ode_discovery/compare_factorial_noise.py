"""Pair known- and estimated-noise runs and audit the fitted covariances."""

import argparse
import json
from pathlib import Path

import numpy as np

from coupling_factorial import CORRELATIONS, GAPS, INNOVATION_SD, METHODS, NOISE_EM_STEPS, SENSOR_SD
from run_full_benchmark import RESULTS
from summarize_coupling_factorial import ENDPOINTS, pairing, scores


def load_runs(path):
    rows = (json.loads(card.read_text(encoding="utf-8")) for card in sorted(path.glob("*/*/*.json")))
    return {(r["system"], r["coupling"], r["rho"], r["seed"], r["hidden_channel"]): r for r in rows}


def paired_conditions(known, estimated):
    if set(known) != set(estimated):
        raise ValueError(f"Different fitted cases. Missing estimated {set(known) - set(estimated)}")
    for key in known:
        old, new = known[key], estimated[key]
        if new["noise_source"] != "estimated":
            raise ValueError(f"Invalid noise source for {key}")
        np.testing.assert_array_equal(old["scale"], new["scale"])
        scale = np.asarray(new["scale"])
        for width in GAPS:
            baseline, result = old["conditions"][width], new["conditions"][width]
            for name in ("train_hidden", "test_hidden", "duration"):
                if baseline[name] != result[name]:
                    raise ValueError(f"Unmatched {name} for {key}, {width}")
            noise = result["noise_estimation"]
            Q, R = (np.array(noise[letter]) * np.outer(scale, scale) for letter in ("Q", "R"))
            np.testing.assert_array_equal(R, np.diag(np.diag(R)))
            if min(np.linalg.eigvalsh(Q).min(), np.diag(R).min()) <= 0:
                raise ValueError(f"Non-positive covariance for {key}, {width}")
            yield (key[0], key[1], key[2], width, baseline["methods"], result["methods"],
                   {"innovation_sd_ratio": np.sqrt(np.diag(Q)) / INNOVATION_SD,
                    "measurement_sd_ratio": np.sqrt(np.diag(R)) / SENSOR_SD,
                    "innovation_correlation": Q[0, 1] / np.sqrt(Q[0, 0] * Q[1, 1]),
                    "iterations": noise["noise_iterations"], "last_change": noise["last_relative_update"]})


def noise_summary(records):
    parameters = [row[6] for row in records]
    return {
        "conditions": len(parameters),
        "innovation_sd_ratio_quartiles": np.quantile(
            np.concatenate([r["innovation_sd_ratio"] for r in parameters]), [.25, .5, .75]).tolist(),
        "measurement_sd_ratio_quartiles": np.quantile(
            np.concatenate([r["measurement_sd_ratio"] for r in parameters]), [.25, .5, .75]).tolist(),
        "correlation_quartiles": {str(rho): np.quantile(
            [row[6]["innovation_correlation"] for row in records if row[2] == rho], [.25, .5, .75]).tolist()
            for rho in CORRELATIONS if any(row[2] == rho for row in records)},
        "at_iteration_cap": sum(r["iterations"] >= NOISE_EM_STEPS for r in parameters),
        "last_relative_update_quartiles": np.quantile([r["last_change"] for r in parameters], [.25, .5, .75]).tolist(),
    }


def outcome_summary(records):
    result = {}
    for method in METHODS:
        original, revised = (np.stack([scores(row[i][method]) for row in records]) for i in (4, 5))
        result[method] = {endpoint: pairing(a, b) for endpoint, a, b in zip(ENDPOINTS, revised.T, original.T)}
    return result


def draw(known, estimated, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    indexes = [{(r["family"], r["coupling"], r["rho"], r["width"]): r for r in run["cells"]}
               for run in (known, estimated)]
    charts = (
        ("rotational", 2., .7, "coupled_a_fullq", "Strong rotation\nFull vs diagonal transition"),
        ("random_walk", 0., .7, "correlated_q_at_identity", "Correlated random walk\nFull vs diagonal covariance"),
        ("random_walk", 0., .7, "affine_vs_identity_fullq", "Correlated random walk\nFull vs identity transition"),
    )
    styles = (("#4c6a85", "--"), ("#ac562e", "-"))
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.5), layout="constrained")
    for axis, (family, c, rho, contrast, title) in zip(axes, charts):
        for index, (color, line) in zip(indexes, styles):
            cards = [index[family, c, rho, width]["contrasts"][contrast]["gap_state"] for width in GAPS]
            points = [card["median_relative_gain_pct"] for card in cards]
            bands = np.array([card["bootstrap_95_pct_by_seed"] for card in cards]).T
            x = np.arange(len(points))
            axis.fill_between(x, *bands, color=color, alpha=.13, linewidth=0)
            axis.plot(x, points, color=color, linestyle=line, marker="o")
        axis.set(title=title, xticks=(0, 1, 2), xticklabels=("0.225", "0.90", "2.70"),
                 xlabel="Gap length / reference time")
        axis.axhline(0, color="#889097", lw=.85, zorder=-1)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Median paired gap RMSE gain (%)")
    handles = [Line2D([], [], color=color, ls=line, marker="o", label=name)
               for (color, line), name in zip(styles, ("Known Q and R", "Estimated Q and R"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("Do the gap-reconstruction effects survive noise estimation?", weight="bold")
    fig.savefig(output / "estimated_vs_known_noise.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "coupling_factorial")
    args = parser.parse_args()
    root = args.out_dir
    estimates = root / "estimated_noise"
    main_rows = list(paired_conditions(load_runs(root / "cases"), load_runs(estimates / "cases")))
    swaps = list(paired_conditions(load_runs(root / "target_swap/cases"),
                                   load_runs(estimates / "target_swap/cases")))
    data = {"noise": noise_summary(main_rows), "swap_noise": noise_summary(swaps), "main": outcome_summary(main_rows),
            "by_family": {family: noise_summary([r for r in main_rows if r[0] == family])
                          for family in sorted({r[0] for r in main_rows})}}
    data["cells"] = [
        {"family": family, "coupling": coupling, "rho": rho, "width": width, "outcomes": outcome_summary(group)}
        for family, coupling, rho in sorted({r[:3] for r in main_rows})
        for width in GAPS
        if (group := [r for r in main_rows if r[:4] == (family, coupling, rho, width)])
    ]
    (estimates / "matched_comparison.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                                      encoding="utf-8")
    original, fitted = (json.loads((folder / "summary.json").read_text(encoding="utf-8"))
                        for folder in (root, estimates))
    draw(original, fitted, estimates)


if __name__ == "__main__":
    main()
