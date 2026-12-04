"""Aggregate paired library comparisons and physical dissipation measurements."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from gap_length_benchmark import LEVELS
from pendulum_energy_study import AMPLITUDE_BAND
from run_full_benchmark import RESULTS
from summarize_gap_length_study import compare, load, quartiles


PAIRS = (("affine_gp", "direct_gp"), ("affine_gp", "brownian_gp"),
         ("affine_gp", "affine_cubic_sindy"), ("affine_gp", "affine_cubic_weak"),
         ("direct_gp", "direct_cubic_weak"), ("affine_informed_weak", "affine_gp"),
         ("affine_informed_weak", "affine_cubic_weak"), ("direct_informed_weak", "direct_cubic_weak"),
         ("affine_informed_weak", "direct_informed_weak"))
METRICS = ("rollout_nrmse", "field_nrmse", "near_field_nrmse", "far_field_nrmse")


def synthetic_results(paths):
    bundles = defaultdict(list)
    for path in paths:
        bundle = load(path)
        with np.load(path.with_name("masks.npz")) as archive:
            masks = archive["train_masks"]
        if masks.shape != (3, 2, 481) or not np.all((~masks).sum(axis=-1) == 144):
            raise ValueError(f"Unexpected gap masks for {path}")
        bundles[bundle["system"]].append(bundle)

    output = []
    for system, cases in bundles.items():
        levels = {}
        for level in LEVELS:
            rows = [case["conditions"][level] for case in cases]
            values = {key: {metric: [row["methods"][key].get(metric) for row in rows] for metric in METRICS}
                      for key in rows[0]["methods"]}
            levels[level] = {
                "methods": {key: {name: quartiles(scores) for name, scores in method.items()}
                            for key, method in values.items()},
                "paired": {f"{a} vs {b}": {metric: compare(values[a][metric], values[b][metric], False)
                                           for metric in METRICS} for a, b in PAIRS},
                "training_gap_rmse": {key: quartiles([r["training_gap_rmse"][key] for r in rows])
                                      for key in ("brownian", "affine")},
                "near_fraction": quartiles([r["near_fraction"] for r in rows]),
            }
        output.append({"system": system, "seeds": [row["seed"] for row in cases],
                       "dt": cases[0]["dt"], "horizon": cases[0]["rollout_horizon"],
                       "conditions": levels,
                       "capacity_field_nrmse": {key: quartiles([row["capacity_field_nrmse"][key] for row in cases])
                                                for key in ("cubic", "informed")}})
    return output


def energy_results(paths):
    groups = defaultdict(list)
    for path in paths:
        row = load(path)
        with np.load(path.with_name("mask.npz")) as archive:
            mask = archive["mask"]
        if mask.shape != (1200,) or (~mask).sum() != 360:
            raise ValueError(f"Unexpected pendulum mask for {path}")
        groups[row["setting"], row["test_release"]].append(row)
    results = []
    paired = defaultdict(lambda: ([], []))
    for (setting, release), rows in groups.items():
        first = rows[0]
        for row in rows:
            np.testing.assert_array_equal(row["observed_cycles"], first["observed_cycles"])
        methods = {}
        for method in first["methods"]:
            all_rows = [row["methods"][method] or {} for row in rows]
            methods[method] = {key: quartiles([r.get(key) for r in all_rows])
                               for key in ("median_absolute_error", "band_absolute_error",
                                           "band_predicted_loss", "cycles_completed", "target_cycles_completed")}
            remaining = [r["coefficients"] for r in all_rows if "coefficients" in r]
            if remaining:
                methods[method]["median_coefficients"] = np.median(remaining, axis=0).tolist()
        for a, b in (("affine_gp", "direct_gp"), ("affine_gp", "brownian_gp"),
                     ("raw_quadratic", "raw_linear"), ("affine_quadratic", "affine_linear"),
                     ("affine_quadratic", "affine_gp")):
            first_series, second_series = paired[setting, a, b]
            for row in rows:
                first_series.append((row["methods"][a] or {}).get("median_absolute_error"))
                second_series.append((row["methods"][b] or {}).get("median_absolute_error"))
        results.append({"setting": setting, "test_release": release, "seeds": [r["seed"] for r in rows],
                        "band_cycles": first["band_cycles"], "cycles": len(first["observed_cycles"]),
                        "observed_cycles": first["observed_cycles"], "band_observed_loss": first["band_observed_loss"],
                        "training_amplitude_range": first["training_amplitude_range"], "methods": methods})
    return {"releases": results,
            "paired_across_masks_by_setting": {f"{setting}: {a} vs {b}": compare(first, second, False)
                                               for (setting, a, b), (first, second) in paired.items()}}


def plot_synthetic(plt, rows, out):
    names = {"chua": "Chua circuit", "double_pendulum": "Double pendulum"}
    styles = (("direct_gp", "Direct GP", "#717475"), ("brownian_gp", "Brownian + GP", "#b05527"),
              ("affine_gp", "Affine RTS + GP", "#156689"), ("affine_cubic_sindy", "Affine RTS + cubic SINDy", "#76549c"),
              ("affine_cubic_weak", "Affine RTS + cubic weak SINDy", "#9b7223"),
              ("affine_informed_weak", "Affine RTS + informed weak SINDy", "#238478"))
    fig, axs = plt.subplots(len(rows), 2, figsize=(10.5, 6.6), squeeze=False)
    for i, row in enumerate(rows):
        for j, metric in enumerate(("field_nrmse", "rollout_nrmse")):
            ax = axs[i, j]
            for key, label, color in styles:
                parts = [row["conditions"][level]["methods"][key][metric] for level in LEVELS]
                q = 100 * np.asarray([p["q25_median_q75"] or [np.nan] * 3 for p in parts])
                ax.plot(range(3), q[:, 1], "-o", lw=1.3, markersize=4, color=color, label=label)
                ax.fill_between(range(3), q[:, 0], q[:, 2], color=color, alpha=.08, linewidth=0)
                for k, p in enumerate(parts):
                    if p["available"] < p["total"] and np.isfinite(q[k, 1]):
                        ax.plot(k, q[k, 1], "o", color=color, markerfacecolor="white", markersize=4)
            ax.set_xticks(range(3), [f"{n * row['dt']:.2f}" for n in (12, 24, 48)])
            ax.set_title(f"{names[row['system']]} · {'Field' if j == 0 else 'Rollout'} NRMSE (%)", fontsize=11)
            if i == len(rows) - 1:
                ax.set_xlabel("Gap duration (model time units)")
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, loc="upper center", frameon=False, fontsize=8)
    fig.text(.5, .018, "Bands show the middle 50% of seeds. Hollow points indicate incomplete coverage.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .043, 1, .88))
    fig.savefig(out / "synthetic_library_comparison.png", dpi=175)
    plt.close(fig)


def plot_energy(plt, rows, out):
    from matplotlib.lines import Line2D

    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.2))
    colors = {"air": "#176388", "baffle": "#bb5638"}
    for setting in colors:
        matching = [r for r in rows if r["setting"] == setting]
        for i, r in enumerate(matching):
            cycles = np.asarray(r["observed_cycles"])
            axs[0].scatter(np.abs(cycles[:, 2]), 100*cycles[:, 3], color=colors[setting], s=9, alpha=.34,
                           label=setting.capitalize() if i == 0 else None)
    axs[0].axvspan(*AMPLITUDE_BAND, alpha=.12, color="#718598")
    axs[0].set_xlabel("Starting turning angle |θ| (rad)")
    axs[0].set_ylabel("Energy lost per cycle (%)")
    axs[0].set_title("Directly measured turning points", fontsize=11)
    axs[0].legend(frameon=False, fontsize=8)

    measured = [r for r in rows if r["band_observed_loss"] is not None]
    styles = (("direct_gp", "Direct GP", "v"), ("affine_gp", "Affine RTS + GP", "s"),
              ("affine_linear", "Affine RTS + linear drag", "x"),
              ("affine_quadratic", "Affine RTS + linear/quadratic drag", "^"))
    for i, r in enumerate(measured):
        color = colors[r["setting"]]
        axs[1].scatter(i, 100*r["band_observed_loss"], color=color, s=35, marker="o")
        for j, (key, _, marker) in enumerate(styles):
            values = r["methods"][key]["band_predicted_loss"]["q25_median_q75"]
            if values:
                axs[1].scatter(i + (-.18 + j*.12), 100*values[1], color=color, s=35, marker=marker)
    labels = [f"{r['setting'].capitalize()} {r['test_release']}" for r in measured]
    axs[1].set_xticks(range(len(labels)), labels)
    axs[1].set_title("Held-out energy loss at 0.58–0.65 rad", fontsize=11)
    axs[1].set_ylabel("Energy lost per cycle (%)")
    handles = [Line2D([], [], marker=m, linestyle="none", color="#515151", label=name)
               for name, m in [("Measured", "o"), *((name, m) for _, name, m in styles)]]
    axs[1].legend(handles=handles, ncols=2, frameon=False, fontsize=7)
    for ax in axs:
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "pendulum_energy_loss.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "nonpolynomial_study")
    args = parser.parse_args()
    synthetic = sorted((args.out_dir / "synthetic").glob("*/*/metrics.json"))
    real = sorted((args.out_dir / "pendulum_energy").glob("*/*/*/metrics.json"))
    methods = {"bundles": {"synthetic": len(synthetic), "real": len(real)},
               "synthetic": synthetic_results(synthetic), "real": energy_results(real)}
    (args.out_dir / "summary.json").write_text(json.dumps(methods, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if synthetic:
        plot_synthetic(plt, methods["synthetic"], args.out_dir)
    if real:
        plot_energy(plt, methods["real"]["releases"], args.out_dir)
    print(methods["bundles"])


if __name__ == "__main__":
    main()
