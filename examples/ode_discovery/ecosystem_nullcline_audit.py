"""Audit the archived Isle Royale nullclines on supported census states."""

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import Delaunay, cKDTree
from threadpoolctl import threadpool_limits

from ecosystem_benchmark import CONDITIONS, affine_rts, load_counts
from ecosystem_full_field_comparison import DEST, PAPER_RESULTS, PUBLISHED, count_model, features, restore_full
from ecosystem_gp_mean_benchmark import OUT as MEAN_RESULTS, ROOT
from ecosystem_interaction_benchmark import RADIUS, restore_gp
from ecosystem_lag_benchmark import SOURCE
from run_full_benchmark import RESULTS, configure_imports
from summarize_gap_length_study import load


MODELS = {
    "affine/log/matern32/order1": "Affine RTS + GP, log growth",
    "affine/log/matern32/order2": "Affine RTS + GP, log + acceleration",
    "affine/count/matern32/order2": "Affine RTS + GP, counts + acceleration",
    "direct/log/matern32/order1": "Direct GP, log growth",
    "published_m4": "Published M4 equation",
}
SLICES = {"moose": (800, 900, 1000, 1100, 1200, 1400, 1600), "wolf": (12, 16, 20, 22, 25, 30, 35)}


def support_checker(census, scale):
    observed = np.log(census) / scale
    hull, tree = Delaunay(observed), cKDTree(observed)

    def support(counts):
        standardized = np.log(counts) / scale
        return (hull.find_simplex(standardized) >= 0) & (tree.query(standardized)[0] <= RADIUS)

    return support


def crossings(field, fixed, coordinate, support):
    # Hold the focal population fixed. Find changes in sign along the
    # other population, then check support on both sides of each zero.
    direction = 1 - coordinate
    steps = np.linspace(1., 55., 541) if direction else np.linspace(300., 2600., 461)
    span = 2. if direction else 75.

    def point(samples):
        states = np.full((len(samples), 2), fixed, dtype=float)
        states[:, direction] = samples
        return states

    def rate(samples):
        return field(point(samples))[:, coordinate]

    values = rate(steps)
    roots = []
    for i in np.flatnonzero(values[:-1] * values[1:] <= 0):
        zero = brentq(lambda z: rate([z])[0], steps[i], steps[i + 1])
        if roots and abs(roots[-1]["other_count"] - zero) < 1e-8:
            continue
        samples = np.array([zero - span, zero, zero + span])
        rates = rate(samples[[0, 2]])
        checked = support(point(samples))
        roots.append({"other_count": zero, "zero_supported": bool(checked[1]),
                      "both_sides_supported": bool(checked.all()), "side_signs": np.sign(rates).astype(int).tolist()})
    return roots


def chronological(years, counts, scale):
    from run import Coordinates

    logs = np.log(counts)
    reports = {}
    archive = {(r["fold"], r["seed"]): r["conditions"]["intact"] for r in load(MEAN_RESULTS / "cases.json")}
    paths = {}
    for path in ROOT.glob("*/*/metrics.json"):
        row = load(path)
        paths[row["test_start"], row["seed"]] = path
    for fold in sorted({fold for fold, _ in archive}):
        folds = [(seed, cards) for (year, seed), cards in sorted(archive.items()) if fold == year]
        start = np.flatnonzero(years == fold)[0]
        origin = start + np.arange(8) - 1
        observed_growth = logs[origin + 1] - logs[origin]
        result = {"observed_growing": (observed_growth > 0).sum(axis=0).tolist(),
                  "target_years": years[origin + 1].tolist(), "models": {}}
        forecasts = {"direct": [], "affine": []}
        for seed, cards in folds:
            with np.load(paths[fold, seed].with_name("masks.npz")) as data:
                masks = data["masks"]
            n = masks.shape[1]
            mask = masks[CONDITIONS.index("intact")]
            support = support_checker(counts[:n][mask], scale)
            is_supported = support(counts[origin])
            result["supported_issue_years"] = years[origin[is_supported]].tolist()
            coords = Coordinates.fit(logs[:n][masks.all(axis=0)])
            values = coords.encode(logs)
            _, smooth = affine_rts(values[:n], mask, np.full(2, .20))
            for pipeline in forecasts:
                saved = cards[f"{pipeline}/matern32/likelihood/empirical"]
                forecasts[pipeline].append(saved["forecast"]["1"]["prediction_log"])
                if seed == 0:
                    model, _, _ = restore_gp(pipeline, saved, values, mask, smooth)
                    field = count_model(model.predict, coords, "log")
                    result["models"][pipeline] = {
                        "zero_moose_growth_at_1000_moose": crossings(field, 1000., 0, support),
                        "zero_wolf_growth_at_25_wolves": crossings(field, 25., 1, support),
                    }
        for pipeline, predictions in forecasts.items():
            predicted_growth = np.median(predictions, axis=0) - logs[origin]
            agreement = np.sign(predicted_growth) == np.sign(observed_growth)
            result["models"][pipeline]["supported_one_year_sign_agreement"] = agreement[is_supported].sum(axis=0).tolist()
            result["models"][pipeline]["all_one_year_sign_agreement"] = agreement.sum(axis=0).tolist()
        reports[str(fold)] = result
    return reports


def draw(fields, counts, years, support, destination):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    x, y = np.meshgrid(np.linspace(350, 2200, 360), np.linspace(3, 45, 280))
    grid = np.column_stack((x.ravel(), y.ravel()))
    keep = support(grid).reshape(x.shape)
    styles = (
        ("affine/log/matern32/order1", "#218575", "solid"),
        ("affine/count/matern32/order2", "#2a60a5", "solid"),
        ("affine/log/matern32/order2", "#87528b", "dashdot"),
        ("published_m4", "#262936", "dashed"),
    )
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11.6, 5.2), layout="constrained")
    for coordinate, (axis, species) in enumerate(zip(axes, ("moose", "wolf"))):
        axis.contourf(x, y, keep, levels=[.5, 1.5], colors=["#e9eff3"])
        axis.scatter(*counts[years < 2019].T, s=12, color="#939ca3", alpha=.67, linewidths=0)
        axis.scatter(*counts[-1], color="#ac7d2f", s=32, marker="*", zorder=5)
        for key, color, linestyle in styles:
            rates = fields[key](grid)[:, coordinate].reshape(x.shape)
            axis.contour(x, y, np.ma.masked_where(~keep, rates), [0], colors=[color],
                         linestyles=[linestyle], linewidths=1.65)
        axis.set(xlabel="Moose count", title=f"Zero {species} growth", xlim=(350, 2200), ylim=(3, 45))
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Wolf count")
    handles = [Line2D([], [], color=color, ls=style, label=MODELS[key]) for key, color, style in styles]
    handles += [Line2D([], [], color="#939ca3", ls="none", marker="o", label="Annual census"),
                Line2D([], [], color="#ac7d2f", ls="none", marker="*", label="2019 census")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Isle Royale nullclines on census-supported states", fontsize=15, weight="bold")
    fig.savefig(destination, dpi=190)
    plt.close(fig)


def main():
    configure_imports(RESULTS / "expanded_benchmark" / "vendor")
    from run import Coordinates, write_json

    years, counts, _ = load_counts(SOURCE)
    scale = np.log(counts).std(axis=0)
    support = support_checker(counts, scale)
    archive = load(PAPER_RESULTS / "summary.json")["historical"]["models"]
    target = DEST / "nullcline_audit"
    target.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        fields = {key: restore_full(counts, key, archive[key]) for key in MODELS if key != "published_m4"}
        coefficients = np.array(PUBLISHED["published_m4"])
        units = Coordinates(np.zeros(2), counts.std(axis=0))
        fields["published_m4"] = count_model(lambda x: features(x) @ coefficients, units, "count")
        results = {key: {species: {str(value): crossings(field, value, i, support) for value in SLICES[species]}
                         for i, species in enumerate(SLICES)} for key, field in fields.items()}
        write_json(target / "diagnostics.json", {"full_record": results, "chronological": chronological(years, counts, scale)})
        draw(fields, counts, years, support, target / "supported_nullclines.png")


if __name__ == "__main__":
    main()
