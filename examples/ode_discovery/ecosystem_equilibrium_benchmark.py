"""Test recurrence of fixed points in the original Isle Royale benchmark fits."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json

import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits

from ecosystem_benchmark import CONDITIONS, affine_rts, load_counts
from ecosystem_interaction_benchmark import AR, GP_METHODS, LABELS, RADIUS, SINDY, restore_gp
from ecosystem_gp_mean_benchmark import ROOT, OUT as GP_RESULTS
from ecosystem_lag_benchmark import SOURCE
from gp_reconstruction import VectorFieldGP
from run_full_benchmark import RESULTS, configure_imports
from summarize_ecosystem_lags import equilibrium_search
from summarize_gap_length_study import load


DEST = RESULTS / "ecosystem_equilibrium_reproducibility"
LENGTH_FACTORS = (.8, 1.25)
MATCH_RADII = (.3, .5, .65)


def census_support(counts, census, scale):
    normalized = np.log(counts) / scale
    points = np.log(census) / scale
    return Delaunay(points).find_simplex(normalized) >= 0 and cKDTree(points).query(normalized)[0] <= RADIUS


def visits(counts, census, years, scale):
    distance = np.linalg.norm((np.log(census) - np.log(counts)) / scale, axis=1)
    near = years[distance <= RADIUS]
    if not len(near):
        return []
    return [x.tolist() for x in np.split(near, np.flatnonzero(np.diff(near) > 1) + 1)]


def map_roots(card, coords):
    coefficients = np.array(card["growth_coefficients"])
    B = coefficients[1:].T
    if np.linalg.matrix_rank(B) < 2:
        return [], "rank-deficient growth map"
    fixed = np.linalg.solve(B, -coefficients[0])
    spectrum = np.linalg.eigvals(np.eye(2) + B)
    radii = np.abs(spectrum)
    if np.any(np.abs(radii - 1) < 1e-6):
        kind = "nonhyperbolic"
    elif np.min(radii) < 1 < np.max(radii):
        kind = "saddle"
    else:
        kind = ("stable" if np.max(radii) < 1 else "unstable") + (" focus" if np.any(spectrum.imag) else " node")
    return [{"counts_moose_wolves": np.exp(coords.decode(fixed)).tolist(), "stability": kind,
             "multipliers": [[float(v.real), float(v.imag)] for v in spectrum]}], "fit"


def ode_roots(predict, jacobian, kept, coords):
    roots = equilibrium_search(predict, jacobian, kept, (coords.mean, coords.scale), grid_size=19)
    for point in roots:
        point["nearest_retained_state_distance_z"] = point.pop("nearest_smoothed_state_distance_z")
        point.pop("within_plot_radius")
    return roots


def evaluate(archive, masks, years, census, gp_cards, scale):
    from run import Coordinates
    from weak_baseline import SparsePolynomial

    n = masks.shape[1]
    log_counts = np.log(census)
    coords = Coordinates.fit(log_counts[:n][masks.all(axis=0)])
    values = coords.encode(log_counts)
    for condition, mask in zip(CONDITIONS, masks):
        kept = values[:n][mask]
        kept_counts = census[:n][mask]
        _, smoothed = affine_rts(values[:n], mask, np.full(2, .20))
        cards = archive["conditions"][condition]["methods"]
        methods = {}
        for pipeline, name in GP_METHODS:
            saved = gp_cards[condition][f"{pipeline}/matern32/likelihood/empirical"]
            field, inputs, targets = restore_gp(pipeline, saved, values, mask, smoothed)
            roots = ode_roots(field.predict, lambda x: field.jacobian(x)[0], kept, coords)
            alternatives = {}
            for factor in LENGTH_FACTORS:
                alt = VectorFieldGP.fit(inputs, targets, field.length * factor, field.ridge, kernel=field.kernel)
                alt_roots = ode_roots(alt.predict, lambda x: alt.jacobian(x)[0], kept, coords)
                alternatives[str(factor)] = alt_roots
            methods[name] = {"status": "fit", "roots": roots, "length_sensitivity": alternatives}
        for name in SINDY:
            spec = cards[name]
            status = spec["status"]
            roots = []
            if status == "fit":
                model = SparsePolynomial(np.array(spec["powers"]), np.array(spec["coefficients"]))
                if np.linalg.matrix_rank(model.coefficients) < 2:
                    status = "rank-deficient field"
                else:
                    def jacobian(x):
                        delta = np.eye(2) * 1e-5
                        return ((model.predict(x + delta) - model.predict(x - delta)) / 2e-5).T

                    roots = ode_roots(model.predict, jacobian, kept, coords)
            methods[name] = {"status": status, "roots": roots}
        for name in AR:
            roots, status = map_roots(cards[name], coords)
            methods[name] = {"status": status, "roots": roots}
        for model in methods.values():
            for roots in (model["roots"], *model.get("length_sensitivity", {}).values()):
                roots[:] = [r for r in roots if census_support(r["counts_moose_wolves"], kept_counts, scale)]
                for point in roots:
                    point["census_visits"] = visits(point["counts_moose_wolves"], census, years, scale)
        yield {"fold": archive["test_start"], "seed": archive["seed"], "condition": condition,
               "retained_years": years[:n][mask].tolist(), "methods": methods}


def positions(roots, scale):
    return np.log([r["counts_moose_wolves"] for r in roots]) / scale


def match(rows, method, scale, radius, common_observations):
    matches = []
    for combination in product(*(row["methods"][method]["roots"] for row in rows)):
        if any(len(root["census_visits"]) < 2 for root in combination):
            continue
        points = positions(combination, scale)
        distance = float(pdist(points).max())
        if distance > radius:
            continue
        center = np.exp(points.mean(axis=0) * scale)
        if not all(census_support(center, observed, scale) for observed in common_observations):
            continue
        kinds = [root["stability"] for root in combination]
        same_type = len(set(kinds)) == 1 and "nonhyperbolic" not in kinds
        same_stability = len({kind.split()[0] for kind in kinds}) == 1 and "nonhyperbolic" not in kinds
        matches.append({"counts": center.tolist(), "types": kinds, "spread": distance,
                        "same_stability": same_stability, "same_type": same_type})
    return sorted(matches, key=lambda item: (not item["same_type"], not item["same_stability"], item["spread"]))


def summarize(rows, census, years, scale):
    groups = defaultdict(list)
    for row in rows:
        groups[row["seed"], row["condition"]].append(row)
    report = {}
    for method in LABELS:
        controls = [r["methods"][method] for r in rows]
        recurring = {str(radius): [] for radius in MATCH_RADII}
        for (seed, condition), folds in groups.items():
            observed = [census[np.searchsorted(years, r["retained_years"])] for r in folds]
            for radius in MATCH_RADII:
                possibilities = match(folds, method, scale, radius, observed)
                if possibilities:
                    recurring[str(radius)].append({"seed": seed, "condition": condition, **possibilities[0]})
        stats = {"fits": len(controls), "fits_with_root": sum(bool(m["roots"]) for m in controls),
                 "median_roots": float(np.median([len(m["roots"]) for m in controls])),
                 "status": dict(Counter(m["status"] for m in controls)),
                 "root_types": dict(Counter(r["stability"] for m in controls for r in m["roots"])),
                 "groups": len(groups), "recurrence": recurring}
        if method in dict(GP_METHODS).values():
            nominal = surviving = 0
            for card in controls:
                for point in card["roots"]:
                    nominal += 1
                    query = positions([point], scale)[0]
                    surviving += all(any(
                        root["stability"] == point["stability"] and np.linalg.norm(positions([root], scale)[0] - query) <= .5
                        for root in roots) for roots in card["length_sensitivity"].values())
            stats["length_sensitivity"] = {"matching_both": surviving, "nominal_roots": nominal}
        report[method] = stats
    return report


def plot(rows, census, destination):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    fig, axes = plt.subplots(2, 5, figsize=(15, 7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.063, right=.982, top=.868, bottom=.20, wspace=.15, hspace=.28)
    symbols = {1995: "o", 2003: "^", 2011: "s"}
    colors = {"stable": "#24639c", "unstable": "#b5213c", "saddle": "#704d8e", "nonhyperbolic": "#717a82"}
    for ax, (method, label) in zip(axes.flat, LABELS.items()):
        ax.scatter(*census.T, facecolor="none", edgecolor="#b9c4cd", linewidth=.5, s=15)
        for row in rows:
            for point in row["methods"][method]["roots"]:
                ax.scatter(*point["counts_moose_wolves"], marker=symbols[row["fold"]],
                           color=colors[point["stability"].split()[0]], alpha=.55, s=22)
        ax.set(xscale="log", yscale="log")
        ax.set_title(label, fontsize=11)
        ax.set_xticks([400, 800, 1600], [400, 800, 1600])
        ax.set_yticks([2, 5, 10, 20, 40], [2, 5, 10, 20, 40])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Moose count", y=.104)
    fig.supylabel("Wolf count")
    handles = [Line2D([], [], color=c, marker="o", linestyle="none", label=k.capitalize()) for k, c in colors.items()]
    handles.extend(Line2D([], [], color="#566571", marker=m, linestyle="none", label=f"Test fold {year}")
                   for year, m in symbols.items())
    handles.append(Line2D([], [], color="#b9c4cd", marker="o", markerfacecolor="none", linestyle="none", label="Census"))
    fig.suptitle("Isle Royale equilibria across masked training fits", fontsize=16, y=.968)
    fig.legend(handles=handles, loc="lower center", ncol=8, frameon=False, fontsize=9, bbox_to_anchor=(.5, .016))
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def run_bundle(path, years, census, cards, scale):
    configure_imports(RESULTS / "expanded_benchmark" / "vendor")
    archive = load(path)
    with np.load(path.with_name("masks.npz")) as file:
        masks = file["masks"]
    with threadpool_limits(limits=1):
        return list(evaluate(archive, masks, years, census, cards, scale))


def main():
    gp_cards = {(r["fold"], r["seed"]): r["conditions"] for r in load(GP_RESULTS / "cases.json")}
    years, census, _ = load_counts(SOURCE)
    years, census = years[:-1], census[:-1]
    scale = np.log(census).std(axis=0)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        pending = []
        for path in sorted(ROOT.glob("*/*/metrics.json")):
            archive = load(path)
            key = archive["test_start"], archive["seed"]
            pending.append(pool.submit(run_bundle, path, years, census, gp_cards[key], scale))
        for task in as_completed(pending):
            bundle = task.result()
            rows.extend(bundle)
            print(f"Checked fold {bundle[0]['fold']}, seed {bundle[0]['seed']}", flush=True)
    rows.sort(key=lambda r: (r["fold"], r["seed"], CONDITIONS.index(r["condition"])))
    masked = [row for row in rows if row["condition"] != "intact"]
    intact = [row for row in rows if row["condition"] == "intact"]
    report = {name: summarize(group, census, years, scale) for name, group in (("masked", masked), ("intact", intact))}
    DEST.mkdir(parents=True, exist_ok=True)
    for name, data in (("summary.json", report), ("roots.json", rows)):
        (DEST / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot(masked, census, DEST / "equilibria_by_fit.png")


if __name__ == "__main__":
    main()
