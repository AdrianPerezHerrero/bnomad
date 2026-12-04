"""Compare published and reconstructed fields on the complete Isle Royale census record."""

import json

import numpy as np
from scipy.optimize import root
from scipy.spatial import Delaunay, cKDTree
from threadpoolctl import threadpool_limits

from ecosystem_acceleration_benchmark import fit_field, response
from ecosystem_benchmark import affine_rts, load_counts
from ecosystem_equilibrium_benchmark import census_support, visits
from ecosystem_higher_derivative_benchmark import DEST as HIGHER_RESULTS, temporal_labels
from ecosystem_interaction_benchmark import DESTINATION as INTERACTIONS, shared_states
from ecosystem_lag_benchmark import SOURCE
from ecosystem_gp_mean_benchmark import ROOT
from ecosystem_paper_comparison import DEST as PAPER_RESULTS, PUBLISHED, features, historical_path
from gp_reconstruction import VectorFieldGP
from run_full_benchmark import RESULTS, configure_imports
from summarize_ecosystem_lags import stability
from summarize_gap_length_study import load


DEST = RESULTS / "ecosystem_full_fields"
GP_KEYS = tuple(f"{p}/{d}/matern32/order{o}" for p in ("direct", "affine") for d, o in (("log", 1), ("log", 2), ("count", 2)))
XMAX, YMAX = 2600., 55.
LIMITS = np.array([XMAX, YMAX])
COLORS = {"stable": "#2666a4", "unstable": "#b42544", "saddle": "#754e8a", "nonhyperbolic": "#626977"}


def count_model(predict, coordinates, domain):
    def count_field(counts):
        if domain == "log":
            return counts * coordinates.scale * predict(coordinates.encode(np.log(counts)))
        return coordinates.scale * predict(coordinates.encode(counts))

    return count_field


def log_model(count_field):
    class LogField:
        def predict(self, state):
            counts = np.exp(np.atleast_2d(state))
            return count_field(counts) / counts

    return LogField()


def restore_full(counts, key, stored):
    from run import Coordinates

    pipeline, domain, kernel, order = key.split("/")
    coords = Coordinates.fit(np.log(counts) if domain == "log" else counts)
    z = coords.encode(np.log(counts) if domain == "log" else counts)
    if pipeline == "affine":
        _, track = affine_rts(z, np.ones(len(z), bool), np.full(2, .20))
        noise = .05
    else:
        track, noise = z, .20
    settings = stored["settings"]
    ticks = np.arange(len(z))
    labels = temporal_labels(ticks, track, ticks, settings["temporal_length"], noise)
    length = np.asarray(settings["field_length"])
    if order == "order1":
        field = VectorFieldGP.fit(*labels[:2], length, settings["ridge"], indices=ticks, kernel=kernel)
    else:
        field, _ = fit_field(*labels[:3], length, settings["ridge"], settings["acceleration_noise"])
    predicted = coords.decode(historical_path(field.predict, z[0], len(z)))
    if domain == "log":
        predicted = np.exp(predicted)
    np.testing.assert_allclose(predicted / counts.std(axis=0), stored["prediction"], atol=1e-8, rtol=1e-8)
    return count_model(field.predict, coords, domain)


def roots(field, counts, years, is_paper, *, support_scale=None):
    """Search the plotted box and record support separately from the numerical classification."""
    scale = np.log(counts).std(axis=0) if support_scale is None else support_scale
    floor = np.zeros(2) if is_paper else np.array([25., .5])
    units = counts.std(axis=0)
    starts = np.vstack((counts, np.array(np.meshgrid(*(np.linspace(lo, hi, 22) for lo, hi in zip(floor, LIMITS)))).reshape(2, -1).T))
    found = []
    for start in starts:
        if is_paper:
            f = lambda x: field(np.atleast_2d(x*units))[0] / units
            x = start / units
        else:
            model = log_model(field)
            f = lambda x: model.predict(np.clip(x, -10, 15))[0]
            x = np.log(start)
        sol = root(f, x, options={"maxfev": 90})
        p = sol.x*units if is_paper else np.exp(np.clip(sol.x, -10, 15))
        if not sol.success or np.any(p < floor - 1e-7) or np.any(p > LIMITS) or np.linalg.norm(f(sol.x)) > 1e-8:
            continue
        p = np.maximum(p, floor)
        if any(np.linalg.norm((p - q["counts"]) / units) < 1e-5 for q in found):
            continue
        delta = np.eye(2) * 1e-5
        matrix = np.column_stack([(f(sol.x+row) - f(sol.x-row)) / 2e-5 for row in delta])
        spectrum = np.linalg.eigvals(matrix)
        support = bool(np.all(p > 0) and census_support(p, counts, scale))
        found.append({"counts": p.tolist(), "stability": stability(spectrum), "supported": support,
                      "visits": visits(p, counts, years, scale) if np.all(p > 0) else [],
                      "eigenvalues_per_year": [[v.real, v.imag] for v in spectrum]})
    return sorted(found, key=lambda row: row["counts"])


def probes(counts):
    scale = np.log(counts).std(axis=0)
    return np.array([point for point in counts if all(census_support(point*multiplier, counts, scale)
                    for multiplier in ((1., 1.), (1.10, 1.), (1., 1.10)))])


def intact_comparison(years, counts):
    from run import Coordinates

    units = Coordinates(np.zeros(2), np.ones(2))
    scale = np.log(counts[:-1]).std(axis=0)
    sources = []
    for p in sorted(ROOT.glob("*/*/metrics.json")):
        with np.load(p.with_name("masks.npz")) as f:
            sources.append((load(p), f["masks"]))
    ref = shared_states(sources, years[:-1], np.log(counts[:-1]))
    interactions = {(r["fold"], r["seed"]): r for r in load(INTERACTIONS / "state_effects.json") if r["condition"] == "intact"}
    gp = {(r["fold"], r["seed"]): r for r in load(HIGHER_RESULTS / "cases.json") if r["condition"] == "intact"}
    results = []
    for row in load(PAPER_RESULTS / "forward_cases.json"):
        if row["condition"] != "intact":
            continue
        fold, seed = row["fold"], row["seed"]
        state = np.log(counts[:-1][ref[seed, "intact"]])
        assert years[:-1][ref[seed, "intact"]].tolist() == interactions[fold, seed]["state_years"]
        training = counts[years < fold-6]
        method_results = {}
        for k, card in row["methods"].items():
            if k.startswith("paper_") and "coefficients" in card:
                coefficient = np.array(card["coefficients"])
                f = count_model(lambda x: features(x) @ coefficient, Coordinates(np.zeros(2), training.std(axis=0)), "count")
                rank_deficient = np.linalg.matrix_rank(coefficient) < 2
                field_roots = [] if rank_deficient else roots(f, training, years[:len(training)], True, support_scale=scale)
                method_results[k] = {"interaction": response(log_model(f), state, units), "roots": field_roots,
                                     "rank_deficient_field": bool(rank_deficient)}
        for pipeline in ("direct", "affine"):
            for order in (1, 2):
                card = gp[fold, seed]["gp"][pipeline][order-1]
                method_results[f"{pipeline}_order{order}"] = {"interaction": card["interaction"], "roots": [
                    {"counts": x["counts_moose_wolves"], "stability": x["stability"], "supported": True} for x in card["roots"]]}
        results.append({"fold": fold, "seed": seed, "methods": method_results})
    return results


def draw(fields, cards, counts, years, rows, columns, title, destination):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    scale = np.log(counts).std(axis=0)
    log_states = np.log(counts) / scale
    hull, nearest = Delaunay(log_states), cKDTree(log_states)
    fig, axes = plt.subplots(rows, columns, figsize=(4.6*columns, 7.6), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=.078, right=.98, top=.865, bottom=.18, wspace=.16, hspace=.22)
    for ax, (key, field) in zip(axes.flat, fields.items()):
        paper = key.startswith("published")
        lo = (0., 0.) if paper else (25., .5)
        x, y = np.meshgrid(np.linspace(lo[0], XMAX, 115), np.linspace(lo[1], YMAX, 115))
        grid = np.column_stack((x.ravel(), y.ravel()))
        logs = np.log(np.maximum(grid, 1e-8)) / scale
        keep = (hull.find_simplex(logs) >= 0) & (nearest.query(logs)[0] <= .65)
        ax.contourf(x, y, keep.reshape(x.shape), levels=[.5, 1.5], colors=["#e8eff4"])
        v = field(grid).reshape(*x.shape, 2)
        for i, color in enumerate(("#138276", "#af623e")):
            if v[..., i].min() < 0 < v[..., i].max():
                ax.contour(x, y, v[..., i], levels=[0], colors=[color], linestyles=["-" if i == 0 else "--"], linewidths=1.25)
        a, b = np.meshgrid(np.linspace(lo[0]+25, XMAX-25, 18), np.linspace(lo[1]+.65, YMAX-.65, 15))
        arrows = np.column_stack((a.ravel(), b.ravel()))
        vectors = field(arrows)
        denom = np.maximum(np.linalg.norm(vectors / LIMITS, axis=1), 1e-12)
        ax.quiver(*arrows.T, *(.029*vectors/denom[:, None]).T, angles="xy", scale_units="xy", scale=1,
                  color="#788592", width=.0028, alpha=.42)
        ax.plot(*counts[:-1].T, color="#303b44", alpha=.68, linewidth=.85, zorder=4)
        ax.scatter(*counts[:-1].T, s=7.5, color="#303b44", zorder=5)
        ax.plot(*counts[-2:].T, color="#c08830", linestyle="--", linewidth=1.2, zorder=5)
        ax.scatter(*counts[-1], color="#c08830", marker="*", s=70, edgecolor="white", linewidth=.5, zorder=7)
        for r in cards[key]["roots"]:
            kind = r["stability"].split()[0]
            color = COLORS[kind]
            ax.scatter(*r["counts"], color=color if r["supported"] else "white", edgecolor=color, marker="D",
                       s=52, linewidth=.9, zorder=6, clip_on=False)
        label = key.split("_")[-1].upper() if paper else {"log": "Log-count", "count": "Count"}[key.split("/")[1]]+(
            " · growth" if key.endswith("order1") else " · acceleration")
        ax.set_title(label, fontsize=11)
        ax.set(xlim=(0, XMAX), ylim=(0, YMAX))
        ax.spines[["top", "right"]].set_visible(False)
    for i, ax in enumerate(axes[:, 0]):
        ax.set_ylabel(("Direct GP\n" if i == 0 else "Affine RTS + GP\n") + "Wolves" if columns == 3 else "Wolves")
    for ax in axes[-1]:
        ax.set_xlabel("Moose")
    handles = [Line2D([], [], color="#303b44", label="Annual census path"),
               Line2D([], [], color="#c08830", ls="--", marker="*", label="2019 census after releases began"),
               Line2D([], [], color="#138276", label="Zero moose growth"), Line2D([], [], color="#af623e", ls="--", label="Zero wolf growth")]
    handles += [Line2D([], [], color=c, marker="D", linestyle="none", label=k.capitalize()) for k, c in COLORS.items()]
    fig.suptitle(title, fontsize=15)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .047), ncols=4, frameon=False, fontsize=8)
    fig.text(.5, .02, "Shading shows census support. Open diamonds mark equilibria outside it. Arrows show direction.",
             ha="center", fontsize=8, color="#4a5c66")
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def main():
    configure_imports(RESULTS / "expanded_benchmark" / "vendor")
    from run import Coordinates

    years, counts, _ = load_counts(SOURCE)
    unit = Coordinates(np.zeros(2), np.ones(2))
    paper_coord = Coordinates(np.zeros(2), counts.std(axis=0))
    archive = load(PAPER_RESULTS / "summary.json")["historical"]["models"]
    DEST.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        paper = {k: count_model(lambda x, c=np.asarray(v): features(x) @ c, paper_coord, "count") for k, v in PUBLISHED.items()}
        gp = {k: restore_full(counts, k, archive[k]) for k in GP_KEYS}
        shared = np.log(probes(counts))
        cards = {k: {"roots": roots(f, counts, years, k in paper), "interaction": response(log_model(f), shared, unit)}
                 for k, f in (paper | gp).items()}
        draw(paper, cards, counts, years, 2, 2, "Published Isle Royale equations · full census path", DEST / "published_fields.png")
        draw(gp, cards, counts, years, 2, 3, "Full-record GP reconstructions · full census path", DEST / "gp_fields.png")
        intact = intact_comparison(years, counts)
    summary = {}
    for name in sorted({name for row in intact for name in row["methods"]}):
        cases = [row["methods"][name] for row in intact if name in row["methods"]]
        summary[name] = {"fits": len(cases), "supported_stable": sum(any(q["supported"] and q["stability"].startswith("stable") for q in c["roots"]) for c in cases),
                         "both_expected_signs": sum(v is not None and w is not None and v < 0 < w for v, w in (
                             (c["interaction"]["wolves_to_moose"], c["interaction"]["moose_to_wolves"]) for c in cases))}
    data = {"years": years.tolist(), "full_record_probe_count": len(shared), "full_record": cards,
            "intact_summary": summary, "intact": intact}
    (DEST / "comparison.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print("Reproduced six full-record GP paths and compared their fields with four published models", flush=True)


if __name__ == "__main__":
    main()
