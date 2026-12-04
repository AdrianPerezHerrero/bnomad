"""Summarize matched lag forecasts and diagnose equilibria in archived ODEs."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import root
from scipy.spatial import Delaunay, cKDTree

from ecosystem_benchmark import CONDITIONS, HORIZONS
from gp_reconstruction import VectorFieldGP
from plot_ecosystem_regimes import SUPPORT_RADIUS, log_coordinates
from run_full_benchmark import RESULTS, configure_imports
from summarize_gap_length_study import compare, load, quartiles


METHOD_PAIRS = (
    ("independent_ar2", "independent_ar"), ("var1", "independent_ar"),
    ("var1_own_memory", "var1"), ("var1_cross_memory", "var1"), ("var2", "var1"),
    *((f"affine_{method}_cross_delay", f"affine_{method}") for method in ("gp", "sindy", "weak")),
    ("affine_gp", "persistence"), ("affine_gp_cross_delay", "persistence"),
)


def summarize_forecasts(paths):
    groups = defaultdict(list)
    for path in paths:
        case = load(path)
        for condition, methods in case["conditions"].items():
            mask = np.asarray(case["retained_masks"][condition])
            gap_count = dict(zip(CONDITIONS, (0, 3, 2, 1)))[condition]
            if (len(mask) != len(case["train_years"]) or not mask[[0, -1]].all()
                    or np.count_nonzero(~mask) != (round(.30 * len(mask)) if gap_count else 0)
                    or np.count_nonzero(mask[:-1] & ~mask[1:]) != gap_count):
                raise ValueError(f"Unexpected mask for {path}, {condition}")
            for method in methods.values():
                if method is not None and any(method["forecast"][str(h)]["total"] != 9-h for h in HORIZONS):
                    raise ValueError(f"Unexpected forecast origin count for {path}, {condition}")
            groups[str(case["fold"]), condition].append(methods)
            groups["all", condition].append(methods)
            if condition != "intact":
                groups[str(case["fold"]), "masked"].append(methods)
                groups["all", "masked"].append(methods)
    report = defaultdict(dict)
    for (fold, condition), rows in groups.items():
        errors = {name: {str(h): [row[name]["forecast"][str(h)]["rmse"] if row[name] else None for row in rows]
                         for h in HORIZONS} for name in rows[0]}
        report[fold][condition] = {
            "cases": len(rows),
            "methods": {name: {h: quartiles(series) for h, series in by_h.items()} for name, by_h in errors.items()},
            "paired": {f"{a} vs {b}": {h: compare(errors[a][h], errors[b][h], higher_is_better=False)
                                       for h in errors[a]} for a, b in METHOD_PAIRS},
        }
    return report


def stability(eigenvalues, tolerance=1e-6):
    real = eigenvalues.real
    if np.any(real > tolerance) and np.any(real < -tolerance):
        return "saddle"
    if np.any(np.abs(real) <= tolerance):
        return "nonhyperbolic"
    geometry = "focus" if np.any(np.abs(eigenvalues.imag) > tolerance) else "node"
    return f"{'stable' if real.max() < 0 else 'unstable'} {geometry}"


def equilibrium_search(predict, jacobian, states, coordinates, *, grid_size=13):
    mean, scale = coordinates
    hull, nearby = Delaunay(states), cKDTree(states)
    axes = [np.linspace(lo, hi, grid_size) for lo, hi in zip(states.min(axis=0), states.max(axis=0))]
    grid = np.column_stack([a.ravel() for a in np.meshgrid(*axes)])
    rhs = lambda x: predict(x)[0]
    zeroes = []
    for start in np.vstack((states, grid[hull.find_simplex(grid) >= 0])):
        result = root(rhs, start, jac=jacobian, options={"maxfev": 120})
        point = result.x
        if (not result.success or hull.find_simplex(point) < 0 or np.linalg.norm(rhs(point)) > 1e-8
                or any(np.linalg.norm(point - other) < 1e-5 for other in zeroes)):
            continue
        zeroes.append(point)
    records = []
    for point in sorted(zeroes, key=lambda z: tuple(z)):
        matrix = jacobian(point)
        eigenvalues = np.linalg.eigvals(matrix)
        distance = float(nearby.query(point)[0])
        records.append({"z": point.tolist(), "counts_moose_wolves": np.exp(mean + scale * point).tolist(),
                        "stability": stability(eigenvalues), "nearest_smoothed_state_distance_z": distance,
                        "within_plot_radius": distance <= SUPPORT_RADIUS, "residual_norm": float(np.linalg.norm(rhs(point))),
                        "jacobian_z": matrix.tolist(),
                        "eigenvalues_per_year": [[float(v.real), float(v.imag)] for v in eigenvalues]})
    return records


def characterize_ode(spec, method, states, coordinates):
    from weak_baseline import SparsePolynomial

    if spec is None:
        return None
    if method == "gp":
        fitted = VectorFieldGP(*(np.asarray(spec[key]) for key in ("centres", "weights", "offset", "field_length")), 0.)

        def jacobian(point):
            return fitted.jacobian(point)[0]
    else:
        fitted = SparsePolynomial(np.asarray(spec["powers"]), np.asarray(spec["coefficients"]))
        flat = np.flatnonzero(np.all(fitted.coefficients == 0, axis=0))
        if len(flat):
            return {"flat_components": flat.tolist(), "equilibria": None}

        def jacobian(point):
            step = np.eye(2) * 1e-5
            return ((fitted.predict(point + step) - fitted.predict(point - step)) / 2e-5).T

    return {"equilibria": equilibrium_search(fitted.predict, jacobian, states, coordinates)}


def diagnose_models(report):
    coordinates = log_coordinates(report)
    years = np.arange(report["train_years"][0], report["train_years"][-1] + 1)
    output = {}
    for key in ("single", "bnomad_single", "historical_1981_refit", "bnomad_fixed_1981"):
        cards = []
        offset = 0
        for card in report["models"][key]["regimes"]:
            states = np.asarray(card["smoothed_state_z"])
            stop = offset + len(states)
            fields = {name: characterize_ode(spec, name, states, coordinates) for name, spec in card["odes"].items()}
            cards.append({"years": [int(years[offset]), int(years[stop-1])], "fields": fields})
            offset = stop
        output[key] = cards
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "ecosystem_lags")
    parser.add_argument("--regimes", type=Path, default=RESULTS / "ecosystem_regimes" / "shared_state.json")
    parser.add_argument("--vendor", type=Path, default=RESULTS / "expanded_benchmark" / "vendor")
    args = parser.parse_args()
    paths = sorted((args.out_dir / "cases").glob("*/*.json"))
    if not paths:
        parser.error(f"No lag cases under {args.out_dir / 'cases'}")
    configure_imports(args.vendor)
    from run import write_json

    reports = load(args.regimes)["forecasts_and_profiles"]
    full_record = max(reports, key=lambda row: row["train_years"][-1])
    write_json(args.out_dir / "summary.json", summarize_forecasts(paths))
    write_json(args.out_dir / "equilibria.json", diagnose_models(full_record))
    print(f"Summarized {len(paths)} lag bundles and checked the full-record equilibrium fits")


if __name__ == "__main__":
    main()
