"""Test growth through fourth-time-derivative supervision and plot each fitted field."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from html import escape
from itertools import product
import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import Delaunay, cKDTree
from scipy.special import eval_hermitenorm
from threadpoolctl import threadpool_limits

from ecosystem_acceleration_benchmark import DEST as ACCELERATION_RESULTS
from ecosystem_acceleration_benchmark import AccelerationGP, acceleration_covariance, fit_field, forecast, response, with_direction
from ecosystem_benchmark import CONDITIONS, HORIZONS, affine_rts, annual_validation, load_counts
from ecosystem_equilibrium_benchmark import census_support, ode_roots
from ecosystem_gp_mean_benchmark import OUT as GP_RESULTS, ROOT
from ecosystem_interaction_benchmark import AR, DIRECTIONS, GP_METHODS, SINDY, restore_gp, shared_states
from ecosystem_lag_benchmark import SOURCE
from gp_reconstruction import field_covariance, rbf, validation_score
from run_full_benchmark import RESULTS, configure_imports
from summarize_gap_length_study import compare, load, quartiles


DEST = RESULTS / "ecosystem_higher_derivatives"
ORDERS = (1, 2, 3, 4)
NOISE_GRID = (.3, 3., 30.)
COL_TITLES = ("Growth", "Through acceleration", "Through third derivative", "Through fourth derivative")


def temporal_labels(ticks, samples, query, width, noise):
    distance = (query[:, None] - ticks[None, :]) / width
    correlation = np.exp(-.5 * distance**2)
    covariance = rbf(ticks[:, None], ticks[:, None], width) + noise**2 * np.eye(len(ticks))
    weights = cho_solve(cho_factor(covariance, lower=True), samples)
    return [(((-1 / width)**order * eval_hermitenorm(order, distance) * correlation) @ weights) for order in range(5)]


def annual_stencils(n):
    identity = np.eye(n)
    return (identity, (identity[2:] - identity[:-2]) / 2, identity[2:] - 2 * identity[1:-1] + identity[:-2])


def higher_field(states, velocity, labels, length, growth_ridge, higher_ridges):
    n = len(states)
    offset = velocity.mean(axis=0)
    transform = np.vstack(annual_stencils(n)[:len(higher_ridges)])
    target = np.vstack((velocity - offset, labels[0], *(label[1:-1] for label in labels[1:len(higher_ridges)])))
    cross = with_direction(states, states, velocity, length) @ transform.T
    acceleration = transform @ acceleration_covariance(states, velocity, length) @ transform.T
    covariance = np.block([[field_covariance(states, states, length, "matern32"), cross], [cross.T, acceleration]])
    diagonal = np.repeat([growth_ridge, *higher_ridges], [n, n, *([n - 2] * (len(higher_ridges) - 1))])
    covariance.flat[::len(target) + 1] += diagonal
    weights = cho_solve(cho_factor(covariance, lower=True), target)
    # Map the stencil coefficients back to directional kernel weights for prediction.
    return AccelerationGP(states, velocity, offset, length, np.vstack((weights[:n], transform.T @ weights[n:])))


def diagnostics(field, kept, coords, scale):
    def jacobian(x):
        eye = np.eye(2) * 1e-5
        return ((field.predict(x + eye) - field.predict(x - eye)) / 2e-5).T

    roots = ode_roots(field.predict, jacobian, kept, coords)
    counts = np.exp(coords.decode(kept))
    return [r for r in roots if census_support(r["counts_moose_wolves"], counts, scale)]


def score_field(field, values, start, coords, kept, shared, scale):
    return {"forecast": forecast(field, values, start), "interaction": response(field, shared, coords),
            "roots": diagnostics(field, kept, coords, scale)}


def fit_pipeline(pipeline, values, coords, start, mask, smoothed, shared, previous, base_card, scale):
    n = len(mask)
    base, _, _ = restore_gp(pipeline, base_card, values, mask, smoothed)
    nvars = np.ones(n, dtype=bool)
    track, visible, noise = (values[:n], mask, .20) if pipeline == "direct" else (smoothed, nvars, .05)
    settings = previous["settings"]
    times = np.arange(n)
    states, velocity, *labels = temporal_labels(times[visible], track[visible], times, settings["temporal_length_years"], noise)
    length = np.asarray(settings["field_length"])
    ridge = settings["velocity_ridge"]
    field, _ = fit_field(states, velocity, labels[0], length, ridge, settings["acceleration_ridge"])
    fields = [base, field]
    selected = [settings["acceleration_ridge"]]
    grid, valid, validation = annual_validation(values[n:start])
    for _ in ORDERS[2:]:
        candidates = []
        for penalty in NOISE_GRID:
            fitted = higher_field(states, velocity, labels, length, ridge, [*selected, penalty])
            loss = validation_score(fitted.predict, validation, grid, valid)
            candidates.append((loss, penalty, fitted))
        _, penalty, fitted = min(candidates, key=lambda c: c[0])
        selected.append(penalty)
        fields.append(fitted)
    results = [score_field(model, values, start, coords, values[:n][mask], shared, scale) for model in fields]
    for measured, expected in ((results[0], {h: f["rmse"] for h, f in base_card["forecast"].items()}), (results[1], previous["forecast"])):
        np.testing.assert_allclose(list(measured["forecast"].values()), [expected[str(h)] for h in HORIZONS], atol=1e-10)
    for i in (2, 3):
        results[i]["added_derivative_ridge"] = selected[i-1]
    return fields, results


def draw_fields(groups, results, coords, retained, scale, fold, seed, condition, filename, *, kernel=None):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    observed = retained / scale
    hull, tree = Delaunay(observed), cKDTree(observed)
    lower, upper = retained.min(axis=0) - .10, retained.max(axis=0) + .10

    def points(size):
        x, y = np.meshgrid(*(np.linspace(a, b, size) for a, b in zip(lower, upper)))
        logged = np.column_stack((x.ravel(), y.ravel()))
        z = coords.encode(logged)
        scaled = logged / scale
        supported = (hull.find_simplex(scaled) >= 0) & (tree.query(scaled)[0] <= .65)
        return x, y, logged, z, supported

    x, y, _, grid, keep = points(95)
    _, _, a, az, inside = points(17)
    fig, axes = plt.subplots(2, 4, sharex=True, sharey=True, figsize=(13.7, 7.5))
    fig.subplots_adjust(left=.075, right=.98, top=.84, bottom=.145, hspace=.31, wspace=.15)
    for i, (name, fields) in enumerate(groups.items()):
        for j, (ax, field, card) in enumerate(zip(axes[i], fields, results[name])):
            ax.contourf(x, y, keep.reshape(x.shape), levels=[.5, 1.5], colors=["#edf2f5"])
            velocities = field.predict(grid).reshape(*x.shape, 2)
            for k, color in enumerate(("#168078", "#ad5632")):
                values = np.ma.masked_where(~keep.reshape(x.shape), velocities[..., k])
                if values.min() < 0 < values.max():
                    ax.contour(x, y, values, levels=[0], colors=[color], linestyles=["solid" if k == 0 else "--"], linewidths=1.15)
            arrows = field.predict(az[inside]) * coords.scale
            norm = np.maximum(np.linalg.norm(arrows / (upper - lower), axis=1, keepdims=True), 1e-12)
            ax.quiver(*a[inside].T, *(.038 * arrows / norm).T, angles="xy", scale_units="xy", scale=1,
                      color="#6e8291", width=.0035, alpha=.7)
            ax.scatter(*retained.T, s=10, facecolor="white", edgecolor="#7b8390", linewidth=.55)
            stable = [r["counts_moose_wolves"] for r in card["roots"] if r["stability"].startswith("stable")]
            if stable:
                ax.scatter(*np.log(stable).T, marker="o", s=60, color="#2856a0", edgecolor="white", linewidth=1, zorder=6)
            h3 = card["forecast"]["3"]
            score = f"{h3:.2f}" if h3 is not None else "incomplete"
            ax.set_title(f"{COL_TITLES[j]}\nStable points {len(stable)}  |  3-year RMSE {score}", fontsize=9)
            ax.set_xticks(np.log([500, 800, 1200, 1800]), ["500", "800", "1,200", "1,800"])
            ax.set_yticks(np.log([15, 20, 30, 40]), ["15", "20", "30", "40"])
            ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel(("Direct GP" if i == 0 else "Affine RTS + GP") + "\nWolves")
            if i == 1:
                ax.set_xlabel("Moose")
    title = f"Isle Royale {kernel} derivative benchmark" if kernel else "Isle Royale derivative benchmark"
    fig.suptitle(f"{title}  |  Test {fold}–{fold+7}  |  Seed {seed}  |  {condition.capitalize()}", fontsize=15)
    handles = [Line2D([], [], color="#168078", label="Zero moose growth"),
               Line2D([], [], color="#ad5632", linestyle="--", label="Zero wolf growth"),
               Line2D([], [], color="#2856a0", marker="o", linestyle="none", label="Stable equilibrium"),
               Line2D([], [], color="#7b8390", marker="o", markerfacecolor="white", linestyle="none", label="Retained census")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, .043), fontsize=9)
    fig.text(.5, .026, "Axes show counts on log scales. Fields and stable points are evaluated near the retained training data.",
             ha="center", fontsize=8, color="#4b5b66")
    fig.savefig(filename, dpi=115)
    plt.close(fig)


def execute(archive, masks, years, logged, scale, shared, previous, gp_case):
    configure_imports(RESULTS / "expanded_benchmark" / "vendor")
    from run import Coordinates

    fold, seed = archive["test_start"], archive["seed"]
    start = int(np.searchsorted(years, fold))
    n = masks.shape[1]
    coords = Coordinates.fit(logged[:n][masks.all(axis=0)])
    values = coords.encode(logged)
    records = []
    with threadpool_limits(limits=1):
        for condition, mask in zip(CONDITIONS, masks):
            _, smoothed = affine_rts(values[:n], mask, np.full(2, .20))
            ref = values[shared[seed, condition]]
            result, fields = {}, {}
            for pipeline, method in GP_METHODS:
                fields[pipeline], result[pipeline] = fit_pipeline(pipeline, values, coords, start, mask, smoothed, ref,
                    previous[condition][method + "_acceleration"], gp_case[condition][f"{pipeline}/matern32/likelihood/empirical"], scale)
            image_name = f"{fold}_seed_{seed}_{condition}.png"
            draw_fields(fields, result, coords, logged[:n][mask], scale, fold, seed, condition, DEST / "fields" / image_name)
            controls = archive["conditions"][condition]["methods"]
            scores = {m: {str(h): controls[m].get("forecast", {}).get(str(h), {}).get("rmse_training_sd")
                          for h in HORIZONS} for m in SINDY + AR}
            records.append({"fold": fold, "seed": seed, "condition": condition,
                            "image": "fields/" + image_name, "gp": result, "controls": scores})
    return records


def summary(rows):
    report = {}
    for pipeline, _ in GP_METHODS:
        result = {}
        for index, order in enumerate(ORDERS):
            cases = [r["gp"][pipeline][index] for r in rows]
            baseline = [r["gp"][pipeline][index-1] for r in rows] if index else cases
            entry = {"forecast": {str(h): quartiles([c["forecast"][str(h)] for c in cases]) for h in HORIZONS},
                     "paired_vs_previous": {str(h): compare([c["forecast"][str(h)] for c in cases],
                                              [c["forecast"][str(h)] for c in baseline], False) for h in HORIZONS},
                     "two_expected_signs": sum((effects["wolves_to_moose"] is not None and effects["moose_to_wolves"] is not None
                                               and effects["wolves_to_moose"] < 0 < effects["moose_to_wolves"])
                                              for effects in (c["interaction"] for c in cases)),
                     "fits_with_supported_stable_equilibrium": sum(any(r["stability"].startswith("stable") for r in c["roots"]) for c in cases)}
            if index >= 2:
                entry["selected_added_noise"] = dict(Counter(c["added_derivative_ridge"] for c in cases))
            result[str(order)] = entry
        report[pipeline] = result
    report["controls"] = {name: {str(h): quartiles([r["controls"][name][str(h)] for r in rows]) for h in HORIZONS}
                          for name in SINDY + AR}
    return report


def gallery(rows, destination=DEST, title="Isle Royale derivative fields"):
    options = []
    for row in rows:
        label = f"Test {row['fold']}–{row['fold']+7} · seed {row['seed']} · {row['condition']}"
        options.append(f'<option value="{escape(row["image"])}">{escape(label)}</option>')
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>
body{{margin:2rem auto;padding:0 1rem;max-width:90rem;font:16px system-ui;color:#1e3441}}
img{{width:100%;height:auto}} select,button{{font:inherit;padding:.35rem}} h1{{margin-bottom:.4rem}}
</style><h1>{escape(title)}</h1><p>Choose any of the {len(rows)} executions to view both GP pipelines and all four derivative orders.</p>
<label for="case">Execution</label> <button id="prev" type="button">Previous</button>
<select id="case">{''.join(options)}</select> <button id="next" type="button">Next</button>
<p><a id="full" href="{rows[0]['image']}">Open full-size figure</a></p>
<img id="figure" src="{rows[0]['image']}" alt="Eight ecological vector fields with stable equilibria marked">
<script>
const cases=document.querySelector('#case'), figure=document.querySelector('#figure'), full=document.querySelector('#full');
function update(){{figure.src=cases.value;full.href=cases.value;}}
cases.addEventListener('change',update);
document.querySelector('#prev').onclick=()=>{{cases.selectedIndex=Math.max(0,cases.selectedIndex-1);update();}};
document.querySelector('#next').onclick=()=>{{cases.selectedIndex=Math.min(cases.length-1,cases.selectedIndex+1);update();}};
</script></html>'''
    (destination / "gallery.html").write_text(page, encoding="utf-8")


def main():
    gp = {(r["fold"], r["seed"]): r["conditions"] for r in load(GP_RESULTS / "cases.json")}
    previous = {}
    for r in load(ACCELERATION_RESULTS / "cases.json"):
        previous.setdefault((r["fold"], r["seed"]), {})[r["condition"]] = r["methods"]
    bundles = []
    for path in sorted(ROOT.glob("*/*/metrics.json")):
        with np.load(path.with_name("masks.npz")) as data:
            bundles.append((load(path), data["masks"]))
    years, counts, _ = load_counts(SOURCE)
    years, logged = years[:-1], np.log(counts[:-1])
    shared = dict(shared_states(bundles, years, logged))
    (DEST / "fields").mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        tasks = []
        for archive, masks in bundles:
            key = archive["test_start"], archive["seed"]
            tasks.append(pool.submit(execute, archive, masks, years, logged, logged.std(axis=0), shared, previous[key], gp[key]))
        for task in as_completed(tasks):
            records = task.result()
            rows.extend(records)
            print(f"Plotted fold {records[0]['fold']}, seed {records[0]['seed']}", flush=True)
    rows.sort(key=lambda r: (r["fold"], r["seed"], CONDITIONS.index(r["condition"])))
    masked = [r for r in rows if r["condition"] != "intact"]
    report = {"masked": summary(masked), "intact": summary([r for r in rows if r["condition"] == "intact"]),
              "by_gap": {c: summary([r for r in masked if r["condition"] == c]) for c in CONDITIONS[1:]},
              "by_fold": {str(f): summary([r for r in masked if r["fold"] == f]) for f in sorted({r["fold"] for r in rows})}}
    for name, payload in (("cases.json", rows), ("summary.json", report)):
        (DEST / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    gallery(rows)
    print(f"Saved {len(rows)} case figures and the gallery")


if __name__ == "__main__":
    main()
