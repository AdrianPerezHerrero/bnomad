"""Test coupled smoothing and numerical dynamics on LSTNet Exchange-Rate."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from enso_benchmark import affine_smooth, masked_rts, ode_step, write_json
from enso_xro_comparison import integrate
from gap_length_benchmark import fixed_gaps
from gp_reconstruction import VectorFieldGP, field_covariance, space_filling, temporal_operator
from run_full_benchmark import RESULTS


HOME = RESULTS / "currency_pilot"
SOURCE = "exchange_rate.txt.gz"
HASH = "6a4fbb561dcdee43f071a83badbeec9223a335552278348656738b556f1c2e9d"
CURRENCIES = ("AUD", "GBP", "CAD", "CHF", "CNY", "JPY", "NZD", "SGD")
TARGETS = (0, 5)
FOLDS = (4200, 5400, 6600)
SEEDS = (0, 7, 23)
TRAIN, VALIDATE, TEST = 480, 96, 180
LEADS = (1, 5, 20)
GAPS = {"short": 24, "medium": 8, "long": 3}
OBS_SD = .02
COLORS = {"linear": "#8b7d6c", "coupled": "#00667f", "diagonal": "#ba704c", "fixed_diagonal": "#ac806d",
          "random_walk_bridge": "#755b9b", "direct_gp": "#90813e", "affine_gp": "#00667f",
          "bridge_gp": "#755b9b", "affine_only": "#6d9287", "persistence": "#606469"}
LABELS = {"linear": "Log-linear interpolation", "coupled": "Coupled Affine RTS", "diagonal": "Diagonal RTS",
          "fixed_diagonal": "Off-diagonals removed", "random_walk_bridge": "Correlated random-walk bridge",
          "direct_gp": "Direct GP", "affine_gp": "Affine RTS + GP", "bridge_gp": "Random-walk bridge + GP",
          "affine_only": "Affine transition", "persistence": "Persistence"}


def read_data(root):
    source = root / "data" / SOURCE
    if sha256(source.read_bytes()).hexdigest() != HASH:
        raise ValueError("Unexpected Exchange-Rate archive")
    rate = np.loadtxt(source, delimiter=",")
    if rate.shape != (7588, 8) or not np.isfinite(rate).all() or (rate <= 0).any():
        raise ValueError("Expected the 7,588 by 8 positive-rate matrix")
    return np.log(rate)


def temporal_track(x, mask, width):
    t = np.arange(len(x), dtype=float)
    tracks, slopes = np.empty_like(x), np.empty_like(x)
    for j in range(x.shape[1]):
        seen = mask[:, j]
        position, velocity, *_ = temporal_operator(t[seen], width, OBS_SD**2, query=t)
        tracks[:, j] = position @ x[seen, j]
        slopes[:, j] = velocity @ x[seen, j]
    return tracks, slopes


def likelihood_fit(x, slopes):
    indices = space_filling(x, 120)
    centres = x[indices]
    centred = slopes[indices] - slopes[indices].mean(axis=0)
    best = None
    for length, ridge in product((1.2, 2.5, 5., 10.), (.01, .1, 1.)):
        K = field_covariance(centres, centres, length, "matern32")
        K.flat[::len(K)+1] += ridge
        factor = cho_factor(K, lower=True)
        weights = cho_solve(factor, centred)
        variance = np.mean(centred * weights, axis=0).clip(1e-16, None)
        n, d = centred.shape
        loss = 2*d*np.log(factor[0].diagonal()).sum() + n*np.log(variance).sum()
        if best is None or loss < best[0]:
            best = loss, length, ridge
    _, length, ridge = best
    return VectorFieldGP.fit(x, slopes, length, ridge, indices, kernel="matern32")


def gp_rollout(field, initial, origin):
    def rhs(x, _):
        return field.predict(x)

    return integrate(lambda x, t: ode_step(rhs, x, t), initial, origin, max(LEADS), state_limit=np.inf)


def choose_gp(x, mask, values, target):
    valid = np.arange(TRAIN-1, TRAIN + VALIDATE - max(LEADS))
    complete = mask.all(axis=1)
    best = None
    for width in (1.5, 3., 6.):
        track, slopes = temporal_track(x, mask, width)
        field = likelihood_fit(track[complete], slopes[complete])
        rollouts = gp_rollout(field, values[valid], valid)
        errors = [np.mean((rollouts[:, h, target] - values[valid+h, target])**2) for h in LEADS]
        loss = float(np.mean(errors)) if np.isfinite(errors).all() else 1e6
        if best is None or loss < best[0]:
            best = loss, field, width
    return best[1:]


def plot_field_data(field, values, seen, center, scale, target, test):
    partner = 6 if target == 0 else 0
    ids = [target, partner]
    retained = values[:TRAIN][seen.all(axis=1)]
    q = np.median(retained, axis=0)
    domain = np.vstack((retained, values[test]))[:, ids]
    low, high = domain.min(axis=0)-.1, domain.max(axis=0)+.1
    grids = np.meshgrid(*(np.linspace(a, b, 25) for a, b in zip(low, high)))
    points = np.column_stack([grid.ravel() for grid in grids])
    query = np.tile(q, (len(points), 1))
    query[:, ids] = points
    derivative = field.predict(query)[:, ids] * scale[ids] * 100
    points = np.exp(points*scale[ids]+center[ids])
    # Convert log tendencies to the level-coordinate arrows used in the plot.
    return {"level": points.tolist(), "velocity": (points*derivative/100).tolist(),
            "support_distance": cdist(query, retained).min(axis=1).tolist(), "pair": ids}


def run_case(task):
    root, fold, target, condition, seed = task
    with threadpool_limits(1):
        start = fold - VALIDATE - TRAIN
        raw = read_data(root)[start:fold+TEST]
        visible = np.ones((TRAIN, raw.shape[1]), dtype=bool)
        visible[:, target] = fixed_gaps(TRAIN, GAPS[condition], seed)
        hidden = ~visible[:, target]
        count = len(CURRENCIES)
        center = np.array([raw[:TRAIN, j][visible[:, j]].mean() for j in range(count)])
        scale = np.array([raw[:TRAIN, j][visible[:, j]].std() for j in range(count)])
        if (scale <= 0).any():
            raise ValueError("A training currency is constant")
        values = (raw - center)/scale
        x = np.where(visible, values[:TRAIN], np.nan)
        affine, A, b, info = affine_smooth(x, visible, iterations=12, diagnostics=True, observation_sd=OBS_SD)
        diagonal, *_ = affine_smooth(x, visible, structure="diagonal", iterations=12, observation_sd=OBS_SD)
        A_diag = np.diag(np.diag(A))
        no_cross, *_ = masked_rts(x, visible, A_diag, b, info["Q"], info["R"])
        # Static return correlation can explain gap recovery even with no learned lagged coupling.
        complete = visible.all(axis=1)
        paired = complete[:-1] & complete[1:]
        Q_walk = np.cov(np.diff(values[:TRAIN], axis=0)[paired].T) + 1e-7*np.eye(count)
        bridge, *_ = masked_rts(x, visible, np.eye(count), np.zeros(count), Q_walk, info["R"])
        tick = np.arange(TRAIN)
        observed = visible[:, target]
        linear = np.interp(tick, tick[observed], x[observed, target])
        scale_bp = 100*scale[target]
        paths = {"linear": linear, "coupled": affine[:, target], "diagonal": diagonal[:, target],
                 "fixed_diagonal": no_cross[:, target], "random_walk_bridge": bridge[:, target]}
        finite_difference = (values[2:TRAIN, target] - values[:TRAIN-2, target])/2
        interior = hidden[:-2] & hidden[1:-1] & hidden[2:]
        row = {"fold": fold, "target": CURRENCIES[target], "condition": condition, "seed": seed,
               "train_range": [start, start+TRAIN], "validation_range": [start+TRAIN, fold],
               "test_range": [fold, fold+TEST], "gap_ticks": np.flatnonzero(hidden).tolist(),
               "gap_rmse": {}, "gap_tendency_rmse": {}, "forecast_rmse": {}, "fits": {}}
        example = condition == "long" and seed == 0 and fold == FOLDS[-1]
        if example:
            row["figure"] = {"gap_paths": {k: np.exp(v*scale[target]+center[target]).tolist() for k, v in paths.items()},
                             "fields": {}, "forecast": {}}
        for name, path in paths.items():
            row["gap_rmse"][name] = float(scale_bp*np.sqrt(np.mean((path[hidden]-values[:TRAIN,target][hidden])**2)))
            slopes = (path[2:] - path[:-2])/2
            row["gap_tendency_rmse"][name] = float(scale_bp*np.sqrt(np.mean((slopes[interior]-finite_difference[interior])**2)))
        first = TRAIN + VALIDATE
        origin = np.arange(first-1, len(values)-max(LEADS))
        forecasts = {"persistence": np.repeat(values[origin,None], 1+max(LEADS), axis=1),
                     "affine_only": integrate(lambda z, _: z @ A.T + b, values[origin], origin, max(LEADS),
                                              state_limit=np.inf)}
        all_seen = np.ones_like(visible)
        for name, track, mask in (("direct_gp", x, visible), ("affine_gp", affine, all_seen), ("bridge_gp", bridge, all_seen)):
            field, width = choose_gp(track, mask, values, target)
            forecasts[name] = gp_rollout(field, values[origin], origin)
            row["fits"][name] = {"time_width": width, "state_width": float(field.length), "ridge": field.ridge}
            if example:
                row["figure"]["fields"][name] = plot_field_data(field, values, visible, center, scale, target, np.arange(first,len(values)))
        for name, predictions in forecasts.items():
            row["forecast_rmse"][name] = {}
            for h in LEADS:
                pred = predictions[:, h, target]
                valid = np.isfinite(pred)
                score = None if not valid.all() else float(scale_bp*np.sqrt(np.mean((pred-values[origin+h,target])**2)))
                row["forecast_rmse"][name][str(h)] = {"error": score, "complete": int(valid.sum()), "count": len(valid)}
            if example:
                row["figure"]["forecast"][name] = {"target_tick": (origin+5+start).tolist(),
                                                     "pred": np.exp(predictions[:,5,target]*scale[target]+center[target]).tolist()}
        correlations = Q_walk[target] / np.sqrt(Q_walk[target, target] * Q_walk.diagonal())
        row["return_correlations"] = dict(zip(CURRENCIES, correlations.tolist()))
        return row


def summarize(rows):
    groups = {}
    for target in ("all", *(CURRENCIES[j] for j in TARGETS)):
        selected = [r for r in rows if target == "all" or target == r["target"]]
        result = groups[target] = {"cases": len(selected), "gaps": {}, "forecasts": {}}
        for gap in (*GAPS, "all"):
            subset = [r for r in selected if gap == "all" or gap == r["condition"]]
            metrics = result["gaps"][gap] = {"cases": len(subset), "methods": {}}
            for name in subset[0]["gap_rmse"]:
                errors = np.array([r["gap_rmse"][name] for r in subset])
                slopes = [r["gap_tendency_rmse"][name] for r in subset]
                base = np.array([r["gap_rmse"]["coupled"] for r in subset])
                metrics["methods"][name] = {"median_rmse": float(np.median(errors)), "median_tendency_rmse": float(np.median(slopes)),
                                            "coupled_wins": int(np.count_nonzero(base < errors))}
        for name in selected[0]["forecast_rmse"]:
            method = result["forecasts"][name] = {}
            for h in LEADS:
                fits = [(r["forecast_rmse"][name][str(h)]["error"], r["forecast_rmse"]["persistence"][str(h)]["error"])
                        for r in selected]
                complete = np.array([p for p in fits if p[0] is not None]).reshape(-1,2)
                method[str(h)] = {"complete": len(complete), "median_rmse": float(np.median(complete[:,0])) if len(complete) else None,
                                  "wins_vs_persistence": int(np.count_nonzero(complete[:,0] < complete[:,1])),
                                  "median_skill": float(np.median(1-complete[:,0]/complete[:,1])) if len(complete) else None}
    return groups


def figures(out, rates, rows, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(1, 3, figsize=(13.9,4.65), layout="constrained")
    for panel, name in zip(ax[:2], (CURRENCIES[j] for j in TARGETS)):
        for method in ("linear", "diagonal", "fixed_diagonal", "coupled", "random_walk_bridge"):
            panel.plot(list(GAPS), [summary[name]["gaps"][g]["methods"][method]["median_rmse"] for g in GAPS], "o-",
                       color=COLORS[method], label=LABELS[method])
        panel.set(title=f"{name} gap reconstruction", ylabel="Median error (log percentage points)")
    ax[0].legend(fontsize=8, frameon=False)
    for method in summary["all"]["forecasts"]:
        stats = summary["all"]["forecasts"][method]
        ax[2].plot(LEADS, [stats[str(h)]["median_rmse"] for h in LEADS], "o-", color=COLORS[method], label=LABELS[method])
    ax[2].set(title="Held-out FX forecasts", ylabel="Median error (log percentage points)", xlabel="Lead (observations)", xticks=LEADS)
    ax[2].legend(fontsize=8, frameon=False)
    for panel in ax:
        panel.grid(alpha=.2)
    fig.savefig(out / "scores.png", dpi=175)
    plt.close(fig)

    selected = [r for r in rows if "figure" in r]
    fig, axes = plt.subplots(2, 2, figsize=(12.6,7.6), layout="constrained")
    field_fig, field_axes = plt.subplots(2, 3, figsize=(13.3,7.3), layout="constrained")
    for row, (gap_ax, forecast_ax), panels in zip(selected, axes, field_axes):
        target = CURRENCIES.index(row["target"])
        start = row["train_range"][0]
        f = row["figure"]
        missing = np.asarray(row["gap_ticks"])
        gap = np.split(missing, np.flatnonzero(np.diff(missing)>1)+1)[1]
        ticks = np.arange(gap[0]-12,gap[-1]+13)
        test = np.arange(*row["test_range"])
        gap_ax.plot(ticks+start,rates[ticks+start,target],"k--",lw=1.45,label="Archived rate")
        for method in ("coupled", "diagonal", "random_walk_bridge"):
            gap_ax.plot(ticks+start, np.asarray(f["gap_paths"][method])[ticks],color=COLORS[method],label=LABELS[method],lw=1.45)
        gap_ax.axvspan(gap[0]+start,gap[-1]+start,color="#dfeaf0",zorder=0)
        gap_ax.set(title=f"{row['target']} · one 48-observation training gap", ylabel=f"{row['target']} rate")
        forecast_ax.plot(test,rates[test,target],"k-",lw=1.55,label="Archived rate")
        for method in ("affine_gp", "direct_gp", "bridge_gp", "persistence"):
            chart = f["forecast"][method]
            forecast_ax.plot(chart["target_tick"],chart["pred"],color=COLORS[method],label=LABELS[method],lw=1.18)
        forecast_ax.set(title=f"{row['target']} · held-out 5-observation forecasts", ylabel=f"{row['target']} rate")
        for plot in (gap_ax, forecast_ax):
            plot.set(xlabel="Archive row")
            plot.grid(alpha=.2)
        for name, ax_plot in zip(("direct_gp","affine_gp","bridge_gp"), panels):
            data = f["fields"][name]
            a,b = data["pair"]
            pos, speed = np.asarray(data["level"]), np.asarray(data["velocity"])
            axis_scale = np.ptp(pos, axis=0)
            norm = np.maximum(np.linalg.norm(speed/axis_scale, axis=1),1e-8)
            ax_plot.contourf(*(axis.reshape(25,25) for axis in pos.T),np.asarray(data["support_distance"]).reshape(25,25),
                             levels=[0.,1.5],colors=["#e1ebee"])
            ax_plot.quiver(*pos.T, *(speed/norm[:,None]).T, color=COLORS[name], width=.003, angles="xy",
                           scale_units="xy", scale=30.,alpha=.66)
            ax_plot.plot(*rates[test][:,[a,b]].T,color="#252a2e",lw=1.08)
            ax_plot.scatter(*rates[test[0],[a,b]],color="#252a2e",edgecolor="white",marker="s",s=36,zorder=5)
            ax_plot.set(title=LABELS[name],xlabel=f"{CURRENCIES[a]} rate",ylabel=f"{CURRENCIES[b]} rate")
    axes[0,0].legend(fontsize=8,frameon=False)
    axes[0,1].legend(fontsize=8,frameon=False,ncols=2)
    field_fig.suptitle("Conditional GP tendency fields with the held-out exchange-rate paths",fontsize=15)
    field_fig.legend(handles=[Line2D([0],[0],color="#252a2e",label="Observed path"),
                              Patch(facecolor="#e1ebee",label="Near complete training states")],
                     loc="outside lower center",ncols=2,frameon=False)
    fig.savefig(out / "gap_and_forecast_examples.png",dpi=170)
    field_fig.savefig(out / "conditional_fields.png",dpi=175)
    plt.close(fig)
    plt.close(field_fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HOME)
    parser.add_argument("--workers",type=int,default=5)
    args = parser.parse_args()
    tasks = [(args.root,*z) for z in product(FOLDS,TARGETS,GAPS,SEEDS)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as runner:
        for row in runner.map(run_case,tasks):
            rows.append(row)
            print(row["fold"],row["target"],row["condition"],row["seed"],flush=True)
    summary = summarize(rows)
    write_json(args.root / "results.json", {"source_sha256": HASH,"rows":rows,"summary":summary})
    figures(args.root,np.exp(read_data(args.root)),rows,summary)


if __name__ == "__main__":
    main()
