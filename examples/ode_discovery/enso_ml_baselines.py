"""Fit the published SAITS and reservoir architectures to the shared ENSO benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from enso_xro_comparison import (FOLDS, GAPS, LEADS, MODES, PLOT_FOLDS, ROOT, SEEDS, TEST_START,
                                 affine_smooth, choose_gp, configure, design, feedback, fixed_gaps,
                                 integrate, read_inputs, score_predictions, validation_score, write_json)


def desn(x, values, end, first):
    """Train two-layer ensembles with the public RC-ENSO constructor and a compact width."""
    from RCENSO import Create_Deep_ESN
    from reservoirpy import verbosity

    verbosity(0)
    X = design(x[:-1], np.arange(len(x)-1))
    y = x[1:]
    rng_seeds = (13, 29, 41)
    best = None
    for ridge in (.03, .3, 2.):
        models = []
        for seed in rng_seeds:
            with redirect_stdout(StringIO()):
                model = Create_Deep_ESN(units=[384, 192], lr=[1, 1], sr=[1, 1], rc_connectivity=[0., 0.],
                                        input_connectivity=[.1, .1], input_scaling=[1., 1.], ridge=ridge,
                                        noise_rc=[.05, 0.], output_dim=x.shape[1], seed=seed,
                                        deep_ip_list=[True, False])
                model.fit(X, y)
            models.append(model)

        def forecast(initial, t, h, models=tuple(models)):
            members = [integrate(lambda z, s: model.run(design(z, s), reset=True), initial, t, h)
                       for model in models]
            return np.mean(members, axis=0)

        loss = validation_score(forecast, values, end, first)
        if best is None or loss < best[0]:
            best = loss, forecast, {"ridge": ridge, "widths": [384, 192], "member_seeds": list(rng_seeds),
                                    "validation_mse": loss}
    return best[1:]


def saits_path(x, seen, reference, end, first, mask_seed, steps):
    import torch
    from modeling.saits import SAITS
    from enso_xro_comparison import seasonal

    torch.set_num_threads(1)
    torch.manual_seed(1223)
    rng = np.random.default_rng(733 + mask_seed)
    window = 72  # longer than the largest 49-month holdout
    count = 16
    model = SAITS(1, 1, window, x.shape[1]+4, 32, 64, 2, 16, 16, .05,
                  input_with_mask=True, param_sharing_strategy="between_group", diagonal_attention_mask=True,
                  MIT=True, device="cpu")
    optim = torch.optim.AdamW(model.parameters(), lr=.001)
    calendar = seasonal(np.arange(first))
    targets = np.column_stack((np.vstack((x, reference[end:first])), calendar))
    available = np.isfinite(targets)
    targets = np.nan_to_num(targets).astype(np.float32)
    left_edges = np.flatnonzero(np.diff(np.r_[False, ~seen[:, 1], False])).reshape(-1, 2)
    lengths = left_edges[:, 1] - left_edges[:, 0]
    valid_right = first - window
    valid_index = valid_right + np.arange(window)[None, :]
    valid_index = np.repeat(valid_index, len((3, 6, 12, 18)), axis=0)
    validation_holdout = np.zeros((len(valid_index), window), dtype=bool)
    for i, width in enumerate((3, 6, 12, 18)):
        pos = (window + (end-valid_right)-width)//2
        validation_holdout[i, pos:pos+width] = True

    def batch(indices, holdout=None):
        train_mask = available[indices].copy()
        output = {"X_holdout": torch.from_numpy(targets[indices])}
        if holdout is not None:
            indication = np.zeros_like(train_mask)
            indication[:, :, 1] = holdout & train_mask[:, :, 1]
            train_mask &= ~indication
            output["indicating_mask"] = torch.from_numpy(indication.astype(np.float32))
        output["X"] = torch.from_numpy(targets[indices] * train_mask)
        output["missing_mask"] = torch.from_numpy(train_mask.astype(np.float32))
        return output

    validation_batch = batch(valid_index, validation_holdout)
    best = None
    for i in range(steps):
        model.train()
        indices = rng.integers(0, end-window+1, size=count)[:, None] + np.arange(window)
        widths = rng.choice(np.r_[lengths, 3, 6, 12, 18], size=count)
        start = rng.integers(3, window-2-widths)
        artificial = (np.arange(window) >= start[:, None]) & (np.arange(window) < (start+widths)[:, None])
        result = model(batch(indices, artificial), "train")
        loss = result["reconstruction_loss"] + result["imputation_loss"]
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optim.step()
        if (i+1) % 20 == 0 or i+1 == steps:
            model.eval()
            with torch.no_grad():
                val = float(model(validation_batch, "val")["imputation_MAE"])
            if best is None or val < best[0]:
                best = val, i+1, {key: value.clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best[2])
    model.eval()
    start = np.unique(np.r_[np.arange(0, end-window+1, 6), end-window])
    indices = start[:, None] + np.arange(window)
    with torch.no_grad():
        estimated = model.impute(batch(indices))[0].numpy()[:, :, 1]
    weights = np.sin(np.pi * (np.arange(window)+.5)/window)**2
    total = np.bincount(indices.ravel(), weights=(estimated*weights).ravel(), minlength=end)
    norm = np.bincount(indices.ravel(), weights=np.tile(weights, len(start)), minlength=end)
    path = x.copy()
    path[~seen[:, 1], 1] = (total/norm)[~seen[:, 1]]
    return path, {"validation_mae_standardized": best[0], "step": best[1], "context_months": window}


def case(task):
    root, fold, condition, seed, saits_steps = task
    configure(root)
    sys.path.insert(0, str((root / "data" / "SAITS").resolve()))
    with threadpool_limits(1):
        dates, physical = read_inputs(root)
        first = int(np.searchsorted(dates, np.datetime64(TEST_START[fold])))
        end, last = first-24, first+36
        seen = np.ones((end, len(MODES)), dtype=bool)
        if seed is not None:
            seen[:, 1] = fixed_gaps(end, GAPS[condition], seed)
        center = np.array([physical[:end][seen[:, j], j].mean() for j in range(len(MODES))])
        scale = np.array([physical[:end][seen[:, j], j].std() for j in range(len(MODES))])
        values = (physical-center)/scale
        x = np.where(seen, values[:end], np.nan)
        affine = affine_smooth(x, seen)[0]
        origin = np.arange(first-1, last-1)
        t = np.arange(end)
        interpolated = x.copy()
        retained = seen[:, 1]
        interpolated[:, 1] = np.interp(t, t[retained], x[retained, 1])
        forecasts = {}
        result = {"fold": fold, "condition": condition, "seed": seed, "forecasts": forecasts, "gap": {}, "figure": {}}
        if seed is not None:
            saits, result["saits_fit"] = saits_path(x, seen, values, end, first, seed, saits_steps)
            gp, rhs, gp_info, _ = choose_gp(saits, np.ones_like(seen), values, end, first)
            forecasts["saits_gp"] = {"lead": score_predictions(gp(values[origin], origin, max(LEADS)), origin, last,
                                                              values, scale, center), "fit": gp_info,
                                    "feedback": feedback(rhs, values, x, seen, first, last, scale)}
            error = (saits[~retained, 1] - values[:end][~retained, 1])*scale[1]
            result["gap"]["saits"] = float(np.sqrt(np.mean(error**2)))
            if fold in PLOT_FOLDS and condition == "long" and seed == SEEDS[0]:
                result["figure"]["gap_paths"] = {"saits": (saits[:, 1]*scale[1] + center[1]).tolist()}
        for name, path in (("desn", interpolated), ("affine_desn", affine)):
            predict, cfg = desn(path, values, end, first)
            p = predict(values[origin], origin, max(LEADS))
            forecasts[name] = {"lead": score_predictions(p, origin, last, values, scale, center),
                               "fit": cfg, "feedback": None}
        write_json(root / "ml_cases" / f"{fold}_{condition}_{seed}.json", result)
        return fold, condition, seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=FOLDS)
    parser.add_argument("--seeds", type=int, nargs="+", default=(SEEDS[0],))
    parser.add_argument("--saits-steps", type=int, default=180)
    args = parser.parse_args()
    directory = args.root / "ml_cases"
    directory.mkdir(parents=True, exist_ok=True)
    tasks = [(args.root, year, condition, seed, args.saits_steps) for year in args.folds
             for condition, seed in [("intact", None), *product(GAPS, args.seeds)]]
    with ProcessPoolExecutor(max_workers=args.workers) as runner:
        for completed in runner.map(case, tasks):
            print(*completed, flush=True)
    write_json(directory / "settings.json", {"saits_steps": args.saits_steps})


if __name__ == "__main__":
    main()
