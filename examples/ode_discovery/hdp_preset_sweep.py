"""Compare HDP presets with calibrated and inflated observation covariance."""

import argparse
from itertools import product
from pathlib import Path

from threadpoolctl import threadpool_limits
import torch

from assignment_prior_sweep import DATASETS, SEEDS, run_fit


PRESETS = ("balanced", "more", "max")
SIGMAS = (100., 1.)
GAMMA_PRIOR = 0.0003


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--sigma", nargs="+", type=float, choices=SIGMAS, default=SIGMAS)
    args = parser.parse_args()
    with torch.no_grad(), threadpool_limits(limits=1):
        for seed in args.seeds or SEEDS[args.dataset]:
            name = f"seed_{seed}"
            out = args.out_dir / args.dataset / name
            out.mkdir(parents=True, exist_ok=True)
            for sigma, preset in product(args.sigma, PRESETS):
                path = out / f"sigma_{sigma:g}_{preset}.json"
                run_fit(args.source / name, path, args.dataset, seed, sigma, GAMMA_PRIOR,
                        test=True, hdp_preset=preset)


if __name__ == "__main__":
    main()
