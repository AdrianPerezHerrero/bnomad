"""Fit one full Kato recording. No annotations enter calibration or inference."""
from dataclasses import asdict, dataclass, replace
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from hdpgpc import HDPGPC
from hdpgpc.config import with_koopman_emission
from hdpgpc.emissions import estimate_autoencoder_observation, estimate_koopman_observation
from hdpgpc.experiments import _koopman, records
from hdpgpc.experiments._runs import ExperimentRun, log_configuration, save_results


@dataclass(frozen=True)
class Setting:
    components: int = 10
    sigma: float = 1.
    gamma: float = .1
    preset: str = 'max'

    def __post_init__(self):
        if type(self.components) is not int or self.components < 1:
            raise ValueError('components must be a positive integer')
        if not all(math.isfinite(x) and x > 0 for x in (self.sigma, self.gamma)):
            raise ValueError('D0 multipliers must be positive and finite')


ARMS = ('joint', 'frozen', 'ae')


def recipe(values, grid, arm, setting, seed):
    """Reproduce the original jump-clock recipe, including explicit D0 multipliers."""
    if arm not in ARMS or setting.components >= min(values.shape[:2]):
        raise ValueError('Unknown emission or too many components for this recording')
    args = records.build_parser('celegans', 'autoencoder', defaults=dict(
        offline_strategy='split_merge', split_merge_refine_steps=1, exploration_steps=6,
        iterations=None, max_clusters=None, lds_degrees=5, constant_input=True,
        dynamics_clock='cluster-clock-jump', sigma_mode='shared_diagonal',
        plots=False, epochs=450, calibration_samples=len(values), calibration_sampling='uniform',
        components=setting.components, seed=seed)).parse_args([
            '--noise-base', 'd0', '--sigma-prior', str(setting.sigma),
            '--gamma-prior', str(setting.gamma), '--hdp-preset', setting.preset])
    kwargs = dict(components=args.components, max_samples=len(values), random_state=seed,
                  noise_floor=args.noise_floor)
    if arm == 'ae':
        estimate = estimate_autoencoder_observation(values, grid, epochs=args.epochs,
                                                      noise_structure='diagonal', **kwargs)
        initial = estimate.model
    else:
        initial = estimate_koopman_observation(values, grid, **kwargs)
    config = records.make_config(grid, args, decoder=initial)
    if arm != 'ae':
        scaled = replace(initial, Sigma=config.observation.Sigma_policy.value)
        config = with_koopman_emission(config, scaled, freeze_rotation=arm == 'frozen')
    return args, config, initial


def fit(data_dir, output, worm, arm, setting, seed):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    source = data_dir / f'worm{worm}.npz'
    digest = hashlib.sha256(source.read_bytes() + Path(__file__).read_bytes()).hexdigest()
    settings = dict(worm=worm, arm=arm, seed=seed, neurons='identified', **asdict(setting))
    run = ExperimentRun(output, f'worm{worm}', arm, settings, digest)
    if run.complete():
        return run.path
    with run, np.load(source) as data:
        x = data['x'][:, data['identified']]
        if not np.isfinite(x).all():
            raise ValueError(f'Non-finite features in {source}')
        values = x[..., None]
        grid = np.arange(x.shape[1])[:, None]
        args, config, initial = recipe(values, grid, arm, setting, seed)
        log_configuration(config, args, source=arm)
        model = HDPGPC(config).fit(values, grid=grid)
        meta = dict(settings, sample_rate=float(data['fps']))
        if arm == 'ae':
            codes = (x - initial.offset) @ np.linalg.pinv(initial.C).T
            residual = x - (codes @ initial.C.T + initial.offset)
            meta.update(decoder_is_fixed=True, epochs=args.epochs,
                        reconstruction_r2_in_sample=1 - (residual ** 2).sum() / ((x - x.mean(0)) ** 2).sum())
            np.savez_compressed(run.path / 'ae.npz', codes=codes, C=initial.C, offset=initial.offset)
        else:
            _, _, codes = _koopman.save_fit(model, values, run.path, meta)
        labels = data['labels']
        np.savez_compressed(run.path / 'labels.npz', labels=np.asarray(model.labels_))
        save_results(run, model, values, labels, grid, args, ordered=True, metadata=meta,
                     codes=codes, evaluation_mask=labels != 'nostate', row_metadata=dict(second=data['seconds']))
    return run.path
