"""One recipe runs under every inference schedule.

A configuration preset is written once and fitted offline (legacy or
split_merge) or online (online, online_fast). Combinations that are not natural
extensions of a preset are rejected by validation; they are listed in REJECTED
with the reason, so the supported boundary is stated in one place.
"""
import contextlib
import io
import unittest
from dataclasses import replace

import numpy as np

from hdpgpc import HDPGPC
from hdpgpc.config import (NoisePolicyConfig, with_fixed_observation_model, with_lds_preset,
                           with_mfa_emission)
from hdpgpc.emissions import estimate_pca_observation
from hdpgpc.emissions._fixed_observation import AffineGaussianObservation
from hdpgpc.examples import configuration

SCHEDULES = {
    'legacy': dict(schedule='offline', offline_strategy='legacy'),
    'split_merge': dict(schedule='offline', offline_strategy='split_merge'),
    'online': dict(schedule='online', offline_strategy='legacy'),
    'online_fast': dict(schedule='online_fast', offline_strategy='legacy'),
}
# An ordered (left-to-right) chain is not a plain extension of the other schedules:
# the legacy optimizer re-sorts clusters by mass, and online messages would need
# a newborn state reachable only from the last state of the chain.
LEFT_TO_RIGHT = 'left_to_right currently requires'
REJECTED = {
    ('left_to_right', 'legacy'): LEFT_TO_RIGHT,
    ('left_to_right', 'online'): LEFT_TO_RIGHT,
    ('left_to_right', 'online_fast'): LEFT_TO_RIGHT,
}


def switching(n=18, points=6, outputs=1, seed=3):
    """Three waveform regimes in six runs, so regimes recur after other regimes."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, 1, points)
    shapes = [2 * np.sin(2 * np.pi * grid), -2 * np.sin(2 * np.pi * grid),
              2 * np.exp(-((grid - .5) / .15) ** 2)]
    regimes = np.repeat([0, 1, 0, 2, 1, 2], n // 6)
    data = np.asarray([shapes[r] + rng.normal(0, .05, points) for r in regimes])
    if outputs == 2:
        return np.stack([data, .7 * data[:, ::-1] + .02], axis=-1)
    return data[:, :, None]


def recipe(schedule, data, hard=True):
    c = configuration('offline')
    grid = np.arange(data.shape[1], dtype=float)[:, None]
    online = SCHEDULES[schedule]['schedule'] != 'offline'
    return replace(c, verbose='silent', x_basis=grid,
                   alignment=replace(c.alignment, x_basis_warp=grid),
                   hdp=replace(c.hdp, max_models=3),
                   inference=replace(c.inference, **SCHEDULES[schedule], hard_assignments=hard,
                                     n_explore_steps=2, it_limit=None if online else 1))


def section(c, **sections):
    """Replace several sections at once; validation sees only the final recipe."""
    return replace(c, **{k: replace(getattr(c, k), **v) for k, v in sections.items()})


def decoder(data, components=2):
    grid = np.arange(data.shape[1], dtype=float)[:, None]
    estimate = estimate_pca_observation(data, grid, components=components)
    return AffineGaussianObservation(C=estimate.components, Sigma=estimate.residual_covariance,
                                     observation_grid=estimate.grid, offset=estimate.mean,
                                     latent_covariance=np.diag(estimate.latent_variances))


PRESETS = {
    'default': lambda c, d: c,
    'static': lambda c, d: section(c, dynamics=dict(model_type='static')),
    'warp_gp': lambda c, d: section(c, inference=dict(warp=True), alignment=dict(policy='gp')),
    'multi_output': lambda c, d: section(c, multi_output=dict(n_outputs=2, use_snr=True)),
    'batch_update': lambda c, d: section(c, dynamics=dict(lds_update='conjugate_batch')),
    'physical_clock': lambda c, d: section(c, dynamics=dict(clock='physical-clock')),
    'left_to_right': lambda c, d: section(c, hdp=dict(transition_topology='left_to_right')),
    'lds_shared_all': lambda c, d: with_lds_preset(c, 'shared_all'),
    'affine': lambda c, d: with_fixed_observation_model(
        c, decoder(d), sigma_policy=NoisePolicyConfig(mode='cluster')),
    'affine_jump': lambda c, d: section(with_fixed_observation_model(c, decoder(d)),
                                        dynamics=dict(clock='cluster-clock-jump'),
                                        alignment=dict(policy='none')),
    'mfa': lambda c, d: with_mfa_emission(c, decoder(d)),
    'mfa_dynamic': lambda c, d: with_mfa_emission(c, decoder(d), dynamic=True),
    'mfa_shared': lambda c, d: with_mfa_emission(c, decoder(d), shared=True),
}


def fit(preset, schedule, hard=True):
    data = switching(outputs=2 if preset == 'multi_output' else 1)
    model = HDPGPC(PRESETS[preset](recipe(schedule, data, hard), data))
    with contextlib.redirect_stdout(io.StringIO()):
        model.fit(data)
    return model, data


class ScheduleCompatibilityTests(unittest.TestCase):
    def test_every_preset_runs_under_every_schedule(self):
        for preset in PRESETS:
            for schedule in SCHEDULES:
                with self.subTest(preset=preset, schedule=schedule):
                    reason = REJECTED.get((preset, schedule))
                    if reason is not None:
                        with self.assertRaisesRegex(ValueError, reason):
                            fit(preset, schedule)
                        continue
                    model, data = fit(preset, schedule)
                    self.assertEqual(len(model.labels_), len(data))
                    backend = model._backend
                    # online_fast keeps -inf scores for clusters born later, by design.
                    for name in ('resp_last', 'q_last'):
                        value = getattr(backend, name, None)
                        if value is not None:
                            self.assertFalse(bool(np.isnan(np.asarray(value.detach().cpu())).any()), name)

    def test_jump_clock_transitions_link_only_adjacent_members(self):
        for schedule in SCHEDULES:
            with self.subTest(schedule=schedule):
                model, _ = fit('affine_jump', schedule)
                bouts = 0
                for emission in model._backend.gpmodels[0]:
                    pairs = sum(b == a + 1 for a, b in zip(emission.indexes, emission.indexes[1:]))
                    bouts += len(emission.indexes) - pairs
                    gain = float(emission.internal_params.n0 - emission.free_deg_MNIV)
                    self.assertAlmostEqual(gain, pairs, places=9)
                self.assertGreater(bouts, len(model._backend.gpmodels[0]))


if __name__ == '__main__':
    unittest.main()
