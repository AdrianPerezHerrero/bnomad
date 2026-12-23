"""Offline protocol checks plus a smoke test for locally prepared recordings."""
from contextlib import redirect_stderr
from io import BytesIO, StringIO
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from hdpgpc.datasets import celegans
from hdpgpc.experiments.celegans import prior_grid
from hdpgpc.experiments.celegans.fit import ARMS, Setting, recipe
from hdpgpc.experiments.celegans.metrics import scores
from hdpgpc.experiments.celegans.prior_grid import GRID, HDP_PRESETS, rank
from hdpgpc.experiments.celegans.run import MEASURES, plan, select, summarize


class BenchmarkTests(unittest.TestCase):
    def test_bad_download_never_enters_cache(self):
        with TemporaryDirectory() as tmp, patch.object(celegans, 'urlopen', return_value=BytesIO(b'incomplete')):
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                celegans.download_celegans(tmp)
            self.assertFalse(list(Path(tmp).iterdir()))

    @unittest.skipUnless((celegans.DATA / 'worm1.npz').exists(), 'Run python -m hdpgpc.datasets.celegans')
    def test_prepared_recordings(self):
        for w, (frames, cells) in enumerate([(3137, 38), (3134, 44), (3059, 32), (3311, 47), (3021, 31)], 1):
            with self.subTest(worm=w), np.load(celegans.DATA / f'worm{w}.npz') as record:
                traces = record['x'][:, record['identified']]
                self.assertEqual(traces.shape, (frames, cells))
                np.testing.assert_allclose(traces.mean(0), 0, atol=1e-10)
                np.testing.assert_allclose(traces.std(0), 1)
                self.assertGreater(record['fps'].item(), 0)
                codes = np.unique(record['labels'], return_inverse=True)[1]
                self.assertEqual(scores(record['labels'], codes, record['seconds'])['ari'], 1.)
                if w == 1:
                    recipe(traces[:100, :, None], np.arange(cells)[:, None], 'joint', Setting(), 42)

    def test_prior_grid_is_factorial_and_contains_the_reference(self):
        self.assertEqual(GRID[0], Setting())
        expected = {Setting(10, s, g, p) for s, g, p in
                    product([.1, 1., 3.], [.01, .1, 1.], HDP_PRESETS)}
        self.assertEqual(set(GRID), expected)
        self.assertEqual(len(GRID), len(expected))

    def test_prior_ranking_pairs_worms_and_rejects_bad_designs(self):
        rows = [dict(candidate=i, worm=w, **dict.fromkeys(MEASURES, value))
                for i, pair in enumerate([(.1, .9), (.6, .6), (.5, .7)])
                for w, value in enumerate(pair, 1)]
        table = rank(rows[::-1], GRID[:3])
        self.assertEqual(table.candidate.tolist(), [1, 2, 0])
        self.assertAlmostEqual(table.iloc[0].ari, .6)
        self.assertAlmostEqual(table.iloc[-1].ari_worm2, .9)
        for bad in [rows[:-1], [*rows, rows[0]], [*rows[:-1], dict(rows[-1], worm=3)],
                    [*rows[:-1], dict(rows[-1], ari=np.nan)]]:
            with self.assertRaises(ValueError):
                rank(bad, GRID[:3])

    def test_prior_evaluation_rejects_a_different_winner(self):
        rows = pd.DataFrame([dict(candidate=i, worm=w, **dict.fromkeys(MEASURES, 1 / (i + w)))
                             for i in range(len(GRID)) for w in (1, 2)])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for w in (1, 2):
                (root / f'worm{w}.npz').write_bytes(b'test')
            spec = prior_grid.design(root)
            manifest = root / 'design.json'
            manifest.write_text(json.dumps(spec))
            rows.to_csv(root / 'tuning.csv', index=False)
            ranking = rank(rows, GRID)
            changed = prior_grid.selection_record(manifest, ranking.iloc[1:], spec)
            (root / 'selection.json').write_text(json.dumps(changed))
            args = ['prior_grid.py', 'evaluate', '--data', tmp, '--output', tmp]
            with patch('sys.argv', args), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                prior_grid.main()
            self.assertIn('Selection does not match', err.getvalue())

    def test_exclude_ambiguous_frames_and_never_match_across_gaps(self):
        y = ['slow', 'fwd', 'nostate', 'dt', 'dt', 'dt']
        pred = [4, 4, 8, 2, 9, 9]
        result = scores(y, pred, np.arange(6) * .1)
        self.assertEqual(result['reference_switches'], 1)
        self.assertEqual(result['switches'], 1)
        self.assertEqual(result['f1_1s'], 0)
        self.assertEqual(result['matched'], 3 / 5)
        self.assertEqual(result['turn_recall'], 1)
        self.assertEqual(scores(y, [2, 9, 9, 4, 4, 4], np.arange(6))['ari'], 1.)

    def test_real_times_and_one_to_one_matching(self):
        result = scores(['slow', 'fwd', 'fwd', 'fwd'], [0, 0, 1, 0], np.array([0., .1, .9, 1.]))
        self.assertEqual(result['f1_0.5s'], 0.)
        self.assertAlmostEqual(result['f1_1s'], 2 / 3)

    def test_lock_excludes_tuning_worms_and_rejects_reselection(self):
        lock = dict(worms=[1, 3], seeds=[42], selected={'gamma': 1.})
        self.assertEqual(plan('evaluate', None, None, None, lock), ([2, 4, 5], [42], [Setting(gamma=1.)]))
        for worms, grid, saved in [([1, 2], None, lock), ([2], [], lock), ([2], None, None)]:
            with self.assertRaises(ValueError):
                plan('evaluate', worms, None, grid, saved)

    def test_selection_uses_all_seeds_and_worms_only_for_joint(self):
        grid, worms, seeds = [Setting(), Setting(6)], [1, 2], [0, 1]
        rows = []
        for i, arm, w, seed in product(range(2), ARMS, worms, seeds):
            value = (float(seed == 0 and w == 1) if i == 0 else .3) if arm == 'joint' else 1. - i
            rows.append(dict(candidate=i, arm=arm, worm=w, seed=seed, **dict.fromkeys(MEASURES, value)))
        summary = summarize(rows, grid, worms, seeds)
        best = select(summary, grid)
        self.assertEqual(best['joint']['components'], 6)
        self.assertEqual(best['ae']['components'], 10)
        self.assertEqual(best['frozen']['components'], 10)
        self.assertEqual(len(summary), 6)
        with self.assertRaises(ValueError):
            summarize(rows[:-1], grid, worms, seeds)

    def test_rotation_is_only_recipe_difference_and_d0_multipliers_apply(self):
        x = np.random.default_rng(42).normal(size=(30, 5, 1))
        grid = np.arange(5)[:, None]
        setting = Setting(2, 3., 1.)
        joint, frozen = [recipe(x, grid, arm, setting, 42)[1] for arm in ('joint', 'frozen')]
        self.assertEqual((joint.noise_prior.sigma, joint.noise_prior.gamma), (3., 1.))
        self.assertEqual(joint.dynamics.clock, 'cluster-clock-jump')
        config = frozen.to_dict()
        self.assertTrue(config['observation'].pop('koopman_freeze_rotation'))
        self.assertEqual(config, joint.to_dict())
