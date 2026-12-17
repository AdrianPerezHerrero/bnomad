"""Regression checks for the alternating affine Koopman emission."""
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from hdpgpc import HDPGPC
from hdpgpc.emissions import GaussianProcessEmission, KoopmanAutoencoder, estimate_linear_prediction_observation
from hdpgpc.emissions._koopman import _feedback
from hdpgpc.experiments import calms21, cas_colon, records, _image_sequences
from hdpgpc.experiments._runs import ExperimentRun, experiment_settings


class KoopmanTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).standard_normal((42, 6))
        self.grid = np.arange(6)[:, None]
        self.args = records.build_parser('mitbih', 'autoencoder').parse_args(
            '--offline-strategy split_merge --iterations 2 --max-clusters 2 --exploration-steps 1 '
            '--sigma-prior .3 --constant-input --dynamics-clock cluster-clock-jump --verbose silent'.split())

    def build(self, decoder):
        return records.make_config(self.grid, self.args, decoder=decoder)

    def test_matched_refits_and_exact_incoming_loss(self):
        trainer = KoopmanAutoencoder(self.x, self.grid, components=2, epochs=8,
            prediction_weight=.7, posterior_weight=.2, segment_ids=np.arange(len(self.x)) // 8)
        builds = []
        def build(decoder):
            builds.append(decoder)
            return self.build(decoder)
        fit = trainer.fit(build, rounds=2)
        self.assertGreater(fit.steps[0].best_iteration, 0)
        self.assertEqual(len(builds), 1 + sum(step.best_iteration > 0 for step in fit.steps))
        self.assertIs(fit.observation, builds[-1])
        obs = fit.model.config.observation
        np.testing.assert_array_equal(obs.C_policy.value, fit.observation.C)
        np.testing.assert_allclose(obs.Sigma_policy.value, .3 * fit.observation.Sigma)
        self.assertFalse(np.allclose(fit.encoder, trainer.initial_encoder))
        codes = fit.transform(self.x[..., None])
        np.testing.assert_allclose(codes.T @ codes / len(codes), np.eye(2), atol=1e-12)
        np.testing.assert_allclose(fit.observation.C.T @ fit.encoder, np.eye(2), atol=1e-12)
        for step, decoder in zip(fit.steps, builds):
            i, j = step.pair_indices.T
            np.testing.assert_array_equal(i + 1, j)
            np.testing.assert_array_equal(i // 8, j // 8)
            np.testing.assert_array_equal(step.labels[i], step.labels[j])
            k = np.searchsorted(step.cluster_ids, step.labels[i])
            x = self.x - decoder.offset
            h = x @ step.incoming_encoder
            rec = np.sum((x - h @ decoder.C.T)**2) / np.sum(x**2)
            predicted = np.einsum('nij,nj->ni', step.transitions[k], h[i]) + step.intercepts[k]
            pred = np.mean((predicted - h[j])**2)
            post = np.mean((h - step.posterior_means)**2)
            np.testing.assert_allclose(step.losses[0], [rec + .7*pred + .2*post, rec, pred, post])
            self.assertEqual(step.best_iteration, np.argmin(step.losses[:, 0]))

    def test_partition_default_and_fresh_control(self):
        trainer = KoopmanAutoencoder(self.x, self.grid, components=2, epochs=5)
        calls = []
        fit = HDPGPC.fit
        def observe(model, *args, **kwargs):
            result = fit(model, *args, **kwargs)
            calls.append((kwargs.get('initial_labels'), result.labels_))
            return result
        with patch.object(HDPGPC, 'fit', observe):
            updated = trainer.fit(self.build, rounds=2)
            self.assertIsNone(calls[0][0])
            self.assertGreater(len(calls), 1)
            for i, (seed, _) in enumerate(calls[1:]):
                np.testing.assert_array_equal(seed, calls[i][1])
                np.testing.assert_array_equal(seed, updated.steps[i].labels)
                self.assertGreater(updated.steps[i].refit_iterations, 0)
            calls.clear()
            trainer.fit(self.build, rounds=1, initialization='fresh')
            self.assertEqual(len(calls), 2)
            self.assertTrue(all(seed is None for seed, _ in calls))
        with self.assertRaisesRegex(ValueError, 'initialization'):
            trainer.fit(self.build, initialization='invalid')

    def test_partition_rebuilds_each_cluster_from_new_priors_before_search(self):
        # A returning cluster and a hole in the label space exercise both clocks
        # and distinguish actual assignments from equal-duration initialization.
        trainer = KoopmanAutoencoder(self.x, self.grid, components=2)
        decoder = trainer.initial_observation
        initial = np.repeat([8, 3, 8], [12, 14, 16])
        dense = (initial == 8).astype(int)
        fit_emission = GaussianProcessEmission.full_pass_weighted
        for strategy, clock in [('legacy', 'physical-clock'), ('split_merge', 'cluster-clock-jump')]:
            self.args.offline_strategy = strategy
            self.args.dynamics_clock = clock
            seen = []
            def capture(gp, x, y, resp, *args, **kwargs):
                if len(seen) < 2:
                    self.assertEqual(len(gp.indexes), 0)
                    self.assertEqual(len(gp.f_star_sm), 1)
                    np.testing.assert_allclose(gp.C[-1], decoder.C)
                    np.testing.assert_allclose(gp.Sigma[-1], .3 * decoder.Sigma)
                    np.testing.assert_allclose(gp.A[-1], np.eye(2))
                    np.testing.assert_allclose(gp.b[-1], 0.)
                    seen.append(resp.detach().cpu().numpy().copy())
                return fit_emission(gp, x, y, resp, *args, **kwargs)
            with self.subTest(strategy=strategy), patch.object(GaussianProcessEmission,
                                                               'full_pass_weighted', capture):
                model = HDPGPC(self.build(decoder)).fit(self.x, grid=self.grid, initial_labels=initial)
                np.testing.assert_array_equal(np.array(seen).T, np.eye(2)[dense])
                np.testing.assert_array_equal(initial, np.repeat([8, 3, 8], [12, 14, 16]))
                self.assertTrue(model._backend.train_elbo)
                final = model._backend.resp_last
                np.testing.assert_array_equal(final.argmax(1), model.labels_)
                np.testing.assert_array_equal(model._backend.transStateCount_last,
                                              final[:-1].T @ final[1:])

    def test_ordered_seed_and_invalid_paths(self):
        trainer = KoopmanAutoencoder(self.x, self.grid, components=2)
        self.args.transition_topology = 'left_to_right'
        self.args.ordered_hdp_solver = 'row_ratio'
        config = self.build(trainer.initial_observation)
        for invalid in (np.arange(41), np.zeros(42, dtype=float), np.full(42, -1),
                        np.arange(42) % 2, np.arange(42), np.zeros((42, 1), dtype=int)):
            with self.assertRaisesRegex(ValueError, 'initial_labels'):
                HDPGPC(config).fit(self.x, grid=self.grid, initial_labels=invalid)
        model = HDPGPC(config).fit(self.x, grid=self.grid, initial_labels=np.repeat([0, 1], [9, 33]))
        self.assertTrue(np.all(np.diff(model.labels_) >= 0))
        self.assertGreater(model.split_merge_convergence_['iteration'], 0)

    def _birth_fixture(self, strategy):
        x = self.x[:36] * .3
        x[12:24, :2] += 4
        self.args.offline_strategy = strategy
        self.args.iterations = 3
        self.args.max_clusters = 3
        self.args.hdp_preset = 'max'
        self.args.gamma_prior = .075
        self.args.lds_degrees = 5
        self.args.exploration_steps = 3
        self.args.split_merge_refine_steps = 1
        return KoopmanAutoencoder(x, self.grid, components=2, epochs=3)

    def test_birth_trigger_uses_committed_state_and_rebuilds_after_each_update(self):
        for strategy in ('split_merge', 'legacy'):
            with self.subTest(strategy=strategy):
                trainer = self._birth_fixture(strategy)
                fits = []
                fit = HDPGPC._fit
                def observe(model, *args, **kwargs):
                    result = fit(model, *args, **kwargs)
                    fits.append((kwargs['initial_labels'], result.labels_))
                    return result
                with patch.object(HDPGPC, '_fit', observe):
                    result = trainer.fit(self.build, rounds=2, trigger='birth')
                self.assertGreater(len(result.steps), 0)
                self.assertLessEqual(len(result.steps), 2)
                self.assertEqual(len(fits), len(result.searches))
                self.assertIsNone(fits[0][0])
                for step in result.steps:
                    i = step.source_fit - 1
                    np.testing.assert_array_equal(step.labels, fits[i][1])
                    self.assertGreater(len(step.cluster_ids), 1)
                    if step.best_iteration:
                        np.testing.assert_array_equal(step.labels, fits[i+1][0])
                        self.assertEqual(result.searches[i]['iterations'], step.source_iteration)
                        self.assertEqual(result.searches[i+1]['iterations'], step.refit_iterations)
                        if strategy == 'split_merge':
                            self.assertEqual(result.searches[i]['split']['accepted'], 1)
                            self.assertEqual(result.searches[i]['stop'], 'accepted_birth')
                self.assertGreater(result.steps[0].best_iteration, 0)
                self.assertNotEqual(result.searches[-1].get('stop'), 'accepted_birth')
                np.testing.assert_array_equal(result.model.config.observation.C_policy.value,
                                              result.observation.C)

    def test_no_birth_and_zero_budget_leave_frozen_fit_intact(self):
        trainer = self._birth_fixture('split_merge')
        self.args.max_clusters = 1
        with patch('hdpgpc.emissions._koopman.optimize_basis') as optimize:
            result = trainer.fit(self.build, trigger='birth')
            frozen = trainer.fit(self.build, trigger='birth', rounds=0)
            optimize.assert_not_called()
        self.assertEqual(result.stop_reason, 'no_birth')
        self.assertEqual(frozen.stop_reason, 'frozen')
        self.assertEqual(len(result.searches), 1)
        np.testing.assert_array_equal(result.encoder, trainer.initial_encoder)
        np.testing.assert_array_equal(result.model.labels_, frozen.model.labels_)
        with self.assertRaisesRegex(ValueError, 'partition'):
            trainer.fit(self.build, trigger='birth', initialization='fresh')
        with self.assertRaisesRegex(ValueError, 'trigger'):
            trainer.fit(self.build, trigger='candidate')

    def test_rejected_encoder_step_continues_same_search(self):
        trainer = self._birth_fixture('split_merge')
        control = trainer.fit(self.build, rounds=0)
        def reject(basis, loss, **kwargs):
            return basis.numpy(), loss(basis).numpy()[None, :], 0
        with patch('hdpgpc.emissions._koopman.optimize_basis', side_effect=reject) as optimize:
            result = trainer.fit(self.build, trigger='birth', rounds=1)
        optimize.assert_called_once()
        self.assertEqual(result.steps[0].refit_iterations, 0)
        self.assertEqual(result.searches, control.searches)
        self.assertEqual(len(result.searches), 1)
        np.testing.assert_array_equal(result.model.labels_, control.model.labels_)
        np.testing.assert_array_equal(result.encoder, trainer.initial_encoder)

    def test_feedback_handles_returns_and_weak_clusters(self):
        labels = np.array([0, 0, 1, 1, 0, 0, 0, 1])
        gps = []
        for k in (0, 1):
            rows = np.flatnonzero(labels == k)
            gps.append(SimpleNamespace(indexes=rows, A=[torch.eye(2)*(k+1)], Gamma=[torch.eye(2)],
                f_star_sm=[None] + [torch.tensor([i, k]) for i in rows]))
        model = SimpleNamespace(resp_assigned=[torch.as_tensor(labels)], gpmodels=[gps],
                                constant_input=False)
        feedback = _feedback(model, np.arange(8), np.column_stack((np.arange(7), np.arange(1,8))), 2)
        np.testing.assert_array_equal(feedback.pair_counts, [3, 1])
        np.testing.assert_array_equal(feedback.pair_indices, [[0, 1], [4, 5], [5, 6]])
        np.testing.assert_array_equal(feedback.posterior_means, np.column_stack((np.arange(8), labels)))
        np.testing.assert_array_equal(feedback.intercepts, np.zeros((2, 2)))

    def test_frozen_control_and_degenerate_updates(self):
        trainer = KoopmanAutoencoder(self.x, self.grid, components=2, max_samples=24)
        old = estimate_linear_prediction_observation(self.x, self.grid, components=2,
                                                     max_samples=24, prediction_weight=0.)
        frozen = trainer.fit(self.build, rounds=0)
        self.assertEqual(frozen.stop_reason, 'frozen')
        np.testing.assert_array_equal(trainer.indices, old.indices)
        np.testing.assert_allclose(frozen.encoder, old.encoder)
        np.testing.assert_allclose(frozen.observation.C, old.model.C)
        for options, reason in ((dict(prediction_weight=0, posterior_weight=0), 'zero_weights'),
                                (dict(min_pairs=100), 'no_supported_pairs'),
                                (dict(whitening_components=2), 'full_subspace')):
            result = KoopmanAutoencoder(self.x, self.grid, components=2, **options).fit(self.build)
            self.assertEqual(result.stop_reason, reason)
            self.assertFalse(result.steps)

    def test_profiled_loss_matches_single_predictor_for_one_state(self):
        self.args.constant_input = False
        self.args.max_clusters = 1
        self.args.dynamics_clock = 'cluster-clock'
        trainer = KoopmanAutoencoder(self.x, self.grid, components=2, feedback='profiled',
                                     posterior_weight=0., epochs=3)
        fit = trainer.fit(self.build, rounds=1)
        old = estimate_linear_prediction_observation(self.x, self.grid, components=2, epochs=3)
        self.assertEqual(len(fit.steps[0].cluster_ids), 1)
        np.testing.assert_allclose(fit.steps[0].losses[0, 0], old.losses[0, 0])

    def test_profiled_predictors_center_within_each_regime(self):
        trainer = KoopmanAutoencoder(self.x, self.grid, components=2, feedback='profiled',
                                     prediction_ridge=.05, epochs=3)
        fit = trainer.fit(self.build, rounds=1)
        step = fit.steps[0]
        codes = (self.x - trainer.initial_observation.offset) @ step.incoming_encoder
        rss = 0.
        for cluster in step.cluster_ids:
            pairs = step.pair_indices[step.labels[step.pair_indices[:, 0]] == cluster]
            if not len(pairs):
                continue
            u, v = (codes[rows] - codes[rows].mean(axis=0) for rows in pairs.T)
            penalty = .05 * len(pairs)
            B = np.linalg.solve(u.T @ u + penalty * np.eye(2), u.T @ v)
            rss += np.sum((u @ B - v)**2) + penalty * np.sum(B**2)
        np.testing.assert_allclose(step.losses[0, 2], rss / (2 * len(step.pair_indices)))

    def test_physical_clock_regular_samples_and_prefix(self):
        self.args.dynamics_clock = 'physical-clock'
        trainer = KoopmanAutoencoder(self.x, self.grid, components=2, epochs=3,
                                    sampling='prefix', max_samples=12, times=np.arange(42)/30)
        fit = trainer.fit(self.build, rounds=1)
        self.assertEqual(fit.model.config.dynamics.clock, 'physical-clock')
        self.assertEqual(fit.steps[0].posterior_means.shape, (12, 2))
        self.assertEqual(len(fit.model.labels_), 42)

    def test_reject_incompatible_calibration_and_configs(self):
        for options in (dict(min_pairs=0), dict(posterior_weight=-1), dict(feedback='other'),
                        dict(times=np.arange(42)**2), dict(segment_ids=np.arange(42))):
            with self.assertRaises(ValueError):
                KoopmanAutoencoder(self.x, self.grid, **options)
        trainer = KoopmanAutoencoder(self.x, self.grid, components=2)
        config = self.build(trainer.initial_observation)
        for change in (dict(schedule='online'), dict(hard_assignments=False)):
            invalid = replace(config, inference=replace(config.inference, **change))
            with self.assertRaisesRegex(ValueError, 'offline hard'):
                trainer.fit(lambda _: invalid)
        with self.assertRaisesRegex(ValueError, 'decoder'):
            trainer.fit(lambda d: self.build(replace(d, C=-d.C)))
        with self.assertRaisesRegex(ValueError, 'per-cluster'):
            trainer.fit(lambda d: replace(config, dynamics=replace(config.dynamics,
                A_policy=replace(config.dynamics.A_policy, mode='fixed', value=np.zeros((2, 2))))))

    def test_image_workflow_saves_matching_artifacts_and_screens_only_initial_basis(self):
        options = ('--image-size 2 3 --components 2 --epochs 4 --koopman-rounds 1 '
                   '--iterations 1 --max-clusters 2 --no-plots --verbose silent --sigma-prior .4').split()
        for module in (cas_colon, calms21):
            args = module.build_parser(representation='koopman').parse_args(options)
            _image_sequences._validate(args)
        sequence = SimpleNamespace(values=self.x[..., None], seconds=np.arange(42)/30, video='sample',
            annotations=np.arange(42) // 21, evaluation_mask=np.ones(42, dtype=bool))
        def execute(run):
            with run:
                return _image_sequences.run_image_sequence(sequence, args, run,
                    title='sample', segment=0, sequence_metadata={}, row_metadata={}, reference_title='ref')
        with TemporaryDirectory() as root:
            run = ExperimentRun(Path(root), 'sample', 'koopman', experiment_settings(args), 'sample')
            self.assertEqual(execute(run)['status'], 'ok')
            history = json.loads((run.path/'koopman_history.json').read_text())
            self.assertEqual(len(history['koopman_history']), 1)
            self.assertEqual(history['koopman_initialization'], 'partition')
            self.assertEqual(history['koopman_trigger'], 'round')
            self.assertEqual(len(history['koopman_searches']), 2)
            self.assertIn('scored', history['koopman_searches'][1]['split'])
            self.assertEqual(history['koopman_history'][0]['refit_iterations'], 1)
            with (np.load(run.path/'koopman_calibration.npz') as data,
                  np.load(run.path/'observation_calibration.npz') as decoder):
                np.testing.assert_allclose(decoder['C'], data['C'])
                np.testing.assert_allclose(decoder['Sigma'], .4 * data['Sigma_unscaled'])
                np.testing.assert_allclose(data['codes'], (self.x - data['offset']) @ data['encoder'])
                np.testing.assert_array_equal(data['initial_encoder'], data['round_1_incoming_encoder'])
            sequence.annotations = np.arange(42) % 3
            relabeled = ExperimentRun(Path(root), 'relabeled', 'koopman', experiment_settings(args), 'other')
            self.assertEqual(execute(relabeled)['status'], 'ok')
            with (np.load(run.path/'koopman_calibration.npz') as data,
                  np.load(relabeled.path/'koopman_calibration.npz') as other):
                for key in ('encoder', 'round_1_labels', 'round_1_posterior_means', 'round_1_losses'):
                    np.testing.assert_allclose(other[key], data[key], atol=1e-12)
            args.screen_priors = True
            run = ExperimentRun(Path(root), 'screen', 'koopman', experiment_settings(args), 'sample')
            with patch('hdpgpc.experiments._prior_screen.screen_experiment', return_value={'status':'ok'}), \
                    patch.object(KoopmanAutoencoder, 'fit') as fit:
                self.assertEqual(execute(run)['status'], 'ok')
                fit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
