"""Small references for the beta-process residual and tempered chain proposal."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np
import torch

from hdpgpc import HDPGPC, HDPGPCConfig
from hdpgpc.config import with_deep_koopman_emission
from hdpgpc.emissions import deep_koopman_observation
from hdpgpc.emissions._beta_koopman import BetaBernoulliResidual
from hdpgpc.inference import _split_merge as sm
from test_schedule_compatibility import recipe, section, switching


def adaptive(k=6, steps=3):
    data = switching(n=36)
    init = deep_koopman_observation(np.arange(6), components=2, beta_features=k, steps=steps,
                                    random_state=5, rounds=2)
    cfg = with_deep_koopman_emission(recipe('split_merge', data, hard=False), init)
    return section(cfg, alignment=dict(policy='none'), dynamics=dict(constant_input=True),
                   inference=dict(it_limit=3, split_merge_refine_steps=1)), data


class AdaptiveKoopmanTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_single_coordinate_matches_integrated_normal_bayes_factor(self):
        # A single scalar regression observation. Integrate the weight exactly.
        slab = torch.tensor([1.7, .4], dtype=torch.float64)
        model = BetaBernoulliResidual(1, slab, 1.)
        noise, y = slab.new_tensor([.4, .9]), slab.new_tensor([2., -.5])
        x = 1.3
        model.update(slab.new_tensor([[x*x]]), x*y[None], noise, sweeps=1)
        normal = torch.distributions.Normal
        bf = normal(0., (noise+x*x*slab).sqrt()).log_prob(y) - normal(0., noise.sqrt()).log_prob(y)
        p = bf.sigmoid()
        torch.testing.assert_close(model.prob[0], p)
        torch.testing.assert_close(model.a[0], 1+p.sum())
        torch.testing.assert_close(model.b[0], 1+(1-p).sum())
        mean = x*slab*y/(noise+x*x*slab)
        var = noise*slab/(noise+x*x*slab)
        torch.testing.assert_close(model.weight[0], p*mean)
        torch.testing.assert_close(model.variance[0], p*(var+mean.square())-(p*mean).square())
        # Compare the full KL against independent torch distribution formulas.
        from torch.distributions import Beta, kl_divergence
        beta = Beta(model.a, model.b)
        expected = kl_divergence(beta, Beta(1., 1.)).sum()
        lp = model.a.digamma() - (model.a+model.b).digamma()
        lq = model.b.digamma() - (model.a+model.b).digamma()
        expected += (p*(p.log()-lp) + (1-p)*((1-p).log()-lq)).sum()
        expected += (p*kl_divergence(normal(mean, var.sqrt()), normal(0., slab.sqrt()))).sum()
        torch.testing.assert_close(model.kl(), expected)

    def test_variational_gain_and_inactive_features(self):
        # Two orthogonal features, two outputs. Only the first feature is useful.
        model = BetaBernoulliResidual(2, torch.ones(2, dtype=torch.float64), 1.)
        gram = torch.eye(2, dtype=torch.float64) * 100
        noise = gram.new_full((2,), .1)
        cross = gram.new_tensor([[90., -50.], [0., 0.]])
        previous = -float('inf')
        for _ in range(10):
            model.update(gram, cross, noise, sweeps=1)
            loss = ((model.weight.square() + model.variance)*100 - 2*model.weight*cross) / (2*noise)
            score = -float(loss.sum() + model.kl())
            self.assertTrue(score >= previous - 1e-10)
            previous = score
        self.assertTrue((model.prob[0] > .999).all() and (model.prob[1] < .01).all())
        self.assertTrue(model.kl().isfinite())

    def test_joint_score_feedback_prediction_and_affine_control(self):
        for k in (0, 6):
            config, data = adaptive(k)
            model = HDPGPC(HDPGPCConfig.from_yaml(config.to_yaml())).fit(data)
            state = model._backend
            deep = state.deep_koopman
            net = deep.net
            self.assertTrue(net.posterior.prob.shape == (k, 6))
            self.assertTrue(any(row['accepted'] for row in deep.history))
            self.assertTrue(model.observation_parameters_['beta_bernoulli']['active_features'] <= k)
            local = sum(net.local_bound(y, eps)[2].sum() for y, eps in deep._evaluation_batches())
            self.assertAlmostEqual(float((local-net.posterior.kl()).detach()), deep.local_score)
            self.assertAlmostEqual(state._split_merge_parts['reconstruction_entropy'], deep.local_score)
            torch.testing.assert_close(state._split_merge_y[:, :, 0], deep.mean)
            if not k:
                self.assertTrue(net.posterior.kl() == 0)
                torch.testing.assert_close(net.decode(deep.mean), net.center + deep.mean @ net.loading)
                torch.testing.assert_close(deep.mean, net.location(deep.y-net.center))
            pred = model.predictive(model.cluster_ids_[0])
            self.assertTrue(pred.mean.shape == (6, 1))
            self.assertTrue(np.min(np.linalg.eigvalsh(pred.covariance)) > 0)

    def test_trajectory_feedback_and_isolation(self):
        cfg, data = adaptive(steps=0)
        state = HDPGPC(cfg).fit(data)._backend
        block = state.deep_koopman
        before = block.net.posterior.prob.clone()
        block.options = dict(block.options, steps=3)
        candidate = block.advance(state)
        for gp in state.gpmodels[0]:
            gp.f_star_sm[1:] = [-m for m in gp.f_star_sm[1:]]
        changed = block.advance(state)
        self.assertNotAlmostEqual(changed.history[0]['neural_gain'], candidate.history[0]['neural_gain'])
        torch.testing.assert_close(block.net.posterior.prob, before)
        self.assertTrue(not block.history)

    def test_soft_tempered_marginals_match_enumeration(self):
        cfg, _ = adaptive()
        state = cfg.build_model()
        q = torch.tensor([[.4, .8], [.1, -.4], [2., .1]], dtype=torch.float64)
        start = q.new_tensor([.8, .2]).log()
        trans = q.new_tensor([[.9, .1], [.25, .75]]).log()
        state.M, state.trans_A = 2, trans
        state.q_last = q
        state.q_lat_last, state.snr_last = q*.35, None
        state.static_factor = state.dynamic_factor = 1.
        state.weight_mean = lambda values, snr: values
        for temperature in (1., 2.5):
            with patch.object(type(state.hdp), 'expected_log_start', return_value=start):
                resp, pair = sm._assignment_update(state, temperature)
            paths = torch.tensor(list(product(range(2), repeat=3)))
            logp = (start[paths[:, 0]] + trans[paths[:, :-1], paths[:, 1:]].sum(1)
                    + 1.35*q[torch.arange(3), paths].sum(1))
            p = (logp/temperature).softmax(0)
            one_hot = torch.nn.functional.one_hot(paths, 2).to(p)
            torch.testing.assert_close(resp, torch.einsum('n,ntk->tk', p, one_hot))
            expected = torch.einsum('n,nti,ntj->tij', p, one_hot[:, :-1], one_hot[:, 1:])
            torch.testing.assert_close(pair[1:], expected)
            self.assertTrue(pair[0].sum() == 0)

    def test_cold_comparison_rollback_and_replay(self):
        cfg, data = adaptive()
        schedule = (3., 1.5, 1.)
        first, second = [HDPGPC(cfg).fit(data, temperatures=schedule) for _ in range(2)]
        np.testing.assert_array_equal(first.labels_, second.labels_)
        history = first.tempering_history_
        self.assertTrue(history and history == second.tempering_history_)
        for row in history:
            if row['accepted']:
                self.assertTrue(row['proposal_score'] > row['baseline_score'])
                self.assertTrue(tuple(step['temperature'] for step in row['steps']) == schedule)
        state = first._backend
        trace = {}
        with patch.object(sm, '_stage', return_value=None):
            self.assertTrue(sm._tempered_proposal(state, schedule, trace) is state)
        self.assertTrue(not trace['accepted'])
        self.assertTrue(HDPGPC(cfg).fit(data).tempering_history_ == [])

    def test_invalid_prior_and_schedules(self):
        for kw in [dict(beta_features=-1), dict(beta_features=True), dict(beta_features=2, beta_mass=0),
                   dict(beta_features=2, slab_scale=np.inf), dict(beta_mass=.5)]:
            with self.assertRaises(ValueError):
                deep_koopman_observation(np.arange(6), components=2, **kw)
        cfg, data = adaptive()
        for schedule in [(3.,), (1., 2., 1.), (np.nan, 1.), (3., .5)]:
            with self.assertRaisesRegex(ValueError, 'temperatures'):
                HDPGPC(cfg).fit(data, temperatures=schedule)
        with self.assertRaisesRegex(ValueError, 'soft ergodic'):
            HDPGPC(section(cfg, inference=dict(hard_assignments=True))).fit(data, temperatures=(2., 1.))

    def test_pretraining_seed_applies_but_mlp_weight_starts_do_not(self):
        from hdpgpc.emissions._deep_koopman import DeepKoopman
        data = switching(n=36)
        def options(**kw):
            return deep_koopman_observation(np.arange(6), components=2, beta_features=6, max_samples=20, **kw).options
        self.assertFalse({'initialization', 'init_seed', 'pretrain_seed'} & set(options()))
        a, b, c = [DeepKoopman(data, 2, options(**kw)) for kw in (
            dict(random_state=4, pretrain_seed=17), dict(random_state=7, pretrain_seed=17), dict(random_state=17))]
        # Same rows and feature directions, with independent evaluation draws.
        for other in (b, c):
            np.testing.assert_array_equal(a.indices, other.indices)
            torch.testing.assert_close(a.net.direction, other.net.direction, atol=0, rtol=0)
        self.assertNotEqual(a.local_score, b.local_score)
        # PCA is the only start, so naming it does not change the recipe.
        self.assertEqual(set(options(initialization='pca')), set(options()))
        for kw in (dict(initialization='random'), dict(init_seed=3)):
            with self.assertRaisesRegex(ValueError, 'always starts from PCA'):
                options(**kw)

    def test_numerical_failure_in_update_keeps_the_retained_fit(self):
        from hdpgpc.emissions._beta_koopman import AdaptiveCodeNetwork
        from hdpgpc.emissions._deep_koopman import DeepKoopman
        update = AdaptiveCodeNetwork.update_posterior

        def nonfinite(net, batches):
            update(net, batches)
            net.posterior.mean.mul_(float('nan'))

        def raising(net, batches):
            raise FloatingPointError('injected')

        frozen = HDPGPC(adaptive(steps=0)[0]).fit(switching(n=36))
        config, data = adaptive()
        advance = DeepKoopman.advance
        for fault in (nonfinite, raising):
            # Only the update of an existing fit fails. The initial calibration stays intact.
            def failing(codes, state):
                with patch.object(AdaptiveCodeNetwork, 'update_posterior', fault):
                    return advance(codes, state)
            with self.subTest(fault=fault.__name__), patch.object(DeepKoopman, 'advance', failing):
                model = HDPGPC(config).fit(data)
            result, expected = model.observation_parameters_, frozen.observation_parameters_
            np.testing.assert_array_equal(model.labels_, frozen.labels_)
            np.testing.assert_array_equal(result['codes'], expected['codes'])
            np.testing.assert_array_equal(result['network']['posterior.mean'],
                                          expected['network']['posterior.mean'])
            self.assertTrue(result['history'])
            self.assertTrue(all(row['error'] and not row['accepted'] for row in result['history']))

    def test_affine_and_nonlinear_calibration(self):
        from hdpgpc.emissions._deep_koopman import DeepKoopman
        rng = np.random.default_rng(42)
        u = rng.normal(size=500)
        y = u[:, None]*np.array([[1., .75, .4, -.3]]) + .05*rng.normal(size=(500, 4))
        distorted = y.copy()
        distorted[:, 1] += .5*np.sin(2*u)
        distorted[:, 2] += .6*np.log1p(u*u)
        options = deep_koopman_observation(np.arange(4), components=1, beta_features=16,
                                           random_state=5, max_samples=500).options
        linear, nonlinear = [DeepKoopman(x[..., None], 1, options) for x in (y, distorted)]
        self.assertLess(linear.net.summary()['expected_features'], .01)
        self.assertGreater(nonlinear.net.summary()['expected_features'], 1.)

    def test_experiment_prior_arguments(self):
        from hdpgpc.experiments import _koopman, calms21
        parser = calms21.build_parser(representation='koopman')
        args = parser.parse_args(['--koopman-deep', '--deep-beta-features', '12',
                                  '--deep-beta-mass', '1.5', '--deep-slab-scale', '.4'])
        _koopman.validate(args)
        init = _koopman.initialize(switching(), np.arange(6), args, 2)
        self.assertEqual(init.options['beta_features'], 12)
        self.assertEqual(init.options['beta_mass'], 1.5)
        self.assertEqual(init.options['slab_scale'], .4)
        with self.assertRaisesRegex(ValueError, 'require --deep-beta-features'):
            _koopman.validate(parser.parse_args(['--koopman-deep', '--deep-beta-mass', '2']))
        _koopman.validate(parser.parse_args(['--koopman-deep', '--deep-beta-features', '12',
                                             '--deep-initialization', 'pca']))
        for flags in (['--deep-initialization', 'random'], ['--deep-init-seed', '3']):
            with self.assertRaisesRegex(ValueError, 'always starts from PCA'):
                _koopman.validate(parser.parse_args(['--koopman-deep', '--deep-beta-features', '12', *flags]))


class AdaptiveRunnerTests(unittest.TestCase):
    def setUp(self):
        from hdpgpc.experiments import adaptive_koopman
        self.runner = adaptive_koopman
        self.x = switching(n=36)[..., 0]

    def options(self, *flags):
        args = self.runner.build_parser().parse_args(['--components', '2', *flags])
        args.seed = args.seed[0]
        return args

    def config(self, args, record, arm='adaptive'):
        opts = self.runner.record_arguments(args, record, arm, len(self.x))
        cfg = self.runner.configuration(self.x, opts)
        cfg.validate(for_build=True)
        return cfg

    def test_additional_worms_are_opt_in(self):
        extra = ['worm3', 'worm4', 'worm5']
        self.assertTrue(set(extra).isdisjoint(self.options().records))
        for arm in ('deep', 'adaptive'):
            args = self.options('--arms', arm, '--records', *extra)
            self.assertEqual(args.records, extra)
            for record in args.records:
                self.assertIsNotNone(self.config(args, record, arm).observation.deep_koopman)

    def test_domain_defaults_and_legacy_aliases(self):
        args = self.options()
        for record, sigma, clock in [('worm1', 1., 'shared-clock'), ('13_30', .1, 'cluster-clock')]:
            cfg = self.config(args, record)
            self.assertEqual(cfg.dynamics.clock, clock)
            self.assertEqual(cfg.inference.offline_candidate_search, 'combined')
            self.assertEqual(cfg.noise_prior.base, 'd0')
            self.assertEqual(cfg.noise_prior.sigma, sigma)
            self.assertEqual(cfg.noise_prior.gamma, .1)
            self.assertEqual(cfg.hdp.hdp_hyp, 'max')
            self.assertEqual(cfg.inference.n_explore_steps, 12)
            self.assertEqual(cfg.inference.split_merge_refine_steps, 1)
            self.assertIsNone(cfg.hdp.max_models)
        args = self.options('--explore', '7', '--features', '8', '--mass', '1.2', '--slab', '.45')
        cfg = self.config(args, 'worm2')
        self.assertEqual(cfg.inference.n_explore_steps, 7)
        options = cfg.observation.deep_koopman
        self.assertEqual((options['beta_features'], options['beta_mass'], options['slab_scale']),
                         (8, 1.2, .45))

    def test_default_clock_is_resolved_before_any_fit(self):
        from contextlib import redirect_stderr
        import io
        from unittest.mock import patch
        folder = lambda record, *flags: self.runner.fit_directory(self.options(*flags), record, 'affine').name
        self.assertEqual(folder('worm1'), 'worm1-affine-s0-shared-clock-none')
        # Default MoCap runs must not replace the earlier jump-clock runs.
        self.assertEqual(folder('13_30'), '13_30-affine-s0-cluster-clock-none')
        self.assertEqual(folder('13_30', '--dynamics-clock', 'cluster-clock-jump'), '13_30-affine-s0')
        screen = ['--persistence-gate', 'recurrent', '--gate-screen-rounds', '2']
        with patch.object(self.runner, 'run') as run, patch.object(self.runner, 'summarize'):
            for flags in (['--records', 'worm1', '13_30', *screen],
                          ['--records', 'worm1', '--gate-screen-rounds', '2'],
                          ['--records', 'worm1', '13_30', '--persistence-gate', 'recurrent', '--arms', 'drift-gate'],
                          ['--records', '13_30', 'worm1', '--transition-topology', 'left_to_right', '--arms', 'affine']):
                with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.runner.main(flags)
            run.assert_not_called()
            self.runner.main(['--records', 'worm1', '--arms', 'affine', *screen])
            self.runner.main(['--records', 'worm1', '13_30', '--arms', 'affine'])
        self.assertEqual([call.args[0][0] for call in run.call_args_list], ['worm1', 'worm1', '13_30'])

    def test_model_flags_apply_to_every_arm(self):
        args = self.options('--sigma-prior', '.27', '--gamma-prior', '.06',
                            '--hdp-preset', 'more_sticky', '--max-clusters', '7',
                            '--dynamics-clock', 'cluster-clock', '--no-constant-input',
                            '--lds-degrees', '8', '--candidate-search', 'combined',
                            '--exploration-steps', '4', '--split-merge-refine-steps', '2',
                            '--deep-steps', '3', '--deep-beta-features', '12', '--koopman-steps', '4')
        for arm in self.runner.ARMS:
            cfg = self.config(args, 'worm1', arm)
            self.assertEqual((cfg.noise_prior.sigma, cfg.noise_prior.gamma), (.27, .06))
            self.assertEqual((cfg.hdp.hdp_hyp, cfg.hdp.max_models), ('more_sticky', 7))
            self.assertEqual(cfg.dynamics.clock, 'cluster-clock')
            self.assertFalse(cfg.dynamics.constant_input)
            self.assertEqual(cfg.dynamics.free_deg_MNIV, 8)
            self.assertEqual(cfg.inference.offline_candidate_search, 'combined')
            self.assertEqual(cfg.inference.n_explore_steps, 4)
            self.assertEqual(cfg.inference.split_merge_refine_steps, 2)
            options = cfg.observation.deep_koopman
            if arm == 'affine':
                self.assertIsNone(options)
                self.assertEqual(cfg.observation.koopman_steps, 4)
            else:
                self.assertEqual(options['steps'], 3)
                expected = {'deep': None, 'linear-code': 0}.get(arm, 12)
                self.assertEqual(options.get('beta_features'), expected)

    def test_weight_start_only_reaches_the_mlp_arm(self):
        # MLP recipes with random weights carry no 'initialization' entry.
        for flags, expected in [([], dict(initialization='pca')),
                                (['--deep-initialization', 'random', '--deep-init-seed', '3'], dict(init_seed=3))]:
            args = self.options(*flags, '--deep-pretrain-seed', '9')
            for arm in self.runner.ARMS[1:]:
                options = self.config(args, 'worm1', arm).observation.deep_koopman
                self.assertEqual(options['pretrain_seed'], 9)
                self.assertEqual({k: options[k] for k in ('initialization', 'init_seed') if k in options},
                                 expected if arm == 'deep' else {})
            self.assertIsNone(self.config(args, 'worm1', 'affine').observation.deep_koopman)

    def test_joint_adaptive_gate_path_and_tempered_assignments(self):
        from copy import copy
        from hdpgpc.dynamics import _shared_state
        from hdpgpc.emissions._deep_koopman import code_targets

        # A two-bout recording with nonlinear sensors. Use the runner recipe
        # so this also exercises the public CLI and config serialization.
        t = np.arange(64)
        self.x = np.c_[np.sin(.3*t), np.cos(.3*t), np.sin(.6*t), np.tanh(4*np.cos(.3*t)),
                       np.where(t < 32, -2., 2.), np.log1p(4*np.sin(.3*t)**2)]
        self.x += .03*np.random.default_rng(42).normal(size=self.x.shape)
        args = self.options('--dynamics-clock', 'shared-clock', '--persistence-gate', 'recurrent',
                            '--gate-weight-scale', '.7', '--features', '6', '--iterations', '1',
                            '--exploration-steps', '1', '--max-clusters', '2')
        cfg = self.config(args, '13_30', 'adaptive-tempered')
        model = HDPGPC(HDPGPCConfig.from_dict(cfg.to_dict())).fit(self.x, temperatures=(2., 1.))
        state = model._backend
        self.assertEqual(state.M, 2)
        self.assertTrue(model.tempering_history_)
        self.assertTrue(model.split_merge_convergence_['gate']['converged'])
        self.assertTrue(state.deep_koopman.history[0]['accepted'])
        self.assertGreater(model.observation_parameters_['beta_bernoulli']['active_links'], 0)
        self.assertEqual(model.persistence_gates_['weights'].shape, (2, 2))
        self.assertEqual(cfg.hdp.gate_weight_scale, .7)
        # Reconstruct the path from the retained code and outgoing gate moments.
        pair, gates, code = state.respPair_last, state._gates, state.deep_koopman
        redraws = gates.redraws(pair, state.trans_A)
        potential = gates.path_potential(pair, redraws)
        path = _shared_state.smooth(state.gpmodels[0], code.mean, state.resp_last, gate_potential=potential)
        target, mass = code_targets(state)
        torch.testing.assert_close(mass, torch.ones_like(mass))
        np.testing.assert_allclose(target, path.means, atol=1e-6)
        np.testing.assert_allclose(model.shared_path_['covariance'], path.covariances, atol=1e-6)
        for k, gp in enumerate(state.gpmodels[0]):
            tau = code.mean.new_tensor(gp.fixed_observation_model.expected_precision)
            expected = _shared_state.observation_scores(gp, code.mean) - .5*(code.variance @ tau)
            torch.testing.assert_close(state.q_last[:, k, 0], expected)
        parts = state._split_merge_parts
        self.assertAlmostEqual(parts['gate'], float(gates.elbo(pair, redraws)), places=6)
        self.assertAlmostEqual(sum(v for k, v in parts.items() if k != 'lds_raw'),
                               float(state._split_merge_score), places=7)

        # Enumerate a prefix at a non-unit temperature, including self-redraws.
        prefix = copy(state)
        n = 6
        prefix._gates = copy(gates)
        prefix._gates.log_leave = gates.log_leave[:n-1]
        prefix._gates.log_stay = gates.log_stay[:n-1]
        prefix.q_last, prefix.q_lat_last = state.q_last[:n], state.q_lat_last[:n]
        prefix.snr_last = state.snr_last[:n]
        resp, edges = sm._assignment_update(prefix, 2.)
        start = state.hdp.expected_log_start(2, state.startTheta)
        paths = torch.tensor(list(product(range(2), repeat=n)))
        time, i, j = torch.arange(n-1), paths[:, :-1], paths[:, 1:]
        redraw = gates.log_leave[time, i] + state.trans_A[i, j]
        persist = gates.log_stay[time, i].masked_fill(i != j, -torch.inf)
        scores = (start[paths[:, 0]] + torch.logaddexp(redraw, persist).sum(1)
                  + (prefix.q_last + prefix.q_lat_last)[torch.arange(n), paths, 0].sum(1))
        p = (scores/2).softmax(0)
        z = torch.nn.functional.one_hot(paths, 2).to(p)
        torch.testing.assert_close(resp, torch.einsum('n,ntk->tk', p, z))
        torch.testing.assert_close(edges[1:], torch.einsum('n,nti,ntj->tij', p, z[:, :-1], z[:, 1:]))

    def test_clock_and_gate_controls_are_independent(self):
        for clock, gate in [('cluster-clock-jump', 'recurrent'), ('shared-clock', 'none'),
                            ('shared-clock', 'constant')]:
            with self.subTest(clock=clock, gate=gate):
                args = self.options('--dynamics-clock', clock, '--persistence-gate', gate,
                                    '--max-clusters', '1', '--iterations', '1')
                model = HDPGPC(self.config(args, 'worm1')).fit(self.x)
                self.assertEqual(model.shared_path_ is not None, clock == 'shared-clock')
                self.assertEqual(model.persistence_gates_ is not None, gate != 'none')
                self.assertIn('beta_bernoulli', model.observation_parameters_)

    def test_given_priors_and_invalid_cli(self):
        from contextlib import redirect_stderr
        import io
        args = self.options('--noise-base', 'given', '--sigma-prior', '.33', '--gamma-prior', '.08')
        cfg = self.config(args, '13_30', 'adaptive-tempered')
        self.assertEqual(cfg.noise_prior.base, 'given')
        self.assertEqual(cfg.dynamics.ini_gamma, .08)
        np.testing.assert_allclose(cfg.observation.Sigma_policy.value, .33 * np.eye(2))
        for flags in (['--sigma-prior', '0'], ['--gamma-prior', 'nan'], ['--hard-assignments'],
                      ['--hdp-preset', 'unknown'], ['--split-merge-refine-steps', '0']):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.runner.main(flags)
