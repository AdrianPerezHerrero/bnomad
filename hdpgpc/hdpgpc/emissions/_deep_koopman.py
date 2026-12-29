"""An amortized Gaussian code between a neural observation model and the LDS.

The variational family separates q(a_t | y_t) from the state trajectories.
For fixed neural parameters the only LDS inputs are the code means and the
diagonal variances. All proposals within an iteration share the same codes.
"""
from copy import copy, deepcopy
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

from ._fixed_observation import AffineGaussianObservation
from ._observation import ObservationPolicy

# Smallest calibration spread of a code, in standardized input units.
CODE_SCALE_FLOOR = 1e-5


def validate_options(options):
    required = {'grid', 'epochs', 'steps', 'rounds', 'samples', 'learning_rate',
                'max_samples', 'sampling', 'seed', 'noise_floor'}
    if isinstance(options, dict) and 'beta_features' in options:
        required.update(('beta_features', 'beta_mass', 'slab_scale'))
        if type(options['beta_features']) is not int or options['beta_features'] < 0:
            raise ValueError('beta_features must be a nonnegative integer')
        for key in ('beta_mass', 'slab_scale'):
            value = options.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if options.get('initialization', 'pca') != 'pca' or 'init_seed' in options:
            raise ValueError('beta_features always starts from PCA. Random weights and init_seed '
                             'only apply to the MLP')
    if not isinstance(options, dict) or set(options) - {'initialization', 'init_seed', 'pretrain_seed'} != required:
        raise ValueError('Invalid Deep Koopman recipe')
    if options.get('initialization', 'random') not in ('random', 'pca'):
        raise ValueError('Deep Koopman initialization must be random or pca')
    for key in ('init_seed', 'pretrain_seed'):
        if key in options and (type(options[key]) is not int or not 0 <= options[key] < 2**32):
            raise ValueError(f'Deep Koopman {key} must be an integer in [0, 2**32)')
    if 'init_seed' in options and options.get('initialization') == 'pca':
        raise ValueError("Deep Koopman init_seed requires initialization='random'")
    grid = np.asarray(options['grid'])
    if (not isinstance(options['grid'], np.ndarray) or grid.ndim != 2 or grid.shape[1] != 1
            or not len(grid) or not np.isfinite(grid).all()):
        raise ValueError('Deep Koopman requires a finite observation grid')
    for key, minimum in (('epochs', 1), ('steps', 0), ('rounds', 1), ('samples', 1),
                         ('max_samples', 2), ('seed', 0)):
        if type(options[key]) is not int or options[key] < minimum:
            raise ValueError(f'Deep Koopman {key} must be an integer >= {minimum}')
    if options['seed'] >= 2**32 or options['sampling'] not in ('uniform', 'prefix'):
        raise ValueError('Invalid Deep Koopman seed or calibration sampling')
    for key in ('learning_rate', 'noise_floor'):
        if (type(options[key]) not in (float, int) or not math.isfinite(options[key])
                or options[key] <= 0):
            raise ValueError(f'Deep Koopman {key} must be finite and positive')


def weight_start(options):
    """MLP recipes without an entry mean random weights. The beta-process code always uses PCA."""
    return 'pca' if 'beta_features' in options else options.get('initialization', 'random')


def calibration_indices(options, count):
    size = min(count, options['max_samples'])
    if size < 2:
        raise ValueError('Deep Koopman needs at least two calibration observations')
    if options['sampling'] == 'prefix':
        return np.arange(size)
    seed = options.get('pretrain_seed', options['seed'])
    return np.sort(np.random.default_rng(seed).choice(count, size, replace=False))


@dataclass(frozen=True)
class DeepKoopmanInitialization(AffineGaussianObservation):
    """The identity code observation and a data-only neural training recipe."""
    options: dict


def deep_koopman_observation(grid, *, components, epochs=100, steps=5, rounds=10,
                             samples=2, learning_rate=0.001, max_samples=400,
                             sampling='uniform', random_state=0, noise_floor=1e-6,
                             initialization='pca', init_seed=None, pretrain_seed=None,
                             beta_features=None, beta_mass=2., slab_scale=.3):
    """Build a Gaussian code observation with an MLP or beta-process residual.

    Both deep emission variants are experimental and have not been thoroughly tested.

    The MLP starts from PCA or from random weights (initialization='random') and
    is then pretrained. With beta_features >= 0, PCA and variational regression
    replace MLP pretraining (epochs). Zero selects an affine Gaussian code control.
    Neural calibration happens during fit.
    """
    if type(components) is not int or components < 1:
        raise ValueError('Deep Koopman requires positive integer components')
    grid = np.asarray(grid, dtype=float)
    options = dict(grid=grid[:, None] if grid.ndim == 1 else grid.copy(), epochs=epochs,
                   steps=steps, rounds=rounds, samples=samples, learning_rate=learning_rate,
                   max_samples=max_samples, sampling=sampling, seed=random_state, noise_floor=noise_floor)
    # MLP recipes saved before PCA became the default have no entry and mean random.
    # The beta-process code has no other start than PCA, so its recipes need no entry.
    if initialization != ('random' if beta_features is None else 'pca'):
        options['initialization'] = initialization
    if init_seed is not None:
        options['init_seed'] = init_seed
    if pretrain_seed is not None:
        options['pretrain_seed'] = pretrain_seed
    if beta_features is not None:
        options.update(beta_features=beta_features, beta_mass=beta_mass, slab_scale=slab_scale)
    elif beta_mass != 2. or slab_scale != .3:
        raise ValueError('Set beta_features to use the adaptive Koopman prior')
    validate_options(options)
    if beta_features is None and initialization == 'pca' and components > len(grid):
        raise ValueError("PCA initialization requires components <= input features. "
                         "Reduce components or use initialization='random'")
    eye = np.eye(components)
    return DeepKoopmanInitialization(eye, eye, np.arange(components)[:, None],
                                     np.zeros(components), eye, options)


class CodeObservationPolicy(ObservationPolicy):
    """Shared inverse-gamma noise on a_t | z_t with C=I and zero intercept."""

    def attach(self, emission):
        from ._factor_analysis import FactorAnalysisEmission
        super().attach(emission)
        base = emission.fixed_observation_model
        shape = self.posterior.n0 / 2 + 1
        rate = self.posterior.n0 * self.Sigma.diag() / 2
        # A known identity loading has no parameter uncertainty.
        snapshot = FactorAnalysisEmission(
            base.C, self.Sigma.numpy(), base.grid, base.offset, base.latent_covariance,
            np.zeros((base.latent_dim + 1, base.latent_dim + 1)),
            (shape / rate).numpy(), (torch.digamma(rate.new_tensor(shape)) - rate.log()).numpy())
        emission.fixed_observation_model = emission.gp.fixed_observation_model = snapshot

    def update(self, emissions, responsibilities, **kwargs):
        from ..dynamics._trajectory import refresh_affine_trajectory
        super().update(emissions, responsibilities, **kwargs)
        for emission in emissions:
            self.attach(emission)
            if emission.indexes:
                refresh_affine_trajectory(emission)


def _paired_frame(width, dim):
    """Orthonormal cosine columns and their negatives, spreading each PC across units."""
    n = width // 2
    rows = torch.arange(n, dtype=torch.float64)[:, None] + .5
    if dim == 1:
        # A constant column alone would give every unit the same weights for good.
        basis = torch.cos((math.pi / n) * rows * .5) * math.sqrt(2 / n)
    else:
        basis = torch.cos((math.pi / n) * rows * torch.arange(dim)) * math.sqrt(2 / n)
        basis[:, 0] /= math.sqrt(2)
    return torch.cat((basis, -basis))


class CodeNetwork(nn.Module):
    """Shared MLP with a diagonal Gaussian encoder and Gaussian decoder."""

    def __init__(self, features, dim, *, initialization='random'):
        super().__init__()
        # Keep the requested code dimension as the narrowest learned layer.
        inner = max(16, 2 * dim if initialization == 'pca' else dim)
        outer = 2 * inner
        self.encoder = nn.Sequential(nn.Linear(features, outer), nn.SiLU(), nn.Linear(outer, inner), nn.SiLU())
        self.location = nn.Linear(inner, dim)
        self.log_variance = nn.Linear(inner, dim)
        nn.init.zeros_(self.log_variance.weight)
        nn.init.constant_(self.log_variance.bias, -4.)
        self.decoder = nn.Sequential(nn.Linear(dim, inner), nn.SiLU(), nn.Linear(inner, outer),
                                     nn.SiLU(), nn.Linear(outer, features))
        for name, length in (('center', features), ('scale', features), ('noise', features),
                             ('location_center', dim), ('location_scale', dim)):
            self.register_buffer(name, torch.ones(length) if name in ('scale', 'location_scale')
                                 else torch.zeros(length))
        self.double()

    def encode(self, y):
        hidden = self.encoder((y - self.center) / self.scale)
        mean = (self.location(hidden) - self.location_center) / self.location_scale
        return mean, self.log_variance(hidden).clamp(-16., 6.).exp()

    def decode(self, a):
        return self.center + self.scale * self.decoder(a * self.location_scale + self.location_center)

    @torch.no_grad()
    def reconstruct(self, codes):
        values = codes if torch.is_tensor(codes) else torch.tensor(codes, dtype=torch.float64)
        return self.decode(values).numpy()

    @torch.no_grad()
    def _initialize_pca(self, standardized):
        """Start exactly at a PCA reconstruction using SiLU(u) - SiLU(-u) = u."""
        dim = self.location.out_features
        _, singular, axes = torch.linalg.svd(standardized, full_matrices=False)
        supported = int((singular > CODE_SCALE_FLOOR * math.sqrt(len(standardized))).sum())
        if dim > supported:
            raise ValueError(f'The calibration rows support {supported} PCA components, not {dim}. '
                             "Reduce components or use initialization='random'")
        axes = axes[:dim]
        # Choose a consistent sign for each principal direction.
        pivots = axes.gather(1, axes.abs().argmax(1, keepdim=True))
        axes = axes * pivots.sign()
        outer = _paired_frame(self.encoder[0].out_features, dim)
        inner = _paired_frame(self.encoder[2].out_features, dim)
        for layer, weight in (
            (self.encoder[0], outer @ axes),
            (self.encoder[2], inner @ outer.T),
            (self.location, inner.T),
            (self.decoder[0], inner),
            (self.decoder[2], outer @ inner.T),
            (self.decoder[4], axes.T @ outer.T),
        ):
            layer.weight.copy_(weight)
            layer.bias.zero_()

    def calibrate(self, y, options, generator):
        self.center.copy_(y.mean(0))
        self.scale.copy_(y.std(0, unbiased=False).clamp_min(1e-6))
        if options.get('initialization') == 'pca':
            self._initialize_pca((y - self.center) / self.scale)
        optimizer = torch.optim.Adam(self.parameters(), lr=options['learning_rate'])
        for _ in range(options['epochs']):
            for indices in torch.randperm(len(y), generator=generator).split(128):
                batch = y[indices]
                mean, _ = self.encode(batch)
                loss = ((self.decode(mean) - batch) / self.scale).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            mean, _ = self.encode(y)
            self.location_center.copy_(mean.mean(0))
            self.location_scale.copy_(mean.std(0, unbiased=False).clamp_min(CODE_SCALE_FLOOR))
            fitted = self.decode(self.encode(y)[0])
            self.noise.copy_((fitted - y).square().mean(0).clamp_min(options['noise_floor']))

    def local_bound(self, y, eps):
        """Per-row reconstruction log density (MC) plus exact code entropy."""
        mean, var = self.encode(y)
        samples = mean + eps * var.sqrt()
        error = (self.decode(samples) - y).square().mean(0)
        logp = -.5 * (error / self.noise + (2 * math.pi * self.noise).log()).sum(1)
        entropy = .5 * (var.log() + math.log(2 * math.pi) + 1).sum(1)
        return mean, var, logp + entropy


def code_targets(state):
    """Sum r_tk E[z_tk] and r_tk over the same retained observations as the LDS."""
    from ..dynamics import _shared_state
    if _shared_state.enabled(state):
        # The gate-conditioned path is common to all labels. Use each frame
        # once, even when small soft responsibilities are pruned from views.
        means = torch.as_tensor(state.gpmodels[0][0]._shared_path.means)
        return means, means.new_ones((len(means), 1))
    target = torch.zeros_like(state.deep_koopman.mean)
    mass = target.new_zeros((len(target), 1))
    for k, gp in enumerate(state.gpmodels[0]):
        if gp.indexes:
            idx = torch.as_tensor(gp.indexes, dtype=torch.long)
            means = torch.stack(gp.f_star_sm[1:]).reshape(len(idx), -1)
            weights = state.resp_last[idx, k, None]
            target[idx] += weights * means
            mass[idx] += weights
    return target, mass


class DeepKoopman:
    """One retained neural block. Proposals read it without copying or training."""

    def __init__(self, values, dim, options):
        self.options = options
        self.y = torch.as_tensor(values[:, :, 0], dtype=torch.float64)
        self.indices = calibration_indices(options, len(values))
        # The pretraining seed also draws the ridges of the beta-process dictionary.
        seed = options.get('pretrain_seed', options['seed'])
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(options.get('init_seed', seed))
            generator = torch.Generator().manual_seed(seed)
            if 'beta_features' in options:
                from ._beta_koopman import AdaptiveCodeNetwork
                self.net = AdaptiveCodeNetwork(self.y[self.indices], dim, options, generator)
                self.net.update_posterior(self._evaluation_batches())
            else:
                self.net = CodeNetwork(self.y.shape[1], dim, initialization=options.get('initialization', 'random'))
                self.net.calibrate(self.y[self.indices], options, generator)
        self.history = []
        self._refresh()

    def _draw(self, count, seed):
        return torch.randn((self.options['samples'], count, self.net.location.out_features),
                           generator=torch.Generator().manual_seed(seed), dtype=torch.float64)

    def _evaluation_batches(self):
        # Reuse the same evaluation draws at every iteration for paired comparisons.
        for i, batch in enumerate(self.y.split(256)):
            yield batch, self._draw(len(batch), self.options['seed'] + 1 + i)

    @torch.no_grad()
    def _refresh(self):
        rows = [self.net.local_bound(batch, eps) for batch, eps in self._evaluation_batches()]
        self.mean, self.variance, local = (torch.cat(items) for items in zip(*rows))
        self.local_score = float(local.sum())
        if 'beta_features' in self.options:
            self.local_score -= float(self.net.posterior.kl())
        if not math.isfinite(self.local_score):
            raise FloatingPointError('Nonfinite Deep Koopman reconstruction or entropy')

    def with_history(self, history):
        """Share this network and its codes under an updated training record."""
        shared = copy(self)
        shared.history = history
        return shared

    def advance(self, state):
        """Optimize only neural parameters, holding the accepted state moments fixed."""
        options = self.options
        if not options['steps'] or len(self.history) >= options['rounds']:
            return None
        target, mass = code_targets(state)
        tau = self.mean.new_tensor(state.gpmodels[0][0].fixed_observation_model.expected_precision)
        # Constants in the neural coordinate objective (including state covariance)
        # cancel. The state posterior and its dynamics are never differentiated.
        def cost(mean, var, idx):
            return .5 * ((mass[idx] * (mean.square() + var) - 2 * target[idx] * mean) * tau).sum()

        candidate = copy(self)
        candidate.net = deepcopy(self.net)
        if 'beta_features' in options:
            candidate.net.select_encoder_features()
        optimizer = torch.optim.Adam(candidate.net.parameters(), lr=options['learning_rate'])
        seed = options['seed'] + (len(self.history) + 1) * 100000
        rng = torch.Generator().manual_seed(seed)
        for step in range(options['steps']):
            idx = torch.randperm(len(self.y), generator=rng)[:256]
            mean, var, local = candidate.net.local_bound(self.y[idx], self._draw(len(idx), seed + step))
            loss = (cost(mean, var, idx) - local.sum()) / len(idx)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        try:
            if 'beta_features' in options:
                candidate.net.update_posterior(candidate._evaluation_batches())
            candidate._refresh()
            gain = candidate.local_score - self.local_score + float(
                cost(self.mean, self.variance, slice(None)) - cost(candidate.mean, candidate.variance, slice(None)))
            if not math.isfinite(gain):
                raise FloatingPointError('Nonfinite Deep Koopman neural gain')
        except FloatingPointError as error:
            return self.with_history(self.history + [dict(neural_gain=None, accepted=False, error=str(error))])
        return (candidate if gain > 0 else self).with_history(
            self.history + [dict(neural_gain=gain, accepted=gain > 0)])
