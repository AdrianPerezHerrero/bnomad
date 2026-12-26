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
    if not isinstance(options, dict) or set(options) != required:
        raise ValueError('Invalid Deep Koopman recipe')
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


def calibration_indices(options, count):
    size = min(count, options['max_samples'])
    if size < 2:
        raise ValueError('Deep Koopman needs at least two calibration observations')
    if options['sampling'] == 'prefix':
        return np.arange(size)
    return np.sort(np.random.default_rng(options['seed']).choice(count, size, replace=False))


@dataclass(frozen=True)
class DeepKoopmanInitialization(AffineGaussianObservation):
    """The identity code observation and a data-only neural training recipe."""
    options: dict


def deep_koopman_observation(grid, *, components, epochs=100, steps=5, rounds=10,
                             samples=2, learning_rate=0.001, max_samples=400,
                             sampling='uniform', random_state=0, noise_floor=1e-6,
                             beta_features=None, beta_mass=2., slab_scale=.3):
    """Build a Gaussian code observation with an MLP or beta-process residual.

    With beta_features >= 0, PCA and variational regression replace MLP
    pretraining (epochs). Zero selects an affine Gaussian code control.
    """
    if type(components) is not int or components < 1:
        raise ValueError('Deep Koopman requires positive integer components')
    grid = np.asarray(grid, dtype=float)
    options = dict(grid=grid[:, None] if grid.ndim == 1 else grid.copy(), epochs=epochs,
                   steps=steps, rounds=rounds, samples=samples, learning_rate=learning_rate,
                   max_samples=max_samples, sampling=sampling, seed=random_state, noise_floor=noise_floor)
    if beta_features is not None:
        options.update(beta_features=beta_features, beta_mass=beta_mass, slab_scale=slab_scale)
    elif beta_mass != 2. or slab_scale != .3:
        raise ValueError('Set beta_features to use the adaptive Koopman prior')
    validate_options(options)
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


class CodeNetwork(nn.Module):
    """Shared MLP with a diagonal Gaussian encoder and Gaussian decoder."""

    def __init__(self, features, dim):
        super().__init__()
        # Keep the requested code dimension as the narrowest learned layer.
        inner = max(16, dim)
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

    def calibrate(self, y, options, generator):
        self.center.copy_(y.mean(0))
        self.scale.copy_(y.std(0, unbiased=False).clamp_min(1e-6))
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
            self.location_scale.copy_(mean.std(0, unbiased=False).clamp_min(1e-5))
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
    if getattr(state, 'dynamics_clock', None) == 'shared-clock':
        # All regimes emit from the same smoothed state at t. This includes
        # the outgoing gate potential and the responsibility mass is one.
        path = state.gpmodels[0][0]._shared_path
        target = torch.as_tensor(path.means).to(state.deep_koopman.mean)
        return target, target.new_ones((len(target), 1))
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
        seed = options['seed']
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            generator = torch.Generator().manual_seed(seed)
            if 'beta_features' in options:
                from ._beta_koopman import AdaptiveCodeNetwork
                self.net = AdaptiveCodeNetwork(self.y[self.indices], dim, options, generator)
                self.net.update_posterior(self._evaluation_batches())
            else:
                self.net = CodeNetwork(self.y.shape[1], dim)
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
        if 'beta_features' in options:
            candidate.net.update_posterior(candidate._evaluation_batches())
        candidate._refresh()
        gain = candidate.local_score - self.local_score + float(
            cost(self.mean, self.variance, slice(None)) - cost(candidate.mean, candidate.variance, slice(None)))
        chosen = candidate if gain > 0 else copy(self)
        chosen.history = self.history + [dict(neural_gain=gain, accepted=gain > 0)]
        return chosen
