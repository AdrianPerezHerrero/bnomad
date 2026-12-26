"""Finite beta-process approximation for a shared Koopman observation model.

Each decoder channel is a Bernoulli-process draw. A feature has a common
inclusion probability and independent Gaussian slabs across channels. The
amortized encoder is a variational parameter, not another generative draw.
"""
import math

import torch
from torch import nn


class BetaBernoulliResidual(nn.Module):
    """Mean field across features/channels, retaining q(weight | inclusion)."""

    def __init__(self, features, slab_variance, mass):
        super().__init__()
        self.alpha = mass / max(1, features)
        self.register_buffer('slab', slab_variance.clone())
        shape = (features, len(slab_variance))
        self.register_buffer('a', slab_variance.new_full((features,), self.alpha))
        self.register_buffer('b', torch.ones_like(self.a))
        self.register_buffer('prob', slab_variance.new_full(shape, self.alpha / (1 + self.alpha)))
        self.register_buffer('mean', slab_variance.new_zeros(shape))
        self.register_buffer('var', slab_variance.expand(shape).clone())

    @property
    def weight(self):
        return self.prob * self.mean

    @property
    def variance(self):
        return self.prob * (self.var + (1 - self.prob) * self.mean.square())

    @torch.no_grad()
    def update(self, gram, cross, noise, sweeps=5):
        """CAVI with E[H' H] and E[H' (Y - affine)] summed over observations."""
        w = self.weight
        for _ in range(sweeps):
            odds = self.a.digamma() - self.b.digamma()
            for j in range(len(self.a)):
                # Remove the old contribution before computing the partial residual.
                w[j].zero_()
                v = (self.slab.reciprocal() + gram[j, j] / noise).reciprocal()
                m = v * (cross[j] - gram[j] @ w) / noise
                self.var[j], self.mean[j] = v, m
                log_bf = .5 * ((v / self.slab).log() + m.square() / v)
                self.prob[j] = (odds[j] + log_bf).sigmoid()
                w[j] = self.prob[j] * m
            counts = self.prob.sum(1)
            self.a.copy_(self.alpha + counts)
            self.b.copy_(1 + self.prob.shape[1] - counts)

    def kl(self):
        """Global KL, with inactive slabs integrated out and 0 log 0 = 0."""
        a, b, p = self.a, self.b, self.prob
        normalizer = (a + b).digamma()
        log_p, log_q = a.digamma() - normalizer, b.digamma() - normalizer
        beta = ((a - self.alpha) * log_p + (b - 1) * log_q
                + (a + b).lgamma() - a.lgamma() - b.lgamma() - math.log(self.alpha))
        bern = (torch.xlogy(p, p) + torch.xlogy(1-p, 1-p)
                - p * log_p[:, None] - (1-p) * log_q[:, None])
        slab = .5 * ((self.var + self.mean.square()) / self.slab - 1 + (self.slab / self.var).log())
        return beta.sum() + (bern + p * slab).sum()


class AdaptiveCodeNetwork(nn.Module):
    """Whitened affine backbone plus a sparse dictionary of nonlinear ridges."""

    def __init__(self, y, dim, options, generator):
        super().__init__()
        k = options['beta_features']
        self.register_buffer('center', y.mean(0))
        centered = y - self.center
        _, singular, vt = torch.linalg.svd(centered, full_matrices=False)
        if dim >= len(y) or dim > len(vt) or singular[dim-1] <= 1e-10 * singular[0]:
            raise ValueError('Adaptive Koopman requires sufficient calibration rank for components')
        scale = singular[:dim] / math.sqrt(len(y))
        self.register_buffer('projection', vt[:dim].T / scale)
        self.register_buffer('loading', vt[:dim] * scale[:, None])
        code = centered @ self.projection
        error = centered - code @ self.loading
        # Include the initial code uncertainty when estimating the observation noise.
        noise = error.square().mean(0) + math.exp(-4.) * self.loading.square().sum(0)
        self.register_buffer('noise', noise.clamp_min(options['noise_floor']))
        directions = torch.randn((dim, k), generator=generator, dtype=y.dtype)
        self.register_buffer('direction', nn.functional.normalize(directions, dim=0))
        self.register_buffer('bias', torch.randn(k, generator=generator, dtype=y.dtype))
        # Residualize against the affine span so a ridge cannot simply repeat a PC.
        h = torch.tanh(code @ self.direction + self.bias)
        self.register_buffer('offset', h.mean(0))
        self.register_buffer('linear', code.T @ h / len(code))
        residual = h - self.offset - code @ self.linear
        self.register_buffer('scale', residual.square().mean(0).sqrt().clamp_min(.05))
        slab = centered.square().mean(0).clamp_min(options['noise_floor']) * options['slab_scale']**2
        self.posterior = BetaBernoulliResidual(k, slab, options['beta_mass'])
        self.location = nn.Linear(y.shape[1], dim, dtype=y.dtype)
        with torch.no_grad():
            self.location.weight.copy_(self.projection.T)
            self.location.bias.zero_()
        self.correction = nn.Parameter(y.new_zeros((k, dim)))
        self.log_variance = nn.Parameter(y.new_full((dim,), -4.))
        self.register_buffer('gate', y.new_zeros(k))

    def features(self, a):
        return (torch.tanh(a @ self.direction + self.bias) - self.offset - a @ self.linear) / self.scale

    def encode(self, y):
        centered = y - self.center
        h = self.features(centered @ self.projection)
        mean = self.location(centered) + (h * self.gate) @ self.correction
        return mean, self.log_variance.clamp(-16., 6.).exp().expand_as(mean)

    def decode(self, a):
        return self.center + a @ self.loading + self.features(a) @ self.posterior.weight

    def decoder_variance(self, a):
        return self.features(a).square() @ self.posterior.variance

    @torch.no_grad()
    def reconstruct(self, codes):
        a = codes if torch.is_tensor(codes) else torch.tensor(codes, dtype=self.center.dtype)
        return self.decode(a).numpy()

    def local_bound(self, y, eps):
        mean, var = self.encode(y)
        samples = mean + eps * var.sqrt()
        error = ((self.decode(samples) - y).square() + self.decoder_variance(samples)).mean(0)
        logp = -.5 * (error / self.noise + (2 * math.pi * self.noise).log()).sum(1)
        entropy = .5 * (var.log() + math.log(2 * math.pi) + 1).sum(1)
        return mean, var, logp + entropy

    @torch.no_grad()
    def update_posterior(self, batches):
        k = len(self.gate)
        gram = self.center.new_zeros((k, k))
        cross = self.center.new_zeros((k, len(self.center)))
        for y, eps in batches:
            mean, var = self.encode(y)
            a = mean + eps * var.sqrt()
            h = self.features(a)
            residual = y - self.center - a @ self.loading
            gram += (h.mT @ h).mean(0)
            cross += (h.mT @ residual).mean(0)
        self.posterior.update(gram, cross, self.noise)

    @torch.no_grad()
    def select_encoder_features(self):
        # A median-probability mask only constrains the *proposal encoder*.
        # The decoder always integrates the whole variational posterior.
        self.gate.copy_((self.posterior.prob > .5).any(1))

    def summary(self):
        p = self.posterior.prob
        return dict(active_features=int((p > .5).any(1).sum()), active_links=int((p > .5).sum()),
                    expected_features=float((1 - (1 - p).prod(1)).sum()),
                    expected_links=float(p.sum()), feature_kl=float(self.posterior.kl()),
                    encoder_features=int(self.gate.sum()))
