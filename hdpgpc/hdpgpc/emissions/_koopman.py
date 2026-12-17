"""An offline affine autoencoder trained alternately with bnomad.

The fitted decoder is frozen during each ordinary HDPGPC fit. Only the encoder
step uses an auxiliary loss. It never modifies bnomad's structural score.
"""
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
import torch

from ._fixed_observation import AffineGaussianObservation
from ._predictive_basis import prepare_space, optimize_basis

if TYPE_CHECKING:
    from ..model import HDPGPC


@dataclass(frozen=True)
class _Feedback:
    """Small latent quantities from a frozen fit, indexed by cluster_ids."""
    cluster_ids: np.ndarray
    pair_counts: np.ndarray
    pair_indices: np.ndarray
    labels: np.ndarray
    transitions: np.ndarray
    intercepts: np.ndarray
    process_covariances: np.ndarray
    posterior_means: np.ndarray


@dataclass(frozen=True)
class KoopmanStep(_Feedback):
    """Row zero of losses scores the incoming encoder on this partition.

    pair_counts precede the support check. pair_indices are the surviving pairs.
    Operators and posterior means belong to the incoming fit.
    """
    incoming_encoder: np.ndarray
    minimum_pairs: int
    losses: np.ndarray
    best_iteration: int
    refit_iterations: int
    refit_clusters: int


@dataclass(frozen=True)
class KoopmanFit:
    """Matched encoder, unscaled observation calibration and final fitted LDS."""
    model: 'HDPGPC'
    observation: AffineGaussianObservation
    encoder: np.ndarray
    steps: tuple[KoopmanStep, ...]
    stop_reason: str

    def transform(self, observations):
        """Raw encoder coordinates, distinct from smoothed LDS states."""
        x = np.asarray(observations, dtype=float)
        if x.ndim == 3 and x.shape[-1] == 1:
            x = x[..., 0]
        if x.ndim != 2 or x.shape[1] != len(self.encoder) or not np.isfinite(x).all():
            raise ValueError('Expected finite observation rows matching the fitted encoder')
        return (x - self.observation.offset) @ self.encoder


def _feedback(model, indices, pairs, minimum):
    """Gather only the small latent quantities needed for calibration.

    All three clocks agree on adjacent observations retained by the same
    component. Never treat a skipped tick or an independent join as one step.
    """
    labels = np.asarray(model.labels_, dtype=np.int64)
    ids = np.unique(labels)
    same = labels[pairs[:, 0]] == labels[pairs[:, 1]]
    pairs = pairs[same]
    sources = labels[pairs[:, 0]]
    counts = np.bincount(np.searchsorted(ids, sources), minlength=len(ids))
    pairs = pairs[np.isin(sources, ids[counts >= minimum])]
    means = np.empty((len(indices), len(model.config.x_basis)))
    matrices, offsets, covariances = [], [], []
    for cluster in ids:
        gp = model._backend.gpmodels[0][int(cluster)]
        A = gp.A[-1].detach().cpu().numpy()
        matrices.append(A)
        covariances.append(gp.Gamma[-1].detach().cpu().numpy())
        offsets.append(gp.b[-1].detach().cpu().numpy().reshape(-1)
                       if model.config.dynamics.constant_input else np.zeros(len(A)))
        rows = np.flatnonzero(labels[indices] == cluster)
        if not len(rows):
            continue
        # The physical-clock backend also maintains observation-indexed views.
        retained = np.asarray(gp.indexes, dtype=int)
        positions = np.searchsorted(retained, indices[rows])
        if (len(gp.f_star_sm) != len(retained)+1 or np.any(positions >= len(retained))
                or not np.array_equal(retained[positions], indices[rows])):
            raise ValueError('Missing retained posterior for a committed Koopman calibration row')
        means[rows] = torch.stack([gp.f_star_sm[p+1].reshape(-1) for p in positions]).detach().cpu().numpy()
    return _Feedback(ids, counts, pairs, labels.copy(), np.stack(matrices),
                     np.stack(offsets), np.stack(covariances), means)


def _objective(space, feedback, prediction_weight, posterior_weight, profile, ridge, intercept):
    """Cache pair membership and whitening once per frozen E-step."""
    labels, pairs = feedback.labels, feedback.pair_indices
    x = torch.from_numpy((space.values[space.indices] - space.mean) @ space.whitening)
    variance = torch.from_numpy(space.scales ** 2)
    target = torch.from_numpy(feedback.posterior_means)
    groups = []
    for pos, k in enumerate(feedback.cluster_ids):
        selected = pairs[labels[pairs[:, 0]] == k]
        if len(selected):
            i, j = np.searchsorted(space.indices, selected).T
            groups.append((torch.from_numpy(i), torch.from_numpy(j),
                           torch.from_numpy(feedback.transitions[pos]),
                           torch.from_numpy(feedback.intercepts[pos])))
    eye = torch.eye(space.dimension, dtype=torch.float64)

    def loss(q):
        codes = x @ q
        reconstruction = 1 - torch.sum(variance[:, None] * q.square()) / space.total_variance
        agreement = (codes - target).square().mean()
        residual = codes.new_zeros(())
        for i, j, A, b in groups:
            source, dest = codes[i], codes[j]
            if profile:
                if intercept:
                    source = source - source.mean(0)
                    dest = dest - dest.mean(0)
                # The profiled predictor is auxiliary. It never replaces LDS A.
                beta = torch.linalg.solve(source.T @ source + len(i)*ridge*eye, source.T @ dest)
                residual = residual + (source @ beta - dest).square().sum() + len(i)*ridge*beta.square().sum()
            else:
                residual = residual + (source @ A.T + b - dest).square().sum()
        prediction = residual / (max(1, len(pairs)) * space.dimension)
        total = reconstruction + prediction_weight*prediction + posterior_weight*agreement
        return torch.stack((total, reconstruction, prediction, agreement))
    return loss


class KoopmanAutoencoder:
    """Prepare a shared whitened affine encoder and a PCA starting decoder.

    Input rows are an ordered sequence (T,D) or (T,D,1). The optional segment
    IDs restrict encoder training pairs only. They do not reset the LDS.
    No reference labels are accepted. Use separate fits for unrelated records.

    fit(build_config) calls build_config(decoder) for each fresh offline fit.
    This keeps the caller's HDP, clock, Sigma multiplier and scoring policies.
    feedback='lds' uses inferred A and b, 'profiled' fits a ridge predictor
    per inferred state. Both can anchor codes to smoothed latent means.
    """
    loss_columns = ('total', 'reconstruction', 'prediction', 'posterior')

    def __init__(self, observations, grid, *, components=5, max_samples=400,
                 epochs=50, learning_rate=.01, prediction_weight=1., posterior_weight=.1,
                 feedback='lds', prediction_ridge=1e-6, min_pairs=2,
                 whitening_components=None, rank_tolerance=1e-6, sampling='uniform',
                 random_state=42, times=None, segment_ids=None, noise_floor=1e-6):
        if feedback not in ('lds', 'profiled'):
            raise ValueError('feedback must be lds or profiled')
        if not np.isfinite(posterior_weight) or posterior_weight < 0:
            raise ValueError('posterior_weight must be finite and nonnegative')
        if isinstance(min_pairs, bool) or not isinstance(min_pairs, Integral) or min_pairs < 1:
            raise ValueError('min_pairs must be a positive integer')
        self._space = s = prepare_space(observations, grid, components=components,
            max_samples=max_samples, epochs=epochs, learning_rate=learning_rate,
            prediction_weight=prediction_weight, prediction_ridge=prediction_ridge,
            whitening_components=whitening_components, rank_tolerance=rank_tolerance,
            sampling=sampling, random_state=random_state, lag=1, times=times,
            segment_ids=segment_ids, noise_floor=noise_floor)
        self.epochs, self.learning_rate = epochs, learning_rate
        self.prediction_weight, self.posterior_weight = prediction_weight, posterior_weight
        self.feedback, self.prediction_ridge = feedback, prediction_ridge
        self.min_pairs, self.noise_floor = min_pairs, noise_floor
        self.indices, self.pair_indices = s.indices, s.pairs
        self.whitening_dimension = len(s.scales)
        self.numerical_rank = s.rank
        self._initial = np.eye(self.whitening_dimension, s.dimension)
        # Match the sign convention of the existing zero-weight prediction control.
        W = s.whitening[:, :s.dimension]
        self._initial *= np.sign(W[np.abs(W).argmax(0), np.arange(s.dimension)])
        self.initial_observation, self.initial_encoder = self._decode(self._initial)

    def _decode(self, basis):
        s = self._space
        encoder = s.whitening @ basis
        decoder = s.decoder_basis @ basis
        x = s.values[s.indices] - s.mean
        residual = x - (x @ encoder) @ decoder.T
        noise = np.diag(np.maximum(residual.var(axis=0, ddof=1), self.noise_floor))
        return AffineGaussianObservation(C=decoder, Sigma=noise, offset=s.mean,
            observation_grid=s.coordinates, latent_covariance=np.eye(s.dimension)), encoder

    def fit(self, build_config, *, rounds=2, initialization='partition', birth_diagnostic_limit=0):
        """Alternate held-fixed LDS fits and encoder steps. Return the last matched fit.

        Zero rounds or both weights zero gives one ordinary PCA-initialized fit.
        A step must improve its own frozen objective before a new fit is run.
        By default each refit starts from the preceding hard partition, with
        fresh parameters. Set initialization='fresh' to restart the search.
        """
        from ..model import HDPGPC
        if initialization not in ('partition', 'fresh'):
            raise ValueError('initialization must be partition or fresh')
        if isinstance(rounds, bool) or not isinstance(rounds, Integral) or rounds < 0:
            raise ValueError('rounds must be a nonnegative integer')
        s = self._space

        def fit_one(observation, labels=None):
            config = build_config(observation)
            if config.inference.schedule not in (None, 'offline') or not config.inference.hard_assignments:
                raise ValueError('Koopman calibration requires offline hard assignments')
            if (config.observation.fixed_grid is None or config.observation.family != 'linear'
                    or config.observation.C_policy.mode != 'fixed'
                    or not np.array_equal(config.observation.C_policy.value, observation.C)
                    or not np.array_equal(config.observation.fixed_offset, observation.offset)
                    or not np.array_equal(config.observation.fixed_grid, observation.grid)):
                raise ValueError('build_config must install the supplied fixed affine decoder')
            if config.dynamics.A_policy is None or config.dynamics.A_policy.mode != 'cluster':
                raise ValueError('Koopman calibration requires learned per-cluster A')
            return HDPGPC(config).fit(s.values[..., None], grid=s.coordinates,
                                       birth_diagnostic_limit=birth_diagnostic_limit,
                                       initial_labels=labels)

        basis = self._initial
        observation, encoder = self.initial_observation, self.initial_encoder
        model = fit_one(observation)
        steps = []
        reason = 'round_limit' if rounds else 'frozen'
        for iteration in range(rounds):
            if not (self.prediction_weight or self.posterior_weight):
                reason = 'zero_weights'
                break
            if s.dimension == self.whitening_dimension:
                reason = 'full_subspace'
                break
            intercept = model.config.dynamics.constant_input
            profile = self.feedback == 'profiled'
            minimum = max(self.min_pairs, s.dimension + int(intercept) + 1) if profile else self.min_pairs
            feedback = _feedback(model, self.indices, self.pair_indices, minimum)
            if not len(feedback.pair_indices) and self.prediction_weight:
                reason = 'no_supported_pairs'
                break
            loss = _objective(s, feedback, self.prediction_weight, self.posterior_weight,
                              profile, self.prediction_ridge, intercept)
            basis, losses, best = optimize_basis(torch.from_numpy(basis), loss, epochs=self.epochs,
                learning_rate=self.learning_rate, warm_start=True)
            incoming_encoder = encoder
            if model.config.verbose != 'silent':
                print(f'Koopman round {iteration+1}: {len(feedback.pair_indices)} pairs, '
                      f'frozen objective {losses[0, 0]:.6g} -> {losses[best, 0]:.6g}, step {best}', flush=True)
            if best:
                # The previous model informs the encoder only. Rebuild the entire
                # LDS and HDP in the new basis, optionally seeding its hard path.
                del model
                observation, encoder = self._decode(basis)
                model = fit_one(observation, feedback.labels if initialization == 'partition' else None)
            steps.append(KoopmanStep(**vars(feedback), incoming_encoder=incoming_encoder,
                minimum_pairs=minimum, losses=losses, best_iteration=best,
                refit_iterations=len(model._backend.train_elbo) if best else 0,
                refit_clusters=model.n_clusters_ if best else 0))
            if best == 0:
                reason = 'no_improvement'
                break
        return KoopmanFit(model, observation, encoder, tuple(steps), reason)
