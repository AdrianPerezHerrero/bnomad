"""Pooled conjugate MFA: shared loadings/noise and cluster-specific intercepts.

For each feature row the joint regression coefficients are [mu_1,...,mu_K,C].
A single normal/inverse-gamma posterior retains intercept/loading correlations;
cluster emissions expose its [mu_k,C] marginals for existing LDS conditioning.
"""
import torch

from ._factor_analysis import FactorAnalysisPosterior, refresh_factor_observation
from ._observation import ObservationHistory
from ..dynamics._parameter_posterior import ConstrainedPairPosterior


class SharedFactorAnalysisPolicy:
    scope = 'shared'
    factor_analysis = True

    def __init__(self, C, Sigma, degrees, mean_precision=1., loading_precision=1.):
        self.initial_C = torch.as_tensor(C, dtype=torch.float64).clone()
        self.initial_Sigma = torch.as_tensor(Sigma, dtype=torch.float64).clone()
        self.degrees = degrees
        self.mean_precision = mean_precision
        self.loading_precision = loading_precision
        self.intercepts = 0
        self.slots = []  # posterior intercept slot of each cluster position
        self.prior = self._prior(0)
        self.posterior = self.prior
        self.C, self.Sigma = self.initial_C.clone(), self.initial_Sigma.clone()

    def _prior(self, count):
        C = self.initial_C
        mean = torch.cat((C.new_zeros((len(C), count)), C), dim=1)
        precision = torch.diag(C.new_tensor(
            [self.mean_precision]*count + [self.loading_precision]*C.shape[1]))
        return ConstrainedPairPosterior(mean, precision, self.degrees,
                                        self.initial_Sigma, noise='diagonal')

    def attach(self, emission):
        # Preserve the local mean on proposal copies/reordering. A new cluster
        # starts at its own original mean prior, not an existing cluster's slot.
        previous_owner = getattr(emission, 'observation_policy', None)
        local = getattr(emission, 'observation_params', None)
        if local is None:
            # An online birth copy carries no local posterior yet.
            local = FactorAnalysisPosterior.prior(self.initial_C, self.initial_Sigma, self.degrees,
                                                  self.mean_precision, self.loading_precision)
        mean = torch.as_tensor(local.m_mean).clone()
        mean[:, 1:] = self.C
        inverse = torch.cholesky_inverse(torch.linalg.cholesky(
            torch.as_tensor(local.m_r_cov)))
        # Shared loading uncertainty comes from the global posterior. Keep the
        # existing local intercept covariance/cross-covariance where possible.
        global_inverse = torch.cholesky_inverse(torch.linalg.cholesky(self.posterior.m_r_cov))
        if self.intercepts == 0 or not getattr(previous_owner, 'factor_analysis', False):
            inverse[0, 1:] = 0
            inverse[1:, 0] = 0
            inverse[1:, 1:] = global_inverse[self.intercepts:, self.intercepts:]
        # Once fitted, existing marginal cross-covariances must stay intact.
        emission.observation_params = FactorAnalysisPosterior(
            mean, torch.linalg.inv(inverse), self.posterior.n0, self.Sigma, noise='diagonal')
        emission.observation_policy = self
        emission.C = ObservationHistory(self, 'C', emission)
        emission.Sigma = ObservationHistory(self, 'Sigma', emission)
        emission.C_def, emission.Sigma_def = self.initial_C, self.initial_Sigma
        refresh_factor_observation(emission)
        variance = self.Sigma.diag().sqrt().reshape(-1, 1)
        if emission.y_var:
            emission.y_var[-1] = variance
        else:
            emission.y_var = [variance]
        emission.gp.assign_alpha_ini(self.Sigma, emission.Gamma[0])

    def kl(self):
        return self.posterior.kl_divergence(self.prior)

    def convert(self, target):
        method = {'numpy': 'to_numpy', 'torch': 'to_torch',
                  'cpu': 'to_cpu', 'cuda': 'to_cuda'}[target]
        getattr(self.prior, method)()
        if self.posterior is not self.prior:
            getattr(self.posterior, method)()
        for name in ('initial_C', 'initial_Sigma'):
            value = getattr(self, name)
            if target == 'numpy':
                value = torch.as_tensor(value).detach().cpu().numpy()
            else:
                value = torch.as_tensor(value)
                if target in ('cpu', 'cuda'):
                    value = getattr(value, target)()
            setattr(self, name, value)
        self.C = self.posterior.m_mean[:, self.intercepts:]
        self.Sigma = self.posterior.get_scale()

    def follow(self, source_order):
        """Keep each cluster's intercept slot when clusters are reordered, kept or born.

        source_order[k] is the previous position of the cluster now at k; a
        position past the known clusters is a new cluster without a slot yet.
        """
        slots = self._slots()
        self.slots = [slots[int(s)] if int(s) < len(slots) else None for s in source_order]

    def _slots(self):
        # Policies saved before slots were tracked hold one slot per cluster, in order.
        return list(getattr(self, 'slots', range(self.intercepts)))

    def _with_slots(self, count):
        """The posterior with a fresh prior intercept slot for each cluster lacking one."""
        slots = self._slots()[:count]
        slots += [None] * (count - len(slots))
        new = [k for k, slot in enumerate(slots) if slot is None]
        if not new:
            return self.posterior, slots
        old, added = self.intercepts, len(new)
        mean, precision = self.posterior.m_mean, self.posterior.m_r_cov
        size = mean.shape[1] + added
        keep = torch.tensor(list(range(old)) + list(range(old + added, size)))
        joint_mean = mean.new_zeros((mean.shape[0], size))
        joint_mean[:, keep] = mean
        joint_precision = precision.new_zeros((size, size))
        joint_precision[keep[:, None], keep] = precision
        joint_precision[old:old + added, old:old + added] = self.mean_precision * torch.eye(
            added, dtype=precision.dtype, device=precision.device)
        for offset, cluster in enumerate(new):
            slots[cluster] = old + offset
        return ConstrainedPairPosterior(joint_mean, joint_precision, self.posterior.n0,
                                        self.posterior.scale, noise='diagonal'), slots

    def _regression_prior(self, count, online):
        if online:
            return self._with_slots(count)
        return self._prior(count), list(range(count))

    def _transformed(self, Y, U):
        """Hook for an emission that is affine in a transform of the observations."""
        return Y

    def _fit_mean(self, base, precision, information, Y, U, latent_cov, mass):
        return torch.cholesky_solve(information.T, torch.linalg.cholesky(precision)).T

    def update(self, emissions, responsibilities, *, online=False, current_index=None):
        """Pooled normal/inverse-gamma update of the intercepts, loadings and noise.

        Offline responsibilities have shape (beats, clusters) and the update is
        recomputed from the prior with every retained beat. Online
        responsibilities have shape (clusters,) and the current beat is added to
        the posterior; each cluster keeps its intercept slot (see follow).
        """
        latent = self.C.shape[1]
        base, slots = self._regression_prior(len(emissions), online)
        dimension = base.m_mean.shape[1]
        intercepts = dimension - latent
        data, design = [], []
        latent_cov = self.C.new_zeros((dimension, dimension))
        mass = 0.
        for cluster, emission in enumerate(emissions):
            positions = range(len(emission.indexes))
            if online:
                positions = [p for p in positions[-1:] if emission.indexes[p] == current_index]
            for position in positions:
                index = emission.indexes[position]
                weight = float(responsibilities[cluster] if online else responsibilities[index, cluster])
                if weight <= 0:
                    continue
                root = weight**.5
                observation = emission.y_train[position].reshape(-1, 1) - emission.direct_observation_offset
                column = self.C.new_zeros((dimension, 1))
                column[slots[cluster]] = root
                column[intercepts:] = root * emission.f_star_sm[position+1].reshape(-1, 1)
                data.append(root * observation)
                design.append(column)
                latent_cov[intercepts:, intercepts:] += weight * emission.cov_f_sm[position+1]
                mass += weight
        if not mass:
            return
        Y, U = torch.cat(data, 1), torch.cat(design, 1)
        Y = self._transformed(Y, U)
        precision = base.m_r_cov + U @ U.T + latent_cov
        precision = .5*(precision+precision.T)
        information = base.m_mean @ base.m_r_cov + Y @ U.T
        mean = self._fit_mean(base, precision, information, Y, U, latent_cov, mass)
        error, delta = Y - mean @ U, mean-base.m_mean
        residual = (error.square().sum(1) + ((mean @ latent_cov)*mean).sum(1)
                    + ((delta @ base.m_r_cov)*delta).sum(1))
        scale = torch.diag((base.n0*base.scale.diag()+residual)/(base.n0+mass))
        self.prior = self._prior(intercepts) if online else base
        self.posterior = ConstrainedPairPosterior(mean, precision, base.n0+mass,
                                                   scale, noise='diagonal')
        self.intercepts, self.slots = intercepts, slots
        self.C, self.Sigma = mean[:, intercepts:], scale
        self._publish(emissions, online)

    def _publish(self, emissions, online):
        mean, precision, scale = self.posterior.m_mean, self.posterior.m_r_cov, self.Sigma
        slots, intercepts, dimension = self.slots, self.intercepts, mean.shape[1]
        inverse = torch.cholesky_inverse(torch.linalg.cholesky(precision))
        for cluster, emission in enumerate(emissions):
            joint = [slots[cluster]] + list(range(intercepts, dimension))
            covariance = inverse[joint][:, joint]
            emission.observation_params = FactorAnalysisPosterior(
                mean[:, joint], torch.linalg.inv(covariance), self.posterior.n0,
                scale, noise='diagonal')
            emission.observation_policy = self
            emission.C = ObservationHistory(self, 'C', emission)
            emission.Sigma = ObservationHistory(self, 'Sigma', emission)
            refresh_factor_observation(emission)
            if emission.y_var:
                emission.y_var[-1] = scale.diag().sqrt().reshape(-1, 1)
