"""Public input/result adaptation over the native online and offline engines."""

from __future__ import annotations

from copy import deepcopy
import math
from numbers import Integral, Real

from ..config import HDPGPCConfig
from ._results import Prediction, LatentState, UpdateResult, WarpPosterior, _snapshot


def _data(value, name):
    """Normalize the new array-like API to independent finite CPU float64 data."""
    import numpy as np
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.dtype.kind not in 'biuf' or not np.all(np.isfinite(array)):
        raise ValueError(name + ' must contain finite real numeric values')
    return np.array(array, dtype=np.float64, copy=True)


class HDPGPC:
    """Fit waveform batches or stream observations with a typed configuration.

    fit(X, grid=None): X is (samples, points[, outputs]); returns self.
    update(x, grid=None): x is (points[, outputs]); returns UpdateResult.
    Default coordinates come from config.x_basis when it is one shared grid.
    An explicit schedule is honored; None chooses offline for fit and standard
    online for update. fit always starts a fresh model. Offline-to-online mixing
    is rejected on this facade; advanced operations use explicit inference engines.
    """

    def __init__(self, config: HDPGPCConfig):
        if not isinstance(config, HDPGPCConfig):
            raise TypeError('config must be an HDPGPCConfig')
        self._config = deepcopy(config)
        self._config.validate(for_build=True)
        self._backend = None
        self._mode = None
        self._has_data = False
        self._failed = False
        self._noise_prior = None

    @property
    def config(self) -> HDPGPCConfig:
        """An independent copy of the construction recipe."""
        return deepcopy(self._config)

    @property
    def noise_prior_(self):
        """The noise prior resolved by the last fit: factors, Sigma, Gamma and the estimator's diagnostics.

        None when ``config.noise_prior.base`` is ``'given'``: the recipe's own values were used.
        """
        self._require_fitted()
        return deepcopy(self._noise_prior)

    def _require_fitted(self):
        if self._failed:
            raise RuntimeError('The last inference call failed; call fit() for a fresh model')
        if not self._has_data:
            raise RuntimeError('Call fit() or update() before requesting fitted results')

    def _default_grid(self):
        import numpy as np
        if self._config.observation.koopman_drift is not None:
            return self._config.observation.koopman_drift['grid']
        if self._config.observation.deep_koopman is not None:
            return self._config.observation.deep_koopman['grid']
        if self._config.observation.fixed_grid is not None:
            return self._config.observation.fixed_grid
        if self._config.observation.pca_grid is not None:
            return self._config.observation.pca_grid
        basis = self._config.x_basis
        if isinstance(basis, list):
            if not all(np.array_equal(basis[0], other) for other in basis[1:]):
                raise ValueError('Different per-cluster bases require an explicit observation grid')
            basis = basis[0]
        return basis

    def _inputs(self, values, grid, *, batch):
        import numpy as np
        data = _data(values, 'X' if batch else 'x')
        if batch and data.ndim == 2:
            data = data[:, :, None]
        elif not batch and data.ndim == 1:
            data = data[:, None]
        expected_ndim = 3 if batch else 2
        if data.ndim != expected_ndim or any(size == 0 for size in data.shape):
            raise ValueError('Expected nonempty (samples, points[, outputs])' if batch
                             else 'Expected nonempty (points[, outputs])')
        if data.shape[-1] != self._config.multi_output.n_outputs:
            raise ValueError('Observation output count differs from config.multi_output.n_outputs')
        points = data.shape[-2]
        coordinates = _data(self._default_grid() if grid is None else grid, 'grid')
        if coordinates.ndim == 1:
            coordinates = coordinates[:, None]
        if batch and coordinates.ndim == 2 and coordinates.shape == (points, 1):
            coordinates = np.repeat(coordinates[None], len(data), axis=0)
        expected = (len(data), points, 1) if batch else (points, 1)
        if coordinates.shape != expected:
            raise ValueError(f'grid must have shape {expected} (or a shared (points, 1) grid for fit)')
        return data, coordinates

    def fit(self, X, *, grid=None, birth_diagnostic_limit=0, temperatures=()) -> HDPGPC:
        """Fit a fresh model, optionally proposing annealed split/merge refinements.

        For a soft ergodic HMM, pass a nonincreasing schedule ending at 1.
        An all-ones schedule provides a matched cold refinement control.
        The empty schedule preserves ordinary offline or online inference.
        """
        return self._fit(X, grid, birth_diagnostic_limit, temperatures)

    def fit_population(self, records, *, patient_ids=None, population=None, grid=None, temperatures=()) -> HDPGPC:
        """Fit one shared regime dictionary to independent (frames, features) records.

        Equal patient IDs pool personal parameters across visits. Omit IDs for
        record-specific effects. Use population.calibration_data for initialization.
        """
        from ..population import _prepare, _validate
        layout, raw, means = _prepare(records, patient_ids, population)
        _validate(self._config, layout.options)
        return self._fit(raw - means[layout.baseline_index], grid, 0, temperatures, (layout, raw, means))

    @property
    def population_(self):
        """Detached population and patient parameters of the last joint fit."""
        from ..population import _results
        self._require_fitted()
        if not hasattr(self._backend, '_population'):
            raise RuntimeError('Call fit_population first')
        return _results(self._backend)

    @property
    def record_labels_(self):
        """Per-record labels in the same population-wide numbering."""
        self._require_fitted()
        if not hasattr(self._backend, '_population'):
            raise RuntimeError('Call fit_population first')
        labels = self.labels_
        return tuple(labels[s].copy() for s in self._backend._population.slices)

    def _fit(self, X, grid, birth_diagnostic_limit, temperatures, population=None):
        if (isinstance(birth_diagnostic_limit, bool)
                or not isinstance(birth_diagnostic_limit, Integral)
                or birth_diagnostic_limit < 0):
            raise ValueError('birth_diagnostic_limit must be a nonnegative integer')
        values, coordinates = self._inputs(X, grid, batch=True)
        inference = self._config.inference
        temperatures = tuple(temperatures)
        if temperatures:
            if (len(temperatures) < 2 or any(isinstance(t, bool) or not isinstance(t, Real)
                    or not math.isfinite(t) for t in temperatures) or temperatures[-1] != 1
                    or any(t < u for t, u in zip(temperatures, temperatures[1:]))):
                raise ValueError('temperatures must be nonincreasing and end at 1')
            hdp = self._config.hdp
            if (inference.schedule not in (None, 'offline') or inference.offline_strategy != 'split_merge'
                    or inference.hard_assignments or not hdp.hmm_switch or hdp.transition_topology != 'ergodic'):
                raise ValueError('Tempering requires offline split_merge with a soft ergodic HMM')
        if birth_diagnostic_limit and inference.schedule not in (None, 'offline'):
            raise ValueError('Birth diagnostics currently require offline inference')
        if inference.classify:
            raise ValueError('fit/update require classify=False; use OfflineInference for classification')
        self._mode = inference.schedule or 'offline'
        from ..model_selection._noise_base import resolve_noise_prior
        options = self._config.observation.deep_koopman
        drift = self._config.observation.koopman_drift
        background = None
        if drift is not None:
            import numpy as np
            from ..emissions._koopman_drift import DriftPath
            if coordinates.shape[1:] != drift['grid'].shape or not np.all(coordinates == drift['grid']):
                raise ValueError('Koopman drift requires its configured raw observation grid')
            background = DriftPath(values[:, :, 0], drift)
            values = background.signal[..., None]
            coordinates = np.repeat(self._config.observation.fixed_grid[None], len(values), axis=0)
        if options is not None:
            import numpy as np
            from ..emissions._deep_koopman import DeepKoopman
            if coordinates.shape[1:] != options['grid'].shape or not np.all(coordinates == options['grid']):
                raise ValueError('Deep Koopman requires its configured raw observation grid')
            self._config.numerics.apply()
            grid = self._config.observation.fixed_grid
            neural = DeepKoopman(values, len(grid), options)
            values = neural.mean.numpy()[..., None]
            coordinates = np.repeat(grid[None], len(values), axis=0)
        kwargs = {} if population is None else dict(sections=population[0].slices)
        config, self._noise_prior = resolve_noise_prior(self._config, values, **kwargs)
        backend = config.build_model(schedule=self._mode)
        if population is not None:
            import torch
            layout, raw, means = population
            backend._population = layout
            backend._population_raw = torch.as_tensor(raw)
            backend._baseline_mean = torch.as_tensor(means)
            backend._baseline_variance = torch.zeros_like(backend._baseline_mean)
        if background is not None:
            backend.drift_codes_ready = True
            if background.gate is not None:
                backend._drift_gate = background.gate
        self._drift = background
        backend._temperatures = temperatures
        if options is not None:
            backend.deep_koopman = neural
        backend._birth_diagnostic_limit = int(birth_diagnostic_limit)
        backend._birth_diagnostics = []
        self._backend = backend
        self._has_data = False
        self._failed = False
        try:
            if self._mode == 'offline':
                backend.offline.fit(coordinates, values, it_limit=inference.it_limit, warp=inference.warp)
                if background is not None and background.gate is not None:
                    background.retain(backend.gpmodels[0][0]._shared_path)
            else:
                if backend.reduce_outputs:
                    # Select once on the fit batch, then keep the same channels
                    # for every streamed observation, including later updates.
                    backend.reduce_num_outputs(values)
                for x, y in zip(coordinates, values):
                    self._include(x, y)
        except BaseException:
            # The original implementation may already have mutated its state.
            # Preserve the exception; never present stale successful summaries.
            self._failed = True
            raise
        self._has_data = True
        return self

    @property
    def birth_diagnostics_(self):
        """Independent snapshots of offline birth proposals, when requested."""
        self._require_fitted()
        return deepcopy(getattr(self._backend, '_birth_diagnostics', []))

    @property
    def split_merge_history_(self):
        """Detached split/merge scores, components and acceptance decisions."""
        self._require_fitted()
        return deepcopy(getattr(self._backend, '_split_merge_history', []))

    @property
    def tempering_history_(self):
        """Annealing attempts with cold scores, acceptance and rejection reasons."""
        self._require_fitted()
        return deepcopy(getattr(self._backend, '_tempering_history', []))

    @property
    def split_merge_convergence_(self):
        """Stopping reason, final score change and assignment stability diagnostics.

        For a shared recurrent fit, ``gate['coupled_converged']`` also checks the
        retained marginals against a fresh chain update. The structure search
        can stop with a nonzero ``gate['assignment_residual']``.
        """
        self._require_fitted()
        return deepcopy(getattr(self._backend, '_split_merge_convergence', {}))

    @property
    def offline_search_diagnostics_(self):
        """Detached candidate-search dimensions, noise references and fallbacks."""
        self._require_fitted()
        return deepcopy(getattr(self._backend, 'offline_search_diagnostics', {}))

    @property
    def ordered_hdp_diagnostics_(self):
        """Direct solver update and fallback counts across the offline fit."""
        self._require_fitted()
        return deepcopy(getattr(self._backend, '_ordered_hdp_summary', {}))

    @property
    def persistence_gates_(self):
        """Posterior of each regime's gate, P(redraw | x) = sigmoid(bias + weights.x).

        None without a persistence gate. ``mean`` and ``covariance`` order the bias
        first; ``weights`` is empty for constant gates. Rows follow cluster numbering.
        ``redraw_probability`` holds sigmoid(E[bias + weights.x_t]) of every regime
        for the transition that leaves frame t. With a drift gate, the logit
        also includes drift_weights times the selected background states.
        The full mean and covariance order bias, signal, then drift.
        Population fits mark gaps between records with NaN probabilities.
        Optional patient bias columns follow the slopes in patient order.
        """
        self._require_fitted()
        gates = getattr(self._backend, '_gates', None)
        if gates is None:
            return None
        background = getattr(self._backend, '_drift_gate', None)
        stop = gates.mean.shape[1] - (len(background.indices) if background is not None else 0)
        extra = {} if background is None else dict(drift_indices=_snapshot(background.indices),
                                                   drift_weights=_snapshot(gates.mean[:, stop:]))
        if getattr(gates, 'patient_columns', None) is not None:
            stop -= gates.patient_columns.shape[1]
            extra['patient_bias'] = _snapshot(gates.mean[:, stop:])
        probability = (gates.log_leave - gates.log_stay).sigmoid()
        if hasattr(self._backend, '_population'):
            probability[self._backend._population.starts[1:] - 1] = float('nan')
        return {'kind': self._config.hdp.persistence_gate, **extra,
                'bias': _snapshot(gates.mean[:, 0]), 'weights': _snapshot(gates.mean[:, 1:stop]),
                'mean': _snapshot(gates.mean), 'covariance': _snapshot(gates.covariance),
                'redraw_probability': _snapshot(probability)}

    @property
    def shared_path_(self):
        """The latent path common to all clusters under shared-clock dynamics, otherwise None.

        ``mean`` (frames, d) and ``covariance`` (frames, d, d) are smoothed given the
        whole sequence. With the fitted factors held fixed, ``filtered_mean`` and
        ``filtered_covariance`` exclude future frames and the outgoing edge.
        ``lag_covariance[t]`` is Cov(x_t, x_{t-1}), zero for the first frame.
        """
        self._require_fitted()
        path = getattr(self._backend.gpmodels[0][0], '_shared_path', None)
        if path is None:
            return None
        return {'mean': _snapshot(path.means), 'covariance': _snapshot(path.covariances),
                'filtered_mean': _snapshot(path.filtered_means),
                'filtered_covariance': _snapshot(path.filtered_covariances),
                'lag_covariance': _snapshot(path.lag)}

    @property
    def drift_path_(self):
        """Shared background posterior, optionally coupled through the recurrent gate.

        Variance contains the marginal variances. With a drift gate,
        joint_covariance covers the signal followed by gate_indices in order.
        The log likelihood is for the ungated background. The observation-space
        contribution excludes the common offset. signal_codes are the measured
        coordinates passed to inference. shared_path_ holds their latent smoother.
        """
        self._require_fitted()
        drift = getattr(self, '_drift', None)
        if drift is None:
            return None
        o = drift.options
        extra = {} if drift.gate is None else dict(gate_indices=drift.gate.indices.copy(),
                                                    joint_covariance=drift.joint_covariance.copy())
        return dict(mean=drift.mean.copy(), variance=drift.variance.copy(),
                    contribution=drift.mean @ o['decoder'][:, drift.dim:].T,
                    signal_codes=drift.signal.copy(), persistence=o['persistence'],
                    stationary_variance=o['variance'].copy(), log_likelihood=drift.loglik, **extra)

    @property
    def koopman_axes_(self):
        """A consistent, detached lag-oriented view of an offline affine fit.

        Columns follow descending symmetric lag-one covariance of the observed
        codes. The dominant sensor loading fixes each sign. Repeated eigenvalues
        identify a subspace only. The fitted model and its labels are unchanged.
        """
        import numpy as np
        from ..emissions._koopman_drift import orient
        from ..dynamics._shared_state import _dynamics
        self._require_fitted()
        if self._config.observation.family != 'koopman':
            return None
        data = getattr(self._backend, '_split_merge_y', None)
        if data is None or len(data) < 2:
            raise ValueError('Lag axes require at least two offline split_merge observations')
        obs = self.observation_parameters_
        inner = obs.get('signal_parameters', obs)
        codes = (_snapshot(data[:, :, 0]) - inner['offset']) @ inner['encoder']
        pairs = None
        if hasattr(self._backend, '_population'):
            rows = np.setdiff1d(np.arange(len(codes)), self._backend._population.starts)
            if not len(rows):
                raise ValueError('Lag axes need a record with at least two observations')
            pairs = np.column_stack((rows - 1, rows))
        lag, rotation = orient(codes - codes.mean(0), obs['C'], pairs)
        path = self.shared_path_
        if path is not None:
            path = {key: _snapshot(value @ rotation if value.ndim == 2 else
                                   rotation.T @ value @ rotation) for key, value in path.items()}
        operators = {}
        for k in self.cluster_ids_:
            A, b, noise = _dynamics(self._backend.gpmodels[0][int(k)])
            operators[int(k)] = dict(A=_snapshot(rotation.T @ A @ rotation),
                                     b=_snapshot(b @ rotation),
                                     Gamma=_snapshot(rotation.T @ noise @ rotation))
        gates = self.persistence_gates_
        if gates is not None and gates['kind'] == 'recurrent':
            augmented = np.eye(gates['mean'].shape[1])
            augmented[1:1+len(rotation), 1:1+len(rotation)] = rotation
            gates['weights'] = _snapshot(gates['weights'] @ rotation)
            gates['mean'] = _snapshot(gates['mean'] @ augmented)
            gates['covariance'] = _snapshot(augmented.T @ gates['covariance'] @ augmented)
        return dict(rotation=_snapshot(rotation), lag=_snapshot(lag),
                    encoder=_snapshot(obs['encoder'] @ rotation), C=_snapshot(obs['C'] @ rotation),
                    offset=_snapshot(obs['offset']), codes=_snapshot(codes @ rotation),
                    dynamics=operators, shared_path=path, gates=gates)

    def _include(self, grid, values):
        inference = self._config.inference
        method = (self._backend.online.update_fast if self._mode == 'online_fast'
                  else self._backend.online.update)
        selected = getattr(self._backend, 'selected_outputs', None)
        if selected is not None:
            values = values[:, selected]
        return method(grid, values, warp=inference.warp,
                      force_model=inference.force_model, minibatch=inference.minibatch,
                      classify=inference.classify)

    def update(self, x, *, grid=None, include_prediction=False, include_posterior=False) -> UpdateResult:
        """Commit one observation; optional summaries are computed after the commit."""
        import numpy as np
        if type(include_prediction) is not bool or type(include_posterior) is not bool:
            raise TypeError('include_prediction/include_posterior must be boolean')
        if self._failed:
            self._require_fitted()
        inference = self._config.inference
        if inference.schedule == 'offline' or self._mode == 'offline':
            raise ValueError('update cannot continue an offline fit; select online/online_fast on a fresh model')
        if inference.classify:
            raise ValueError('fit/update require classify=False; use OfflineInference for classification')
        values, coordinates = self._inputs(x, grid, batch=False)
        if self._backend is None:
            outputs = self._config.multi_output
            if (outputs.reduce_outputs and
                    round(outputs.n_outputs * outputs.reduce_outputs_ratio) < outputs.n_outputs):
                raise ValueError('Online output reduction requires an initial fit batch')
            if self._config.noise_prior.base != 'given':
                raise ValueError("noise_prior base 'd0' is estimated from a fit batch; call fit() first")
            self._mode = inference.schedule or 'online'
            self._backend = self._config.build_model(schedule=self._mode)
        before = self._backend.M
        try:
            self._include(coordinates, values)
        except BaseException:
            self._failed = True
            raise
        self._has_data = True
        # Do not read resp_last: standard online does not refresh that cache.
        assigned = int(self._backend.resp_assigned[-1][-1].item())
        if not 0 <= assigned < self._backend.M:
            raise RuntimeError('Legacy inference returned an out-of-range assignment')
        hard = np.zeros(self._backend.M, dtype=np.float64)
        hard[assigned] = 1.0
        return UpdateResult(
            observation_index=int(self._backend.T - 1), assigned_cluster=assigned,
            cluster_ids=_snapshot(np.arange(self._backend.M, dtype=np.int64)),
            responsibilities=_snapshot(hard), new_cluster=bool(self._backend.M > before),
            prediction=self.predictive(assigned, grid=coordinates) if include_prediction else None,
            posterior=self.posterior(assigned) if include_posterior else None)

    @property
    def labels_(self):
        """Latest committed hard labels, in current cluster numbering, as a copy."""
        import numpy as np
        self._require_fitted()
        backend = self._backend
        if backend.resp_assigned:
            labels = _snapshot(backend.resp_assigned[-1])
            if labels.shape == (backend.T,):
                return labels
            raise RuntimeError('Legacy inference did not retain one label per observation')
        # A one-sample offline fit exits before its history append. Report the
        # unique component that actually included it, without a new inference pass.
        if backend.T == 1:
            assigned = [m for m, gp in enumerate(backend.gpmodels[0]) if 0 in gp.indexes]
            if len(assigned) == 1:
                return _snapshot(np.array(assigned, dtype=np.int64))
        raise RuntimeError('Legacy inference did not retain unambiguous fitted labels')

    @property
    def cluster_ids_(self):
        """Cluster indices represented in labels_; empty reserve slots are omitted."""
        import numpy as np
        return _snapshot(np.unique(self.labels_))

    @property
    def n_clusters_(self) -> int:
        """Number of represented clusters, excluding unassigned reserve slots."""
        return len(self.cluster_ids_)

    @property
    def observation_parameters_(self):
        """Copy fitted C/Sigma with one representation for the selected scope."""
        self._require_fitted()
        backend = self._backend
        if backend.observation_scope == 'cluster':
            if getattr(backend, 'factor_analysis', False):
                return {'scope': 'cluster', 'family': 'factor_analysis', 'outputs': tuple(
                    tuple({'C': _snapshot(gp.C[-1]), 'Sigma': _snapshot(gp.Sigma[-1]),
                           'offset': _snapshot(gp.fixed_observation_model.offset),
                           'posterior': gp.fixed_observation_model.state_dict()}
                          for gp in output) for output in backend.gpmodels)}
            return {'scope': 'cluster', 'outputs': tuple(
                tuple({'C': _snapshot(gp.C[-1]), 'Sigma': _snapshot(gp.Sigma[-1])}
                      for gp in output) for output in backend.gpmodels)}
        owner = backend.observation_policies[0]
        if hasattr(backend, 'deep_koopman'):
            deep = backend.deep_koopman
            result = dict(scope='shared', family='deep_koopman', C=_snapshot(owner.C),
                        Sigma=_snapshot(owner.Sigma), codes=_snapshot(deep.mean),
                        code_variance=_snapshot(deep.variance), history=deepcopy(deep.history),
                        reconstruction_entropy=deep.local_score,
                        network={k: _snapshot(v) for k, v in deep.net.state_dict().items()})
            if 'beta_features' in deep.options:
                result['beta_bernoulli'] = deep.net.summary()
            return result
        if getattr(owner, 'family', None) == 'koopman':
            snapshot = backend.gpmodels[0][0].fixed_observation_model
            params = {'scope': 'shared', 'family': 'koopman',
                    'C': _snapshot(owner.C), 'Sigma': _snapshot(owner.Sigma),
                    'offset': _snapshot(snapshot.offset), 'posterior': snapshot.state_dict(),
                    'encoder': _snapshot(owner.encoder), 'rotation': _snapshot(owner.rotation),
                    'updates': owner.updates, 'last_gain': owner.last_gain,
                    # Absent from policies pickled before the stationary update.
                    'last_iterations': getattr(owner, 'last_iterations', None),
                    'last_gradient': getattr(owner, 'last_gradient', None)}
            drift = getattr(self, '_drift', None)
            return params if drift is None else drift.parameters(params)
        if getattr(backend, 'factor_analysis', False):
            return {'scope': 'shared', 'family': 'factor_analysis',
                    'C': _snapshot(owner.C), 'Sigma': _snapshot(owner.Sigma),
                    'outputs': tuple(tuple({'offset': _snapshot(gp.fixed_observation_model.offset),
                        'posterior': gp.fixed_observation_model.state_dict()}
                        for gp in output) for output in backend.gpmodels)}
        return {'scope': owner.scope, 'C': _snapshot(owner.C),
                'Sigma': _snapshot(owner.Sigma)}

    @property
    def selected_outputs_(self) -> tuple[int, ...]:
        """Original channel indices in the order used by fitted predictions."""
        self._require_fitted()
        return getattr(self._backend, 'selected_outputs', tuple(range(self._backend.n_outputs)))

    def _cluster(self, cluster):
        self._require_fitted()
        if isinstance(cluster, bool) or not isinstance(cluster, Integral) or cluster < 0:
            raise ValueError('cluster must be a nonnegative integer from cluster_ids_')
        cluster = int(cluster)
        if cluster not in self.cluster_ids_:
            raise ValueError('cluster is not represented in the current labels')
        if any(cluster >= len(output) for output in self._backend.gpmodels):
            raise RuntimeError('Legacy inference did not retain the requested component')
        return cluster

    def _physical_observation_index(self, models, observation_index):
        """Validate a read-only query into committed physical-clock histories."""
        if observation_index is None:
            return
        from ..dynamics import _clock
        if (isinstance(observation_index, bool) or not isinstance(observation_index, Integral)
                or observation_index < 0):
            raise ValueError('observation_index must be a nonnegative integer')
        if not all(_clock.enabled(gp) for gp in models):
            raise ValueError('observation_index requires physical-clock dynamics')
        if any(observation_index >= len(_clock.trajectory(gp).means) for gp in models):
            raise ValueError('observation_index must refer to a retained physical-clock tick')

    def predictive(self, cluster, *, grid=None, observation_index=None) -> Prediction:
        """Read the current observation distribution, not a forecast/label predictor.

        Default coordinates are the waveform grid for a fixed decoder, otherwise this
        cluster's first-output GP basis. Supplied
        coordinates are model/aligned coordinates; no inverse warp is performed.
        An optional observation_index reads a saved physical-clock tick using
        final observation parameters, without advancing the fitted histories.
        """
        import numpy as np
        cluster = self._cluster(cluster)
        models = [output[cluster] for output in self._backend.gpmodels]
        self._physical_observation_index(models, observation_index)
        fixed_grid = (self._config.observation.fixed_grid if
                      self._config.observation.fixed_grid is not None else
                      self._config.observation.pca_grid)
        default_coordinates = (fixed_grid
                               if fixed_grid is not None
                               else models[0].x_basis)
        neural = getattr(self._backend, 'deep_koopman', None)
        drift = getattr(self, '_drift', None)
        if drift is not None and grid is not None:
            if not np.array_equal(_data(grid, 'grid').reshape(-1, 1), self._default_grid()):
                raise ValueError('Koopman drift predictions require the original grid')
            grid = None
        if neural is not None and grid is not None:
            if not np.array_equal(_data(grid, 'grid').reshape(-1, 1), self._default_grid()):
                raise ValueError('Deep Koopman predictions require the original grid')
            grid = None
        coordinates = _data(default_coordinates if grid is None else grid, 'grid')
        if coordinates.ndim == 1:
            coordinates = coordinates[:, None]
        if coordinates.ndim != 2 or coordinates.shape[1] != 1 or not len(coordinates):
            raise ValueError('Prediction grid must be nonempty (points, 1)')
        x = self._backend.cond_cuda(self._backend.cond_to_torch(coordinates))
        predictions = [gp.observe_last(x) if observation_index is None else
                       gp.observe_last(x, observation_index=observation_index) for gp in models]
        means = np.column_stack([_snapshot(mean).reshape(-1) for mean, _ in predictions])
        covariances = np.stack([_snapshot(cov) for _, cov in predictions])
        if (means.shape != (len(coordinates), len(models)) or
                covariances.shape != (len(models), len(coordinates), len(coordinates))):
            raise ValueError('Prediction moments do not match the requested grid')
        if hasattr(self._backend, '_population') and models[0].indexes:
            group = self._backend._population.baseline_index[models[0].indexes[-1]]
            means[:, 0] += _snapshot(self._backend._baseline_mean[group])
            covariances[0] += np.diag(_snapshot(self._backend._baseline_variance[group]))
        if drift is not None:
            from ..dynamics import _clock
            if _clock.enabled(models[0]):
                index = -1 if observation_index is None else observation_index
            else:
                index = int(models[0].indexes[-1])
            raw, cov = drift.moments(means[:, 0], covariances[0], index)
            means, covariances, coordinates = raw[:, None], cov[None], self._default_grid()
        if neural is not None:
            # Spherical-radial cubature of the code Gaussian through the decoder.
            points = np.linalg.cholesky(len(means) * covariances[0]).T
            code_points = means.T + np.vstack((points, -points))
            samples = neural.net.reconstruct(code_points)
            means = samples.mean(0)[:, None]
            centered = samples - means.T
            noise = np.diag(neural.net.noise.numpy())
            if 'beta_features' in neural.options:
                import torch
                # Integrate conditional decoder uncertainty at the same cubature points.
                a = torch.as_tensor(code_points, dtype=torch.float64)
                noise += np.diag(neural.net.decoder_variance(a).mean(0).numpy())
            covariances = (centered.T @ centered / len(samples) + noise)[None]
            coordinates = self._default_grid()
        return Prediction(cluster, _snapshot(coordinates), _snapshot(means), _snapshot(covariances))

    def posterior(self, cluster, *, observation_index=None) -> tuple[LatentState, ...]:
        """Copy the latest state, or a specified saved physical-clock tick."""
        cluster = self._cluster(cluster)
        self._physical_observation_index(
            [output[cluster] for output in self._backend.gpmodels], observation_index)
        result = []
        for ld, output in enumerate(self._backend.gpmodels):
            gp = output[cluster]
            from ..dynamics import _clock
            if _clock.enabled(gp):
                state=_clock.trajectory(gp)
                tick=len(state.means)-1 if observation_index is None else observation_index
                filtered,filtered_covariance=_clock.state_at(gp,tick,smoothed=False)
                smoothed,smoothed_covariance=_clock.state_at(gp,tick)
                result.append(LatentState(output=ld,observation_index=tick,
                    grid=_snapshot(gp.x_basis),filtered_mean=_snapshot(filtered).reshape(-1),
                    filtered_covariance=_snapshot(filtered_covariance),
                    smoothed_mean=_snapshot(smoothed).reshape(-1),
                    smoothed_covariance=_snapshot(smoothed_covariance)))
                continue
            result.append(LatentState(
                output=ld, observation_index=int(gp.indexes[-1]) if gp.indexes else -1,
                grid=_snapshot(gp.x_basis), filtered_mean=_snapshot(gp.f_star[-1]).reshape(-1),
                filtered_covariance=_snapshot(gp.cov_f[-1]),
                smoothed_mean=_snapshot(gp.f_star_sm[-1]).reshape(-1),
                smoothed_covariance=_snapshot(gp.cov_f_sm[-1])))
        return tuple(result)

    def warp_posterior(self, x, *, grid=None, cluster=None) -> dict[int, WarpPosterior]:
        """Infer a new beat's warp against the current cluster GP representers.

        This is read-only: it neither assigns the beat nor changes the learned
        emission state.  The candidate-conditioned posterior is inferred anew
        for each current cluster.  ``cluster`` selects just one candidate.
        Requires alignment.policy='gp_flow' and an already fitted model.
        """
        self._require_fitted()
        if not getattr(self._backend.alignment, 'supports_warp_posterior', False):
            raise ValueError("warp_posterior requires alignment.policy='gp_flow'")
        values, coordinates = self._inputs(x, grid, batch=False)
        if cluster is not None:
            if (isinstance(cluster, bool) or not isinstance(cluster, Integral)
                    or not 0 <= cluster < len(self._backend.gpmodels[0])):
                raise ValueError('cluster must be a current candidate index')
            cluster = int(cluster)
        import torch
        devices = [torch.cuda.current_device()] if self._backend.cuda else []
        with torch.random.fork_rng(devices=devices):
            results, scores = self._backend.alignment.posterior_next(
                self._backend, coordinates, values, candidate=cluster)
        return {m: WarpPosterior(
            cluster=m, grid_samples=_snapshot(result.grid_samples),
            mean_displacement=_snapshot(result.mean_displacement),
            std_displacement=_snapshot(result.std_displacement),
            mean_whitened=_snapshot(result.mean_whitened),
            chol_whitened=_snapshot(result.chol_whitened),
            score_by_output=_snapshot(scores[m]),
            expected_log_likelihood=float(result.expected_log_likelihood),
            kl=float(result.kl), elbo=float(result.elbo))
            for m, result in results.items()}
