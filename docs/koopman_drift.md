# Interpreting affine Koopman coordinates and separating drift

**Experimental.** Background separation and background-dependent recurrence
have not been thoroughly tested. A slow behavioral signal can be mistaken
for background, so compare the split against the unsplit affine fit.

The [affine Koopman emission](koopman_autoencoder.md) has two independent options for offline split/merge fits.

* Read `model.koopman_axes_` on a fitted model to inspect a lag-oriented coordinate system. This leaves the fitted trajectory, predictions, gate logits and segmentation unchanged.
* Set `separate_drift=True` at calibration to allocate a shared background and restrict clustering to the remaining signal coordinates. This changes inference. Use one regularly sampled recording per fit.

## Reading the fitted axes

For observed affine codes centered over the record, let $L$ be their one-step cross moment. The columns of $R$ are the eigenvectors of $(L+L^\top)/2$, ordered by decreasing eigenvalue. The largest absolute sensor loading of each axis is made positive. The resulting convention helps compare coordinates when the lag spectrum is separated. A tied eigenspace can still rotate, close eigenvalues can exchange order, and physically meaningful axes need independent validation.

The returned snapshot uses row codes $xR$, decoder $CR$, encoder $ER$, operators $R^\top A_k R$, offsets $b_k R$ in row form, process covariance $R^\top\Gamma_kR$ and gate slopes $w_kR$. Shared path moments and gate covariances are rotated too. The representation is a view of one fitted model. The convention need not make two independently fitted models agree.

```python
axes = model.koopman_axes_
print(axes["lag"])
# For a recurrent fit, choose one coordinate without reference labels.
j = np.linalg.norm(axes["gates"]["weights"], axis=0).argmax()
trace = axes["shared_path"]["mean"][:, j]  # shared-clock
```

## Fitting two subspaces

For a two-dimensional array `y` of samples by sensors, the following example requires at least four independent calibration directions. Use a single output, CPU inference, no warping and offline `split_merge`. The example uses a [shared trajectory](shared_clock.md) with a [recurrent persistence gate](persistence_gate.md).

```python
import numpy as np
from sklearn.gaussian_process.kernels import RBF
from hdpgpc import HDPGPC, HDPGPCConfig
from hdpgpc.config import (
    AlignmentConfig, DynamicsConfig, GPEmissionConfig, HDPConfig, InferenceConfig,
    MultiOutputConfig,
    with_koopman_emission,
)
from hdpgpc.emissions import estimate_koopman_observation

init = estimate_koopman_observation(
    y, np.arange(y.shape[1]), components=3, max_samples=len(y), separate_drift=True,
)
base = HDPGPCConfig(
    emission=GPEmissionConfig(kernels=[RBF(1.)]),
    alignment=AlignmentConfig(policy="none"),
    dynamics=DynamicsConfig(clock="shared-clock", constant_input=True,
                            bayesian_params=True, lds_update="conjugate_batch", lds_scoring="final"),
    multi_output=MultiOutputConfig(use_snr=False),
    hdp=HDPConfig(hdp_hyp="max", persistence_gate="recurrent"),
    inference=InferenceConfig(schedule="offline", offline_strategy="split_merge"),
)
model = HDPGPC(with_koopman_emission(base, init)).fit(y)
axes = model.koopman_axes_
background = model.drift_path_["contribution"]
signal = axes["shared_path"]["mean"] @ axes["C"].T
reconstruction = axes["offset"] + signal + background
```

Conceptually the observation mean has three terms,

$$
\hat y_t = \mu + C_s x_t + C_b r_t.
$$

Only $x_t$ follows regime-specific dynamics. The background $r_t$ follows one stationary Gaussian process throughout the record. By default the gate uses only $x_t$. The optional [background gate](#background-gate) lets a few slow variables inform redraw decisions. The separation is fixed after calibration. It makes a substantive assumption that useful switching dynamics have predictable motion at the sampling interval, while very persistent components tend to be background.

### Calibration

1. Use real adjacent pairs and whiten their pooled endpoints with PCA, counting each endpoint occurrence. `sampling="uniform"` can use pairs anywhere in the record. For a held-out evaluation, calibrate on training data or use `sampling="prefix"` with a training-only `max_samples`. The subsequent smoothers still use both directions in time.
2. Compute the symmetric lag eigensystem in these whitened coordinates. For an eigenvalue $\lambda$, rank its axis by $\lambda^2(1-\lambda)$. With unit pooled variance, $1-\lambda$ is half the mean squared increment. $\lambda^2$ measures fit to a scalar prediction in the symmetrized pair distribution. This heuristic discounts white noise and nearly constant signals and can favor negative autocorrelation. It can miss rotations near a quarter turn per frame and discard slow switching cues.
3. Keep the highest scoring `components` directions for the signal, in descending lag order. The remaining whitened directions form the background. The two spaces are orthogonal in whitened coordinates. Their sensor loadings need not be orthogonal. `whitening_components` caps the total rank and must leave at least one extra direction. Unretained sensor directions get an isotropic residual variance.

### Background from a long lag

The rule above ranks directions by their change over one sample, so the split depends on the sampling interval. $\lambda^2(1-\lambda)$ peaks at $\lambda=2/3$, an autocorrelation time of about 2.5 samples. When regimes differ in slowly changing levels, as in whole-brain calcium recordings sampled three times per second, those levels are more persistent than that and move to the background. Pass `drift_lag` to define the background by its persistence over a chosen duration instead.

```python
init = estimate_koopman_observation(
    y, np.arange(y.shape[1]), components=3, max_samples=len(y), separate_drift=True,
    drift_lag=60, drift_threshold=0.5,
)
```

1. Whiten the endpoints of the pairs that are `drift_lag` samples apart. `whitening_components` defaults to twice `components` with this rule.
2. The background is every direction whose symmetrized autocorrelation at that lag exceeds `drift_threshold`, up to the calibration rank minus `components`. It can be empty.
3. In the remaining directions, keep the leading sensor-space principal directions of the symmetrized one-step prediction. This is close to PCA after removing the background, except that channels without temporal structure drop out.
4. Directions in neither set are treated as measurement noise, with stationary variance zero.

The lag is the main choice. It is measured in samples and must be shorter than half the calibration record.

* If it is shorter than typical visits to regimes with different levels, those levels count as background and leave the signal.
* If it is so long that the drift has decorrelated, the background is missed and stays in the signal, where the clusters follow it. On the synthetic slow background (600 samples, 14 seeds) a lag of 30 found at least two background directions in every seed and gave a mean ARI of 0.86. A lag of 60 usually found one, with ARI 0.39, and 120 found at most one, with ARI 0.15.

Calibration takes a fraction of a second, so compare the sorted `long_lag` values over several lags before fitting. Prefer the shortest lag above typical visits, and distrust a split whose number of background directions changes with small changes of the lag. `drift_threshold=1` keeps the background empty and is the control for the effect of removing it. Without `drift_timescale`, $\rho$ is matched to the decay of the background autocorrelation between lag one and `drift_lag`. Without `drift_lag` the original rule is unchanged.

`model.observation_parameters_["lag"]` holds the lag-one values in the order signal, background, noise. The runner takes `--drift-lag` and `--drift-threshold`, appends both to the name of the output folder, reports the number of background axes as `drift_axes` in the results table, and saves the autocorrelations at the long lag (`long_lag`) and a mask of the background axes (`drift_axes`) in `fit.npz`.

### Smoothing and inference

For each background coordinate $j$, the measured projection $u_{tj}$ has the following model, with $r_{1j}\sim\mathcal N(0,v_j)$.

$$
r_{tj}=\rho r_{t-1,j}+\eta_{tj},\quad
\eta_{tj}\sim\mathcal N(0,(1-\rho^2)v_j),\quad
u_{tj}=r_{tj}+e_{tj},\quad e_{tj}\sim\mathcal N(0,1-v_j).
$$

Set $\rho=\exp(-1/\tau)$, where `drift_timescale` specifies $\tau$ in samples and defaults to the square root of the distinct calibration row count. The moment estimate $v_j=\mathrm{clip}(\lambda_j/\rho,0,1-10^{-6})$ divides unit variance between drift and measurement noise. A Kalman filter and backward smoother give posterior means and variances once per record.

The regime-specific affine fit receives only the measured signal coordinates. It uses a fixed identity loading mean in that space and learns the shared intercept, noise and posterior uncertainty. D0 calibration, if requested, operates on the same signal coordinates. With the background gate disabled, changing `drift_timescale` changes background smoothing and leaves cluster assignments unchanged. Joint estimation of the two projection matrices remains open.

The split/merge score is a signal-space objective. Avoid comparing its absolute value across encoders or against a raw sensor fit. The separate `drift_path_["log_likelihood"]` covers only projected background observations. Adding these two values would omit the change of variables and any discarded directions.

### Background gate

The `drift-gate` arm uses the same fixed split. Its [recurrent persistence gate](persistence_gate.md) also uses selected background coordinates $r_{t,S}$ at the source frame of each edge. To enable it with the Python setup above, use

```python
config = with_koopman_emission(base, init, drift_gate_scale=0.5, drift_gate_components=3)
model = HDPGPC(config).fit(y)
g = model.persistence_gates_
b = model.drift_path_["mean"][:, g["drift_indices"]]
background_logit = b[:-1] @ g["drift_weights"].T
```

$$
\psi_{kt}=a_k+w_k^\top x_t+\beta_k^\top r_{t,S},
\qquad \beta_k\sim\mathcal N(0,s_b^2 I).
$$

A redraw occurs with probability $\sigma(\psi_{kt})$. The HDP row may redraw the same regime. The prior standard deviation $s_b$ is fixed in whitened background coordinates. The CLI uses 0.5 for this arm, compared with 1 for the signal. The API default of zero omits the background slopes entirely. The component cap selects the first nondegenerate directions in descending lag order, ignoring stationary variances at or below $10^{-8}$. This is fixed Gaussian shrinkage. It does not learn a sparsity pattern.

The shared-clock smoother now solves for $q(x_{1:T},r_{1:T,S})$ jointly. Each outgoing Pólya–Gamma potential uses the complete slope vector $[w_k,\beta_k]$ and its posterior second moments, including cross terms. Gate updates use the joint state moments. The filter excludes the outgoing edge at the current frame. The LDS updates read only the signal block, so they cannot fit a separate drift process in each regime. The remaining background axes stay independent. The solver checks joint means and covariances for convergence.

Let $b$ denote the selected background measurements and $p_0(r)=p(r\mid b)$ the posterior before observing the gate. The additional conditional path terms combine as

$$
H[q(x,r)]+\mathbb E_q\log p_0(r)
=H[q(x)]-\mathbb E_{q(x)}D_{\rm KL}(q(r\mid x)\Vert p_0(r)).
$$

Implementation details matter for comparing partitions. The per-frame latent scores use joint entropy minus the corresponding entropy terms of $p_0$. The score component `drift_conditional` adds $\mathbb E_q\log p_0(r)+H[p_0]$ once per fit. These constants cancel. With no gate potential both corrections reduce to the original signal-only calculation. The Gaussian slope KL is included in the existing gate objective. Changing the background time constant can now affect clustering.

### Outputs

* `model.drift_path_` gives the smoothed background `mean`, diagonal `variance`, sensor `contribution`, measured `signal_codes` before fitting the intercept, `persistence` and `stationary_variance`. It is `None` for ordinary fits.
* `model.observation_parameters_` exposes `C`, `offset`, `encoder` and `Sigma` in sensor space, plus `drift_decoder`, `drift_encoder`, calibration `lag` and inner `signal_parameters` including the affine posterior. `model.predictive(k)` combines both paths at the retained frame and includes drift uncertainty. It is a fitted observation distribution.
* In `hdpgpc.experiments.adaptive_koopman` use `--arms affine drift` and optionally `--drift-timescale` or [`--drift-lag`](#background-from-a-long-lag). In `fit.npz`, multiply `codes @ axis_rotation` to read lag-oriented observations. `axis_lag` is the post-fit spectrum and `axis_gate_weights` is available with recurrence. The drift arm adds `drift`, `drift_variance`, `background`, calibration `lag` and, with shared-clock, the smoothed `signal` contribution. The reported reconstruction scores use the observed codes. High reconstruction can coexist with poor segmentation.

* A gated fit adds `drift_indices` and `drift_weights` to `persistence_gates_`. The existing `weights` field contains only signal slopes. The full coefficient mean and covariance are ordered as intercept, signal, selected background. `drift_path_["joint_covariance"]` uses the original signal axes followed by selected background axes. Sensor predictions include cross-covariance. The runner saves `drift_logit` for each outgoing edge and regime in `fit.npz`.

See the [paired pilot](../tools/predictive_koopman/DRIFT.md) and [background gate grid](../tools/predictive_koopman/GATE.md).
