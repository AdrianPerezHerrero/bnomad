# Affine Koopman emission

For the optional variational neural code, see [Deep Koopman](deep_koopman.md).
For a lag-oriented view of the fitted axes and an optional shared background process,
see [Interpreting affine Koopman coordinates and separating drift](koopman_drift.md).

This experimental family learns one affine representation across regimes.
Each regime has its own linear evolution operator by default. The shared
observation update runs inside the existing inference engine, including
refinement passes in which the number of clusters stays constant.

## Run a small example

```sh
python examples/synthetic_lds_clustering.py --scenario dynamics_only \
  --representation koopman --image-size 8 8 --components 4 \
  --segment-length 10 --iterations 2 --max-clusters 3 --exploration-steps 2 \
  --split-merge-refine-steps 1 --dynamics-clock cluster-clock-jump --constant-input
```

This short run exercises the code. For a dynamics experiment, increase segment
length and the inference budget, repeat across data seeds, and compare with
PCA and the shuffled control. A high reconstruction score alone says little
about regime recovery.

With the [CAS-Colon](cas_colon_pca.md) or [CalMS21](calms21.md) data installed,
the image examples use the same emission and accept the usual inference controls.

```sh
python examples/cas_colon_koopman_clustering.py --records 1 --components 10 \
  --transition-topology left_to_right --ordered-hdp-solver row_ratio
python examples/calms21_clustering.py --representation koopman --records 43 --components 10
```

## Python API

```python
import numpy as np
from hdpgpc import HDPGPC
from hdpgpc.config import with_koopman_emission
from hdpgpc.emissions import estimate_koopman_observation
from hdpgpc.examples import configuration

x = np.random.default_rng(42).normal(size=(30, 6))
initial = estimate_koopman_observation(x, np.arange(6), components=2)
config = with_koopman_emission(configuration("offline"), initial)
model = HDPGPC(config).fit(x)
params = model.observation_parameters_
codes = (x - params["offset"]) @ params["encoder"]
reconstruction = codes @ params["C"].T + params["offset"]
```

The observation axis is a single vector. Pass an array of shape
`(samples, features)` or `(samples, features, 1)`. The affine observation
path uses CPU inference without warping. It learns shared diagonal noise and
uses final LDS scoring. Offline inference uses `conjugate_batch`. Online
and fast online update sequentially using only the new measurement. For a
causal study, calibrate on independent training data or an earlier prefix.
Uniform calibration on the entire record is retrospective.

For a paired ablation, pass the same initialization and
`freeze_rotation=True` to `with_koopman_emission`. This holds the rotation
at its initial value, fixing the encoder matrix and decoder loading mean.
The intercept, noise, posterior uncertainty and local dynamics still update.
The saved `koopman_freeze_rotation` flag distinguishes this control.
The [C. elegans benchmark](celegans.md) compares both
variants with a separately trained tied linear autoencoder.

## What changes during inference

For a centered calibration matrix, let $D$ contain signed principal directions
scaled by their sample standard deviations. Its rank is capped by
`--koopman-rank`, by default the larger of 64 and the latent dimension,
and by the available numerical rank. A direction needs a singular value
above $10^{-8}$ times the largest. Rank below `--components` raises an error.
Allow more directions than components to learn a different subspace.
At equal rank only rotations within the initial span are possible.

The posterior mean of the decoder is $C=DQ$ with $Q^TQ=I$. The dual
encoder is $E=(D^+)^T Q$, so $E^T C=I$. Calibration starts with the
first columns of the identity for $Q$. The encoder maps a sample to
$E^T(y-d)$, where $d$ is the calibration mean plus a learned shared offset.
These codes have identity sample covariance on the calibration rows.
The Gaussian state posterior also uses the temporal context and parameter
uncertainty. Its smoothed means generally differ from the deterministic codes.

1. Filter and smooth the original observations with the current decoder
   and regime dynamics. The clock determines which latent transitions contribute.
2. Update the regime dynamics and pool the retained weighted observation
   statistics, including the smoothed state covariances. Offline updates start
   from the original prior. Online updates start from the previous posterior.
3. Fit one shared intercept, loading matrix and diagonal noise posterior.
   The constraint applies to the loading **mean**. The posterior still
   represents uncertainty in every row of the affine map.
4. Offline, filter and smooth the retained observations again under the new
   parameters before rescoring. This extra pass updates only the states.
   It preserves observation indices, fractional weights, physical gaps and
   bout boundaries. Online updates leave earlier filtered states in place.

Split/merge branches own independent copies of the emission. A rejected
proposal cannot replace the incumbent decoder. Setting
`--split-merge-refine-steps 0` disables the regular refinement passes.
The legacy strategy follows its native shared-parameter update schedule.
The local optimization uses the original emission likelihood and shared
parameter KL. The existing dimension tempering option still affects structural
selection. Use `--no-birth-lds-kl-per-dimension` to compare untempered scores.

## Constrained emission update

The model reuses the [shared MFA](mfa_emission.md) normal/inverse-gamma
regression with just one global intercept. For augmented latent design
$u=(1,z^T)^T$, the posterior precision is
$K=K_0+\sum r\,\mathbb E[uu^T]$. Let $B_*$ be the unrestricted posterior
mean and $s_j$ the prior noise scatter plus the expected penalized residual
at that mean for feature $j$. For any proposed loading mean, the optimal
intercept follows by solving the first normal equation. Write $H$ for the
Schur complement of the intercept in $K$, and $v_j$ for row $j$ of
$DQ-C_*$. After profiling the intercept and noise scales, the variable
part of the negative emission bound is

$$
a\sum_j \log(s_j+v_j H v_j^T),
\qquad a=1+(n_0+\sum r)/2.
$$

Each update solves this small problem over orthonormal $Q$ to a stationary
point with Riemannian trust-region Newton steps. Around the current $Q$, every
move $[Q, Q_\perp]\exp\begin{pmatrix}A & -B^T\\ B & 0\end{pmatrix}$ stays
feasible. The exact gradient and Hessian in $(A, B)$, in closed form, give a
quadratic model, minimized within a trust radius, and a step is kept only if it
lowers the objective. The update ends once the Riemannian gradient norm is at most
`1e-6`, or when the model predicts no decrease that double precision can
resolve. `--koopman-steps` caps the trial steps per update (default 200). On the
motion recordings, updates took a median of 2 steps at whitening rank 6 and 22
at rank 48, and never more than about 120. Only this objective is
differentiated. No training graph spans the smoother or the proposal search.
The [split/merge stopping rule](offline_split_merge.md#stopping-and-diagnostics)
waits until the last update's gain, $a$ times the objective decrease, is within
its score tolerance.

The shared posterior KL enters the LDS parameter term once. Temporal
information reaches the decoder through the state moments. There is no
additional prediction penalty. Descent applies to this coordinate at fixed
state moments. The complete search may reject an update or decrease the raw
bound when using a tempered structural score.

The current implementation is linear. A future nonlinear decoder would
need its own differentiable expected likelihood and state conditioning
approximation, including a consistent treatment of uncertainty. The shared
update and proposal lifecycle can be reused.

## Artifacts

`observation_calibration.npz` in the image examples records initialization.
`koopman.npz` saves the final decoder, offset, noise, dual encoder, rotation,
codes, reconstruction and posterior uncertainty. The `updates` count belongs
to the retained branch. `last_gain` measures only the last rotation improvement
with the same state statistics, in bound units. `last_iterations` and
`last_gradient` give that update's trial steps and the gradient norm it left.
The in-sample reconstruction R² compares decoded deterministic codes with the
original input to the fit. Use
`latent_trajectories.npz` for posterior trajectories in the image examples.
