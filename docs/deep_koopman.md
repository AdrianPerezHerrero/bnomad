# Deep Koopman with probabilistic codes

**Experimental.** The MLP and adaptive Beta–Bernoulli emissions have not been
thoroughly tested. Compare them with the affine baseline on your data.

This experimental option trains a neural encoder and decoder inside offline
split/merge inference. It shares one representation across regimes. The
[affine Koopman model](koopman_autoencoder.md) remains the default.

The nonlinear part comes in two versions. The MLP on this page is the default,
with [PCA or random initial weights](#controlling-initialization). The
[adaptive Koopman extension](adaptive_koopman.md) replaces it with a
Beta–Bernoulli prior over nonlinear features and always starts from PCA. Both
use the same inference and failure handling, and support an optional
[tempered search](adaptive_koopman.md#tempering).

## Run a paired experiment

From the repository root with the package installed from this checkout, run

```bash
for steps in 0 5; do
  python examples/synthetic_lds_clustering.py \
    --representation koopman --koopman-deep --components 3 \
    --image-size 8 8 --segment-length 10 --deep-epochs 120 \
    --deep-steps "$steps" --iterations 3 --seed 42
done
```

Zero steps keeps the pretrained encoder, its initial variance and the decoder
fixed throughout inference. Five steps enables feedback from the smoothed
trajectories. These are small workflow checks. For an evaluation, allow
convergence, compare several seeds and report segmentation alongside
reconstruction. The synthetic runner uses the default or explicit process
prior for neural coordinates. It does not project the generator's true process
covariance through a neural network.

The same flags work with `examples/cas_colon_koopman_clustering.py` and
`examples/calms21_clustering.py --representation koopman` when their data
are installed.

| Option | Default | Meaning |
| --- | ---: | --- |
| `--components` | Runner dependent | Code dimension and LDS dimension |
| `--deep-epochs` | 100 | Reconstruction pretraining epochs on the selected calibration rows |
| `--deep-steps` | 5 | Adam steps after each structural search round, zero for frozen |
| `--deep-rounds` | 10 | Maximum attempted neural updates, subject to normal inference stopping |
| `--deep-samples` | 2 | Reparameterized samples per row for the reconstruction expectation |
| `--deep-learning-rate` | 0.001 | Adam learning rate in both training phases |
| `--deep-initialization` | `pca` | MLP only. Start from a principal component projection, or choose `random` weights |
| `--deep-pretrain-seed` | `--seed` | Select calibration rows, initialize random weights or feature directions and shuffle pretraining batches |
| `--deep-init-seed` | Pretraining seed | MLP only. Override only the initial weights of `--deep-initialization random` |

Use offline `split_merge`, one output, CPU, final scoring, conjugate batch
updates, fixed identity C, and shared diagonal Sigma. Constant input and
soft or hard assignments use the native inference paths. The two cluster
clocks and physical clock support ordered or ergodic topology. The
[shared clock](shared_clock.md) requires ergodic topology and learned
per-regime dynamics. D0 calibration uses the initial code means
once. Neural fits currently exclude online and legacy inference, warping,
prior screening and affine rotation controls.

## Controlling initialization

The Python equivalents on `deep_koopman_observation` are `initialization`,
`pretrain_seed` and `init_seed`. Without the two seeds, `random_state` controls
every stochastic stage. The experiment runners pass `--seed` as
`random_state` and also seed the numerical backend.

To isolate the effect of random initial weights, add
`--deep-initialization random`, hold `--seed 42` fixed and vary
`--deep-init-seed`. To start with the same pretrained network across runs
on identical inputs, use `--deep-pretrain-seed 42` and vary `--seed`.
Neural update batches and Monte Carlo draws still use `--seed`. For an
end-to-end robustness study, vary the pretraining seed as well. A fixed
pretraining seed can reproduce a poor representation just as reliably as
a good one.

By default the initial encoder and decoder implement a principal component
projection and reconstruction of the standardized calibration rows. This works
because SiLU(x) − SiLU(−x) = x. Paired hidden units carry the positive and
negative inputs. All layers are then trained on the original observations using
the usual loss. Row selection and batch order still depend on the pretraining
seed. Near-tied singular values can yield different bases across machines.

This start needs as many independent directions in the calibration rows as code
dimensions. Few rows, constant channels or exact copies of other channels reduce
that number, and the fit then stops with an error that reports it. Lower
`--components` or use `--deep-initialization random`, which has no such limit.
`--deep-init-seed` also requires the random start.

Random weights were the default before PCA. Saved configurations keep the start
they were created with. Rerunning an old command needs
`--deep-initialization random` to reproduce its weights. `results.json` records
the start of each run as `deep_initialization`.

## Recurrence and the shared path

Use a [persistence gate](persistence_gate.md) with an ergodic HMM, a
nonsticky preset and either cluster clock or the shared clock. For example,

```bash
python examples/synthetic_lds_clustering.py --representation koopman \
  --koopman-deep --components 3 --image-size 8 8 --segment-length 10 \
  --dynamics-clock shared-clock --persistence-gate recurrent \
  --hdp-preset max --exploration-steps 2 --iterations 3
```

With `shared-clock`, every frame has one state. The recurrent gate adds
evidence from outgoing transitions to the smoother. Training the encoder
uses the resulting state mean once per frame. The shared noise update
uses encoder variances before the final pass. Scoring includes the variance
correction once after smoothing, even when the gate updates the path again.

With either cluster clock, the gate reads each regime's state moments and
the network uses responsibility-weighted trajectories. Compare
`--persistence-gate constant` at the same clock to isolate the effect of
state-dependent switching. The default `none` disables the gate.

The runners save `persistence_gates.npz` for gated fits and `shared_path.npz`
for the shared clock. Check the gate diagnostics and the outer stopping reason
separately in `results.json`.

## Python API

```python
from dataclasses import replace
import numpy as np
from hdpgpc import HDPGPC
from hdpgpc.config import with_deep_koopman_emission
from hdpgpc.emissions import deep_koopman_observation
from hdpgpc.examples import configuration

x = np.random.default_rng(42).normal(size=(48, 8))
base = configuration("offline")
base = replace(base, inference=replace(base.inference, offline_strategy="split_merge",
                                       it_limit=3, warp=False))
initial = deep_koopman_observation(np.arange(8), components=5, steps=5, random_state=42)
config = with_deep_koopman_emission(base, initial)
model = HDPGPC(config).fit(x)
params = model.observation_parameters_
means, variances = params["codes"], params["code_variance"]
```

## Model and approximation

Write $s_t$ for the active regime, $z$ for each regime's state on its own
clock, $a_t$ for the code and $y_t$ for the observed vector. At each observed
row the selected state emits a noisy code. The decoder maps that code to the
raw observations.

$$
z' = A_k z + b_k + \epsilon,\qquad
a_t \mid z \sim \mathcal N(z,\Sigma),\qquad
y_t \mid a_t \sim \mathcal N(g_\theta(a_t),R).
$$

The encoder has two SiLU hidden layers of widths 2h and h followed by mean
and log-variance heads. By default h is the larger of 16 and twice the code
dimension. With random initialization h is the larger of 16 and the code
dimension, so the two starts also differ in hidden width above eight components.
The decoder reverses the hidden widths. Pretraining
standardizes the input and minimizes reconstruction error. The initial code
means are standardized per coordinate with an inverse scaling inside the
decoder. The initial code log variance is -4. The raw diagonal $R$ is fixed
to calibration residual variances with the configured noise floor.

The mean-field approximation separates $q_\phi(a_t|y_t)=\mathcal N(\mu_t,V_t)$
from the LDS and assignment factors. The LDS conditions on $\mu_t$. Each
expected measurement score adds $-\tfrac12\operatorname{tr}(E[\Sigma^{-1}]V_t)$.
The shared noise posterior includes the same responsibility-weighted code
variance in its sufficient statistics. Adding $V_t$ to the filtering noise
would correspond to a different approximation.

The encoder receives the current responsibility-weighted smoothed state
means and expected code precision. Its objective includes the code
likelihood, Gaussian entropy and the expected reconstruction log density.
State covariance contributes to the LDS score but is constant in this
neural update. There is no gradient through discrete assignments or Kalman
smoothing. No extra one-step prediction loss is added.

One proposal round shares frozen codes and a cached reconstruction plus
entropy term. After the winning partition is chosen, a neural trial uses
minibatches of up to 256 rows. Paired checks use common random draws over
the full sequence. A positive neural gain triggers a refit on the retained
partition. If the untempered score estimate falls, or either step fails
numerically, the previous state is retained and the attempt still counts
towards the maximum number of rounds. A changed representation refreshes proposal features and clears
the previous partition cycle cache. Neither this stochastic estimate nor
the optional dimension-tempered selection criterion guarantees monotonic
improvement of the true evidence.

## Outputs

`koopman.npz` contains code means, diagonal code variances, identity C,
posterior mean Sigma, deterministic reconstructions at the code means and
the network parameters and buffers with a `network_` prefix. The metadata
in `results.json` includes attempted gains, acceptance decisions and the message
of any numerical failure.
`latent_trajectories.npz` contains the separate smoothed LDS states.
The LDS matrices act in code coordinates. Image galleries decode state and
forecast means into pixels. The public `predictive()` method estimates raw
moments with spherical-radial cubature of the code Gaussian and adds $R$.
