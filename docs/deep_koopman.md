# Deep Koopman with probabilistic codes

This experimental option trains a neural encoder and decoder inside offline
split/merge inference. It shares one representation across regimes. The
[affine Koopman model](koopman_autoencoder.md) remains the default.

The [adaptive Koopman extension](adaptive_koopman.md) uses a Beta–Bernoulli
prior for nonlinear features and supports an optional tempered search.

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

Use offline `split_merge`, one output, CPU, final scoring, conjugate batch
updates, fixed identity C, and shared diagonal Sigma. All three clocks,
constant input, soft or hard assignments, and ordered or ergodic topology
use the native inference paths. D0 calibration uses the initial code means
once. Neural fits currently exclude online and legacy inference, warping,
prior screening and affine rotation controls.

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
and log-variance heads. Here h is the larger of 16 and the code dimension.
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
partition. If the untempered score estimate falls, the previous state is
retained. A changed representation refreshes proposal features and clears
the previous partition cycle cache. Neither this stochastic estimate nor
the optional dimension-tempered selection criterion guarantees monotonic
improvement of the true evidence.

## Outputs

`koopman.npz` contains code means, diagonal code variances, identity C,
posterior mean Sigma, deterministic reconstructions at the code means and
the network parameters and buffers with a `network_` prefix. The metadata
in `results.json` includes attempted gains and acceptance decisions.
`latent_trajectories.npz` contains the separate smoothed LDS states.
The LDS matrices act in code coordinates. Image galleries decode state and
forecast means into pixels. The public `predictive()` method estimates raw
moments with spherical-radial cubature of the code Gaussian and adds $R$.
