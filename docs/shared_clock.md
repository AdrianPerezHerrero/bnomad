# One shared latent path across regimes

Under `cluster-clock`, `cluster-clock-jump` and `physical-clock`, a latent state belongs
to a cluster. With `shared-clock` there is a single path, and the active cluster only
selects the dynamics that move it.

\[
x_1\sim\mathcal N(m,P),\qquad
x_t=A_{z_t}x_{t-1}+b_{z_t}+\mathcal N(0,\Gamma_{z_t}),\qquad
y_t\sim\text{emission}(x_t).
\]

This is a switching linear dynamical system with HDP-HMM labels. The state carries
over every switch, and all clusters are compared on the same state.

| Clock | State when a cluster is entered | Transition into the first frame of a bout |
|---|---|---|
| `cluster-clock` | the cluster's state at its last visit | counted, whatever the gap |
| `cluster-clock-jump` | a fresh draw from the prior | none |
| `physical-clock` | the cluster's own state, propagated through the gap | counted at every tick |
| `shared-clock` | the state the previous cluster left | counted for the entered cluster |

```sh
python examples/mitbih_autoencoder_clustering.py --records 207 \
  --offline-strategy split_merge --hdp-preset max --dynamics-clock shared-clock
```

```python
from dataclasses import replace

config = replace(config, dynamics=replace(config.dynamics, clock='shared-clock'))
model = HDPGPC(config).fit(X)
path = model.shared_path_   # mean, covariance, filtered_mean, filtered_covariance, lag_covariance
```

The runners save the smoothed path in `shared_path.npz`. It combines with the
[persistence gate](persistence_gate.md#shared-clock-feedback). With `recurrent`,
the shared state controls redraws and the outgoing transitions inform the
smoothed path. The destination distribution conditional on a change remains
the normalized off-diagonal part of the HDP row.

## Choosing a clock

- Use `shared-clock` for a continuous recording of one system whose dynamics change,
  such as neural activity or motion.
- Use `cluster-clock-jump` when a new bout says nothing about where the last one ended,
  such as separate trials or episodes.

## Requirements

Offline `split_merge` with full-batch Bayesian updates (`conjugate_batch`, final
scoring), ergodic topology, one output without SNR weights, no warping, CPU, a learned
transition matrix per cluster and a common decoder. This can be a fixed decoder
(PCA, autoencoder, Fourier or wavelet) or a Koopman decoder. For [adaptive Koopman](adaptive_koopman.md),
the smoothed trajectory provides targets for the encoder at every frame. Other combinations raise an error. Classifying new batches,
fitting given labels and predictive prior screening are not supported.

## Estimation

Labels and path factorize, \(q(z)\,q(x)\).

- **Path.** Given the other variational factors, \(q(x)\) is a Gaussian smoother with
  natural parameters averaged over labels. A recurrent gate contributes a local
  quadratic term for each outgoing transition. With hard labels and no gate this
  is an ordinary time-varying Kalman smoother.
- **Labels.** Each frame scores cluster *k* by
  \(E\log\mathcal N(x_t;A_kx_{t-1}+b_k,\Gamma_k)\) under the smoothed path. The first
  frame shares a common prior. Cluster-specific observation noise and the
  outgoing gate can still distinguish clusters there.
- **Dynamics.** Cluster *k* learns from every frame it is active in, including the
  first frame of a bout. The previous state then comes from another cluster's frame.
- **Objective.** The path's entropy is counted once. As under the other clocks, the
  dynamics enter at their posterior means and pay their KL terms.

Changing one label can move the whole path, so every proposal refits all
clusters. Check the [coupled convergence diagnostics](persistence_gate.md#shared-clock-feedback)
when using a recurrent gate. The gate and trajectory can settle while label
probabilities are still changing.
