# Switching affine Koopman autoencoder

Use this experimental emission when the same observation coordinates may evolve
differently in different regimes. One shared affine encoder maps each observation
to a code. bnomad learns the partition, the number of active states, and a
transition model per state. The inferred partition and dynamics then guide the
next encoder update. No reference labels enter the fit.

## Quick experiment

Run a small dynamics-only image sequence from the repository root with bnomad
installed. No download is needed.

```bash
python examples/synthetic_lds_clustering.py \
  --representation koopman --scenario dynamics_only --components 4 \
  --image-size 8 8 --segment-length 24 --iterations 4 \
  --exploration-steps 3 --split-merge-refine-steps 1 --candidate-search dynamics \
  --dynamics-clock cluster-clock-jump --constant-input --koopman-rounds 1 --epochs 30
```

This short run tests the pipeline. Increase the inference budget for an accuracy
comparison. Repeat with `--koopman-rounds 0` for exactly the same calibration
rows and the frozen whitened PCA initialization. Then try
`--koopman-feedback profiled`. Keep the seed, components, clock and priors fixed.
A decrease in the auxiliary objective alone gives no guarantee of better
segmentation or prediction on new data.

With [CAS-Colon](cas_colon_pca.md) or [CalMS21](calms21.md) available locally,
run one video at a time.

```bash
python examples/cas_colon_koopman_clustering.py --records 1 --transition-topology left_to_right --ordered-hdp-solver row_ratio --components 10 --koopman-rounds 1
python examples/calms21_clustering.py --records 43 --representation koopman --components 10 --koopman-rounds 1
```

The two video runners default to the jump clock for this representation. The
synthetic runner keeps its existing clock default. All three expose the usual
HDP, structural search, prior and inference controls. `--screen-priors` screens
the frozen starting decoder and exits before alternating. The ranking can
change after training. Each accepted update starts a new fit. With the
birth trigger, the previous fit can end before convergence.

## Training loop

1. Select calibration rows using the same temporal pairs as the
   [global linear predictor](linear_prediction_observation.md). Center and
   whiten the data on those rows. Initialize the encoder from the leading
   components. The numerical rank, number of sampled pairs and whitening rank
   cap the effective dimension.
2. Fit bnomad on the **original observations** with the corresponding affine
   Gaussian decoder fixed. Its Gaussian likelihood and smoothing yield
   posterior latent means. Raw encoder codes and those means generally differ.
3. Hold the inferred hard assignments and posterior fixed. For each adjacent
   pair in the same regime and source segment, penalize latent prediction
   error. Use all sampled rows for reconstruction and posterior agreement.
4. Keep the lowest finite loss from this round, including its initial basis.
   After an improvement, recompute the decoder and diagonal residual noise,
   apply the requested Sigma multiplier once and rebuild bnomad in the new
   coordinates. By default, only the previous hard assignment of each row
   initializes the next fit. The returned model and decoder always refer to
   the same basis.

### When to train the encoder

The default `--koopman-trigger round` waits for a complete fit before each
encoder update. Use `--koopman-trigger birth` to update immediately after a
winning split in split/merge inference or an accepted birth in legacy
inference. For example, try the same synthetic case with an eight-update
budget.

```bash
python examples/synthetic_lds_clustering.py \
  --representation koopman --scenario dynamics_only --components 4 \
  --image-size 8 8 --segment-length 24 --iterations 16 \
  --exploration-steps 3 --split-merge-refine-steps 1 --candidate-search dynamics \
  --dynamics-clock cluster-clock-jump --constant-input --epochs 30 \
  --koopman-trigger birth --koopman-rounds 8
```

In Python, use `trainer.fit(build_config, trigger="birth", rounds=8)`.
Candidate comparisons use a single fixed decoder. Only after committing a
birth does the shared encoder train on the new partition, using all supported
regimes. Merges and rejected proposals never trigger training. If the update
improves its own loss, the current search ends and the next fit starts with
the accepted partition. This mode requires `--koopman-initialization partition`
so the new cluster is present when the model is rebuilt.

An unsupported partition skips training. A failed improvement leaves the
current fit running. If no birth is accepted, the initial encoder stays
frozen. After the last permitted update, structural search continues with the
decoder fixed. `--koopman-rounds` caps encoder optimization attempts, including
unsuccessful ones. `--iterations` applies to each bnomad fit separately.

### What survives an encoder update

The first fit uses ordinary initialization. After an accepted encoder update,
`--koopman-initialization partition` reconstructs the state indicators and
adjacent transition pairs from the previous path. Each occupied state starts
from the **new** decoder and the configured priors. Both offline strategies
recompute the HDP weights, emission scores, transition parameters, latent
trajectories and representative samples. No posterior or optimization history
is transferred between fits.

The partition is a starting point. The selected optimizer can still move
boundaries, reassign observations and change the number of clusters under
its normal proposal, topology and cluster limits. With `left_to_right`, the
path must remain nondecreasing. Cluster IDs can change during search.

With the round trigger, use `--koopman-initialization fresh` to restart the search after every
accepted update. In Python, set `trainer.fit(build_config, initialization="fresh")`.
Both choices require a new fit. Starting from the previous partition may
reduce iterations, but can also lead to a different local optimum.

Let \(X\) be the centered calibration matrix, \(W\) its whitening map, and
\(Q\) a matrix with orthonormal columns. The raw codes are \(H=XWQ\).
With \(n\) calibration rows, \(H^T H/n=I\) prevents collapse. The least
squares decoder is \(C=X^T H/n\). With incoming smoothed means \(m_i\),
code width \(d\), and eligible pair set \(P\), the direct loss is

\[
\frac{\|X-HC^T\|_F^2}{\|X\|_F^2}
+\frac{\lambda}{d|P|}\sum_{(i,j)\in P}
\|h_j-A_{k_i}h_i-b_{k_i}\|^2
+\frac{\eta}{nd}\sum_i\|h_i-m_i\|^2 .
\]

The encoder optimizer uses Adam and a QR factorization with a consistent
diagonal sign. Each round starts in the incoming latent coordinates. This is
a point estimate objective. It omits posterior covariance terms and leaves
the LDS updates, ELBO and proposal acceptance rule unchanged. The model
approximates within-regime evolution by affine maps. It makes no claim of an
exact Koopman invariant subspace.

| Control | Effect |
| --- | --- |
| `--koopman-trigger round` (default) | Train after a full fit. Select `birth` to train after each accepted birth up to the update budget. |
| `--koopman-initialization partition` (default) | Start each refit with the previous assignments. Choose `fresh` for the original initialization. |
| `--koopman-feedback lds` (default) | Use the fitted \(A_k,b_k\) directly. Intercepts are zero unless constant input is enabled. |
| `--koopman-feedback profiled` | Refit a separate ridge predictor on each inferred regime at each encoder step. Weight by pair count. The intercept, if enabled, is unpenalized. The auxiliary matrices never replace bnomad's operators. |
| `--prediction-weight 1`, `--posterior-weight 0.1` | Set \(\lambda\) and \(\eta\). Zero posterior weight isolates the prediction term alongside reconstruction. Both zero give the frozen control. |
| `--koopman-rounds 2`, `--epochs 50`, `--learning-rate 0.01` | Maximum feedback rounds, Adam steps per round and step size. |
| `--koopman-min-pairs 2` | Skip weaker regimes in the prediction term. Profiled fits also require more pairs than predictors, including an optional intercept. |
| `--prediction-ridge 1e-6` | Add this coefficient times the squared Frobenius norm of the predictor to the per-regime mean squared residual before dividing by width. Only applies to profiled fits. |
| `--prediction-whitening-components 64` | Limit the CLI whitening rank. Set this above the requested code width to leave room to learn a different subspace. |

The encoder remains frozen when it spans the full whitening subspace or both
weights vanish. With the round trigger, training also stops when no eligible
prediction pairs survive or a round fails to improve its own initial loss.
Losses from different rounds have different targets.

## Python API

This example uses a packaged offline recipe for a small input matrix. For
real data, supply a suitable offline recipe and your ordered observation rows.

```python
from dataclasses import replace
import numpy as np
from hdpgpc.config import with_fixed_observation_model
from hdpgpc.emissions import KoopmanAutoencoder
from hdpgpc.examples import configuration

x = np.random.default_rng(42).standard_normal((42, 6))
base = configuration("offline")
base = replace(base,
    alignment=replace(base.alignment, policy="none"),
    inference=replace(base.inference, offline_strategy="split_merge", it_limit=3),
    dynamics=replace(base.dynamics, clock="cluster-clock-jump",
                     lds_scoring="final", lds_update="conjugate_batch", bayesian_params=True))
trainer = KoopmanAutoencoder(x, np.arange(x.shape[1]), components=2)
fit = trainer.fit(lambda decoder: with_fixed_observation_model(base, decoder), rounds=1)
codes = fit.transform(x)
labels = fit.model.labels_
print(fit.stop_reason, codes.shape, np.unique(labels))
```

The builder receives a fresh unscaled `AffineGaussianObservation` for every
fit. `fit.observation` is the final unscaled calibration. The fitted config
holds the actual noise prior. A fixed affine decoder requires CPU inference,
one vector output, and no warping. This procedure requires hard offline
assignments and learned per-cluster transitions.

The underlying `HDPGPC(config).fit(x, grid=grid, initial_labels=previous_path)`
also accepts a partition for an unwarped offline hard affine fit. Supply one
nonnegative integer per observation. Unoccupied slots are removed. Omitting
the argument preserves ordinary initialization. The Koopman loop always
obtains the path from the previous fit on the same ordered observations.

The encoder uses adjacent, regularly spaced, same-regime pairs with all
three clocks. bnomad retains the selected clock for its own filtering,
smoothing and parameter updates. Pass `times=` and `segment_ids=` to
`KoopmanAutoencoder` to validate spacing and exclude artificial joins from
the auxiliary loss. Segment IDs alone do not reset the bnomad history. Fit
unrelated records separately. Prefix calibration still uses posterior feedback
from an offline fit on the full sequence.

## Evidence saved per run

The normal config, observation calibration, assignments, plots and metrics
describe the last refit. `koopman_history.json` reports initialization, stopping,
eligible pair counts, skipped regimes, losses and in-sample reconstruction.
Each update records its source fit and iteration, incoming cluster count,
`refit_iterations` and `refit_clusters`. Both refit fields are zero if the
encoder update was rejected. The `koopman_searches` list includes the initial
search and each refit. It reports whether the partition changed up to label
permutation. For split/merge, it also counts proposed, scored and accepted
moves for each type. `accepted_birth` identifies an intentional pause to
replace the decoder. Ordinary model diagnostics describe the final fit.

In `koopman_calibration.npz`, `encoder`, `codes`, `C`, `offset` and
`Sigma_unscaled` describe the final calibration. Each `round_N_` group records
the incoming encoder, partition, operators, process covariances, smoothed
means on `indices`, pair indices in original row coordinates and optimizer
history. Use `cluster_ids` to match operator rows to labels.
