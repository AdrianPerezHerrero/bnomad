# Adaptive Koopman emissions and tempered split/merge search

**Experimental.** Deep Koopman and the adaptive Beta–Bernoulli emission have
not been thoroughly tested. The [paired experiments](../tools/synthetic_koopman/README.md)
include affine controls and moving-window comparisons.

This experimental extension uses the [Deep Koopman](deep_koopman.md) Gaussian code interface. It keeps the HDP, the linear regime dynamics, and the Gaussian smoother. A shared dictionary of nonlinear features lets the decoder model curvature that would otherwise require several local affine fits.

## Using the model

Start with an offline, CPU, single-output configuration with warping disabled. This example combines the adaptive decoder, a [shared latent trajectory](shared_clock.md), [recurrent persistence](persistence_gate.md) and tempered search in one fit.

```python
from dataclasses import replace
import numpy as np
from hdpgpc import HDPGPC
from hdpgpc.config import HDPConfig, with_deep_koopman_emission
from hdpgpc.emissions import deep_koopman_observation
from hdpgpc.examples import configuration

def fit_adaptive(y):
    base = configuration("offline")
    base = replace(base, alignment=replace(base.alignment, policy="none"),
                   inference=replace(base.inference, offline_strategy="split_merge",
                                     hard_assignments=False, warp=False, it_limit=20))
    init = deep_koopman_observation(np.arange(y.shape[1]), components=5,
                                    beta_features=16, beta_mass=2., slab_scale=.3,
                                    steps=5, rounds=10, samples=2, random_state=0)
    cfg = with_deep_koopman_emission(base, init)
    cfg = replace(cfg, dynamics=replace(cfg.dynamics, clock="shared-clock", constant_input=True),
                  hdp=HDPConfig(hdp_hyp="max", persistence_gate="recurrent", gate_weight_scale=1.))
    return HDPGPC(cfg).fit(y, temperatures=(3., 1.8, 1.25, 1.))
```

Omit `temperatures` for standard search. Omit `beta_features` for the original MLP, or use zero for an exactly affine Gaussian code control. The latter has a different observation model from native affine Koopman. Shared Koopman experiment parsers accept `--koopman-deep --deep-beta-features 16 --deep-beta-mass 2 --deep-slab-scale 0.3`. The adaptive path replaces MLP pretraining with PCA and variational regression, so `epochs` only applies to the MLP. The adaptive model always starts from PCA. The random start of the [MLP](deep_koopman.md#controlling-initialization) (`initialization="random"` and `init_seed`) raises an error together with `beta_features`. `pretrain_seed` works with both and here fixes the calibration rows and the random feature directions.

## Joint recurrence and adaptive emission

Run both worm recordings from the repository root after [preparing the data](celegans.md).

```bash
PYTHONPATH="$PWD/hdpgpc" python -m hdpgpc.experiments.adaptive_koopman \
  --records worm1 worm2 --arms adaptive-tempered \
  --dynamics-clock shared-clock --persistence-gate recurrent --gate-weight-scale 1 \
  --components 5 --features 16 --mass 2 --slab 0.3 \
  --noise-base d0 --sigma-prior 1 --gamma-prior 0.1 --hdp-preset max \
  --temperatures 3 1.8 1.25 1 --workers 2 --trajectory-plots \
  --output-dir benchmarks/adaptive-recurrent
```

In this runner, `--arms adaptive` enables the Beta–Bernoulli decoder and `adaptive-tempered` also enables the extra search proposals. The gate and clock are independent switches. For a matched comparison, repeat with `--persistence-gate constant` and the same prior settings. The constant gate keeps the learned intercept and drops the state-dependent slopes. Both gated modes require an ergodic HDP-HMM with zero sticky mass. The gate defaults to `none`. The default clock [depends on the recording](#runner-defaults).

The shared clock carries a single state $x_t$ across switches. Regime $i$ requests a redraw with probability $h_i(x_t)=\sigma(b_i+w_i^\top x_t)$. A redraw can return to $i$, so the actual exit probability is $h_i(x_t)(1-\pi_{ii})$ for HDP row $\pi_i$. The gate controls timing. The HDP row determines the destination.

At fixed codes the recurrent smoother includes the outgoing gate's Gaussian potential. The updated path determines the gate moments and provides the encoder target at every frame. The encoder variance enters both the pooled noise update and the expected code log likelihood. A proposed encoder and feature update triggers a fresh fit of the trajectory and gate on the retained partition. Only an accepted update changes the codes used for subsequent splits and merges. Tempering scales the time-dependent log transition tables after combining persistence and redraw, along with the start and frame scores.

The runner writes `persistence_gates.npz` and `shared_path.npz` when their respective options are enabled. The same arrays are available through `model.persistence_gates_` and `model.shared_path_`. For shared recurrent fits, inspect `result.json` under `convergence.gate`. The `converged` field checks the gate, redraws and trajectory at fixed assignments. The `coupled_converged` field also requires the retained state and adjacent-pair marginals to agree with a fresh update within $10^{-6}$. Check the outer stopping reason separately.

## Model and variational updates

For code $a_t$, channel $d$ and feature $j=1,\ldots,K$, use

$$
\pi_j\sim\mathrm{Beta}(\alpha/K,1),\quad
s_{jd}\mid\pi_j\sim\mathrm{Bernoulli}(\pi_j),\quad
w_{jd}\sim\mathcal N(0,\tau_d^2),\qquad
y_{td}\mid a_t,s,w\sim\mathcal N\left(c_d + L_d^\top a_t +
\sum_j h_j(a_t)s_{jd}w_{jd},R_d\right).
$$

Channels share feature popularity within a record. The prior expected feature count per channel is $K\alpha/(K+\alpha)$. This is a finite beta-process approximation, with a user-specified truncation. Each fixed random tanh ridge has its best affine fit removed on whitened calibration codes and is scaled by its residual standard deviation with a floor. PCA determines the affine decoder, and calibration fixes the noise and slab scales. The slab standard deviation is proportional to the channel standard deviation. These empirical choices condition the inference on a dictionary and noise estimate.

Use $q(\pi_j)q(s_{jd})q(w_{jd}\mid s_{jd})$ with inactive weights integrated out. Compute $G=E[H^\top H]$ and $B=E[H^\top(Y-c-aL)]$ over Gaussian code draws, summing over times and averaging over draws. Five coordinate sweeps update each active Gaussian and its inclusion probability

$$
v_{jd}=(\tau_d^{-2}+G_{jj}/R_d)^{-1},\quad
m_{jd}=v_{jd}\left(B_{jd}-\sum_{i\ne j}G_{ji}p_{id}m_{id}\right)/R_d,
$$

$$
\operatorname{logit} p_{jd}=\psi(A_j)-\psi(B_j^{\pi})
 +\tfrac12\left[\log(v_{jd}/\tau_d^2)+m_{jd}^2/v_{jd}\right],\qquad
(A_j,B_j^{\pi})=(\alpha/K+\sum_d p_{jd},1+D-\sum_d p_{jd}).
$$

The observation variance contribution of each coefficient is $p[v+(1-p)m^2]$. It enters the expected reconstruction loss and prediction. The score includes code entropy and subtracts the joint feature KL once per fit, irrespective of sequence length or regime count.

The encoder starts at whitened PCA. It learns an affine map and nonlinear corrections using ridges whose previous decoder posterior has at least one inclusion probability above 0.5. This threshold only selects encoder inputs and defines the reported active count. The decoder integrates all posterior weights. A near-zero posterior gives an approximately affine decoder.

The encoder objective includes $E_q\log p(a_t\mid z_{tk},\Sigma)$ weighted by the retained responsibilities. Its code-dependent cost per dimension is $\tfrac12 E[\Sigma^{-1}]\,(M_t(\mu_t^2+V_t)-2\mu_t\sum_k r_{tk}E[z_{tk}])$, with $M_t$ the retained responsibility mass. The smoothed states depend on the fitted regime operators. Encoder steps hold those moments fixed, then re-estimate the decoder posterior on the full sequence. Acceptance requires a positive fixed-moment gain and a nonnegative raw score change after refitting the partition. Common Monte Carlo draws reduce comparison noise. This is approximate alternating inference.

## Tempering

The optional search branch scales the expected start, transition and observation plus dynamics log potentials by $1/T$ before forward-backward. It refits the native model using consistent singleton and pair marginals at each step. The branch can lose score while hot. It must reach $T=1$, undergo ordinary refinement and improve the untempered structure score to replace the incumbent. Empty components or numerical failure discard the branch. The first attempt precedes the first multistate encoder update. A second attempt occurs on a later pass with no accepted structural move. This is a search heuristic with a finite cold refinement budget and no guarantee of finding a global optimum.

Read `model.tempering_history_` for scores and decisions, `model.observation_parameters_["beta_bernoulli"]` for complexity, and `model.observation_parameters_["network"]["posterior.prob"]` for feature-by-channel probabilities.

## Reproducing the real-data pilot

Use the [Kato preparation instructions](celegans.md) and a local copy of [MoCap6](https://github.com/michaelchughes/mocap6dataset) containing `dataset.npz` and `metadata_per_seq.csv`, such as the copy bundled with bnpy. From the repository root run

```bash
export PYTHONPATH="$PWD/hdpgpc" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m hdpgpc.experiments.adaptive_koopman \
  --mocap-dir /path/to/mocap6 --seed 0 1 2 --workers 6 \
  --dynamics-clock cluster-clock-jump --candidate-search dynamics --exploration-steps 3 \
  --output-dir benchmarks/adaptive

python -m hdpgpc.experiments.adaptive_koopman \
  --records worm1 worm2 --arms adaptive adaptive-tempered \
  --dynamics-clock cluster-clock-jump --candidate-search dynamics --exploration-steps 3 \
  --seed 0 --features 32 --workers 4 --output-dir benchmarks/adaptive-k32
```

The second line of each command restores the search settings and clock the pilot used, which were the runner defaults until 2026-12-29. Use a separate output directory per set of hyperparameters. Runs are keyed by recording, arm and seed. The directory names also include the clock, gate and applicable weight scale, except for ungated jump-clock runs. The runner writes the model recipe to `config.json` and the search schedule, metrics and diagnostics to `result.json` beside each fit. It saves labels, codes and neural weights in `fit.npz` and produces `runs.csv` and `summary.csv` for the whole directory. Use `--summary-only` to aggregate existing results. Each model sees one full recording. Only evaluation uses labels. MoCap6 uses standardized channels at 10 Hz. Worms use the identified neurons and exclude ambiguous frames and cross-gap switches from evaluation.

## Runner defaults

`hdpgpc.experiments.adaptive_koopman` uses `--candidate-search combined` with 12 exploration steps. Without `--dynamics-clock`, worms use the shared clock and MoCap recordings use `cluster-clock`. An explicit clock applies to every selected recording. The defaults come from an ablation on the six MoCap6 trials and five worms. Each recording was fitted in full and with the first or last 10% removed. All fits used native affine Koopman, five dimensions, hard assignments, the recurrent gate, the `more` preset and D0 multipliers of 1. Entries are mean ARI / homogeneity.

| Search and steps (shared clock, two screening rounds) | MoCap6 | Worms |
|---|---:|---:|
| `dynamics`, 2 | .727 / .837 | .183 / .250 |
| `dynamics`, 12 | .660 / .791 | .242 / .311 |
| `combined`, 2 | .578 / .736 | .350 / .524 |
| `combined`, 6 | .698 / .840 | .354 / .514 |
| `combined`, 12 | .648 / .801 | .405 / .573 |
| `combined`, 24 | .674 / .810 | .390 / .597 |

| Clock (`combined`, 12 steps, full scoring) | MoCap6 | Worms |
|---|---:|---:|
| `shared-clock` | .590 / .744 | .376 / .573 |
| `cluster-clock` | .682 / .769 | .066 / .159 |
| `cluster-clock-jump` | .661 / .761 | .347 / .408 |

On worms the shared clock has the highest homogeneity in every fit. On MoCap6 the advantage of `cluster-clock` is uneven, with a higher ARI on three of six recordings. The fitted score favours the shared clock on every MoCap6 recording, so do not use it to choose a clock.

The other defaults differ from the ablation. The runner keeps soft assignments, no persistence gate, the `max` preset and gamma 0.1. Pass `--hard-assignments --persistence-gate recurrent --hdp-preset more --sigma-prior 1 --gamma-prior 1` to match it. For worms, add `--gate-screen-rounds 2` to shorten the search.

As a check of the defaults themselves, one affine fit per full recording gave these mean ARI / homogeneity values. The former defaults were `dynamics`, 3 steps and `cluster-clock-jump`.

| Runner defaults | MoCap6 | Worms |
|---|---:|---:|
| Former | .667 / .851 | .118 / .214 |
| Current | .702 / .867 | .364 / .559 |

The current worm fits took 11–13 minutes each and all stopped at the 20-iteration limit. Neural arms with soft assignments and the recurrent gate can take hours per worm.

## Overriding model settings

For example, to change priors and search settings on both worms, run

```bash
PYTHONPATH="$PWD/hdpgpc" python -m hdpgpc.experiments.adaptive_koopman \
  --records worm1 worm2 --arms adaptive adaptive-tempered \
  --noise-base d0 --sigma-prior 0.25 --gamma-prior 0.075 --hdp-preset more_sticky \
  --components 5 --dynamics-clock cluster-clock-jump --constant-input --lds-degrees 6 \
  --offline-strategy split_merge --candidate-search dynamics \
  --exploration-steps 6 --split-merge-refine-steps 2 \
  --features 16 --deep-steps 5 --deep-rounds 10 --deep-samples 2 \
  --trajectory-plots --workers 2 --output-dir benchmarks/adaptive-worm-priors
```

With `--noise-base d0`, sigma and gamma multiply the data-derived noise estimates. With `given`, sigma scales the initialized observation covariance and gamma gives the process variance. Omitted sigma defaults to 0.1 for MoCap and 1 for worms. An explicit value applies to every selected recording. Gamma defaults to 0.1 and the HDP preset to `max`.

Use `--arms` to select the model variants. The affine arm uses `--koopman-steps` and `--koopman-rank`. Neural arms share `--deep-steps`, `--deep-rounds`, `--deep-samples` and `--deep-learning-rate`. Only the fixed-width MLP uses `--deep-epochs`, `--deep-initialization` and `--deep-init-seed`. The runner ignores the last two in the other arms. By default `--arms deep adaptive` compares an MLP started from PCA with the adaptive model. Add `--deep-initialization random` for an MLP started from random weights. `--deep-pretrain-seed` applies to every neural arm. The short options `--explore`, `--features`, `--mass` and `--slab` remain aliases for `--exploration-steps`, `--deep-beta-features`, `--deep-beta-mass` and `--deep-slab-scale`. Both extra refinement arms require soft ergodic assignments. Use `--help` for the full option list.

## Pilot results

The main pilot used MoCap6 trials 13_29, 13_30, 13_31, 14_06, 14_14 and 14_20, plus worms 1 and 2. Each fit used five code dimensions, a soft ergodic HDP-HMM, the cluster jump clock, a constant input, the max HDP preset, dynamics proposals, three exploration steps and a 20-iteration limit. D0 multipliers were 0.1 for process noise, 0.1 for MoCap observation noise and 1 for worms. The recurrent persistence gate was outside this experiment. The fits predate the [correction of the HDP score](hdp_presets.md#the-2026-12-24-score-correction), so a rerun can give different segmentations. Their fixed-width MLP started from random weights, which now needs `--deep-initialization random`. Results are descriptive in-sample averages over three seeds per record, weighted equally across records. F1 uses one-to-one switch matches within one second.

| Model | MoCap ARI | MoCap F1 | MoCap reconstruction R² | Worm ARI | Worm F1 | Worm reconstruction R² |
|---|---:|---:|---:|---:|---:|---:|
| Native affine Koopman | .607 | .528 | .790 | .058 | .024 | .725 |
| Fixed-width deep Koopman | .719 | .698 | .857 | .076 | .023 | .903 |
| Affine Gaussian code | .663 | .631 | .856 | .056 | .024 | .753 |
| Adaptive | .682 | .651 | .929 | .058 | .028 | .837 |
| Adaptive with matched extra steps at T=1 | .674 | .646 | .929 | .057 | .016 | .837 |
| Adaptive with tempering | .681 | .644 | .929 | .056 | .013 | .837 |

The optimizer stopped for lack of progress on 141 of 144 fits. Only native affine Koopman on 13_31 reached the iteration cap, for all three seeds. A seed-0 check with a 40-iteration budget stopped at iteration 32 with unchanged ARI and F1.

On MoCap the adaptive model used 7–14 of 16 features and reduced mean switches from 14.3 for native affine to 9.6 against 5.3 annotated. Its ARI improved by .019 over the affine Gaussian code. Deep Koopman retained the highest mean ARI and F1 despite lower reconstruction R². The tempered branch won 31 of 36 local score comparisons on MoCap, with little aggregate effect on segmentation.

On worms the tempered model averaged 6 switches against 119.5 annotated. Every adaptive fit used all 16 features. The four additional seed-0 fits with 32 candidates also used all 32. Reconstruction R² reached .867, while ARI stayed below .060 on average for each of the two adaptive variants. A larger dictionary alone appears unlikely to resolve the missing switches. The next comparison should hold the emission fixed and measure the effect of the transition model and proposal mechanism on missed behavioral changes.
