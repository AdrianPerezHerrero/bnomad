# Population BNomad

This experimental offline model fits **one regime dictionary across multiple
recordings**. Each recording has its own initial latent state and initial
label. It can revisit any population regime. Repeated patient IDs pool
information about a person's dynamics across visits. A visit can have its
own sensor baseline even when the dynamics are pooled by patient.

Use a common sampling interval, feature order and measurement units across
records. Scale features once across the training set if needed. Centering
every recording independently removes the between-record levels the sensor
baseline is intended to estimate. All fits here are transductive. A patient
who contributed to the fit is part of the training population.

## Quick start

For the [run and cut ablations](population_runs.md), including the MoCap6
command and interactive exercise viewer, use the separate comparison runner.

From the checkout root, this example uses the local virtual environment
and the built-in synthetic generator. No benchmark files are required.

```bash
export PYTHONPATH="$PWD/hdpgpc"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m hdpgpc.experiments.population --seed 0 --iterations 7 \
  --exploration-steps 5 --window-size 24 --output-dir benchmarks/population_native/recheck
```

For MoCap6, set `MOCAP_DIR` to the directory containing bnpy's
`dataset.npz` and `metadata_per_seq.csv`. The path below is the location
used in this checkout. The six records are grouped by `subj_uid`. The
example estimates six sensor offsets, two sets of patient effects and
one population dictionary.

```bash
MOCAP_DIR="$HOME/miniconda3/envs/myenv/lib/python3.10/site-packages/bnpy/datasets/mocap6"
.venv/bin/python -m hdpgpc.experiments.population \
  --mocap-dir "$MOCAP_DIR" --components 5 --koopman-rank 8 \
  --hdp-preset max --noise-base d0 --sigma-prior .1 --gamma-prior .1 \
  --candidate-search combined --iterations 7 --exploration-steps 5 \
  --split-merge-refine-steps 1 --window-size 24 \
  --baseline-scope record --baseline-scale 1 --local-dynamics full \
  --transition-concentration 10 --warmup-steps 2 --alignment-trials 2 \
  --output-dir benchmarks/population_native/mocap-record-recheck
```

Use a new output directory for each run. The runner writes `report.json`
with settings, metrics, stop reason, structural proposals and matching trials,
and `fit.npz` with frame labels, starts, patient IDs, latent path and fitted
parameter arrays. The reference labels only enter evaluation and the saved
comparison. These files are summaries. Resuming inference from an intermediate
iteration is currently unsupported.

## Fit your own records

This complete example also works with a list of finite arrays of shape
`(frames, channels)` or `(frames, channels, 1)`. The numbers of frames can
differ. Replace the call to `synthetic` with your own records and one
string or integer ID per recording. Omit IDs to treat every record as a
different person. Pass the original records to `fit_population`. The array
from `calibration_data` is used only for the initial Koopman basis.

```python
from dataclasses import replace
import numpy as np
from sklearn.gaussian_process.kernels import RBF
from hdpgpc import HDPGPC, HDPGPCConfig
from hdpgpc.config import (
    AlignmentConfig, GPEmissionConfig, DynamicsConfig, InferenceConfig, MultiOutputConfig,
    NoisePriorConfig, with_koopman_emission,
)
from hdpgpc.emissions import estimate_koopman_observation
from hdpgpc.population import PopulationConfig, calibration_data
from hdpgpc.experiments.population import synthetic

records, ids, _ = synthetic(seed=0, people=3, frames=60)
options = PopulationConfig(baseline_scope="record", window_size=24)
initial = calibration_data(records, patient_ids=ids, population=options)
decoder = estimate_koopman_observation(initial, np.arange(initial.shape[1]), components=3)
recipe = HDPGPCConfig(
    emission=GPEmissionConfig(kernels=[RBF(1.)], fit_gp=False),
    dynamics=DynamicsConfig(clock="shared-clock", constant_input=True,
                            lds_update="conjugate_batch", free_deg_MNIV=5),
    inference=InferenceConfig(offline_strategy="split_merge", it_limit=4,
                              n_explore_steps=3, split_merge_refine_steps=1),
    alignment=AlignmentConfig(policy="none"),
    multi_output=MultiOutputConfig(use_snr=False),
)
recipe = with_koopman_emission(recipe, decoder)
model = HDPGPC(replace(recipe, noise_prior=NoisePriorConfig(base="d0", sigma=.1, gamma=.1)))
model.fit_population(records, patient_ids=ids, population=options)
print([len(labels) for labels in model.record_labels_])
print(model.population_["patient_A"].shape)
```

For three visits belonging to two people, for example, use
`ids = ["A", "B", "A"]` for both calibration and fitting.
The API requires the affine Koopman shared clock, a constant input, learned
regime operators with full process noise for personal dynamics, an ergodic
HMM and offline conjugate batch split/merge inference. Online updates,
warping, deep codes and the separate background process are outside this
implementation. An ordinary `fit` still starts a fresh single-series model.

### Reading a fit

- `record_labels_` preserves input record order. Its concatenation equals
  `labels_`. A label has the same meaning in every recording.
- `population_["patients"]` gives patient order by first appearance.
  `record_patient_index` maps each visit into it. `starts` gives zero-based
  recording offsets. `patient_mass[p,k]` is the responsibility mass for
  patient p and regime k. Inspect support before interpreting personal
  coefficients. A patient who never visits a regime retains its population
  dynamics.
- `population_A[k]`, `population_b[k]` and `Gamma[k]` describe the common
  regime. `patient_A[p,k]` and `patient_b[p,k]` include the personal part.
  Subtract the corresponding population arrays to obtain deviations.
  `baseline_mean` and `baseline_variance` have one row per patient or visit.
  `predictive(k)` adds the baseline and its uncertainty at the last retained
  frame of that cluster.
- `stick_weights`, `start_theta`, `population_theta` and optional
  `patient_theta` include a final unseen-state mass. Normalize the theta
  arrays along the last axis for posterior means. `patient_counts` holds
  redraw counts. `population_counts` holds approximate table counts with
  patient rows enabled, and pooled redraw counts otherwise.
- `shared_path_` contains concatenated independent trajectories with zero
  lag covariance at each start. The optional `persistence_gates_` reports
  NaN at gaps between records and exposes `patient_bias` when enabled.
  `koopman_axes_` estimates lag axes using within-record pairs only.
- `split_merge_history_` records structural comparisons.
  `population_["alignment_history"]` gives each trial's patient index,
  proposed label mapping, screening gain, refitted score change and
  acceptance. A missing change means no valid refit survived.

## Model and inference

For visit r of patient p, let k be the regime at frame t. The shared
encoder and decoder learn one coordinate system. The model uses

$$
y_{rt} = \mu + u_{g(r)} + Cx_{rt} + e_{rt},\qquad
u_g \sim N(0,s^2 I),\qquad e_{rt}\sim N(0,\Sigma).
$$

The grouping g selects recordings or patients. The diagonal Gaussian factor
for u uses the sum of residuals from the shared decoder and expected sensor
precisions. Its variance enters the decoder update, expected log likelihood
and prediction. The score charges its Gaussian KL once. This sensor baseline
is constant across a group's regimes.

After the first frame of each visit, the **destination** regime governs

$$
x_{rt}=(A_k+D_{pk})x_{r,t-1}+b_k+c_{pk}+\epsilon_{rt},\qquad
\epsilon_{rt}\sim N(0,\Gamma_k).
$$

The prior on $[D_{pk},c_{pk}]$ is matrix normal with row covariance
$\Gamma_k$ and column precision $\mathrm{diag}(\tau_A I,\tau_b)$.
The grouped regression uses smoothed first, second and lag moments.
A Schur complement solves for the joint means of the common and personal
coefficients. The smoother and native M-step condition on these point
deviations. The score includes a deviation penalty and a relative
log-determinant cost with the same scaling as the native LDS cost.
A bounded coordinate search estimates shared log precisions under Gaussian
priors centered at their configured log values with standard deviation 1.5.
This is empirical Bayes. Full joint uncertainty in the personal operators
is not propagated into the smoother.

The native HDP weights $\beta$ center the population rows. Conditional on
them, the intended hierarchy is

$$
\bar\pi_k \sim \mathrm{Dir}(\alpha\beta+\kappa e_k),\qquad
\pi_{pk}\sim\mathrm{Dir}(\lambda\bar\pi_k).
$$

Patient rows pool redraw counts n across all visits of that patient. A
persistence gate can force a stay or redraw from that row. A redraw can
return to the same regime. The optional patient gate intercept is a Gaussian
deviation in the redraw logit. Its covariance with the slopes contributes
to the shared-path update. Only expected redraws enter the row counts.
Every recording contributes one start distribution and its own start entropy.

The row update plugs in the posterior mean of the population row. It starts
with pooled counts, then makes two table-count updates and global refits.
For a cell with $a=\lambda E[\bar\pi_{kj}]$, the approximation uses
$a[\psi(a+n)-\psi(a)]$ clipped to $[0,n]$ for fractional counts. The local
posterior row has parameters $a+n$. The score replaces the expected log
likelihood of the tables with a conditional log-beta ratio for the local
rows. This approximation, the point deviations and the native scaling of
LDS costs make the resulting score a **structure-selection criterion**.
It does not establish a rigorous marginal likelihood or an exact joint ELBO.

## Controls and ablations

| Control | Effect |
|---|---|
| `--baseline-scope patient` (default) or `record` | Select one sensor offset per patient or per visit. `--baseline-scale 0` disables the offsets. |
| `--record-effects` | Give every record a distinct patient ID for all layers. |
| `--transition-concentration 10` | Higher values shrink patient rows toward the population rows. `--pooled-rows` disables patient rows. |
| `--local-dynamics none / offset / full` | Pool the dynamics, personalize only the latent intercept, or personalize both intercept and operator. |
| `--operator-precision 10 --offset-precision 10` | Set the prior centers. Add `--no-learn-precision` to fix them. |
| `--persistence-gate recurrent --gate-bias-scale .5` | Learn a shared state-dependent persistence gate with patient intercepts. The default has no gate. |
| `--warmup-steps 2` | Hold back personal dynamics through the first two passes. The effective count leaves at least one personal pass. |
| `--alignment-trials 2` | Cap additional patient matching trials per pass once personal dynamics are active. Zero disables matching. |
| `--window-size 24` | Add at most one cross-patient split per pass. Omit for ordinary search. |
| `--run-search runs_cuts --run-trials 2` | Try a whole-run regrouping followed by a cut and regrouping. Defaults to off and requires hard assignments. |
| `--run-screen gate` | Screen cuts with the fitted recurrent chain. The default uses the empirical switching rate. |
| `--run-schedule each` | Try the moves after each post-warmup pass. The default tries them once the standard fit finishes. |
| `--no-hard-assignments` | Use soft chain marginals. The Python API also accepts a nonincreasing `temperatures` schedule ending at 1 for soft fits. |

For a pooled control use
`--baseline-scale 0 --pooled-rows --local-dynamics none` and keep the gate
disabled. Keep the same IDs and window setting in the matched comparison.
The IDs still guide the grouping of candidate windows.

## Search and recovery

1. Warm-up starts before the first score. Activating patient dynamics forces
   a full refit and clears stale partition and convergence history. The
   dynamics clock stays fixed.
2. Matching ranks a patient's label permutations using leave-one-patient-out
   affine evidence and a linear assignment. It also considers collapsing a
   pair of that patient's labels. The proposal remaps joint edge marginals
   along with frame probabilities. Only a full refit and score improvement
   can accept it.
3. The optional shared split estimates ridge operators in disjoint windows
   of the smoothed path. It uses adjacent frames assigned to the same parent,
   without crossing record boundaries. It subtracts each patient's average
   operator and projects onto the leading direction of variation, weighting
   windows by transition mass. At least two patients must contribute windows
   on both sides. The highest-variation parent supplies a single candidate
   to the standard refit and acceptance loop. This can discover one activity
   recurring in disjoint parts of different patients' trajectories.

### Further search experiments

- Compare equal numbers of **evaluated** branches across methods. Window
  proposals and matching add work beyond `--exploration-steps`. Rotate record
  order, vary window length and repeat the comparison with the same noise
  and HDP priors. Report between-run stability after undoing record order.
- Try partial matching with an explicit unmatched option. A person can lack
  an activity. Forcing a permutation can map private activity to an unrelated
  population atom. Rank moves on one set of visits and check predictive
  density on another before committing a global merge.
- Keep a small beam of distinct partitions through the warm-up boundary.
  Rescore every branch under the same active personal layers, then refine.
  This tests whether early splits are reinforced when deviations turn on.
- Propose multi-scale windows and local changes near uncertain boundaries.
  Rank them by within-patient improvement on held-out transitions, then
  require the joint score to improve. Inspect short true activities as well
  as spurious switches before adding a duration prior.

Use reference labels for evaluation only. Include pooled ARI, record ARI,
state support, switch counts, a permutation-matched cross-patient naming
metric and out-of-sample predictive performance in a larger study.

## Pilot results

These are in-sample, short runs with hard assignments, combined proposals,
seven outer passes, five ordinary exploration slots, one refinement, the
max HDP preset, D0 multipliers 0.1 and no persistence gate. Window runs
allow an additional proposed split per pass. The personalized runs use
patient rows, full personal dynamics, two warm-up passes and up to two
alignment trials per pass. Joint adjusted Rand index (ARI) scores all
frames in a common label space. Mean record ARI weights recordings equally
and allows independent permutations in each. High record ARI alone can
coexist with poor agreement about which activity is shared.

### Synthetic population

Six people each have 200 frames, three latent coordinates and four possible
shared rotation regimes. Personal changes in tempo, latent intercept and
switching follow the heterogeneous scenario in the original experiment.
There is no separately injected constant sensor offset. The personalized
arms still estimate one per person. Seeds change the simulated population.

| Fit | Seed 0 ARI | Seed 1 ARI | Seed 2 ARI | Mean joint ARI | Mean record ARI | States by seed |
|---|---:|---:|---:|---:|---:|---|
| Pooled | .318 | .460 | .445 | .407 | .713 | 8, 8, 8 |
| Personalized | .217 | .386 | .630 | .411 | .588 | 4, 7, 4 |
| Pooled with 24-frame proposals | .345 | .401 | .702 | .483 | .795 | 8, 8, 8 |
| Personalized with 24-frame proposals | .428 | .694 | .746 | .623 | .819 | 3, 4, 4 |

The extra proposal improved the personalized fit on all three seeds.
Personalization with ordinary search was inconsistent. On seed 2 the
pooled window fit had better record ARI (.936 versus .784) and lower joint
ARI (.702 versus .746). The different numbers of regimes also affect ARI,
so this comparison alone cannot isolate label sharing.

### MoCap6

All six recordings from subjects 13 and 14 were fitted jointly in metadata
order, with 2,058 frames, five latent components and whitening rank eight.

| Fit | Joint ARI | Mean record ARI | Within-record switches |
|---|---:|---:|---:|
| Pooled | .240 | .382 | 76 |
| Personalized, patient baseline | .305 | .400 | 138 |
| Pooled with 24-frame proposals | **.495** | **.566** | 79 |
| Personalized, patient baseline and 24-frame proposals | .374 | .454 | 125 |
| Personalized, record baseline and 24-frame proposals | .482 | .545 | 77 |

Every MoCap6 fit reached the iteration cap with eight states. The annotation
has 32 within-record switches, so substantial fragmentation remains. The
pooled model with shared-window search is the strongest MoCap6 control.
Increasing ordinary exploration from five to six slots without the window
proposal left personalized MoCap6 and seed 0 synthetic ARI unchanged.
These results motivate further search work. They do not establish a general
benefit from personalization. No held-out patients were scored.

To repeat all synthetic arms in Bash, use the environment from Quick start.

```bash
for seed in 0 1 2; do
  for arm in pooled full pooled-windows full-windows; do
    flags=()
    if [[ $arm == pooled* ]]; then
      flags+=(--baseline-scale 0 --pooled-rows --local-dynamics none)
    fi
    if [[ $arm == *windows ]]; then
      flags+=(--window-size 24)
    fi
    .venv/bin/python -m hdpgpc.experiments.population --seed "$seed" \
      --iterations 7 --exploration-steps 5 "${flags[@]}" \
      --output-dir "benchmarks/population_repeat/$arm-$seed"
  done
done
```
