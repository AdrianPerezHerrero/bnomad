# HDP presets and birth sensitivity

`HDPConfig(hdp_hyp='balanced')` selects a starting bundle according to
`hmm_switch`. This switch concerns cluster assignments and is independent of
the LDS matrix A.

The optional [left-to-right topology](transition_topology.md) enforces ordered,
non-repeating stages with its own reduced-simplex transition prior and ELBO.
It requires HMM assignments and offline split/merge inference; kappa alone does
not enforce that ordering.

## Markov assignments (`hmm_switch=True`)

These are the HMM values **since 2026-12**. Every preset shares `gamma=1` and
`startAlpha=1` and differs only in the transition concentration `transAlpha`:

| Preset | `gamma` | `transAlpha` | `startAlpha` | `kappa` |
| --- | ---: | ---: | ---: | ---: |
| `less` | 1 | 30 | 1 | 0 |
| `less_extra_sticky` | 1 | 30 | 1 | 10000 |
| `balanced` | 1 | 10 | 1 | 0 |
| `balanced_sticky` | 1 | 10 | 1 | 1000 |
| `more` | 1 | 3 | 1 | 0 |
| `more_sticky` | 1 | 3 | 1 | 1000 |
| `more_extra_sticky` | 1 | 3 | 1 | 10000 |
| `max` | 1 | 0.01 | 1 | 0 |

Select a bundle with `HDPConfig(hdp_hyp='max')`, or pass
`--hdp-preset max` to a dataset runner. `HDPConfig` defaults to `balanced`;
the dataset runners default to `max` unless their workflow sets another preset.

### Two controls: the preset and the observation multiplier

The preset and the observation multiplier σ (`--sigma-prior` under the
[d0 noise base](noise_priors.md)) do different jobs:

| Control | What it sets | Typical use |
| --- | --- | --- |
| `--hdp-preset less` … `max` | How strongly each transition row is pooled towards the global state weights | Coarse to permissive discovery of regimes at a given resolution |
| `--sigma-prior` | Observation resolution: how large a difference must be before it needs its own state | Finer subdivisions of the regimes, or merging them |

The transition posterior is `theta_ij = transAlpha * E[beta_j] + N_ij + kappa * 1(i = j)`.
A row with `N_i` transitions follows its own counts with weight
`N_i / (N_i + transAlpha)`. A large `transAlpha` pulls every row towards the
same global weights, which leaves no room for a state with distinctive
transitions. A small `transAlpha` lets each state keep its own transitions.
For the same reason, `transAlpha` cannot create states that the observation
model does not support. Below about 1 the state count stops rising: 1 and 0.01
gave nearly the same counts, and earlier sweeps down to 1e-4 added none.

Under the `max` preset, lowering σ adds states. In the calibration below, the
median number of states rose from 4 at σ = 10 to 9.5 at σ = 0.01, and it rose
in all 18 recordings. Most extra states split a reference activity rather than
mixing two of them. Homogeneity rose from 0.78 to 0.86 while completeness fell
from 0.83 to 0.62, and ARI fell from 0.73 to 0.60.

**ARI alone would therefore penalise the finer solutions, which can be the
interesting ones.** In CMU MoCap, for example, they can separate movements of
the left and right arms within one activity. The evidence for physically
meaningful sub-states is modest, though, and should be checked case by case:
- **Homogeneity:** splitting a state can never lower it. After a control for
  splitting the sequence into blocks of time, it improved in only 7 of 18
  recordings.
- **Joint angles within each bout of an activity:** the variance explained
  improved in 6 of 9 MoCap trials, by a small median amount.
- **Recurrence:** states that recur across bouts of the same activity were rare.
- **Sensitivity:** an example of repeating punch phases appeared only within a
  narrow range of σ.

When the extra states matter, also judge them by:
- completeness;
- state occupancy;
- whether a state recurs in different bouts;
- the movement or signal it corresponds to;
- whether it survives small changes of σ.

Raising σ merges states, and every recording but one collapsed to one state
at some σ. Regimes that differ strongly can stay separate at any σ, and that
is expected. A synthetic recording with distinct appearances kept 3–5 states
up to σ = 1e8, and the preset made no difference to it.

### The 2026-12 calibration

The presets were recalibrated after the runners switched to the d0 noise
base. Under that base, the earlier `less`, `balanced` and `more` gave a single
state in 17, 11 and 14 of 18 recordings, at the multipliers where `max`
recovered the reference number of states. A `gamma` or `transAlpha` of 100 or
more flattens every transition row.

**Design.** 1,314 offline split/merge fits, nonsticky, with the d0 base:
- **Recordings:** 18 in all: nine CMU MoCap trials of subject 86, six generated
  switching-LDS series and three bundled synthetic workloads.
- **Settings:**
  - `transAlpha` ∈ {100, 30, 10, 3, 1, 0.01} at `gamma=1`;
  - the LDS KL exponents 1.5, 2 and 3 at `transAlpha=0.01`.
- **Observation multipliers:** σ ∈ {0.01, 0.1, …, 1e4}, with larger values for
  the two recordings that had not collapsed by 1e4.

These fits predate a [correction of the HDP score](#the-2026-12-24-score-correction),
which mainly lowers the state counts of `max`.

The table gives the results at σ ∈ {0.1, 1, 10}: 54 fits per preset.

| Preset | Mean states | Single-state fits | Median ARI | Median homogeneity |
| --- | ---: | ---: | ---: | ---: |
| `less` (30) | 3.91 | 6/54 | 0.39 | 0.45 |
| `balanced` (10) | 4.98 | 1/54 | 0.57 | 0.71 |
| `more` (3) | 6.30 | 1/54 | 0.65 | 0.79 |
| `max` (0.01) | 7.07 | 0/54 | 0.65 | 0.79 |

- **The order is reliable.** The four presets never fell out of order in 52 of
  the 54 comparisons, so from `less` to `max` each level keeps at least as
  many states as the one before. `less`, `balanced` and `max` are clearly
  separate.
- **`more` sits close to `max`.** It is strictly above `balanced` in 56% of
  comparisons and strictly below `max` in 41%.
- **`max` keeps its earlier values.** The score correction below can still change its
  results.
- **Nothing tested gave reliably more states than `max` at a fixed σ.**
  `transAlpha=1` matched it. A larger LDS KL exponent added few states and made
  the effect of σ less regular.
- **`transAlpha=100` was rejected** as a `less` level: it gave a single state
  in 24 of 54 fits.
- **Scope.** The calibration covers the nonsticky offline split/merge HMM under
  the d0 base. The sticky values below come from an earlier, smaller pilot.
  The independent-label presets were not recalibrated.
- **Left-to-right fits.** With `transAlpha` between 3 and 30, the default
  `quadrature` solver of the
  [left-to-right topology](transition_topology.md) is much slower. Pass
  `--ordered-hdp-solver row_ratio` for those fits; `max` is unaffected.

### The 2026-12-24 score correction

The HDP bound included the transition row of a cluster that does not exist, and its
stick update used that row as well. Under `max` this added about 7 to 8 nats for every
extra cluster, so the score could exceed the exact log evidence that it bounds from
below. Both terms now use the existing rows only. The other presets were barely affected,
because the size of the error depends on `transAlpha`.

On the six generated switching-LDS series, only `max` changed noticeably:

| σ | `max` before | `max` after |
| ---: | ---: | ---: |
| 0.1 | 3.50 states | 2.83 states |
| 1 | 3.83 | 2.83 |
| 10 | 3.83 | 3.17 |

ARI stayed the same, and `max` is now closer to `more`. Where the data support a state
strongly, nothing changes: five *C. elegans* recordings kept identical labels. The
calibration has not been repeated.

### Sticky variants

A sticky variant keeps the values of its base preset and adds the
self-transition pseudocount `kappa`:
- `balanced_sticky` and `more_sticky` use `kappa=1000`;
- `less_extra_sticky` and `more_extra_sticky` use `kappa=10000`.

In the pilot, `kappa` below about 1000 changed few fits. At 1000 it shortened
the generated recordings' segmentation from 18 to 11 segments, and ARI fell
from 0.75 to 0.40. The value 10000 is ten times that and has not been
calibrated.

Because `transAlpha` is now at most 30, `kappa` outweighs the prior pull
towards the global weights. Its effect depends on how it compares with the
counts `N_ii` of each state.

Stickiness encourages persistence without imposing a minimum dwell time. The
nonzero-kappa top-level surrogate score uses the same stick coefficients as
the optimizer (`K+1-eta1` and `K*kvec(K)+1+gamma-eta0`), correcting the
previous sign and constant discrepancies.

```powershell
python examples/cas_colon_sfa_clustering.py --records 1 --hdp-preset balanced_sticky
```

### Earlier values and reproducing older runs

Until 2026-12 the HMM presets were:

| Preset | `gamma` | `transAlpha` | `startAlpha` | `kappa` |
| --- | ---: | ---: | ---: | ---: |
| `less` | 1000 | 1000 | 1 | 0 |
| `less_extra_sticky` | 1000 | 1000 | 1 | 100 |
| `balanced` | 1000 | 100 | 1 | 0 |
| `balanced_sticky` | 1000 | 100 | 1 | 10 |
| `more` | 10 | 100 | 1 | 0 |
| `more_sticky` | 10 | 100 | 1 | 10 |
| `more_extra_sticky` | 10 | 100 | 1 | 100 |
| `max` | 1 | 0.01 | 1 | 0 |

**Runs that change.** A run with any preset other than `max` and HMM
assignments changes, including under the `given` noise base. That covers the
runners that default to:
- `balanced`: expression, image sequences, flutter, XJTU-SY and synthetic image
  clustering;
- `more`: the record runners (MIT-BIH waveform, PCA and autoencoder, and
  Daphnet) and the Xenopus example.

**Runs that keep their hyperparameters.** Runs with `max`, the UCR runners (independent
labels) and recipes that pin explicit concentrations. The later score correction can
still change HMM runs; it does not affect independent labels.

**Reproducing an older run.** Pin the earlier values in the configuration.
The dataset runners have no flag for explicit concentrations:

```python
HDPConfig(hdp_hyp='balanced', gamma=1000., trans_alpha=100., start_alpha=1., kappa=0.)
```

A saved recipe stores the preset name, so rebuilding it resolves the new
values. A fitted-state snapshot keeps the hyperparameters stored in it.

### What each concentration does

`gamma` controls the global stick concentration, `transAlpha` controls
transition-row concentration around those weights, `startAlpha` affects the
initial-state distribution, and `kappa` favors self transitions. These have
different roles in the [hierarchical Dirichlet process](https://doi.org/10.1198/016214506000000302)
and the [sticky HDP-HMM](https://doi.org/10.1214/10-AOAS395).
Changing one does not imply a monotonic change in this implementation's birth
score. The older preset comparisons in `agents/` used earlier preset values;
their numerical ordering does not characterize the current table.

The HDP concentration `HDPConfig.gamma` is separate from dataset runners'
`--gamma-prior`, which initializes/scales the LDS process covariance `Gamma`.
Likewise, `--sigma-prior` concerns observation covariance `Sigma`; calibrated
representations may interpret the supplied value as a covariance multiplier.
Check the dataset workflow when comparing those scales across representations.

## Independent assignments (`hmm_switch=False`)

Only gamma is active in the independent stick-weight prior and linear ELBO:

| Preset | `gamma` |
| --- | ---: |
| `less` | 0.001 |
| `less_extra_sticky` | 0.001 |
| `balanced` | 0.1 |
| `balanced_sticky` | 0.1 |
| `more` | 1.0 |
| `more_sticky` | 1.0 |
| `more_extra_sticky` | 1.0 |
| `max` | 100.0 |

Larger gamma spreads prior mass over more mixture components. These
values give the names an increasing concentration
ordering; the final cluster count still depends on the observations, priors,
objective and search. They are not calibrated birth probabilities.
`transAlpha`, `startAlpha` and `kappa` keep their bundle values as inactive
fields; neither assignment weights nor the independent-mixture ELBO uses them.
Consequently, `balanced_sticky` and `balanced` behave identically when
`hmm_switch=False`: their gamma is 0.1 and the sticky mass has no effect.
Likewise, `more_sticky` matches `more` with gamma=1.0 when HMM is disabled.
`more_extra_sticky` also resolves gamma=1.0 with inactive stickiness in that mode.
`less_extra_sticky` matches `less` with gamma=0.001 when HMM is disabled.
The independent weight posterior remains
`q(v_k) = Beta(1 + N_k, gamma + sum_{j>k} N_j)`.

Resolution is automatic when the model is built, including for UCR runners
and LDS presets that disable HMM. No extra CLI flag or configuration system
is needed. For example, `HDPConfig(hdp_hyp='max', hmm_switch=False)` uses
gamma=100; fixing A=0 alone with HMM still enabled retains the HMM bundle.
Saved recipes retain the preset name and dependence switch; rebuilding an
older non-HMM recipe now resolves the updated mixture gamma values. Historical
fitted-state snapshots retain the hyperparameters stored in those snapshots.

## A controlled birth experiment

The package's HDP-only diagnostic compares a one-cluster 200-beat baseline
with splits of 198+2 or 180+20. It updates the baseline global stick and
transition parameters twice, then initializes the proposed newborn by the
production temporary-growth path. `startAlpha=0.1`, `kappa=0`. The entries
below are **HDP score of the birth proposal minus HDP score of the baseline**;
a larger number favors birth. GP, LDS, and warp scores are excluded.
This is an HMM transition diagnostic; it does not characterize the independent
mixture preset table above.

| Newborn beats | `transAlpha` | `gamma=0.01` | `gamma=0.1` | `gamma=1` | `gamma=10` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.01 | -20.94 | -17.97 | -12.89 | -20.93 |
| 2 | 1 | -21.27 | -18.30 | -13.29 | -21.54 |
| 2 | 10 | -22.82 | -19.88 | -15.13 | -26.20 |
| 20 | 0.01 | -20.88 | -17.90 | -12.82 | -20.85 |
| 20 | 1 | -24.02 | -21.05 | -15.95 | -22.79 |
| 20 | 10 | -38.86 | -35.91 | -30.95 | -39.21 |

This fixture penalizes all shown births. Moving `gamma` from 0.01 to 1
reduces the penalty, but moving to 10 increases it again. Larger
`transAlpha` penalizes the 20-beat split particularly strongly. The effect
depends on both concentrations and proposed occupancy. A clustering run
also includes the emission, latent, and LDS terms, so these entries cannot
predict the full decision alone.

The [full decade-grid diagnostic](hdp_birth_grid.md) records every
combination from `1e-8` through `1e8` for both concentrations. Extreme
settings exposed optimizer fallbacks and very large score excursions; finite
values there are stress-test results, not recommended prior settings. The
diagnostic characterizes the implemented variational score, not a proof of
its derivation or a data-independent birth probability.
