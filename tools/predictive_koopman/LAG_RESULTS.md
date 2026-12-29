# What helps the segmentation?

The strongest result on C. elegans is the diversity of the split proposals.
Keep the affine Koopman observation, the shared clock, signal-dependent
recurrent persistence and combined search as the baseline. Twelve proposals
per pass worked well for recovering behavior classes. With 24, boundary F1
and transfer of behavior names improved, and ARI dropped slightly.

On MoCap6, evaluate the clock separately. The cluster clock with a lagged
split produced the best mean ARI among the matched clock comparisons.
The same clock missed most worm transitions.

## What was measured

The [protocol and commands](LAG_SEARCH.md) describe five Kato worms and
six CMU MoCap6 records. The step study includes 1,295 fits. The two
studies share 91 fits with identical predictions and matching selection
scores. Deduplication leaves 1,431 fits in the combined audit, with ten
additional 60-second references reported separately. The figures below average a full recording
and two refits with the first or last tenth removed, then weight each
record equally, except where explicitly labeled full recordings.
These are overlapping views of five and six independent recording units.
The study is exploratory and the behavioral evaluations are retrospective.

ARI evaluates the partition. F1 matches switches one-to-one within one second
inside contiguous annotated intervals. The seven-class naming score maps
each inferred state to its majority behavior on four chronological folds
and tests on the fifth with a five-second exclusion buffer. The reported
score is mean recall across behaviors. The partition itself sees the whole
record, so this measures transfer of names within a recording.

### C. elegans, shared clock and screened affine proposals

| Search | Budget | ARI | F1 | Seven-class naming | Switches |
|---|---:|---:|---:|---:|---:|
| Dynamics | 2 | .183 | .231 | .239 | 52.9 |
| Dynamics | 12 | .242 | .254 | .261 | 57.7 |
| Dynamics | 24 | .257 | .243 | .271 | 55.7 |
| Combined | 2 | .350 | .274 | .343 | 96.5 |
| Combined | 12 | .405 | .341 | .413 | 109.4 |
| Combined | 24 | .390 | .375 | .455 | 122.3 |

The reference has 107.3 switches on average. At 12, combined increased
ARI on 14 of 15 views and on all five worm averages. It increased F1
on four worm averages. Homogeneity rose from .311 to .573 and
completeness from .303 to .466. The model's own selection score increased
in all 15 comparisons under the same observation and priors. Raising the
outer iteration cap from 20 to 100 at budget two left mean ARI at .350.

Combined accepted 93 out of 135 splits from the score-guided or noise-aware
families. The first accepted split depended strongly on scoring effort. With
two screening rounds, noise-aware proposals won 14 of 15 first splits. With
standard scoring, dynamics proposals won 11 of 15 first splits and the other
families still provided 109 of 139 accepted splits. The benefit extends
beyond initialization.

The independent six-proposal comparison on the five full worms gave
.361 ARI with combined and .160 with dynamics. Starting with dynamics
and adding the other families after stalling gave .293. The prototype
adding short windows, recurrent proposals, deeper search and staged
selection obtained .335 ARI and .375 F1 versus combined's .331 F1.
At 12 in the screened study it obtained .328 ARI and .288 F1. The
prototype changed several mechanisms together.

### Order and budget

Reversing the selected batches reproduced the complete proposal traces
in reverse within each iteration, including scores and rejections, on all
ten full-worm affine comparisons across 162 iterations. The winner must
beat the incumbent, and each eligible proposal is scored against the same
starting fit. Near ties could still matter.

Changing the starting family affects quota allocation and deduplication
before the batch is scored. At two proposals, either priority shift
changed all five full-worm partitions. At twelve, starting with dynamics
left every partition unchanged. Starting with noise changed worm 4,
costing .159 ARI and gaining .049 F1 there. Use the ordinary rotation
at twelve. At two, dynamics-first merits testing when runtime is tight.

| First family in combined search | ARI at 2 | F1 at 2 | ARI at 12 | F1 at 12 |
|---|---:|---:|---:|---:|
| Score-guided (default) | .350 | .274 | .405 | .341 |
| Dynamics | .368 | .332 | .405 | .342 |
| Noise-aware | .324 | .256 | .392 | .332 |

These are paired means across the three views per worm. Dynamics-first
still uses the other two families. Dynamics-only at two reached .183 ARI.

### Background separation

The label-free stability rule selected 65 seconds for worms and 1.5 seconds
for MoCap. The former tied 70 seconds to numerical precision with worst
overlap .994. The latter was weakly determined, with .493 versus .490 at
3.5 seconds. The criterion measures subspace stability. A stable direction
can also be informative about behavior.

On the two full calibration worms, splitting at 65 seconds reached .470
ARI versus .323 for affine. The remaining three gave .320 versus .408.
On the full MoCap recordings outside calibration, the split gave .731
ARI and .619 F1 versus .740 and .522 for affine. The projection control
uses the same whitening rank and lag while retaining the slow directions.

| Shared clock, 12 screened proposals | Worm ARI | Worm F1 | MoCap ARI | MoCap F1 |
|---|---:|---:|---:|---:|
| Affine | .405 | .341 | .648 | .518 |
| Projection control | .373 | .356 | .678 | .572 |
| Selected lag | .362 | .335 | .668 | .542 |
| Selected lag with background gate | .366 | .320 | .671 | .541 |

Across all three views, the projection control outperformed the split
on both metrics in both domains. The extra background slopes raised ARI
by less than .004 in each domain. They reduced worm boundary F1 by .016.
The split without the extra slopes did have one advantage on worms.
Seven-class naming rose from .413 for affine to .434. Of the 15 worm
fits per arm, the full coupled check passed for 15 affine, 13 control,
15 lagged and 14 background-gated fits.

In the original 60-second comparison with standard scoring and two proposals,
the five full worms averaged .362 ARI and .356 F1. Including the background
in the gate gave .329 and .349. The earlier unconditioned split's ARI
was .378 after dropping the last tenth, and .279 after dropping the first
tenth. Affine scored .372 and .343 respectively. Nine completed seed
repeats reproduced both codes and labels exactly. These deterministic
repeats add no independent evidence of generalization.

At 12 screened proposals on the five full worms, the same fixed
60-second lag gave .376 ARI and .345 F1 without the background gate,
and .349 and .338 with it. Three of five fits with signal-only gates and
all five background-gated fits passed the initial coupled check.
The one-step split reached only .004 ARI on the first two full worms
and predicted 2.5 changes against 119.5 annotated. The long lag recovered
much of the lost signal compared with this one-step split.

### MoCap6 and the clock

| Clock and scoring | Observation | Search | Budget | ARI | F1 |
|---|---|---|---:|---:|---:|
| Shared, screened | Affine | Combined | 12 | .648 | .518 |
| Shared, screened | Affine | Dynamics | 12 | .660 | .612 |
| Shared, screened | Affine | Dynamics | 2 | .727 | .688 |
| Shared, standard | Affine | Combined | 12 | .590 | .445 |
| Shared, standard | Lagged split | Combined | 12 | .635 | .452 |
| Cluster, standard | Affine | Combined | 12 | .682 | .659 |
| Cluster, standard | Projection control | Combined | 12 | .700 | .746 |
| Cluster, standard | Lagged split | Combined | 12 | .736 | .720 |

With the cluster clock, the lagged split and its control both predicted
6.7 switches against 5.0 annotated on average. On worms the same affine
cluster clock predicted only 6.0 against 107.3 and reached .066 ARI.
Both clocks use recurrent persistence. These contrasts do not measure
the effect of removing recurrence.

### Convergence and numerical checks

The standard 60-second comparisons had five settled gate solves out of
ten before continuation. All ten reached the coupled tolerances afterward.
The five signal-only partitions exactly matched their earlier labels.
One of ten hit the separate outer iteration cap. The extra updates solve
the retained partition and do not reopen structural search.

In the step study 68 of 69 standard shared-clock fits and 896 of 925
screened shared-clock fits passed the full coupled check. Of the 30
exceptions, 29 retained a disagreement with a proposed hard assignment.
One cropped worm 5 fit with sigma .01 exhausted the factor budget.
All fits are included in the means. Screening limits both gate rounds and
assignment refits during search. It changes the trajectory of the optimizer.
With standard scoring, combined affine at 12 gave .376 ARI and .330 F1
on worms, with 14 of 15 coupled fits passing.

Two shared-clock cases in the combined audit exhausted the original
450 extra rounds. Both were on worm 5. Continuing the same inference
at the same tolerance settled the full 60-second fit at 479 rounds and
the cropped 65-second fit with sigma .01 at 831 rounds on its final
partition. No labels changed. The package now allows 900 extra rounds
per retained factor solve, with early stopping. The original audit flags
remain intact. With the two retries, all 1,130 shared-clock fits in the
combined audit settled their continuous factors. There were 1,095 fully
coupled solutions. The remaining 35 had a nonzero hard assignment
residual. No label change was forced to satisfy the stopping check.

### Synthetic checks

In the five-seed split-search study with a typical dwell of 40 frames,
combined and dynamics reached .588 and .587 ARI when the operators changed.
When the regime equilibria changed, the same searches reached .968 and
.354. This suggests testing which worm behaviors change the level of
activity and which change the operator. It does not identify a biological
mechanism.

The separate synthetic drift experiment used samples as the unit of lag.
Of 30, 60 and 120 samples, only 30 gave a stable nonempty slow space on
both calibration sequences (seeds 80 and 81, neighbors five samples away).
On eight fresh slow-drift sequences (seeds 90 through 97), the corresponding
ARIs were .823, .420 and .123. At 30 samples the drift reconstruction
had mean R² .894. With clean observations, white nuisance or a slow
switching driver, no candidate had positive worst-case overlap. This
supports abstaining when no reproducible slow space is present.
