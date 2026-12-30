# Whole-run and cut search for population BNomad

This optional search uses the [population model](population.md) on the current
branch. It keeps first-order shared-clock affine Koopman dynamics. The default
`PopulationConfig()` leaves the search off. It requires hard assignments.
The recurrent gate is fitted in every arm of the examples, including the
ones that use a global switch price to screen cuts.

## MoCap6 comparison

Run from the checkout root. The six records share one dictionary. There are
two participants, each with three recordings. The three orders measure
sensitivity to record order on **the same six recordings**. The first
character of an order chooses the first record in zero-based metadata order.

```bash
export PYTHONPATH="$PWD/hdpgpc"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MOCAP_DIR="$HOME/miniconda3/envs/myenv/lib/python3.10/site-packages/bnpy/datasets/mocap6"
.venv/bin/python -m hdpgpc.experiments.population_ablation \
  --mocap-dir "$MOCAP_DIR" --orders 012345 345012 524130 \
  --dynamics-modes none full --components 5 \
  --center-records --baseline-scale 0 --pooled-rows \
  --hdp-preset more --noise-base d0 --sigma-prior 1 --gamma-prior 1 \
  --persistence-gate recurrent --gate-screen-rounds 2 \
  --candidate-search combined --iterations 20 --exploration-steps 12 \
  --warmup-steps 10 --split-merge-refine-steps 1 \
  --run-trials 2 --cut-min 5 --cut-points 16 \
  --arms refine runs cuts cut_regroup gate_cuts gate_cut_regroup runs_cuts gate_runs_cuts \
  --during runs runs_cuts gate_runs_cuts --workers 3 --plots \
  --output-dir benchmarks/population_native/mocap-run-cuts
```

This comparison uses per-record centering, a common channel scale and pooled
redraw rows to follow the original motion experiment. `none` pools dynamics
and `full` learns subject-specific differences in the operator and intercept.
For learned sensor offsets, omit `--center-records` and set
`--baseline-scope record --baseline-scale 1`. Omit `--pooled-rows` to fit
patient-specific redraw rows. Use a fresh output directory for each study.

For a faster initial check use `--orders 012345 --dynamics-modes full` and
omit the three `--during` arms. The full command fits a baseline and three
independent training variants per case. The eight final-stage variants each
reuse the case's fitted baseline. Every case writes its outputs as it finishes.
Workers run different cases. The root index and CSV summaries appear when
the full command finishes.

### Inspect the motion

Open `benchmarks/population_native/mocap-run-cuts/index.html` in a browser.
Select a case and a pair of fits. Each case also has a standalone
`inspect.html` that works offline. Compare `runs` with `runs_cuts` at the
end of fitting, and `each_runs` with `each_runs_cuts` during training.
Use the gate-prefixed counterpart to isolate the cut screen.

- **More segments only** ranks contiguous annotated exercise bouts by the
  increase in the number of segments inside the bout. A segment intersecting
  the start counts once. Boundaries coinciding with the start or end of the
  annotation add nothing. Uncheck the filter to see coarsening and ties.
- **Whole recording** puts the selected activity in context. The closer view
  includes ten frames of context on each side when available. Sensor traces
  are standardized within each record. Motion is the Euclidean length of the
  frame-to-frame change across standardized sensors. It is a display quantity.
- Each fit retains its own state IDs. Colors align the comparison to the
  reference by one-to-one maximum frame overlap across **all** records.
  Compare recurring colors and IDs *within* a fit. Look for visits that
  recur at similar sensor reversals over multiple repetitions. Check for
  boundaries confined to the edges of the annotation and very short states
  before interpreting extra subdivisions as movement phases.
- `exercises.csv` includes the internal segment count per fit, recording
  and activity bout. Frame indices start at zero within each record. Stops
  are exclusive. The sampling rate is 10 Hz.
- Per-arm `fit.npz` holds the labels, reference, starts and fitted parameters.
  In `report.json`, `run_history` distinguishes the proposed and refitted
  boundary changes, accepted moves and unchanged-label refits. Its frame
  indices refer to the **concatenated** data. Subtract the corresponding
  record start to recover the local indices. Check `accepted` before using
  the trial's changes.

## Search controls

Use the same settings for one fit with `hdpgpc.experiments.population` or
pass a `PopulationConfig` to `fit_population`. For example,

```python
from hdpgpc.population import PopulationConfig

options = PopulationConfig(run_search="runs_cuts", run_schedule="final",
                           run_screen="gate", run_trials=2, cut_min=5, cut_points=16)
# Use an existing shared-clock Koopman model configured with a recurrent gate.
model.fit_population(records, patient_ids=patients, population=options)
history = model.population_["run_history"]
```

| Comparison arm | Single-fit `run_search` | Proposal |
|---|---|---|
| baseline | off | Ordinary population fit, including configured patient matching |
| refine | refine | Start each extra refit from the existing assignments |
| runs | runs | Reassign whole runs, including births and whole-state merges |
| cuts | cuts | Change windows within runs, with no explicit regrouping |
| cut_regroup | cut_regroup | Cut first, then regroup the resulting runs in one proposal |
| runs_cuts | runs_cuts | Spend the first slot on whole runs. Use subsequent slots for cuts plus regrouping, with cut-only fallbacks if rejected. |

The prefix `gate_` selects `run_screen="gate"` in the comparison. The
corresponding unprefixed arms use `run_screen="global"`. The prefix
`each_` marks a separate fit requested with `--during`. On the single-fit
runner use `--run-schedule each` to enable that schedule.

**Final-stage control.** The baseline completes its normal stopping procedure
and recurrent polish. Each arm starts from that same state with its own local
proposal generator. Each spends `run_trials` candidate slots. A slot without
a structural candidate refits the current labels. All trials use the same
native staging, at least two local refinement steps as a budget and the
normal final coupled solve before acceptance. Actual work varies with
convergence. A trial can start from identical labels and end with different
labels after native inference. Only improvements of the full score are kept.
The original stopping reason is retained in `convergence`. See
`convergence.final_search` for the extra phase and `convergence.gate` for
the resulting gate and assignment checks.

**During training.** Search runs after ordinary structural selection and
patient matching, once personal dynamics are active or immediately if pooled.
The budget applies at each pass. Empty proposal sets can stop early. The
gate screening budget applies during training. Full coupled polishing runs
on the final winner. These arms measure interactions with training order
and cost more than one final refit stage.

**Candidate construction.** The implementation adapts the local
`shared_states/code/cut` proposal geometry to model-owned recording layouts.
A run ends at any label change or recording break. The search uses prefix
sums of the smoothed transition moments, including lag covariance. Record
starts carry zero dynamics mass. Integrating out patient deviations by
Schur complements gives a batched affine evidence for transfers. Whole-run
regrouping alternates single-run reassignments and beneficial whole-state
merges. A cut moves a strict subwindow to another existing state or a fresh
one, subject to the model's state limit. The coarse grid is refined at frame
resolution around its winning window and target. The minimum applies to
the moved window. A remaining fragment may be shorter. A single cut can
shift an edge or add one or two edges. Whole-run moves, regrouping and the
joint refit can remove them.

**Screening.** The global screen subtracts a price per additional switch,
`log((N-S+1)/(S+1)) + log(max(K-1,1))`, with N within-record transitions,
S switches and K current states. The gate screen replaces that term with
the difference of the frozen variational chain scores. It includes incoming,
internal and outgoing transitions, self-redraws, patient rows when present,
and the initial potential at a recording start. A new state lacks a fitted
row and gate. The screen approximates entry with residual redraw mass and
departure with the empirical switch rate and mean stick weights. Regrouping
uses dynamics evidence in both arms. The native refit reestimates the full
model. Both screens are heuristics.

**Rejections.** Duplicate partitions are identified up to label permutation
only within one fixed posterior. A new accepted refit discards the generator
and all of its rejections, even if the labels stayed the same. Window evidence
uses per-state versions inside the screen. The cache and rejection policy
are tested in `tests/test_population_runs.py`.

## Synthetic reproduction

Use the environment variables from the MoCap example. All scenarios have
six records of 200 frames and four true regimes. The eight seeds provide
paired cases of common dynamics, personal intercepts, personal intercepts
and tempos, and additionally personal switching. Reference labels are
used only for evaluation and visualization.

```bash
.venv/bin/python -m hdpgpc.experiments.population_ablation \
  --scenarios same offset dynamics all --seeds 10 11 12 13 14 15 16 17 \
  --components 3 --local-dynamics full --pooled-rows --baseline-scale 0 \
  --hdp-preset more --noise-base d0 --sigma-prior 1 --gamma-prior 1 \
  --persistence-gate recurrent --gate-screen-rounds 2 \
  --candidate-search combined --iterations 20 --exploration-steps 6 --warmup-steps 7 \
  --run-trials 2 --workers 4 --plots --output-dir benchmarks/population_native/synthetic-search
```

Frame error uses one global Hungarian assignment. Joint ARI measures
population-wide labels. Record ARI averages within-record ARIs. Boundary
precision, recall and F1 use one-to-one matching separately per recording
with a tolerance of two synthetic frames or ten MoCap frames. No join is
scored. `comparison.csv` contains one row per case and arm. `means.csv`
averages over the selected cases. Final-stage times exclude the shared
baseline fit.

### Results on this branch

The 30 December run used the synthetic settings above in two batches, one
for the six individual arms and one for the two sequential arms. I checked
the baseline labels, truth and latent paths for exact equality between batches
in every case. The controls and search arms each used two final trial slots.
All 32 ordinary searches met the stable-assignment outer stopping rule.
The scenarios and seeds were previously used in prototype development.
Treat the table as a paired comparison on known examples.

| Search | Global frame error ↓ | Joint ARI ↑ | Record ARI ↑ | Boundary F1 ↑ | Coupled checks passed |
|---|---:|---:|---:|---:|---:|
| Ordinary fit | 6.57% | .863 | .897 | .892 | 26/32 |
| Extra refinement | 6.55% | .864 | .897 | .893 | 27/32 |
| Runs | 4.29% | .901 | .929 | .908 | 29/32 |
| Cuts | 4.95% | .898 | .929 | .911 | 28/32 |
| Gate-screened cuts | 4.98% | .896 | .926 | .906 | 29/32 |
| Cut and regroup | 3.88% | .913 | .942 | .915 | 29/32 |
| Gate-screened cut and regroup | 3.86% | .912 | .939 | .911 | 29/32 |
| Runs then cut and regroup | **3.12%** | **.925** | **.946** | **.919** | 29/32 |
| Runs then gate-screened cut and regroup | 3.18% | .923 | .945 | .916 | 29/32 |

The sequential global screen improved error over runs alone on 14 cases
and tied on 18. Nine improvements exceeded half a percentage point. On
the full-variation scenario with seed 12, error increased from 10.08% to
14.92% when cutting and regrouping directly. A whole-run move first brought
it to 2.08%, followed by 1.92% after the cut stage. On seed 16 of the same
scenario, whole runs left the 20.58% error unchanged and the cut stage
brought it down to 12.83%. There is still a substantial recovery failure.
The sequential search found four regimes on 28 cases, compared with 29
for the original fit.

The failed coupled checks all ended with `no_score_gain`. A further hard
assignment update changed labels but a refit failed the objective check.
For the 26 cases passing the coupled check in **every** arm, errors were
5.52% with extra refinement, 4.27% with whole runs and 3.09% with the
sequential global screen. The improvement persists on this subset.

A timing pilot used `--seeds 12 16 --scenarios same all --arms runs_cuts
gate_runs_cuts --during runs runs_cuts gate_runs_cuts`. Across those four
cases, sequential global search averaged 5.40% error after fitting and
5.38% when interleaved. The latter requires a separate training run.
These selected cases are too few to establish a timing preference.
