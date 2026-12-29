# Lag, recurrence and proposal order

See the [paired results and conclusions](LAG_RESULTS.md).

The study uses all frames of each selected record, five signal coordinates,
the shared clock, recurrent persistence, hard assignments, the `more` HDP
preset, D0 noise, both priors at 1, an intercept, five LDS degrees, seed 0,
one requested refit and at most 20 outer iterations. The first two records
per domain are for calibration and exploration. Use the other records for
follow-up with the same settings. This is retrospective segmentation.

## What changes in each comparison

* **affine** uses the learned affine Koopman observation.
* **original** uses the one-step split. **lag** reserves the directions
  with lagged correlation above 0.5 for background. The lagged calibration
  uses a rank cap of 10. **control** uses the same lag and rank and sets
  the threshold to 1, so that no directions are removed. Compare lag to
  control to isolate separation. The affine and one-step arms use the
  ordinary rank cap of 64, bounded by the available data.
* **fixed** uses the pre-existing 60 second worm lag. The **-gate** suffix
  adds up to three background coordinates to recurrent persistence, with
  slope prior SD 0.5. Both members of each pair have signal recurrence.
* **reverse** scores the same deduplicated batch backwards. **noise_first**
  and **dynamics_first** rotate the first family served by combined search
  before quota allocation and deduplication. The default starts with
  score-guided proposals. Rotation continues across iterations. Changing
  priority can change the set of candidates, especially at small budgets.
  The budget is an upper bound per iteration, including merges.
* **screen 0** uses standard scoring. **screen 2** evaluates each search
  partition with up to two gate rounds and only the requested assignment
  refits. It is an accelerated experiment. Either way the final solver
  checks the retained fit using the same residual thresholds. Treat the
  screening budget as a separate experimental factor.

## Label-free lag choice

For each trial lag, form an orthonormal basis Q of the slow time series
on each calibration record. Compare neighboring bases Q and R by the
squared Frobenius norm of Q-transpose times R, divided by the larger
dimension. Empty subspaces receive zero. Signs and rotations leave the
score unchanged. A change in the number of directions reduces the score.
Choose the interior lag with the largest minimum similarity to both
neighbors on both records. Break ties in favor of the shorter lag.

The worm grid spans 30 to 90 seconds in steps of five seconds. The MoCap
grid spans 1 to 6 seconds in steps of half a second. Round each duration
to samples using the median time step of the record. These grids and the
correlation threshold are design choices. Stability across nearby lags
alone cannot establish that the slow axes are irrelevant to behavior.

## Reproduce the paired pilot

Run from the repository root with the package dependencies installed.
Set MOCAP to the directory containing dataset.npz and metadata_per_seq.csv.
The default worm location is .bnomad/celegans/data.

```bash
export PYTHONPATH="$PWD/hdpgpc" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MOCAP="${MOCAP:-.bnomad/mocap6}"
runner=tools/predictive_koopman/lag_search.py
opts=(--mocap-dir "$MOCAP" --workers 4 --steps 2 12 --screen 2)
python "$runner" "${opts[@]}" --variants affine control lag lag-gate original original-gate
python "$runner" "${opts[@]}" --variants affine lag lag-gate --search dynamics
python "$runner" "${opts[@]}" --records worm1 worm2 --variants affine \
    --orders reverse noise_first dynamics_first
python "$runner" "${opts[@]}" --records worm1 worm2 --variants fixed fixed-gate
python tools/predictive_koopman/lag_report.py --mocap-dir "$MOCAP"
```

Omit `--screen 2` to run the same grid with standard scoring. For all
five worms at the historical lag with standard scoring, use this command
in a fresh results directory if the reference fits already exist.

```bash
python "$runner" --records worm1 worm2 worm3 worm4 worm5 --variants fixed fixed-gate \
    --steps 2 12 --workers 4 --out benchmarks/lag-confirmation/study
python tools/predictive_koopman/lag_report.py --root benchmarks/lag-confirmation
```

## Audit

The runner caches completed jobs with matching settings. Use a fresh
output root after changing code or input data. The default root is
`benchmarks/lag-search`. The two stability tables live in `study`.
The audit rescoring checks ARI and one-to-one boundary F1 on annotated
intervals. Each record gets equal weight. The optional `--peer` folder
supports the original seed, crop and six-proposal experiment layouts.

* `audit/fits.csv` contains per-record scores and separate diagnostics for
  structural search and coupled inference. Keep capped fits visible.
* `audit/contrasts.csv` pairs only completed records at matching settings.
  Deltas are row minus comparator. Partition ARI compares both predictions
  on every frame, including unlabeled frames. It ignores permutations of
  cluster IDs. The identical-label flag requires exact equality.
* `audit/means.csv` includes the number of records contributing to each
  mean. `audit/cohorts.csv` separates calibration from remaining records.
  Compare matching records when a run is incomplete.
* `proposals.json` in each fit directory contains the selected batches and
  scores. The audit checks the retained winner before replaying each batch
  in reverse with the original improvement tolerance. This tests the score
  comparison only. The reverse refits also test evaluation order.

## Reconcile the larger ablation

Use the following commands for the recordings outside the first two, the
proposal order tests and the two cropped versions of each recording. The
study runner skips previously completed jobs. Crops remove the first or
last tenth of the samples after the standard record loader, retaining its
time base and normalization. Lag selection uses the full calibration
recordings in all versions.

```bash
worms=(worm1 worm2 worm3 worm4 worm5)
records=("${worms[@]}" 13_29 13_30 13_31 14_06 14_14 14_20)
python "$runner" "${opts[@]}" --records "${records[@]}" --variants affine control lag lag-gate
python "$runner" "${opts[@]}" --records "${worms[@]}" --variants fixed fixed-gate
python "$runner" "${opts[@]}" --records "${worms[@]}" --variants affine --orders reverse dynamics_first noise_first
more=(--workers 4 --screen 2 --steps 12 --mocap-dir "$MOCAP")
python "$runner" "${more[@]}" --records "${records[@]}" --variants affine --search dynamics
python "$runner" "${more[@]}" --records "${records[@]}" --variants lag-gate --versions no-start no-end
python "$runner" "${more[@]}" --records "${worms[@]}" --variants affine --versions no-start no-end --orders dynamics_first noise_first
python tools/predictive_koopman/lag_report.py --mocap-dir "$MOCAP"
python tools/predictive_koopman/lag_robustness.py --mocap-dir "$MOCAP"
```

`lag_robustness.py` reads the existing `benchmarks/step_ablation` tree if
available. It verifies label scores against the experiment and the supplied
CSV, checks duplicate predictions and objectives, and keeps one copy. It
writes `robust_fits.csv`, `robust_records.csv`, `robust_means.csv` and
`robust_contrasts.csv` under the audit folder. The last three use only
complete triplets. The separate standard 60-second reference runs appear
in `fits.csv`. The external step ablation and the raw records remain local
artifacts. To regenerate the key triplets without that tree, run the
following additional fits and repeat the robustness report.

```bash
python "$runner" "${opts[@]}" --records "${records[@]}" --versions no-start no-end --variants affine control lag
python "$runner" "${more[@]}" --records "${records[@]}" --versions no-start no-end --variants affine --search dynamics
python "$runner" "${opts[@]}" --records "${worms[@]}" --versions no-start no-end --variants affine --orders dynamics_first noise_first
python tools/predictive_koopman/lag_robustness.py --mocap-dir "$MOCAP"
```
