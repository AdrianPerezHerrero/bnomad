# Per-worm C. elegans benchmark

This benchmark evaluates retrospective segmentation on the five WT_NoStim recordings from
[Kato et al. (2015)](https://doi.org/10.1016/j.cell.2015.09.034). It uses the installed
package with the YAML extra. Run from the repository root with this checkout installed.
The [OSF dataset](https://osf.io/2395t/) stays outside Git and the installed package.

## Prepare the recordings

From the repository root run

```sh
python -m pip install -e ".[celegans,test]"
python -m hdpgpc.datasets.celegans
python -m pytest tests/test_celegans_benchmark.py
```

The preparation command downloads the 54 MiB WT_NoStim.mat, checks its SHA-256,
and writes five compressed recordings (about 15 MiB total) under
`.bnomad/celegans/data`. To use an existing source file offline, run
`python -m hdpgpc.datasets.celegans --source /path/to/WT_NoStim.mat`.
Use the same working directory or pass the same `--data` directory to preparation
and the experiment commands. Tests never download files. The real recording
check runs when the default cache exists. The other tests use synthetic inputs.

## Input

Use the prepared files or point `--data` at a directory containing
`worm1.npz` through `worm5.npz`. Only the requested recordings are needed for each run.
Each file contains the following arrays.

| Key | Contents |
|---|---|
| `x` | Frames × neurons, bleach-corrected ΔF/F, z-scored per neuron over the recording |
| `identified` | Boolean mask of identified neurons for this worm |
| `labels` | One lowercase state per frame from `dt fwd rev1 rev2 revsus slow vt nostate` |
| `seconds`, `fps` | Increasing frame timestamps in seconds and scalar frame rate |

## Run

### Joint Koopman prior grid

To select one Koopman configuration for the rest of the domain, use the separate
prior grid. It crosses all eight [HDP presets](hdp_presets.md) with
`--sigma-prior` values 0.1, 1 and 3 and `--gamma-prior` values 0.01, 0.1 and 1.
These are D0 multipliers on observation and process noise. The HDP's own gamma stays
at 1. The grid keeps 10 latent dimensions, seed 42 and `cluster-clock-jump`.

```sh
# 72 candidates × 2 development recordings, with completed fits reused.
python -m hdpgpc.experiments.celegans.prior_grid tune --jobs 4

# Only the locked winner is applied to worms 3, 4 and 5.
python -m hdpgpc.experiments.celegans.prior_grid evaluate --jobs 3
```

The default output is `.bnomad/celegans/runs/prior_grid`. Each fit uses one
CPU thread. This is a full-record sweep and can take several hours with four workers.
`tuning.csv` contains per-worm scores. `ranking.csv` sorts candidates by mean ARI
on worms 1 and 2, breaking ties in grid order. The original configuration is candidate 0.
`selection.json` locks the winner before evaluation, and `evaluation.csv` contains
the results for the three remaining recordings. To fit the two controls as well,
pass `--grid .bnomad/celegans/runs/prior_grid/winner_grid.json` to the
`python -m hdpgpc.experiments.celegans.run fit` command below with the desired worms. Use a separate output directory
for the three-arm benchmark.

#### Results on the five WT_NoStim recordings

The 72-setting search selected `--sigma-prior 0.1 --gamma-prior 0.01 --hdp-preset more_sticky`
on worms 1 and 2. All 144 development fits converged, including six reused from
the pilot. Only this setting was applied to the other three worms in this search.

| Joint Koopman configuration | ARI, worms 1–2 | ARI, worms 3–5 | Boundary F1 at 1 s, worms 1–2 | Boundary F1 at 1 s, worms 3–5 |
|---|---:|---:|---:|---:|
| Pilot, σ=1, γ=0.1, `max` | 0.2770 | 0.3127 | 0.1901 | 0.2044 |
| Selected, σ=0.1, γ=0.01, `more_sticky` | 0.3120 | 0.2664 | 0.2102 | 0.1990 |

ARI improved on both development worms. Most of the evaluation decline came
from worm 4, where ARI fell from 0.2977 to 0.1630. The setting remains locked
for this experiment. The historical comparison had already used all five worms,
so these one-seed results are exploratory.

### Three-emission pilot

```sh
# Optional. Cache one recording at a time.
python -m hdpgpc.experiments.celegans.run fit --worms 1 --jobs 4
python -m hdpgpc.experiments.celegans.run fit --worms 2 --jobs 4

# Fit any missing combinations, score the two development recordings and lock one setting.
python -m hdpgpc.experiments.celegans.run tune --worms 1 2 --jobs 4

# Fit each remaining recording separately with the locked setting and all three emissions.
python -m hdpgpc.experiments.celegans.run evaluate --jobs 3

# Secondary comparison with equally tuned controls.
python -m hdpgpc.experiments.celegans.run evaluate --independent --jobs 3
```

By default, the pilot runs **24 full fits** at seed 42. A fit can take several minutes
on one CPU core. Use `--jobs` to control process count. The default is one.
Keep the same `--output` across stages. The default is `.bnomad/celegans/runs/pilot`.
Completed fits are reused by data, code and setting hashes. Each stage writes per-fit
and summary CSVs. The tuning stage writes `selection.json`. Evaluation rejects overlap
with the tuning worms or a new grid. It allows a subset such as `--worms 3`.
Use a fresh output directory for a different tuning design. For multiple restarts
pass `--seeds 0 1 2` at tuning time. Evaluation inherits the seeds unless specified.
Full-record SVD initialization and much of the search are deterministic. Verify that
seeds change the fitted partitions before interpreting their variation.

The default grid starts at 10 dimensions, D0 observation multiplier 1 and process
multiplier 0.1. The other three candidates change one value each, to 6 dimensions,
process multiplier 1 or observation multiplier 3. All use the `max` HDP preset,
affine dynamics and `cluster-clock-jump` with independent starts for contiguous bouts.
To run a custom design, pass `--grid path/to/grid.json` to `fit` and `tune`. Omitted
fields use the first candidate's defaults. An example grid is

```json
[{}, {"components": 6, "sigma": 3.0}, {"gamma": 1.0, "preset": "balanced"}]
```

| Arm | What changes |
|---|---|
| `joint` | Learns the shared affine Koopman projection inside bnomad inference |
| `frozen` | Holds the initial whitened projection fixed. Shared intercept, noise, posterior uncertainty and dynamics still update |
| `ae` | Trains the package's tied linear AE on reconstruction for 450 epochs and fixes its affine map. Shared diagonal noise still updates |

The first two arms isolate projection learning. The AE also changes coordinates,
initial covariance and observation posterior. All arms fit every frame without labels.
Tuning **uses labels** to select the highest adjusted Rand index (ARI) for each arm, averaged
over seeds within each worm and then equally across worms. The earlier grid row breaks ties.
Default evaluation tests all arms at the chosen joint configuration to isolate the effect
of learning the projection. The optional independent evaluation uses each arm's own winner.

## Read the scores

* ARI and adjusted mutual information (AMI) compare the raw partitions. `matched` is the
  fraction correct under optimal one-to-one assignment, equal to one minus matched Hamming loss.
* `switches` and boundary F1 use adjacent annotated frames and one-to-one event matching
  at 0.5, 1 and 2 seconds. Matches cannot cross an ambiguous interval.
* `turn_recall` assigns each state its most frequent coarse class (forward, reverse, turn)
  on the scored record and measures coverage of DT and VT. This mapping uses the same labels
  for assignment and scoring. It is descriptive.
* `probe` is balanced accuracy of a class-balanced ridge classifier on the deterministic codes.
  Five chronological blocks are held out in turn with a five-second training buffer.
  Only the classifier is held out. The representation has seen the entire unlabeled sequence.
  Reconstruction R² is in-sample too.
