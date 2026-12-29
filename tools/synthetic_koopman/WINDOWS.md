# One moving window per sample

A sample contains the raw measurements of consecutive frames in chronological order. With 24 channels and a trailing width of five, the observation at time `t` is the concatenation of the 24 channels at each time from `t-4` through `t`. It has 120 entries. The fitted state remains three-dimensional by default. Delays can expose phase and direction that are ambiguous in an isolated frame. A window spanning a change can also mix distinct dynamics.

## Compare emissions

Run from the root of the merged checkout with its Python environment. This launches 96 paired fits on the linear and twisted data. The command can reuse completed fits. Change `--workers` to fit the machine.

```bash
.venv/bin/python tools/synthetic_koopman/run_windows.py \
  --cases linear twist --windows 1 5 11 --alignment trailing --stride 1 \
  --arms affine linear-code adaptive deep --gates recurrent --hard \
  --seeds 20 21 22 23 --frames 600 --components 3 \
  --hdp-preset max --sigma-prior 0.1 --gamma-prior 0.1 \
  --iterations 20 --exploration-steps 2 --workers 8 \
  --output-dir benchmarks/windowed-synthetic/paired
```

The `affine` arm uses native Koopman. Compare `adaptive` with `linear-code` to isolate the Beta–Bernoulli dictionary, and compare `deep` with `frozen` to isolate joint MLP updates after pretraining. The adaptive arm has 16 candidate features, mass 2 and slab SD 0.3. Its encoder still uses the shared feature mask. Direct case runs use the shared clock, dynamics proposals and a learned intercept. To evaluate centered windows with the same seeds, change `--alignment trailing` to `--alignment centered`. Centered windows require odd widths and contain future observations relative to the anchor.

## Compare recurrence and temperature

This smaller design makes 24 soft fits. In the matched `yoked` case, the visible switching driver is replaced with an unrelated process while the actual switches stay fixed. For the same comparison on the nonlinear sensor, use `--cases twist yoked_twist`. For a quicker check of command execution, reduce the budget with `--frames 160 --iterations 2 --exploration-steps 1`.

```bash
.venv/bin/python tools/synthetic_koopman/run_windows.py \
  --cases linear yoked --windows 1 5 \
  --arms adaptive adaptive-cold adaptive-tempered --gates constant recurrent \
  --temperatures 3 1.8 1.25 1 --gate-weight-scale 1 \
  --seeds 20 --frames 600 --iterations 20 --workers 6 \
  --output-dir benchmarks/windowed-synthetic/search
```

Both extra search arms require soft assignments. The cold control uses four steps at temperature one. Compare the search arms at fixed gate and compare gates at fixed search. Inspect `coupled`, `residual`, `stop` and switch counts alongside F1. Soft recurrent fits can be much slower.

## Repeat the original ablations

Use `--groups` in place of `--cases` for the [original experiment matrix](README.md#design). In group mode `--arms` and `--gates` filter the prescribed jobs. In case mode the script runs all requested combinations. Add `--dry-run` to count jobs without fitting. Remove it to start.

```bash
.venv/bin/python tools/synthetic_koopman/run_windows.py \
  --groups core mechanisms --windows 1 5 11 --seeds 20 21 22 23 --workers 8 --dry-run

.venv/bin/python tools/synthetic_koopman/run_windows.py \
  --groups paired nonlinear stress --hard --windows 1 5 11 --seeds 20 21 22 23 --workers 8 --dry-run
```

## Interpretation and outputs

- **Matched timestamps.** Every width uses the valid anchors of the widest window in that invocation. There is no padding. With 600 frames, widths 1, 5 and 11 and stride 1, trailing anchors run from 10 through 599. The single-frame control is refitted on those 590 frames. Centered anchors run from 5 through 594. Keep the same width list and alignment for a paired comparison.
- **Stride.** The default advances one frame per LDS step. For a non-overlapping check use `--windows 1 5 --stride 5`. This also subsamples the control and changes the physical duration of a model step. ARI, homogeneity and completeness use the sampled labels. A predicted change is dated at the first new label. The boundary scorer retains true changes between samples and measures tolerance in original frames. Per-edge gate diagnostics are omitted when stride exceeds one.
- **Evaluation.** The script never uses labels to select windows. The fitted label and anchor reconstruction are scored at the last or middle frame. `mixed_fraction` is the fraction of samples spanning at least one true change. The state-alignment probe leaves an overlap gap before its evaluation half. Training and smoothing still use the full recording, so this is a retrospective experiment. Overlapping inputs reuse observations, and the number of sensor dimensions changes with width. Avoid comparing raw fit scores across widths. Use recordings or seeds as replicates.
- **Files.** The printed run directory contains settings, JSON recipes, NPZ arrays with zero-based `anchors`, `labels`, `latent`, `codes` and flattened `recon`, plus `scores.csv` and `means.csv`. When width 1 and wider windows are present, `paired_deltas.csv` gives each wider result minus its one-frame control at fixed seed and model. Positive ARI and F1 differences are improvements. Negative MSE differences are improvements. The result directory is keyed by experiment settings and code, independent of worker count.
