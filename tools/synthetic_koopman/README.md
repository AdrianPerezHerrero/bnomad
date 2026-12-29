# Paired synthetic checks for Koopman BNomad

Run these scripts from the checkout root. The runner imports the package under `hdpgpc/`. It generates each record from a seed, supplies only the observation matrix to the estimator, and saves the predictions before scoring. The directory is self-contained and uses the project's Python environment.

For the delay-embedding experiment, see [One moving window per sample](WINDOWS.md). It uses the same generators and package, matches evaluation frames across window sizes and writes scores automatically.

## Reproduce the study

```bash
export MPLCONFIGDIR=/tmp/bnomad-mpl
p=.venv/bin/python
s=tools/synthetic_koopman
out=benchmarks/merged-synthetic
"$p" "$s/test_design.py"
"$p" "$s/run.py" --groups core mechanisms --workers 4 --output "$out"
"$p" "$s/run.py" --groups refinement --refine 25 --workers 4 --output "$out"
"$p" "$s/run.py" --hard --groups paired nonlinear stress --workers 4 --output "$out"
```

These three commands print distinct directories. Set `soft`, `refined`, and `hard` to those paths in order. The names depend on the source and settings. The groups share fits within a directory. Run sequentially to avoid simultaneously writing an overlapping fit. The full study is CPU-intensive. `--dry-run` counts jobs. Repeating a command reuses completed fits. For a small execution check use `--seeds 20 --frames 160 --iterations 1 --explore 1`.

```bash
for folder in "$soft" "$refined" "$hard"; do
  "$p" "$s/score.py" "$folder"
done
"$p" "$s/probes.py" "$soft" --seeds $(seq 20 39)
"$p" "$s/probes.py" "$hard" --joint-curved
"$p" "$s/compare.py" "$soft" "$hard" "$refined" "$out/report"
"$p" "$s/plot.py" "$out/report" "$soft"
```

Each fit writes a JSON recipe, diagnostics, neural updates and search history plus an NPZ with labels, posterior trajectory means, codes, reconstructions, HDP row parameters and applicable gate and inclusion probabilities. The analysis produces per-fit and mean scores, matched seed differences, frame and lag baselines and an independent decoder calibration check.

## Design

Four independent seeds (20–23), 600 frames, 24 channels and three latent coordinates per fit. Within a seed, sensor maps and innovations are paired wherever the scenario permits. Every fit uses offline split/merge, the max HDP preset, D0 noise multipliers 0.1 and 0.1, two exploration steps, a 20-iteration cap and no state-count cap. The default is shared-clock, a learned intercept and dynamics-based proposals. The recurrent weight scale is 1. The adaptive model has 16 candidate features, mass 2 and slab SD 0.3. The network budget is five steps per update, ten rounds and two samples. The fixed-width deep model starts from PCA and pretrains for 100 epochs. The frozen control stops after the same pretraining.

| Group | Comparison |
|---|---|
| Core, S3 | A state-driven switching law versus its matched hidden-driver control, each with a linear or twisted sensor. Cross native affine, frozen MLP, trained MLP, zero-feature code and adaptive code with constant and recurrent gates. Also run ungated adaptive, and compare recurrent adaptive with ordinary search, extra steps at temperature one and cooling through 3, 1.8, 1.25, 1. |
| Refinement | Increase the constant-gate refinement budget to 25 on the two linear sensors. The recurrent solver can already take up to 25 coupled sweeps with the default one requested step. The stopping checks differ. |
| Mechanisms, S4 | Remove the recurrent Gaussian contribution to the shared smoother only, at driver SD 0.05 and 2. A fit-scoped patch leaves the gate in the messages and score. |
| Mechanisms, S5–S7 | Vary the clock for continuous, restarted and resumed paths. Toggle the intercept for drifting or identical dynamics. Test effective K on one, two, four and four identical regimes. Use a constant gate throughout. |
| Mechanisms, S9 | Three regimes with state-dependent versus random destination. The recurrent gate controls timing. The HDP row distributes mass between destinations. |
| Paired and nonlinear | Use the historical hard-assignment setting on linear, twist, cubic, signed log, one-state twist and nonlinear cubic/log dynamics. Compare affine, deep, zero-feature and adaptive emissions. |
| Stress, S1–S2, S8, S10 | Constant switching with linear or twisted observations, short visits to a third state, short two-state reversals and ramps of 0, 10 and 20 frames. Also vary the proposal family on short bouts. |

The hard protocol omits temperature schedules, which require soft assignments. Always compare within a protocol. The 25-step constant control is a separate sensitivity check. `linear-code` removes the nonlinear dictionary while retaining the Gaussian code formulation. Native affine Koopman uses a different observation model.

## Interpretation

- **Regimes and events** use permutation-invariant adjusted Rand index (ARI), homogeneity, completeness, and one-to-one boundary F1 within 0, 1 and 3 frames. The time-shift baseline rotates all predicted edges together. For identical laws the effective reference has one state. Inspect false switches and occupied K there. Two empty edge sets have undefined F1.
- **Brief bouts** require both edges of the same predicted bout within two frames. The two-state reversal task additionally requires a return to the same neighboring state. For ramps the allowed interval is the entire ramp plus one frame either side.
- **Representation** uses an affine alignment trained on the first half and evaluated on the second. Entry MSE uses the first three frames after a true switch. Exit MSE uses the source frame. The smoother has access to the full record, so these metrics are retrospective.
- **Gate diagnostics** take the smoothed redraw probability at the inferred source and multiply by the posterior row probability of leaving that source, conditional on allocated destinations. Average precision and correlation with the simulated hazard describe a fitted path. They do not measure online forecasting.
- **Calibration** isolates the initial decoder update before segmentation. Evaluate on an independent path generated with seed plus 10,000 and the training sensor. The additional curved sensor adds two functions of the three coordinates in orthogonal sensor directions. The supplementary curved-sensor check repeats the held-out comparison after a full hard fit. The frame and windowed lag K-means controls use the true state count.
- **Uncertainty** uses seed-paired differences with all resamples of four seeds. Percentile intervals are descriptive. A small number of independent records and incomplete convergence both limit the conclusions. Include every fit, retain the outer stopping reason and check the coupled residual separately.
