# Can slow variables improve recurrent switching?

This experiment compares three affine Koopman emissions under the same recurrent HDP model. See [the mathematical description](../../docs/koopman_drift.md#background-gate) and [the slow-driver motivation](DRIFT.md).

* `affine` learns a shared affine observation map from all sensors.
* `drift` keeps the calibrated signal subspace and models the complement with a shared AR process. Only the signal enters the recurrent gate.
* `drift-gate` keeps the same projection. It also lets the gate see the three slowest nondegenerate background axes. Their slopes have independent zero-mean Gaussian priors with standard deviation 0.5. The signal slope prior has standard deviation 1 in prior-standardized units. Each switching operator still acts on five signal coordinates. The smoother updates the selected drift and signal jointly.

## Protocol

Tune separately for each model and domain using only 13_29 and 13_30 on MoCap6, and worm1 and worm2 on C. elegans. The eight combinations use HDP presets `max` and `more` crossed with D0 sigma and gamma multipliers of 0.1 and 1 each. Rank by the equally weighted mean adjusted Rand index (ARI) on the two records, breaking ties by mean boundary F1 within one second. There are 96 tuning fits. Each winner is then evaluated on the other records without further selection.

For each record, fit from scratch on the full sequence without labels. Use hard assignments, shared-clock, recurrent persistence, a constant input, five signal coordinates, dynamics-based proposals, two exploration steps, one requested refinement, 20 outer iterations and seed 0. Reconstruction and the fit objective do not determine the winner. The experiments use previously studied datasets. Held out here means reserved from hyperparameter selection in this grid. The scores describe offline segmentation. They do not measure prediction on future observations or transfer of a fitted model across subjects.

Each domain mean weights records equally. Boundary events are matched one-to-one with a one-second tolerance, excluding ambiguous intervals on worms. A stable partition can still have unconverged gate factors. Retain all runs and record both stopping diagnostics.

## Results

The following means use the selected settings at 20 iterations. All three models use recurrent persistence. The last column is the mean number of detected changes per recording.

| Domain | Model | HDP | Sigma | Gamma | Tuning ARI | Held-out ARI | Boundary F1 | Changes |
|---|---|---|---:|---:|---:|---:|---:|---:|
| MoCap6 | Affine | more | 1 | 1 | .664 | .722 | .608 | 11.75 |
| MoCap6 | Split | more | 1 | .1 | .594 | .520 | .438 | 18.50 |
| MoCap6 | Split + background gate | more | 1 | .1 | .528 | .633 | .494 | 19.00 |
| C. elegans | Affine | more | 1 | 1 | .191 | .232 | .259 | 80.33 |
| C. elegans | Split | max | .1 | .1 | .061 | .031 | .016 | 3.67 |
| C. elegans | Split + background gate | more | 1 | 1 | .055 | .041 | .022 | 4.33 |

**Recommendation.** Keep ordinary recurrent affine Koopman as the reference model. On MoCap the background gate recovered some of the performance lost by imposing a fixed split. On C. elegans the decomposition produced severe undersegmentation at both sets of selected priors. A useful next test would retain all the affine signal coordinates and add slow residuals to the gate without first removing them from the representation.

### What changed with the background gate?

The cleanest comparison uses the original split model's winning parameters for both split variants. At those settings, the mean change in fitted redraw probability from zeroing only the background slopes was 1.19 percentage points on MoCap and 0.03 points on C. elegans. These are averages of absolute changes at the estimated source label, holding the rest of the fit fixed. A redraw can return to the same regime. This measures the effect on the gate logit after applying the sigmoid.

On the first two MoCap records, adding the slow variables lowered mean ARI from .594 to .528. Across all eight pairs of tuning configurations the mean ARI change was −.007. With the chosen settings on the other four records, the gate improved ARI on all four at 20 iterations. The regular affine model still had higher mean ARI and boundary F1. At the gate's settings even ordinary affine reached .690 ARI and .526 F1.

Several MoCap fits reached 20 iterations. Keeping parameters fixed and raising the limit to 40 stabilized all eight split fits. The average ARI gain persisted, with three wins out of four. The largest gain came on 14_14. The new gate fragmented 14_20, with 35 detected changes versus five annotated events. The changes in ARI across the two budgets are shown below.

| MoCap6 record | Split, 20 | Gated, 20 | Split, 40 | Gated, 40 |
|---|---:|---:|---:|---:|
| 13_31 | .506 | .547 | .506 | .547 |
| 14_06 | .660 | .713 | .660 | .733 |
| 14_14 | .538 | .810 | .538 | .810 |
| 14_20 | .376 | .461 | .376 | .352 |
| Mean | .520 | .633 | .520 | .610 |

On C. elegans the two best gated settings differed by just .0002 tuning ARI. At the original split winner (`max`, 0.1, 0.1), adding the gate changed mean ARI from .0311 to .0236 and F1 from .0159 to .0226. At the gated winner (`more`, 1, 1), turning on the background slopes changed ARI from .0575 to .0405 and F1 from .0230 to .0218. The apparent gain after separate tuning therefore does not isolate a benefit from the additional slopes. The individually tuned gated model found only 4.3 changes per recording on average, versus 110.7 annotated changes. The extra slopes give the gate access to slow variables while leaving them outside the regime-specific dynamics.

**Convergence check on worms.** With `more`, 1, 1 the ordinary affine labels stabilized on all three evaluation recordings, but the joint gate updates reached their 50-round limit. Treat .232 ARI and .259 F1 as approximate. The best `max` configuration by tuning ARI (sigma .1, gamma 1) passed the coupled convergence check on all three and achieved .213 ARI and .247 F1. Both affine fits substantially outperformed both split variants. The sensitivity checks were kept separate from selection.

### Limitations

The calibration on all eleven records saturated the stationary variance of the three selected directions at its upper bound of 0.999999. With that very small measurement noise, the drift follows those measured coordinates closely. These runs primarily test access to slow covariates. They offer little evidence about how well a highly uncertain drift trajectory can be recovered. The fixed lag decomposition can move behaviorally useful variables into the background. Two tuning records, a single seed and a small set of remaining records support a pilot comparison only.

## Reproduce

From the repository root with the five prepared `.bnomad/celegans/data/worm*.npz` files and a local MoCap6 directory, run

```bash
export PYTHONPATH="$PWD/hdpgpc"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mocap="$HOME/miniconda3/envs/myenv/lib/python3.10/site-packages/bnpy/datasets/mocap6"
.venv/bin/python tools/predictive_koopman/gate_grid.py \
  --mocap-dir "$mocap" --workers 8 \
  --hdp-preset max more --sigma-prior 0.1 1 --gamma-prior 0.1 1
.venv/bin/python tools/predictive_koopman/gate_report.py
```

The runner reuses completed fits. Supply a new `--output` directory to both commands if changing the data or implementation. Use `--tune-only` to stop before evaluation. The report expects the full comparison with all three arms. Under `benchmarks/drift-gate`, `tuning.csv` has individual fits, `ranked.csv` and `selected.csv` capture selection, `held_out.csv` and `summary.csv` contain separately tuned outcomes, `matched.csv` compares both split arms at the original split winner, and `common.csv` compares all three at the new gate winner. The report verifies the saved gate logits and writes `held_out.png` and per-record gate effects.

For the sensitivity checks, use the same environment and run

```bash
.venv/bin/python -m hdpgpc.experiments.adaptive_koopman \
  --mocap-dir "$mocap" --records 13_31 14_06 14_14 14_20 \
  --arms drift drift-gate --components 5 --dynamics-clock shared-clock \
  --persistence-gate recurrent --noise-base d0 --hdp-preset more \
  --sigma-prior 1 --gamma-prior 0.1 --hard-assignments --iterations 40 \
  --candidate-search dynamics --exploration-steps 2 --workers 4 --output-dir benchmarks/drift-gate/check40

.venv/bin/python -m hdpgpc.experiments.adaptive_koopman \
  --records worm3 worm4 worm5 --arms affine --components 5 \
  --dynamics-clock shared-clock --persistence-gate recurrent --noise-base d0 \
  --hdp-preset max --sigma-prior 0.1 --gamma-prior 1 --hard-assignments \
  --candidate-search dynamics --exploration-steps 2 --workers 3 --output-dir benchmarks/drift-gate/check-max
```
