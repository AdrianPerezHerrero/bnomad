# Predictive representations for affine BNomad

This study uses the [paired synthetic generators](../synthetic_koopman/signals.py).
See [the predictive energy findings](FINDINGS.md) for the initial experiments,
[the drift pilot](DRIFT.md) for the opt-in package extension and lag-axis audit,
[the background gate grid](GATE.md) for the follow-up comparison, and
[lag and proposal search](LAG_SEARCH.md) for the protocol and
[paired results](LAG_RESULTS.md).

## Run

From the repository root, the main synthetic controls require no downloads.

```bash
p=.venv/bin/python
s=tools/predictive_koopman
"$p" "$s/test_energy.py"
"$p" "$s/study.py" --groups clocks interleaved predict drift --workers 6
```

For the full experiment, point `--mocap-dir` to the directory containing bnpy's MoCap6 `dataset.npz` and `metadata_per_seq.csv`. The path below is the one used locally. The study loads the data files directly.

```bash
p=.venv/bin/python
s=tools/predictive_koopman
mocap="$HOME/miniconda3/envs/myenv/lib/python3.10/site-packages/bnpy/datasets/mocap6"
"$p" "$s/study.py" --groups clocks mocap predict motion cluster interleaved coordinates drift spectral \
  --workers 6 --mocap-dir "$mocap"
"$p" "$s/review.py"
"$p" "$s/worms.py"
```

- `review.py` needs all nine groups and produces combined scores, a plot and checks on the learned coordinates. The separate `worms.py` audit needs the previous local `agents/recurrent_study/runs/celegans_coupled*` directories and the five Kato reference files in `.bnomad/celegans/data`. It checks that configurations match after removing just the persistence gate and excludes the ten-component runs.
- Results go into the ignored `benchmarks/predictive-koopman/` directory. Each group writes per-record results and means. The `fits` directory holds labels, truth, affine maps, configuration, input digests and stopping diagnostics. The cache matches the package digest and input arrays for a named fit. Use `--refit` or change `--output` when editing the pilot logic. Use the same output root for the review.
- Defaults are seeds 60–65, with 10 added for the separate drift check. MoCap uses seed 0 for each of six records. Set `--seeds 60` for a smaller synthetic run. MoCap evaluation uses boundary F1 within one second. Synthetic F1 uses three frames except for the fast interleaving test, which uses exact matches.
- All new fits use hard assignments, max HDP preset, D0 noise multipliers 0.1, a constant input, two exploration steps, one requested refinement and a 20-iteration limit. We use 5 dimensions on MoCap and 3 on synthetic data. Proposal search uses dynamics except for the rapid interleaving control, which uses combined proposals. Constant and recurrent gates can perform different numbers of internal updates. These are exploratory fits with fixed budgets.

## What the energy changes

The shared-clock [state model](../../hdpgpc/hdpgpc/dynamics/_shared_state.py) already evaluates an expected Gaussian transition log likelihood on the smoothed path, including posterior uncertainty and a path entropy term. [Affine Koopman](../../hdpgpc/hdpgpc/emissions/_koopman.py) learns a constrained shared loading from those moments. Adding another squared one-step loss on the same smoothed states would overlap with the transition likelihood.

Instead, [energy.py](energy.py) operates on the observed sequence before segmentation. Center and whiten the calibration data to obtain rows of W. Learn a projection Q with orthonormal columns and a single linear operator A. Use the same encoder for context and target. For row coordinates, the objective is

```text
Z = W Q                         QᵀQ = I
E = mean over h in H of ||Z[h:] − Z[:-h] A^h||²_F / ((T−h) d)
```

Whitening ensures sample covariance I and rules out the constant-code solution. For the one-step test H = {1}. The multi-step test uses {1, 3, 6}, making the same operator responsible for all horizons. We use L-BFGS with signed QR and two initial projections. One is PCA. The other uses the top eigenvectors of the sum of L_h L_hᵀ + L_hᵀ L_h, where L_h is the whitened lag cross moment. `spectral-code` uses that one-step eigenspace alone as a control. Each energy fit is label-free and uses its training sequence only.

| Mode | BNomad input | Role of the energy |
|---|---|---|
| native | original sensors | native learned rotation |
| pca-fixed | original sensors | freeze native PCA rotation |
| one-fixed, multi-fixed | original sensors | freeze the predictive loading, retain the native likelihood |
| multi-warm | original sensors | start from the predictive loading and update the rotation |
| pca-code | whitened principal coordinates | matched dimensionality reduction control |
| one-code, multi-code | predictive coordinates | fixed identity loading in coordinate space |
| contrast-code | predictive coordinates | one-step prediction with a long-lag penalty |

A loading on original sensors and a direct fit to encoder outputs are different models. In the first case the Gaussian smoother weights the sensors using the fitted observation covariance. In the second, BNomad sees only the retained coordinates and recalibrates D0 there. All fits retain BNomad's native switching dynamics and inference. Coordinate-space scores and original-space ELBOs are incommensurable.

The follow-up penalty is ‖Z[:-L]ᵀ Z[L:] / (T−L)‖²_F / d with L = round(√T), added with weight 1. This is a deliberately time-scale-specific prior preference, chosen after seeing the slow-distractor failure. Genuine long-lived modes could also be suppressed.

## Controlled data

- **Clocks.** The same regime schedule switches rotation direction. The trajectory continues through the switch, restarts independently, or resumes a paused regime-specific process. We compare three clocks without a gate. A second pair switches much faster, about once per four frames. It alternates one evolving trajectory or two independently advancing streams on their own visits. Those fits compare HMM and independent assignment weights with the same search settings.
- **Predictive subspace.** Two rotating coordinates and a third state driving exits are mixed into twelve sensors. Relative signal scale is 2. Three orthogonal distractors at scale 5 are absent, independent white noise or AR(1) noise with coefficient .995. Sensor noise SD is .2. The latent path, boundaries, random basis and noise draws are paired across conditions. Every record has 600 samples.
- **Scoring.** ARI and boundary F1 describe retrospective segmentation. An independent second realization shares the same mixing matrix for each seed. The test readout uses a linear map trained on the training codes and true physical coordinates for evaluation only. The reported driver R² measures recoverability from the deterministic encoder. The code prediction NMSE uses a fresh global linear operator fitted on training codes and tested at horizons 1, 3 and 6. The test trajectory never selects the projection.
- **Coordinates.** Orthogonal rotations of Z with corresponding conjugation of A have equal energy. To explore interpretability, we compare the full readout with the best single coordinate before and after diagonalizing the symmetric lag-one cross moment. Single-coordinate selection uses training truth only. The orientation itself uses no targets. Signs and repeated eigenspaces remain ambiguous.
