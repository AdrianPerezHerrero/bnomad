# Can the Koopman emission keep a common drift out of the clustering?

The [implementation](../../docs/koopman_drift.md) provides a post-fit lag orientation and an optional fixed split into switching and background coordinates. The first is useful for inspecting affine fits. The split helped when the simulator supplied separate slow nuisance channels. It lost useful information when the switching cue itself moved slowly.

## Paired pilot

Each cell gives the mean adjusted Rand index and boundary F1, using a tolerance of three frames on the synthetic records and one second on the real recordings.

| Case | Records | Native affine | Spectral encoder | Split emission |
|---|---:|---:|---:|---:|
| Clean | 6 | .939 / .790 | .933 / .757 | .934 / .765 |
| White distractors | 6 | .002 / .045 | .937 / .763 | .933 / .765 |
| Slow background | 6 | −.005 / .069 | .042 / .029 | .737 / .608 |
| Slow switching driver, white distractors | 6 | .045 / .117 | .901 / .834 | .900 / .821 |
| MoCap6 | 6 | .636 / .477 | .508 / .416 | .511 / .410 |
| C. elegans | 2 | .058 / .068 | untested | .045 / .000 |

* **Slow background.** The estimated drift recovered the centered injected background with mean in-sample sensor-space $R^2=.927$. Split ARIs were .909, .744, .889, .947, .911 and .025. The last fit stabilized at a poor solution. The selection rule drives the change in labels. At fixed calibration, removing the background smoother leaves the exact same signal inference.
* **MoCap6.** The split scored below native affine on every record and increased mean predicted switches from 16.5 to 20.3. On 13_30, full autoencoding $R^2$ rounded to 1.000, with .102 for the signal alone. ARI fell from .529 to .338.
* **C. elegans.** On worm1 and worm2 the split found 4 and 7 changes in annotated intervals versus 121 and 118 reference changes. The native affine runs found 9 and 33. Mean split autoencoding $R^2$ was .989, with .010 for the signal alone. These settings undersegment both recordings. Unannotated frames were excluded from evaluation.
* **Stopping.** Of 90 synthetic and MoCap fits, 83 reached stable assignments with a small score change, three stalled and four reached the iteration cap. This includes split fits on 14_06 and 14_20 at the cap. The four worm fits stabilized. All outcomes are included.

## What did the representation retain?

A linear regression learned the simulator's switching driver from training codes and was evaluated on an independently drawn trajectory using the same sensor map. Labels and latent truth never enter calibration or the BNomad fit. The readouts are supervised diagnostics. Background readouts use the offline smoother on each trajectory and cannot establish forecasting performance.

On the clean runs, choose the native affine coordinate with the largest Euclidean norm of recurrent weights across regimes. With this label-free axis choice the held-out mean $R^2$ rose from .683 to .974 after lag orientation. A separate choice using the strongest training covariance with the true driver scored .731 and .974. The full affine space scored .988. The lag convention changes neither the information in the full coordinates nor the switch decisions. The effect depends on the lag spectrum. With a slow driver even the spectral encoder's gate-selected axis worsened from .745 to .412.

| Switching driver readout | Spectral signal | Split signal | Split signal plus smoothed background |
|---|---:|---:|---:|
| Clean | .984 | .984 | .984 |
| White distractors | .984 | .984 | .985 |
| Slow background | −.126 | .787 | .986 |
| Slow driver | .956 | −.301 | .956 |

The slow-driver control is the clearest warning. On seeds 80, 82, 83 and 84 the background alone scored .912 to .974 and the signal readout had negative $R^2$. On seeds 81 and 85 the signal retained the driver. The background-only readout failed badly on seed 81 ($R^2=-12.92$), so its six-seed mean was −1.528. The combined readout scored at least .912 on all six. Mean segmentation ARI of .900 obscures these different outcomes. The oscillator can reveal which regime is active even when the signal has lost the cue for the next transition.

The [follow-up experiment](GATE.md) gives a regularized recurrent gate access to a few slow variables and couples the two smoothers. The original split arm here uses independent background inference. A causal comparison would need filtered features at the outgoing edge.

## Design and reproduction

[drift.py](drift.py) uses six seeds (80 through 85), 600 observations, a noisy oscillator whose direction switches, a third variable controlling the redraw hazard, and 12 mixed sensors. The simulator holds the trajectories fixed across clean, white and slow background variants. The three nuisance channels have scale 5 versus 2 for the signal. Slow background uses AR coefficient .995. The slow-driver control changes the actual driver coefficient from .8 to .995, which also changes switch times, and keeps white distractors.

All fits use recurrent persistence, shared-clock, hard assignments, constant input, the max HDP preset, D0 noise, two exploration steps, one requested refinement and a 20-iteration limit. There are three signal dimensions on simulated data and five on real data. Sigma and gamma multipliers are .1 except for sigma 1 on the worms. The spectral control takes the leading eigenvectors of $LL^\top+L^\top L$ for the whitened one-step cross moment $L$. It fits a conditional signal model like the split. Native affine learns directly on sensors. Changes in representation also change the space for D0 calibration. This pilot uses full-record unsupervised calibration and retrospective segmentation. Model scores across these observation spaces are incomparable.

Run from the repository root. Omit the MoCap argument for the synthetic-only study. Adjust the dataset location if needed.

```bash
export PYTHONPATH="$PWD/hdpgpc"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python tools/predictive_koopman/drift.py --workers 6 \
  --mocap-dir "$HOME/miniconda3/envs/myenv/lib/python3.10/site-packages/bnpy/datasets/mocap6"
.venv/bin/python tools/predictive_koopman/drift_report.py
```

The local output folder `benchmarks/koopman-drift` contains `scores.csv`, per-fit NPZ archives, `axes.csv` and `separation.png`. The figure uses the lowest numbered seed and the sensor with greatest injected drift variance for the first two panels. Panel C shows the slow-driver control on a new sequence. The last panel shows means with one standard error across records.

For the two worm recordings with the locally prepared data in `.bnomad/celegans/data`, run

```bash
PYTHONPATH="$PWD/hdpgpc" .venv/bin/python -m hdpgpc.experiments.adaptive_koopman \
  --records worm1 worm2 --arms affine drift --components 5 \
  --dynamics-clock shared-clock --persistence-gate recurrent \
  --noise-base d0 --sigma-prior 1 --gamma-prior 0.1 --hdp-preset max \
  --hard-assignments --candidate-search dynamics --exploration-steps 2 --workers 4 \
  --output-dir benchmarks/koopman-drift/worms
```

Use a fresh output directory for each configuration. The runner aggregates all matching results under its output folder.
