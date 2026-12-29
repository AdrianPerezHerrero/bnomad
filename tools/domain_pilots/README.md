# BNomad domain pilots

The study asks whether a learned state identifies an onset, separates recurring daily profiles, or describes a region of a smooth nonlinear flow. These are different objectives. See [the findings](FINDINGS.md) for the pilot results.

## Reproduce the runs

Start at the repository root with the project's Python environment. The engine reader also needs `h5py` (included in the project's `celegans` extra). The download option uses curl, verifies both SHA-256 digests and keeps the archives under the ignored `.bnomad/domain-pilots/` directory. The DS02 file is about 2.45 GB.

```bash
p=.venv/bin/python
s=tools/domain_pilots
"$p" -m pip install 'h5py>=3.10,<4'  # if missing
"$p" "$s/test_pilots.py"
"$p" "$s/pilot.py" --download --workers 6
"$p" "$s/plot.py"
```

With the local archives present, omit `--download`. To rescore or plot completed fits, neither the archives nor h5py are needed.

```bash
.venv/bin/python tools/domain_pilots/pilot.py --score-only
.venv/bin/python tools/domain_pilots/plot.py
```

A single-seed synthetic run needs no external data.

```bash
.venv/bin/python tools/domain_pilots/pilot.py --domains flow camera --seeds 40 \
  --workers 4 --sigma-prior 0.1 --gamma-prior 0.1 --hdp-preset max \
  --output benchmarks/domain-smoke
.venv/bin/python tools/domain_pilots/plot.py --domains flow camera --output benchmarks/domain-smoke
```

The default output is `benchmarks/domain-pilots/{engine,bike,flow,camera}/`. Each directory contains per-fit scores, a mean summary and a figure. Each record folder contains the inputs and separate reference data, fit recipes including the actual BNomad config and convergence diagnostics, and NPZ arrays with labels, row order, trajectories, codes and reconstructions. The bike figure also exports the example year's assignments. Use distinct output roots for new settings. A matching run reuses completed fits. Rescoring checks input hashes, settings and the package and runner version within each domain.

## Model comparison

The runner uses [the existing paired fit helper](../synthetic_koopman/run.py) and [the paired simulator](../synthetic_koopman/signals.py). The shared-clock comparison crosses affine and adaptive emissions with constant and recurrent persistence. A fixed deep MLP and a zero-feature linear code use recurrent persistence. The linear code isolates the effect of nonlinear features in the adaptive architecture. Native affine Koopman uses a different observation model.

All fits use offline split/merge, hard assignments, 20 outer iterations at most, two exploration steps, one requested refinement, a learned intercept, the max HDP preset and D0 multipliers of 0.1. The adaptive model has 16 candidate features, mass 2 and slab SD 0.3. We use 3 components except for the planar flow, which uses 2. No state-count cap or temperature schedule is imposed. All completed fits enter the summaries, including stalls and iteration limits. A seed is an independent simulation for the synthetic problems. Bike seeds repeat inference on the same observations.

## Aircraft engines

[N-CMAPSS DS02, Arias Chao et al.](https://www.mdpi.com/2306-5729/6/1/5) contains simulated run-to-failure trajectories driven by recorded flight conditions. The downloader uses a [DS02 mirror](https://huggingface.co/datasets/NovaBenya/N-CMAPSS_DS02-006.h5). Keep the original file name `N-CMAPSS_DS02-006.h5` for manual placement.

- One observation per flight. Sample every tenth within-flight row. Fit a degree-four ridge regression of the 14 measured sensors on the four operating conditions using only the first eight flights of the six development engines. Take the median residual per sensor per flight. Center each engine on its first eight flights, scale by the early development variability and apply one overall scale factor per engine. No health flag, simulator parameter, remaining life, engine ID or cycle number enters the fitted observation vector.
- Fit each full record independently. Development units also supply calibration data. The three test engines contribute no regression or sensor-scale calibration data. Full-record scaling and smoothing make these retrospective onset estimates.
- The reference is the first flight with `hs=0`. After eight calibration flights the BNomad estimate is the first of three consecutive flights sharing one label different from the modal calibration label. An abstention contributes zero to coverage and the within-five rate. MAE and signed delay condition on an estimate. Always report coverage with MAE.
- Compare exact least-squares fits for a single step and a continuous broken line with a change of slope. Candidate breaks leave at least eight earlier flights and five flights from the break onward. One-sided CUSUM uses distance to the initial center, standardized on those eight flights, drift 0.5 and threshold 8. It returns the start of the excursion that crossed the threshold, which precedes the alarm. This comparison does not measure real-time alarm delays.
- Raw flight means and inverse-hyperbolic-sine compression of corrected residuals are sensitivity analyses. Compression was added after inspecting the first late estimates. The plotted parameter distance uses only the simulator's hidden component modifiers at each flight start, normalized by each engine's final distance from its initial vector. It measures parameter change. Remaining life is excluded.

## Daily demand clustering

[Hadi Fanaee-T, UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) provides hourly Capital Bikeshare counts. The transformed profiles use total rentals only. The hourly totals match the published daily totals on all 731 dates. Discard eight days with fewer than 22 recorded hours, fill the remaining missing counts with zero, and divide each 24-vector by its daily mean. Each retained day is one sample. Gaps are skipped.

Fit the 359 days in 2011. Freeze a seven-nearest-neighbor readout in the original normalized profile space for each discovered partition and transfer it to 364 days in 2012. Calendar labels, rider type and weather are reserved for evaluation. ARI measures agreement with the workday indicator. The readout tests how well a partition transfers independently of each model's prediction API.

With combined proposals and no persistence gate, vary independent assignment weights (`hmm_switch=False`) versus HMM rows and cluster-specific versus shared latent clocks. The cluster clock updates each trajectory on visits to its group. Independent assignment weights still allow dynamics to depend on order. Compare with permuted days restored to chronological order for scoring and with K-means and diagonal Gaussian mixtures at K = 2, 3 and 4.

The exploratory weather analysis defines the most morning-heavy group using the largest mean 07–09 minus mean 16–19 demand in 2011. Count its workdays in 2012 with weather code 3 or 4 in any of the four evening bins. Also score the direct rule exceeding the training 95th percentile of that same difference. The choice of question followed inspection of the clusters and weather. It needs confirmation on new data.

## Synthetic mechanisms

**Smooth flow.** For seeds 40–51, generate two independent trajectories per condition. Starting from a planar state x, rotate by 0.28 radians per step or by 0.28 + 0.23 tanh(4 x₁), multiply by 0.985 and add independent isotropic Gaussian innovations with variance 1 − 0.985². Drop 100 warmup steps. A fixed random linear sensor projects into 12 channels with noise SD 0.08. There are no switches in either law.

Fit BNomad to 600 training observations. Match each incoming label at t+1 with the source at t. Fit one global affine map, then fit a ridge correction (penalty 1) to its residuals in each group. Route a separate trajectory's source positions by seven nearest training neighbors. Report 100 × (1 − local MSE / global MSE) for one-step prediction, first in true coordinates and again on two training PCA scores of noisy observations. No test destination is used for routing. Position K-means, standardized position-plus-increment K-means and shuffled labels use the same local regression and routing. A continuous RBF kernel ridge correction uses gamma 0.5 and penalty 1. This measures how much information the partition supplies to an external predictor.

**Curved sensor.** Seeds 40–47 reuse the previous state-dependent switching process with two rotation directions and a third switching driver. Append four sensor responses to the three noisy codes (a, b, d) before a fixed random orthogonal mixing into 24 channels. The responses are sin(2a), cos(a+b), tanh(2bd) and cos(2d), scaled together by 0, 0.6 or 1.2. Switches, latent innovations, mixing and observation noise are exactly paired. The linear signal remains observable. The clean signal is the mixed sensor output before final additive noise. Evaluate ARI, homogeneity, completeness, one-to-one boundary F1 within three frames, clean reconstruction error, occupied states and active features. The figure shows means and standard errors over seeds.
