# BNOMAD and GP reconstruction of a nonlinear pendulum

Test whether BNOMAD improves reconstruction of one autonomous vector field from noisy observations. The damped pendulum in proposal P3 starts at a large angle and spirals inward. Its trajectory samples changing restoring-force curvature across several amplitudes, giving local affine fits room to improve on a single global affine fit. Both state coordinates are observed, so the first experiment isolates vector-field recovery from the problem of reconstructing hidden coordinates.

## System and data

The state is $(\theta,\omega)$, with angle in radians and angular velocity in radians per second. The reference field is

$$
\dot\theta = \omega, \qquad \dot\omega = -\sin\theta - 0.1\omega.
$$

Fit both drift coordinates without supplying the analytical field, its Jacobian, or the kinematic equation. Integrate with DOP853 at `rtol=1e-10`, `atol=1e-12` and observe the unwrapped state every 0.05 s. The clean and 5% noise cases use the same trajectories. The generator scales independent Gaussian measurement noise by the clean training standard deviation of each coordinate. Each fitted method estimates its coordinate transform from the same noisy training observations and scores predictions in physical units.

| Split | Initial state | Use |
| --- | --- | --- |
| Train | `(2.4, 0.0)` | Fit one uninterrupted trajectory. |
| Validation | `(1.45, -0.45)` | Select hyperparameters using noisy validation rollouts. |
| Test 1 | `(1.8, 0.35)` | Test at an unseen phase and moderate amplitude. |
| Test 2 | `(-1.25, 0.75)` | Test a smaller orbit beginning on the opposite side. |
| Test 3 | `(-2.4, 0.0)` | Stress extrapolation near a turning point beyond the negative training excursion. |

Use 300 ticks per trajectory and seeds 11 and 23 for smoke runs. Expand to 600 ticks and seeds 11, 23, 37, 53, and 71 for core runs. The seed changes measurement noise. Clean data are deterministic, so count a repeated clean run as an inference-seed check. Every tick has a measurement for both coordinates.

From the repository root, generate a dataset in a new directory using an environment with NumPy and SciPy.

```sh
python examples/ode_discovery/pendulum.py --profile smoke --seed 11 --noise-fraction 0.05 --out-dir ../pendulum-smoke-11 --oracle-check
```

Each split has an `observed.npz` with the time grid, a Boolean mask, and observations of shape `(T, 2, 1)`. The corresponding `truth.npz` holds states, instantaneous derivatives, Jacobians, and interval derivatives. The fit reads the training observations and the sampling interval. The validation selector reads the validation observations. The final evaluator reads test truth after method selection. Supplying `--oracle-check` runs a separate diagnostic and writes `oracle_diagnostics.json`.

## Reconstruction and comparisons

Complete the proposal's P0 analytical checks, P1 coupled affine recovery, and P2 parallel-process control before running this P3 benchmark. Use BNOMAD on CPU with float64, a fixed identity decoder, one output, a learned full transition matrix and intercept, the physical clock, and alignment disabled. Verify the two states are coupled and share the observed coordinates. Begin with a component cap of four and three offline iterations for smoke runs. Record occupied components, cap hits, and the distinction between saved historical dynamics and final fitted dynamics.

| Method | Role |
| --- | --- |
| Global affine DMD and single-component BNOMAD | Measure the error of fitting one affine field across the training domain. |
| Savitzky–Golay or temporal GP derivatives followed by a state-space GP | Measure how much reconstruction a smoother and the same spatial GP can deliver directly from observations. The temporal GP estimates derivatives of a fitted trajectory. [GP gradient matching](https://proceedings.mlr.press/v31/dondelinger13a.html) |
| Local affine regression with state-space k-means followed by a state-space GP | Control for locality. Match the occupied component count and use the same denoised common trajectory, transition weights by distance, and regression budget as the assignment-weighted refit. |
| BNOMAD local generators with and without a state-space GP | Extract final affine generators with the augmented matrix logarithm. Compare the supported local predictions with GP interpolation of their values. This tests the native physical-clock dynamics. |
| BNOMAD smoothed increments followed by a state-space GP | Compare joint smoothed interval derivatives from the single-component fit with temporally smoothed baselines. Use smoothed midpoints as inputs and score interval estimates against exact interval derivatives. |
| BNOMAD assignment-weighted refit followed by a state-space GP | Fit separate affine maps to actual consecutive training pairs on the denoised common trajectory. Weight each pair by BNOMAD membership at its start and state-space distance. This post-fit estimator tests whether the assignments improve local regression. |

For local methods, choose each component's medoid from its measured support. Start with a neighborhood of radius 0.5 in standardized state units and require at least 25 genuine consecutive transition starts, an affine design of rank three, and a weighted design condition number below $10^3$. Report the number of disjoint visits and the exclusions. For native maps, also report locality of observed assignments, the matrix logarithm residual, and branch flags. The local prediction without GP interpolation uses the nearest eligible medoid within its neighborhood. Compare the two on that shared domain and report the GP's coverage separately. The pendulum has one field regardless of how many components BNOMAD occupies.

Use the same independent-output ARD RBF state-space GP for all comparable arms, with at most 150 training locations for dense derivative inputs. Match the number of locations for local-summary comparisons. Use space-filling selection on standardized training inputs and the same validation search for length scales and regularization. Tune on rollout error against noisy validation observations using the same initial observation and forecast horizon. Carry historical lag-one covariance into interval moment calculations. For state uncertainty, fit each GP to summaries from a coherent trajectory draw conditional on the fitted model and aggregate across draws. Compare local values with values plus Jacobians only for eligible summaries. To propagate generator uncertainty in that comparison, obtain paired value and Jacobian summaries from each bootstrap refit. Keep dense derivative and component-summary arms separate so they use one representation of the underlying evidence per fit.

## Evaluation and success criterion

Use nearest-neighbor distance to the standardized observed training states to define support. A held-out point is in support at distance at most 0.25. Freeze this radius before model fitting. Report in-support and out-of-support vector-field normalized RMSE for each test trajectory, then aggregate the trajectory scores with equal weight within each seed. Report acceleration error separately because angular velocity is already an input to the first drift coordinate. Measure field and Jacobian error on a separate $81 \times 81$ grid over $[-2.4, 2.4] \times [-1.9, 1.9]$ with the same support rule. Start test rollouts at the reference initial states and score over the nominal small-angle period $2\pi$ s and, for core runs, three such periods. Report divergence or integration failure alongside RMSE.

For the 5% noise condition, target at least a 10% relative reduction in median in-support vector-field error versus the strongest baseline selected on validation, with improvement on both smoke seeds and at least four of five core seeds. Check the result against rollout error. If the assignment-weighted refit improves while the native generators do poorly, attribute the gain to the refit. A Jacobian benefit requires a paired gain over the value-only GP on the same local summaries.

## Clean-state feasibility check

The diagnostic fit an affine model and an RBF GP to the same 150 exact state and drift pairs. Support in this diagnostic uses the clean training states. The smoke results below quantify the available nonlinear signal and coverage with oracle inputs.

| Test trajectory | In support | Affine drift NRMSE in support | RBF GP drift NRMSE in support |
| --- | ---: | ---: | ---: |
| Test 1 | 80.0% | 17.54% | 1.37% |
| Test 2 | 64.7% | 19.21% | 1.10% |
| Test 3 | 63.7% | 16.75% | 1.39% |

## Run the pilots

Use Python 3.10–3.12 with the dependencies in `pyproject.toml`. Run from the repository root with the local checkout on the Python import path. For example, in PowerShell:

```powershell
$env:PYTHONPATH = Join-Path (Get-Location).Path 'hdpgpc'
python examples/ode_discovery/run.py --pilot P0 P1 P2 P3 --profile smoke --out-dir ../ode_results/new_smoke
python examples/ode_discovery/run.py --pilot P3 --profile core --seeds 11 23 37 53 71 --noise 0.05 --out-dir ../ode_results/new_core
```

P1 also accepts `--p1-system undamped` and `--dt` for a sampling-resolution check. P2 accepts `--p2-blocks MIN MAX` for the selector. Each run requires a fresh output path. `metrics.json` records per-trajectory and per-component scores. The local-regression checks are in `local_controls.json`. Posterior `.npz` files contain physical units for state and derivative moments and standardized coordinates for historical and final transition parameters. The plot bands are conditional on fitted dynamics and assignments.

For the pendulum, the tested reconstruction starts from the coupled one-component BNOMAD posterior. Fit a temporal GP projection to each coherent smoothed path and differentiate the same kernel analytically. Use the state and derivative projections as paired inputs and targets for the field GP. Select settings on the first nominal period of the noisy validation trajectory. Use a separate adaptive fit to check whether BNOMAD supplies enough distinct supported components for a local-summary comparison.

`field_gp.npz` stores the fitted RBF weights and training-coordinate transform. From the repository root, load it into an ODE solver with:

```python
import sys
from scipy.integrate import solve_ivp

sys.path.insert(0, "examples/ode_discovery")
from gp_reconstruction import load_ode

rhs = load_ode("../ode_results/new_core/P3/seed_11_noise_0.05/field_gp.npz")
forecast = solve_ivp(rhs, (0, 6.28), [1.8, 0.35], method="DOP853")
```

## Paired clocks on parallel oscillators

`paired_clock.py` fits both BNOMAD clocks with the same pinned hard assignments and the same six native weighted batch updates. The affine oscillator control uses 450 training ticks and a separate test record at 0.05 s per tick. Three test intervals withhold both processes from every method. Gap RMSE is measured on the same 120 withheld ticks, in units of the pooled training standard deviation. A retained-index map is converted using its mean training inter-arrival time. The ordinal smoother with linear interpolation provides a separate gap reconstruction control.

The comparison uses known assignments and hard labels from each native adaptive clock. Each set of recovered labels is fed to both clocks. A Gaussian classifier fit to the training assignments labels retained test observations. The run also scores the learned maps with known test assignments to isolate errors introduced during training. The prespecified criterion uses a 15% median paired improvement in gap RMSE or generator matrix error, with improvement in at least four of five seeds. The test data consist of full-state observations from a single selected process at each retained tick.

The assignment follow-up fits a two-component Gaussian mixture to observed training positions. The supplied count of two and left-to-right orientation define this control. The sensitivity run uses a two-state Markov model and advances the assignment transition by the actual elapsed ticks over test gaps. The overlap check reduces the equilibrium separation from 2.0 to 0.9 while preserving the initial displacements and oscillator frequencies.

```powershell
python examples/ode_discovery/paired_clock.py --out-dir ../ode_results/new_paired
python examples/ode_discovery/paired_clock.py --out-dir ../ode_results/new_paired --phase improve
python examples/ode_discovery/paired_clock.py --out-dir ../ode_results/new_paired --phase plot
python examples/ode_discovery/paired_clock.py --out-dir ../ode_results/new_overlap --phase stress --seeds 11 37 71
```

`parallel_nonlinear.py` repeats the separated-position setting with a cubic restoring force. Each arm uses the same inferred assignments, a separate validation trajectory to select the temporal and field-GP settings, and the same held-out initial states and support criterion. The direct comparison fits a temporal GP to actual assigned observations at their irregular times. The two clock pipelines project the clock-smoothed states before analytical differentiation and field reconstruction. Each `*_field.npz` can be loaded with `load_ode`.

```powershell
python examples/ode_discovery/parallel_nonlinear.py --out-dir ../ode_results/new_nonlinear
```

## Dynamics-aware assignment on overlapping Van der Pol oscillators

The predictive assignment prototype maintains a latent state and covariance for each process in each label hypothesis. It propagates both processes over every elapsed tick. At a measurement, the score for assigning it to process $k$ is the log selector-transition probability minus half the squared Mahalanobis innovation and log innovation-covariance determinant. Only the hypothesized measured process receives the Kalman update. A 24-hypothesis beam retains alternative label histories through crossings and blackouts. It returns an offline path and separate past-only assignments.

Training uses a supplied component count of two and the synthetic selector's 15–45-tick duration range to initialize blocks from observed jumps. A generic degree-three polynomial motion model is fitted to denoised consecutive observations inside those blocks. The known ODE coefficients and true switch times are available only to simulation and scoring. A shared motion ablation and position-only mixtures isolate the contribution of tracking and of distinct dynamics.

`overlap_vdp.py` uses separate 600-tick train, validation, and test records with three full blackouts at test. For reconstruction it compares the physical and cluster clock GP pipelines with a direct irregular temporal-GP baseline. Within each assignment arm the three methods receive identical labels. A known-label arm tests reconstruction with assignment uncertainty removed. The six-second autonomous rollout starts from the reference initial state, and drift errors use a fixed scoring-only training support mask.

```powershell
python examples/ode_discovery/overlap_vdp.py --out-dir ../ode_results/new_overlap_vdp
```

Use `--assignment-only` to skip the vector-field fits. The per-seed outputs include label scores, numerical ODE exports, assignment traces, and rollout plots. The two clocks in reconstruction still fit affine latent transitions. The nonlinear motion predictor is used for assignment.

## Weak-form and measured-data comparisons

`weak_baseline.py` consumes a completed `overlap_vdp.py` result directory. It integrates compact test functions over each process's contiguous observed windows and fits a sparse cubic polynomial using sequential thresholded ridge regression. Compare raw observations with physical-clock smoothed states on the same eligible windows. Each model tunes its window length, threshold, and penalty on validation rollouts. The exported polynomial uses physical units. The package of Messenger and Bortz uses its own test placement and hyperparameter routines. [Weak SINDy paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10795802/)

```powershell
python examples/ode_discovery/weak_baseline.py --source ../ode_results/overlap_vdp --out-dir ../ode_results/new_weak_comparison
```

`measured_pendulum.py` expects six cleaned CSV files from the public damped-pendulum dataset. Use the air-only setting `cond1` for `len1` and `len4` and attempts 1–3 for each length. Copy the files from `cleaned_data` at dataset commit `cbf82673641ecd65e902ad5c38a048387649a2a0` into the input directory. The script verifies the native 100 Hz clock and records the input hashes. [Dataset and license](https://github.com/EnzeXu/Damped_Pendulum_Dataset/tree/cbf82673641ecd65e902ad5c38a048387649a2a0)

```powershell
python examples/ode_discovery/measured_pendulum.py --source ../ode_results/external_damped_pendulum/source --out-dir ../ode_results/new_measured_pendulum
```

This pilot pairs independent measured trials on their elapsed-time grids and applies a synthetic observation selector. The complete recordings supply the held-out measurements for scoring. Attempts 1, 2, and 3 supply train, validation, and test. The three seeds vary the observation selector on the same physical records. The decoder can reacquire a track from its diffuse training prior if the extrapolated state or covariance becomes numerically unreliable.

The measured runner includes both raw and physical-clock-smoothed weak-form regression on the same contiguous assigned windows. Regenerate both benchmarks' summary plots and five-method rollout panels using the completed result directories. Example phase-plane plots use Van der Pol seed 37 and pendulum selector seed 11.

```powershell
python examples/ode_discovery/benchmark_figures.py --vdp ../ode_results/overlap_vdp --weak ../ode_results/vdp_method_benchmark --real ../ode_results/external_damped_pendulum/five_methods --out-dir ../ode_results/new_method_figures
```

## Independent tracking benchmark

`tracking_benchmark.py` compares the original 24-hypothesis cubic beam with 128-particle association filters using affine or cubic dynamics. The affine filter marginalizes state uncertainty with Kalman updates conditional on each sampled label history. The cubic filter uses extended Kalman updates. The particle trackers use jump-based training initialization and select a dynamics refit by unlabeled validation predictive density. Each tracker independently labels the same masked streams using the same source count, dwell prior, physical timestamps, and observation-noise scale. [Known-count particle data association](https://users.aalto.fi/~ssarkka/pub/nrbmcda-preprint.pdf)

Each tracker's labels feed the same direct temporal GP and physical-clock BNOMAD + GP pipelines. The measured arm also compares raw weak-form regression with weak-form regression on physical-clock smoothed states. The runner checks the original beam's offline labels against the archive before reusing its ODE scores. The reports score label clustering, training-aligned source identity, and autonomous rollouts from reference initial states. Use existing results from `overlap_vdp.py` and `measured_pendulum.py` as inputs and choose fresh output directories.

```powershell
python examples/ode_discovery/tracking_benchmark.py --dataset van_der_pol --source ../ode_results/overlap_vdp --out-dir ../ode_results/new_tracking/van_der_pol
python examples/ode_discovery/tracking_benchmark.py --dataset measured --source ../ode_results/external_damped_pendulum/five_methods --recordings ../ode_results/external_damped_pendulum/source --out-dir ../ode_results/new_tracking/measured
python examples/ode_discovery/tracking_benchmark_figures.py --source ../ode_results/new_tracking --out ../ode_results/new_tracking/benchmark.png
```

## Native BNOMAD assignment sensitivity to noise priors

`assignment_prior_sweep.py` uses the native physical-clock split/merge fit with up to three components and learns assignments from each training stream. It varies the fixed observation covariance `Sigma` by multiplying the pilot's calibrated covariance by 0.1, 1, 10, or 100. It initializes the learned transition noise as `Gamma = g I` with `g` in `(0.00003, 0.0003, 0.003, 0.03, 0.1)`. HDP concentration and the inference budget are held fixed.

The screen fits all prior pairs on seed 11. Each candidate's predictive negative log density is scored on a fresh, separate validation record with frozen fitted LDS and HDP parameters. An external causal MAP decoder propagates over the original timestamps and updates only the most probable component. Native training labels and frozen-decoder labels are scored separately. The confirmation uses the prior from the original ODE pilots, the best validation pair, and the best validation pair among training fits with two occupied components when that pair differs. The mask seeds and archives match the independent tracking benchmark. Use `--sigma` to screen a subset of multipliers in parallel and `--seeds` to confirm a subset of seeds. Select with `--phase select` before launching parallel confirmations.

```powershell
$priorResults = '../ode_results/new_assignment_priors'
$measuredArchive = '../ode_results/external_damped_pendulum/five_methods'
$syntheticArchive = '../ode_results/overlap_vdp'
foreach ($phase in @('screen', 'confirm')) {
    python examples/ode_discovery/assignment_prior_sweep.py --dataset measured --source $measuredArchive --out-dir "$priorResults/measured" --phase $phase
    python examples/ode_discovery/assignment_prior_sweep.py --dataset van_der_pol --source $syntheticArchive --out-dir "$priorResults/van_der_pol" --phase $phase
}
python examples/ode_discovery/assignment_prior_figure.py --source $priorResults --out "$priorResults/prior_grid.png"
python examples/ode_discovery/assignment_prior_sweep.py --dataset van_der_pol --source $syntheticArchive --out-dir "$priorResults/exploratory_van_der_pol" --phase confirm --pair 100 0.0003
```

## HDP presets with increased observation covariance

`hdp_preset_sweep.py` crosses the `balanced`, `more`, and `max` HMM presets with observation covariance multipliers of 1 and 100. It uses the same native physical-clock inference and frozen causal test decoder as the noise-prior sweep. Initial process variance stays at 0.0003 and the adaptive cap stays at three components. The runner records the resolved HMM concentrations, native training assignments, occupied component counts, and held-out scores for each mask. CLI options `--seeds` and `--sigma` allow parallel runs in separate trial directories or covariance cells.

```powershell
$hdpResults = '../ode_results/new_hdp_preset_sweep'
python examples/ode_discovery/hdp_preset_sweep.py --dataset measured --source ../ode_results/external_damped_pendulum/five_methods --out-dir $hdpResults
python examples/ode_discovery/hdp_preset_sweep.py --dataset van_der_pol --source ../ode_results/overlap_vdp --out-dir $hdpResults
python examples/ode_discovery/hdp_preset_summary.py --source $hdpResults --out "$hdpResults/assignment_scores.png"
```

## Matched affine Kalman smoothing comparison

`smoother_comparison.py` holds the earlier inferred assignments, physical timestamps, and ODE readouts fixed. One arm estimates the per-source affine transition and process covariance with six BNOMAD Bayesian updates. The other uses masked Kalman EM for 50 maximum-likelihood updates, initialized by OLS on consecutive assigned observations. Both arms run the same Kalman filter and Rauch–Tung–Striebel smoother with the same observation covariance and downstream state prior. The standard arm uses the archived inferred labels throughout. The historical `oracle_lds` helper fits whichever observation mask it receives.

The comparison replays the previous BNOMAD results, applies the same GP and weak-form candidate grids, and uses only validation observations for selecting ODE settings. The test outputs report pooled standard-deviation gap RMSE and autonomous rollout NRMSE. On Van der Pol, field errors use the scoring-only in-support region. Use a fresh output directory. The optional `--em-iterations 100` sensitivity uses the same commands with a different output directory.

```powershell
$smootherResults = '../ode_results/new_smoother_comparison'
python examples/ode_discovery/smoother_comparison.py --dataset measured --source ../ode_results/external_damped_pendulum/five_methods --assignments ../ode_results/tracking_baseline/measured --recordings ../ode_results/external_damped_pendulum/source --out-dir $smootherResults
foreach ($tracker in @('affine_particle', 'cubic_beam')) {
    python examples/ode_discovery/smoother_comparison.py --dataset van_der_pol --source ../ode_results/overlap_vdp --assignments ../ode_results/tracking_baseline/van_der_pol --tracker $tracker --out-dir $smootherResults
}
python examples/ode_discovery/smoother_comparison_figure.py --source $smootherResults --out "$smootherResults/paired_scores.png"
```

## Expanded synthetic and measured ODE benchmark

`expanded_benchmark.py` evaluates Duffing, Lorenz, a measured four-state double pendulum, and measured free decay of three flexural specimens. The runner uses the same observation gaps and validation record for every readout. A separate run using `--ensemble-only` adds the independent Ensemble-SINDy baseline. `expanded_pendulum_physics.py` refits the mounted pendulum equation structure on each matched training release. Details and source file hashes are in the [benchmark report](../../../ode_results/expanded_benchmark/REPORT.md).

Use the regular project environment plus PySINDy 1.7.5 and its pinned compatibility dependencies in a local target directory. The input folder needs `double_pendulum/DoubleDataFreeSwing_<release>_Dt_0_001.mat` for releases 1–4 and `flexural/Time_Data_Free_decay.xlsx`. The runner verifies the Git blob IDs and workbook SHA-256. [Double pendulum recordings](https://github.com/dynamicslab/MultiArm-Pendulum/tree/e99a7e13fe2adc8fc647321a156b6cb59a48a698/Datas/DoublePendulum) · [Flexural workbook](https://doi.org/10.17632/7rcph2pdf5.1)

```powershell
$odeData = (Resolve-Path '../ode_results/expanded_benchmark/source').Path
$odeOutput = Join-Path (Split-Path (Get-Location).Path -Parent) 'ode_results/new_expanded_benchmark'
python -m pip install --no-deps --target "$odeOutput/vendor" pysindy==1.7.5 derivative==0.6.3 setuptools==77.0.3
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'hdpgpc') + ';' + (Join-Path $odeOutput 'vendor')
foreach ($system in @('duffing', 'lorenz', 'double_pendulum', 'flexural')) {
    python examples/ode_discovery/expanded_benchmark.py --dataset $system --source $odeData --out-dir "$odeOutput/trials"
    python examples/ode_discovery/expanded_benchmark.py --dataset $system --source $odeData --out-dir "$odeOutput/ensemble" --ensemble-only
}
python examples/ode_discovery/expanded_pendulum_physics.py --source $odeData --out-dir "$odeOutput/physics"
python examples/ode_discovery/expanded_benchmark_figure.py --source $odeOutput --out "$odeOutput/benchmark.png"
```

### Repeat the full data-driven comparison across more seeds

`run_full_benchmark.py` runs all eight data-driven pipelines on Duffing, Lorenz, the measured double pendulum and the measured beam. It locates the existing measured inputs and PySINDy installation under `../ode_results/expanded_benchmark` by default. Use `--source` and `--vendor` to override their locations. Run the script with the project Python environment.

On Windows, install the vendored dependencies from the same account that runs the benchmark, or use a vendor directory whose files inherit the project's permissions. A PySINDy import that lists a directory and reports missing APIs can indicate that the launching account cannot read `pysindy/__init__.py`.

```powershell
python examples/ode_discovery/run_full_benchmark.py --n-seeds 20 --jobs 4
python examples/ode_discovery/run_full_benchmark.py --datasets lorenz double_pendulum --seeds 11 37 71 101 131 --jobs 2 --out-dir ../ode_results/lorenz_double_robustness
```

For Duffing and Lorenz, each seed regenerates the initial conditions, measurement noise, masks, and randomized fits. For each measured dataset, every seed repeats all three fixed release splits or specimens. Additional seeds vary the masks and randomized fits on those recordings. The runner reuses completed cases in the same output directory. Each rerun summarizes the seeds and datasets in that command, so increasing `--n-seeds` extends an earlier consecutive-seed run.

Results are saved under `../ode_results/expanded_benchmark_robustness` by default. `summary.csv` and `summary.json` report completion counts and the median and quartiles of successful rollout NRMSE. The measured datasets also have per-fold rows. `benchmark.png` shows the aggregate comparison. Case directories contain the saved equations, rollouts, gap scores, and fit times. Model validation and rollout failures count toward the trial total. A case interrupted before it finishes is retried on the next invocation.
