# Unreleased

- Fixed online HDP counts and growth, sticky scoring of the inactive slot,
  the legacy cluster limit and HMM inference under extreme score differences.
  Online assignments and sticky model selection can change. Dimension scaling
  of the LDS KL term remains enabled by default.
- Shared the streaming commit path, fixed multi-output and initial GP warp
  handling, and exposed `selected_outputs_` for channel reduction. Streaming
  reduction requires an initial fit batch.
- Preserved offline observation history across limited learning calls, checked
  fixed prediction grids, and surfaced failures in retained latent scores.
- Corrected device placement in GP inference, ML transition scoring and
  integer inputs to affine decoders. Reduced unnecessary trajectory copying
  in physical-clock proposals.
- Unified LDS regression statistics, corrected the orientation and number of
  retained transitions, and fixed static smoothing and prior reset scores.
  ML fits and explicit full-data posterior updates can change.
- Reduced redundant online HDP transfers, GP copies and fast proposal scoring.
  Optional `online_history_limit` bounds the number of saved prefix snapshots.
- Shared experiment settings across four builder families, propagated UCR
  representer selection, recorded `runtime.json` and serialized CSV updates.
- Added `NoisePriorConfig` (`noise_prior` section) and the runner flag
  `--noise-base d0`. With `d0`, `fit` estimates the LDS noise prior centres from
  its own data: within-regime one-step increments of the latent codes give D0,
  Σ = σ·(C D0 Cᵀ + c P⊥) and Γ = γ·floor(D0 + 2 D1). `--sigma-prior` and
  `--gamma-prior` then mean the same multipliers in every domain. Recipes
  without the section serialize and fit as before (`given`). Static arms keep
  their own centres. The resolved prior is reported by `noise_prior_`,
  `runtime.json` and `noise_prior.npz`.
- The experiment runners now default to `--noise-base d0` on dynamic arms with a
  calibrated affine map. Unset multipliers are 1 and 0.1 (expression and image
  sequences: 0.01 and 0.1); explicit `--sigma-prior`/`--gamma-prior` replace
  them. GP waveform and static arms keep `given`. Pass `--noise-base given` to
  reproduce earlier runs. `HDPGPCConfig.noise_prior` still defaults to `given`.
  Run settings record the d0 multipliers used, so spelling out a default does
  not change a run's identity.
- `--screen-priors` under the d0 base estimates the bases once on the whole
  series and screens the powers of ten in [0.01, 10] without refinement.
  Recommendations name the base (`--noise-base d0 ...`).
- Added an opt-in persistence gate for the HDP-HMM (`HDPConfig.persistence_gate`,
  `--persistence-gate`). `recurrent` lets each regime's probability of being left
  depend on its latent state; `constant` is the control with one probability per
  regime. It replaces `kappa` and needs offline `split_merge` with affine
  observations. The default omits gate settings from stored recipes.
  With `shared-clock`, the recurrent gate and Gaussian trajectory now update
  each other. Check `split_merge_convergence_['gate']` for convergence of the
  retained fit. See `docs/persistence_gate.md`.
- **Corrected the HDP-HMM score.** The bound and the stick update included the
  transition row of a cluster that does not exist. With `max` this added about 7 to 8
  nats per extra cluster. HMM results can change, mostly with `max`, which now finds
  slightly fewer states where the evidence is weak. Independent labels are unaffected.
  See `docs/hdp_presets.md`.
- Added the opt-in `shared-clock` (`DynamicsConfig.clock`, `--dynamics-clock shared-clock`):
  one latent path common to all clusters, whose dynamics the active cluster selects
  (a switching linear dynamical system). It needs offline `split_merge` with a fixed or
  Koopman affine decoder. `HDPGPC.shared_path_` and `shared_path.npz` hold the path. The
  other clocks give the same results as before. See `docs/shared_clock.md`.
- **Changed the HMM values of the HDP presets.** All presets now share
  `gamma=1` and `startAlpha=1`, and `transAlpha` is 30 / 10 / 3 / 0.01 for
  `less` / `balanced` / `more` / `max`. `max` is unchanged. The sticky variants
  keep their base values and add `kappa=1000` (`balanced_sticky`,
  `more_sticky`) or `kappa=10000` (`less_extra_sticky`, `more_extra_sticky`).
  - **Why.** The earlier `less`, `balanced` and `more` (`gamma` or `transAlpha`
    of 100 or more) gave a single state in most recordings under the d0 base.
  - **Evidence.** In 1,314 calibration fits, the new presets never fell out of
    order in 52 of 54 comparisons. `more` often ties with `max`.
  - **Granularity.** The observation multiplier `--sigma-prior` remains the
    main control for finer states.
  - **What changes.** Runs with any preset other than `max` under HMM
    assignments, including the runners that default to `balanced` or `more`
    (expression, image sequences, flutter, XJTU-SY, synthetic images, MIT-BIH,
    Daphnet, Xenopus). Independent-label presets (UCR) are unchanged.
  - **Reproducing older runs.** Pin the earlier values with
    `HDPConfig(gamma=..., trans_alpha=..., kappa=...)`; see
    `docs/hdp_presets.md`, which gives the old table.
  - **Left-to-right fits.** With these presets (other than `max`), the default
    `quadrature` stick solver is much slower. Use
    `--ordered-hdp-solver row_ratio`; see `docs/transition_topology.md`.

# 0.3.0 — native implementation migration

- Added default combined offline candidate search with per-family quotas for
  `score_guided` (the original fit-score search), `noise_aware`, and `dynamics`.
  Dynamics screening compares regularized conditional operators and innovation
  covariance, using clock-correct transitions in a common coordinate frame.
  Quotas deduplicate proposals, redistribute unused slots and respect the total
  exploration budget. `proposal_family_weights` controls relative allocation;
  old candidate name `legacy` aliases `score_guided`. Optimizer names, posterior
  updates, configured model dimensions and native acceptance scores are retained.
  Reports include screening dimensions and family allocation diagnostics.

- Fixed hard state/transition consistency through shared assignment helpers.
  Offline and standard online pairs now follow the committed labels; forced
  assignments update incoming pairs before learning, including fast online.
  Reload/continuation and ordered decoding share the same construction, and
  older hard fast-online caches are repaired once. Marginal label selection,
  soft HMM calculations and model arguments are retained; corrected counts can
  change learned transitions and clustering results.

- Added opt-in sigma/gamma prior screening with one frozen representation,
  short native fits, pre-update predictive validation, adaptive refinement,
  fit/time budgets and shared experiment reports. Both priors default to a
  five-point logarithmic grid over 1e-3–10.0, with five clips of up to 128 training
  and 32 validation observations, 60 total pilot fits and a 120-second budget
  including local refinement and repeat checks. Explicit
  ranges and budgets remain available. Plots use a common first-clip score for
  grid colors and a separate confirmation/selection panel. Normal inference is
  unchanged.

- Reconciled bundled MIT-BIH record 203 with the corrected reference by source
  sample: removed one obsolete artifact window/label and retained 2,979 paired
  beats. Saved annotation sample positions now propagate into record reports
  and data fingerprints; the unavailable filtered beat is documented.

- Fixed determinism verification to use the same case-relative baseline paths
  as unit tests and report exact per-case differences. Repeated captures still
  require byte-for-byte equality.
- Verified reduced-grid query covariance at the reference fitted white-noise
  value, accounting for the exact diagonal noise term while retaining the
  original residual covariance and prediction checks.

- Added opt-in offline latent-trajectory plots to MIT-BIH waveform, PCA and
  autoencoder scripts through the shared record runner, with both dynamics clocks.

- Fixed initial GP-prior recognition after kernel cloning so machine-rounding
  differences cannot add an unintended LDS prediction step. Added a one-ulp
  regression and retained the learned-covariance evolution check. Portability
  checks cover fitted noise metadata and saved warp optimizer controls while
  retaining scientific-output and exact-repeat checks.

- Standardized core and all dataset-runner sigma/gamma noise prior defaults to
  0.1, including Xenopus clutch defaults. Explicit recipes and fixed covariance
  policies retain their specified values; see docs/noise_priors.md.

- Audited current documentation, tutorials, repository URLs and bibliography;
  added an offline link/metadata check to installed-package validation.
- Scoped float32 covariance and optimized GP log-kernel fixture tolerances to
  observed cross-CPU rounding; model priors and frozen reference data are unchanged.
- Improved CI failure visibility and upgraded GitHub actions to Node 24.
- Accounted for Python 3.10 exception wording and Windows alignment optimizer
  trace/control precision while retaining scientific output checks and exact
  repeated-capture requirements.

- Added XJTU-SY Fourier/Haar example scripts through the shared runner, with
  channel-wise calibration-energy rank selection, paired Fourier coefficients,
  basis provenance, and physical-clock experiment defaults.

- Added opt-in physical-clock latent dynamics on a regular shared sampling grid,
  with prediction-only propagation, gap smoothing, clock-aware statistics and
  global process-prior scoring. Cluster-clock and the pinned reference recipe
  remain unchanged by default. All experiment builders expose the clock flag.

- Added XJTU-SY raw-acquisition-window PCA/autoencoder clustering with explicit
  acquisition clocks, bounded per-bearing downloads, terminal-inspection
  references and standard unlabeled artifacts. Shared transition diagnostics
  are reused by flutter and bearing experiments.
- Added checksum-pinned flutter motion loading and a raw-window autoencoder
  experiment with shared calibration, unlabeled clustering reports and
  variational transition-stability diagnostics. Shared affine configuration is
  reused by flutter and expression experiments.
- Added zebrafish and Xenopus PCA/autoencoder entry scripts using the shared
  expression workflow, fixed calibrated decoders, and standard artifacts.
- Added dense Xenopus GSE65785 expression experiments with separate clutches,
  unsmoothed all-gene inputs, published sample QC and explicit reference-label
  provenance. Zebrafish and Xenopus share expression configuration/execution.
- Added an all-gene zebrafish temporal expression-state experiment with
  versioned/checksummed count loading, shared experiment arguments/results,
  and paired independent-factor/HMM versus dynamic-factor/HMM configurations.
  See docs/zebrafish_workflow.md.
- Added opt-in left-to-right transition topology for CPU offline split/merge:
  reduced-simplex hierarchical priors/ELBO, ordered messages and joint decoding,
  temporal boundary splits and adjacent merges. See docs/transition_topology.md.
- Added learned affine factor-analysis observations through the native HDPGPC
  state and inference strategies, with independent factors by default, optional
  LDS evolution, and a CAS-Colon example. See docs/mfa_emission.md for the
  mathematical formulation, supported policies and validation status.
- Removed legacy model/GP/warp modules and compatibility exports. Old import and pickle paths intentionally break.
- Native typed state composes cluster lifecycle, HMM messages, objective scoring and output weighting from their owning modules.
- GP prior/prediction, training, and GPyTorch models are owned by emissions; alignment directly exports its native AMTGP class.
- Engine entry points are `OnlineInference.update/update_fast` and `OfflineInference.fit/classify_batch/fit_labels`.
- Removed flat configuration adapters. Alignment policy `gp` replaces the serialized default token `legacy`; scientific defaults are unchanged.
- Kept the numerical fixtures, tolerances, algorithm order, optimizer settings and known failure cases unchanged.
- See docs/documentation_audit.md for current validation and
  docs/migration_0_3/report.md for the initial migration measurements.

# Changelog

## 0.2.0 — release preparation (not yet published)

- Added eight public-API, real-record Colab tutorials, shared plotting/loading
  helpers, an uploadable isolated-install bundle and automatic repeated execution.

- Added a typed, serializable configuration and minimal `HDPGPC.fit/update` API.
- Isolated emissions, dynamics, alignment, HDP calculations and inference schedules
  while retaining legacy imports and characterized update ordering.
- Added deterministic small characterization fixtures, exact inference traces,
  integration tests, public API examples and package-install verification.
- Added Python 3.10–3.12 dependency bounds, optional dataset/notebook dependencies,
  wheel/sdist metadata, CI, citation and reproducibility guidance.
- Extended installed-package gates to invoke the console entry point and all five
  standalone examples in isolated Python processes, without checkout imports.
- P01 (`7d259c4`): scalar warp control lookup prepared once per call; paired CPU
  runtime reduced 5.39–9.04%, with exact captured results. No peak-memory saving.
- P02: reuse temporary nongradient HMM message rows; measured post-startup online
  runtime reduced 4.22–5.53%, with exact states and original autograd/subclass fallback.
- No old API is deprecated. Existing unsupported online multi-output/warping
  paths remain documented; no inference formulas were changed for packaging.

## Earlier research implementation

Historical metadata declared 0.1.0 while the README already advertised 0.2.0.
This preparation makes the version consistent. It does not invent a historical
release date, publication DOI, or claim that an unpublished release was uploaded.
