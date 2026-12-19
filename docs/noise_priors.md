# Observation and process noise defaults

## Data-driven base: the runners' default since 2026-12

The experiment runners now default to `--noise-base d0` on dynamic arms that have a
calibrated affine map (PCA, autoencoder, MFA, SFA and linear-prediction codes).
`fit` then estimates the prior centres from the data it receives:

1. Map the observations to latent codes, z = C⁺(y − offset), with the initial map C.
2. Group rows that share a regime with a diagonal Gaussian mixture chosen by BIC.
3. From within-regime one-step increments Δ (jumps beyond 16× the median squared
   norm are dropped), form D0 = mean ΔΔᵀ and D1 = sym(mean Δ_tΔ_{t−1}ᵀ).
4. Set Γ̂ = floor(D0 + 2 D1) and Σ_base = C D0 Cᵀ + c (I − C C⁺), where c is the
   mean out-of-span residual variance.

The prior centres become **Σ = σ·Σ_base** and **Γ = γ·Γ̂**. For a random walk
observed with noise R in code space, D0 = Γ + 2R and D1 = −R, so Γ̂ recovers Γ.
σ and γ therefore mean the same in every domain: the predictive spread (mostly σ)
sets how finely clusters split, and the ratio γ/σ sets how much of the observed
change the dynamics explain (the Kalman memory). Typical uses:

| Goal | σ | γ |
| --- | ---: | ---: |
| Default, fast-changing codes (MIT-BIH, flutter, XJTU-SY, synthetic images, CalMS21) | 1 | 0.1 |
| Default, slowly drifting codes (expression, image sequences) | 0.01 | 0.1 |
| Fewer, broader clusters | 10 | 0.1–1 |
| Trajectory clusters in highly dynamic data (MoCap) | 0.1 | 1 |

σ is also the main control of granularity, separate from the HDP preset. The
preset (`less` … `max`) sets how freely the transition prior keeps states at a
given resolution, and σ sets that resolution. Under `max`, lowering σ from 10
to 0.01 raised the number of states in all 18 recordings of the 2026-12
calibration. The extra states mostly split known activities, which lowers ARI
even when they are meaningful. See
[HDP presets: two controls](hdp_presets.md#two-controls-the-preset-and-the-observation-multiplier).

The defaults come from the 2026-12 D0 screens. MIT-BIH autoencoder codes reach
ARI 0.69 at (1, 0.1) and 0.73 at (10, 0.1). Expression codes need σ = 0.01: at
σ ≥ 1 zebrafish collapses to one cluster. CAS-Colon, CalMS21, flutter and XJTU-SY
have no D0 evidence yet; their defaults follow the closest studied domain.

An explicit `--sigma-prior` or `--gamma-prior` replaces only the multiplier it
names. When unset, the runner's d0 multiplier applies, not the numbers printed
as the flags' defaults. Those numbers remain the `given` centres for:

- static arms (A fixed at 0), which have no one-step change to measure and always
  keep `given`;
- arms without a calibrated affine map, such as GP waveforms and aligned runs,
  which keep `given` unless `--noise-base d0` is passed explicitly;
- every arm under `--noise-base given`.

An explicit value applies to both arms of a mixed invocation, such as the
expression runner's independent and dynamic configurations. Pass
`--noise-base given` to reproduce runs, workflow examples and tuned values from
before 2026-12, which all used the given centres described below. The resolved
matrices are reported by `noise_prior_`, `runtime.json` and `noise_prior.npz`.
In the Python API the base is `HDPGPCConfig.noise_prior`
(`NoisePriorConfig(base='d0', sigma=..., gamma=...)`), and its default stays
`given`: only the runners changed.

## Given centres

Starting with the 2026-11-04 default update, both noise-prior defaults are **0.1**:

- Core typed configuration: `GPEmissionConfig.ini_sigma` and
  `DynamicsConfig.ini_gamma`.
- Low-level dynamic covariance initialization: `Sigma=0.1 I`, `Gamma=0.1 I`.
- All dataset CLI parsers: `--sigma-prior 0.1 --gamma-prior 0.1`, including
  every representation and both Xenopus clutches.

Common values are owned by `hdpgpc._defaults`. Explicit constructor arguments,
saved recipes, CLI flags and caller-supplied parser defaults still override them.
The HDP concentration `HDPConfig.gamma` is a separate assignment parameter;
its presets are unaffected.

### Previous defaults

| Entry point | Previous sigma prior | Previous gamma prior |
| --- | ---: | ---: |
| Typed core configuration | `None` (required explicitly) | `None` (required explicitly) |
| Low-level dynamic initialization | 0.25 | 0.01 |
| MIT-BIH waveform runner | 50 | 10 |
| MIT-BIH PCA runner | 1 | 10 |
| MIT-BIH autoencoder entry script | 1 | 0.1 |
| Daphnet waveform runner | 0.1 | 0.1 |
| Daphnet calibrated representations | 1 | 0.1 |
| UCR runners | 0.001 | 0.001 |
| Expression MFA runners | 0.001 | 0.01 |
| Expression PCA/autoencoder runners | 1 | 0.01 |
| Xenopus autoencoder entry script | A: 0.01; B: 0.005 | 0.1 |
| CAS-Colon runners | 1 | 0.01 |
| Flutter runner | 1 | 1 |
| XJTU-SY runners | 0.1 | 0.1 |
| Synthetic LDS image clustering | 1 | Truth-informed calibrated variance |

### Meaning of the value

For ordinary GP waveform models, these inputs initialize covariance variances,
typically as a scalar times identity. They are not standard deviations and are
not squared. For calibrated affine representations, sigma-prior multiplies the
calibrated observation covariance. UCR also uses gamma-prior as a multiplier of
calibrated latent/process covariance. Other runners generally use gamma-prior
as a per-coordinate process variance. Additional explicit calibration/noise
scales continue to apply. See [experiment workflows](experiment_workflows.md).

The default does not replace supplied covariance matrices or change a model's
structural policies: static dynamics retain Gamma=0; independent MFA factors
retain their fixed Gamma=I convention. A default of 0.1 therefore does not mean
every fitted or calibrated covariance matrix equals `0.1 I`.

Explicit historical tutorial/reference recipes and frozen numerical fixtures
retain their stated values. Historical initializer regression workloads now
supply their old 0.25/0.01 values explicitly; separate tests verify the new
defaults, actual core initialization, calibrated scaling and CLI overrides.

See [fast prior screening](prior_screening.md) for the opt-in `--screen-priors` workflow, which estimates and tests joint prior pairs without a full-data fit. Under the d0 base it screens the round multipliers {0.01, 0.1, 1, 10}.
