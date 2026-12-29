# Which BNomad components help?

Links under `benchmarks/` point to local experiment outputs. See the [reproduction guide](README.md) for the required runs.

**Keep native affine Koopman as the reference.** There is evidence for state-dependent exit timing, separate trajectory clocks and predictive feature selection. These effects occur under different conditions. For the next extension I would prioritize an interpretable orientation of the existing subspace and an optional predictive projection with a model for the discarded directions.

[Reproduction and objective](README.md) · [Per-fit scores](../../benchmarks/predictive-koopman/all.csv) · [Predictive feature plot](../../benchmarks/predictive-koopman/predictive.png)

I ran 486 distinct fits at package revision `460e450`. Of those, 400 reached the stable-assignment criterion, 60 stalled and 26 reached the iteration cap. All scores are retained. The synthetic comparisons have six paired seeds per condition. MoCap has six sequences, one fit per sequence and configuration. Separate from these fits, I rescored 15 existing worm runs and used the previous matched gate study. These are exploratory effect sizes with no tuning or independent validation on additional real datasets.

## 1. Recurrence has a specific job

The persistence gate uses the continuous state to decide when to redraw. The HDP row still selects a destination. To isolate state dependence, compare against a constant gate with the same clock.

- In the [earlier paired soft-assignment study](../../benchmarks/merged-synthetic/report/README.md), the affine gate increased boundary F1 within three frames from .828 to .950 with the driver visible. The same schedule with an independent replacement driver changed from .828 to .805. The difference in gains was positive on all four seeds. Both controls allowed up to 25 refinement sweeps, with different stopping checks. This is the cleanest mechanism test.
- On [five Kato worms](../../benchmarks/predictive-koopman/worms.csv) the mean one-second F1 rose from .293 to .317, but ARI fell from .318 to .289 and switches increased from 113.6 to 146.0. Worm 1 improved on both metrics (ARI .242 → .398, F1 .202 → .282). Worms 3 and 4 improved on F1 alone. Worms 2 and 5 deteriorated on both. All 15 archived configurations match within each worm except the gate, and all reached the stability criterion. The ungated mean was .311 on both metrics.
- On [MoCap6](../../benchmarks/predictive-koopman/mocap.csv) with the shared clock, recurrence changed affine ARI from .641 to .636 and F1 from .469 to .477. Only 13_29 improved on both, with a small ARI gain of .009. On the cluster clock, the mean ARI changed from .697 to .690 and F1 from .622 to .607. There is no consistent recurrence gain here.

Use recurrence when the measured state contains information about imminent exits. Compare boundary accuracy, false switches and partition quality separately. A recurrent advantage in retrospective segmentation does not by itself establish prospective prediction of exits.

## 2. Clocks change what a transition means

In the shared model a new regime advances the same continuous state from the preceding instant. The cluster clock links a regime's successive visits. The jump clock restarts its trajectory on entry. The following comparisons use affine Koopman and no persistence gate. Entries are mean ARI.

| Record | Shared | Cluster | Jump |
|---|---:|---:|---:|
| Continuous state, changing direction | **.857** | .086 | .176 |
| Independent state at each entry | **.801** | .047 | .071 |
| Paused trajectory resumes on return | **.723** | .027 | .082 |
| Rapid switching, one evolving stream | **.269** | .001 | .004 |
| Interleaved independent streams | **.471** | .298 | .354 |
| MoCap6 | .650 | **.717** | .670 |

[Clock pairs](../../benchmarks/predictive-koopman/clocks.csv) · [Interleaving pairs](../../benchmarks/predictive-koopman/interleaved.csv)

The largest shared-clock gain occurs when the physical state continues across switches. The shared clock also wins when the generator resets or resumes, so this experiment does **not** show identification of the true generating clock. In the interleaved case the cluster clock achieved better exact boundary F1 than shared (.728 vs .617). With independent assignment weights the two ARIs were almost identical (.375 cluster vs .372 shared). The K-means reference with the true K scored .177.

On MoCap the cluster clock improved affine F1 from .475 to .682 relative to shared. In particular 13_30 improved from .536 to .702 ARI and 14_20 from .704 to .871. Only two of six ungated affine cluster-clock fits met the stability criterion. The current ranking includes optimization effects.

## 3. Nonlinear emissions occasionally help

These are matched comparisons on the same six MoCap records, with identical proposals and noise multipliers. Each entry is ARI / one-second F1.

| Emission | Shared, recurrent | Cluster, ungated |
|---|---:|---:|
| Native affine Koopman | .636 / .477 | **.717** / .682 |
| Zero-feature linear code | .643 / .604 | .682 / **.750** |
| Adaptive | .667 / .607 | .697 / .731 |
| Deep | **.678 / .656** | .642 / .687 |

The deep model beat native affine on shared-clock ARI for five of six sequences. Against the matching zero-feature code the adaptive gain was .024 ARI and .003 F1 on shared, and .015 ARI with a loss of .019 F1 on the ungated cluster clock. Native affine and the zero-feature code have different observation likelihoods. Attribution of any difference to nonlinear features requires the latter control. The shared recurrent comparison had six stable fits for each of the four arms. The cluster-clock comparison had 2, 0, 1 and 2 stable fits respectively.

The [previous curved-sensor pilot](../domain_pilots/FINDINGS.md) also found substantial nonlinear reconstruction gains with inconsistent segmentation benefits. These results argue for retaining nonlinear controls while prioritizing simpler extensions.

## 4. A predictive energy can select the right signal

The pilot uses a whitened encoder and a tied linear prediction objective. Each representation is learned before BNomad segmentation. The data include two rotating coordinates and a third coordinate that influences the switching probability. Three independent high-variance channels compete for the three available latent dimensions. The full design is in [the protocol](README.md).

| Representation and inference | Clean ARI | White distractors ARI | Slow distractors ARI | White driver R² |
|---|---:|---:|---:|---:|
| Native affine | .944 | −.014 | .024 | .320 |
| PCA coordinates | .929 | .000 | .020 | −.022 |
| One-step predictive loading on raw sensors | .944 | .295 | .053 | .980 |
| One-step predictive coordinates | .934 | .935 | .053 | .980 |
| Multi-step predictive coordinates | .930 | .916 | .047 | .978 |
| Lagged spectral coordinates alone | .933 | .936 | .060 | .980 |

ARI uses training-record segmentations. Driver R² measures a linear readout of the deterministic encoder on a second independent trajectory with the same sensor map. For white distractors, the one-step coordinate model scored between .896 and .967 ARI across seeds. Changing from the frozen loading to fitting the same coordinates directly raised F1 from .092 to .776. The model input, likelihood and D0 calibration change in this comparison. The readout alone cannot tell us what the smoother used.

The spectral control uses just the leading eigenspace of the symmetrized lag product, before numerical optimization. Its performance removes the case for attributing the white-noise result to the optimizer. MoCap shared-clock recurrent ARI was .636 for native affine, .609 for PCA coordinates, .540 for one-step coordinates, .617 for multi-step coordinates and .508 for spectral coordinates. A predictive initialization followed by the usual rotation update achieved .607. There is no evidence for replacing the real-data default.

**Failure under slow drift.** On six new seeds we penalized cross-correlation across a 24-frame lag. Slow-distractor ARI rose from .023 to .547 in all six paired comparisons, and F1 rose from .035 to .429. Oscillator readout R² rose from −.243 to .657, while driver R² remained negative (−.247 with the penalty). Code prediction NMSE got worse, from .141 to .471. The more predictable signal had been largely irrelevant to the switching task. Long-lag decorrelation could also discard meaningful slow dynamics. Treat this as a targeted sensitivity check.

[All energy comparisons](../../benchmarks/predictive-koopman/energy-means.csv) · [Fresh-seed drift results](../../benchmarks/predictive-koopman/drift.csv)

## 5. Interpretability and variational inference

Let Z be row-oriented latent codes. For any orthogonal R, the pair (Z R, Rᵀ A R) has exactly the same prediction loss as (Z, A). Whitening prevents collapse while leaving this ambiguity. A simple diagnostic is to diagonalize the symmetric lag-one cross moment inside the fitted subspace. This requires no labels. On the clean control, the best individual native encoder coordinate explained .861 of the driver variance out of sample before orientation and .971 afterward. A readout using all three reached .986. The strongest single coordinate was selected with training ground truth solely for evaluation. Tied eigenvalues leave subspaces ambiguous and signs require a convention. [Coordinate audit](../../benchmarks/predictive-koopman/axes.csv)

For an interpretable view of a fitted model, rotate the latent means, covariances, transition matrices, offsets, gate slopes and decoder consistently. For a rotating pair report its two-dimensional plane, angle and decay. The experiment above evaluated only the encoder readout. It did not refit a uniquely identifiable physical state.

**Recommended next model.** Fit a predictive signal subspace with an explicit shared model for the remaining directions. In a complete whitened basis, rotate the observations into predictive coordinates u and residual coordinates v. Give u the switching linear model. Give v a stationary shared nuisance model. For fixed orientation and independent nuisance parameters, the log density of v is constant across partitions. BNomad can use the current Gaussian smoother and assignment updates on u. Include the residual likelihood and the whitening Jacobian when evaluating the full observed-data model. For truncated whitening account separately for discarded dimensions.

If learning the orientation jointly, the existing rotation objective and split/merge score need a consistent update. An external energy penalty creates a regularized criterion. Calling it the original variational bound would require a generative derivation. A practical first comparison would freeze the spectral projection, then compare against a soft regime-weighted multi-step predictor. Estimate the latter from training contexts with uncertain switches and evaluate on independent future observations. A hard partition recycled as a training target could reinforce early incorrect splits.

## Relation to previous work

[Richthofer and Wiskott's Predictable Feature Analysis](https://arxiv.org/abs/1311.2503) already selects predictable signals under an explicit predictor. [Wu and Noé's VAMP](https://arxiv.org/abs/1707.04659) supplies the broader Koopman and lagged-covariance framework. [V-JEPA](https://arxiv.org/abs/2404.08471) motivates predicting representations, while [Ruiz-Morales et al.](https://arxiv.org/abs/2511.09783) directly connect time-series JEPA objectives to Koopman invariants in an idealized setting. This pilot uses tied linear projections with explicit whitening. It includes no masked neural target encoder or moving-average teacher. A potential contribution lies in separating predictable nuisance variation from regime-specific dynamics under posterior uncertainty. The connection between predictive embeddings and Koopman operators is established prior work.
