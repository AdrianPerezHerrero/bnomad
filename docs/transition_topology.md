# Ordered transition topology

`HDPConfig.transition_topology` selects the assignment topology:

- **`ergodic`** (default): the existing unrestricted model and inference paths.
- **`left_to_right`**: start in stage 0, remain there or advance to stage 1,
  then remain or advance to stage 2, and so on. No backward transitions or skips.

Each inferred stage occupies one contiguous interval in the decoded path. An
appearance can recur, but it must belong to a new stage; anatomical majority
labels may therefore repeat across different stage IDs. Increasing kappa
encourages persistence. It does not guarantee a minimum duration; conditional
on a row's stay probability, durations remain geometric.

## Configuration

```python
from hdpgpc.config import HDPConfig, InferenceConfig

hdp = HDPConfig(
    hdp_hyp='more_extra_sticky',
    hmm_switch=True,
    transition_topology='left_to_right',
)
inference = InferenceConfig(
    schedule='offline',
    offline_strategy='split_merge',
    hard_assignments=False,
    it_limit=30,
)
```

Use these sections in the ordinary `HDPGPCConfig`. Old serialized configurations
without a topology field resolve to `ergodic`. Emission and LDS configuration
remain independent of the assignment topology: PCA, MFA, fixed affine decoders
and ordinary GP observations use their existing filtering and matrix updates.

For CAS-Colon:

```bash
python examples/cas_colon_pca_clustering.py --records 1 --transition-topology left_to_right --offline-strategy split_merge --hdp-preset more_extra_sticky
```

The global stick update uses `row_ratio` by default; see
[the global stick solver](#global-stick-solver) below.

For MFA with independent latent factors but ordered assignments:

```bash
python examples/cas_colon_mfa_clustering.py --records 1 --hmm-switch --transition-topology left_to_right --offline-strategy split_merge
```

Add `--dynamic` to the MFA command to learn A/Gamma. Selecting an ordered
assignment prior does not itself require or change latent LDS evolution.

## Global stick solver

The global Beta sticks have no conjugate update under the ordered prior, so
each update maximizes this model's ELBO contribution numerically with
L-BFGS-B. Two solvers do this:

| Solver | How it evaluates the objective and gradient | Used by |
| --- | --- | --- |
| `row_ratio` | Exactly, by Fourier inversion of the characteristic function of each row's stay log-odds, with analytic derivatives | Default since 2026-12, in the runners and in `InferenceConfig` |
| `quadrature` | Gauss-Jacobi/adaptive integration of each row, with finite-difference gradients | Recipes saved before 2026-12; the `row_ratio` fallback |

**How `row_ratio` works.** Row i stays with prior weight `r_i`, and
`logit(r_i) = logit(V_i) - log(V_(i+1))` for the sticks `V_i` and `V_(i+1)`.
For independent Beta factors, the characteristic function of that log-odds is
a product of Gamma-function ratios. Inverting it on a grid gives each row's
expected log prior together with its derivatives in the Beta shapes. The grid
is bounded by tail bounds and refined until its spectrum has decayed.

Every update is then re-evaluated on two finer grids. It is kept only if:
- its value agrees within 1e-7 and its gradient within 1e-6;
- it improves on the starting point.

Otherwise the update is repeated with `quadrature`. An audited improvement can
stop at the optimizer's iteration limit, and the solvers can lead to different
accepted splits or merges.

**Why it became the runners' default (2026-12).** The study compared the
solvers on 18 recordings (MoCap, generated switching series and package
synthetic workloads), the Xenopus example and three CAS-Colon records:
- **Same optimum or better.** 204 stick updates captured from real fits were
  re-solved by both solvers from the same state. `row_ratio` reached at least
  the `quadrature` objective in all 204. It improved on the starting point in
  201, against 139 for `quadrature`.
- **The `quadrature` evaluator can be wrong.** In five problems where the
  evaluators disagreed, an
  independent 2-D adaptive integration over both sticks agreed with the
  `row_ratio` evaluator to about 1e-6. The `quadrature` evaluator was off by
  up to 81. In two of those problems the `quadrature` solver had accepted a step
  whose apparent gain was only its own integration error.
- **Whole fits.**
  - At `max`, `quadrature` finished on only four recordings. On those, both
    solvers gave identical labels and scores.
  - With the earlier `more` values (21 pairs), the median ARI between the
    solvers' labels was 1.00. `row_ratio`'s final score was equal (9) or
    higher (12) in every pair.
  - With the earlier `balanced` values, `quadrature` kept a single state in 11
    of 16 recordings. `row_ratio` found 2–7 states there, with a higher final
    score in 12 of 16.
- **Speed.** Per update, `row_ratio` was a median 32× faster.
  - Under `quadrature`, 14 of 18 recordings, and all four runner jobs, did not
    finish within 45 minutes at `max`.
  - `row_ratio` fits took a median of about 4 minutes at every preset.
- **Robustness.** 0.16% of `row_ratio` updates fell back to `quadrature`, and
  13% stopped at the iteration limit after an audited improvement.

`row_ratio` is the default of the runners' `--ordered-hdp-solver` and of
`InferenceConfig.ordered_hdp_solver`. To reproduce runs from before 2026-12:
- **Runners:** pass `--ordered-hdp-solver quadrature`.
- **Python:** set `InferenceConfig(..., ordered_hdp_solver='quadrature')`.
- **Saved recipes** replay unchanged. A recipe without the field means
  `quadrature`, the solver of every recipe saved before 2026-12. A recipe saved
  now records `row_ratio`; one that uses `quadrature` still omits the field.

With ergodic topology the solver is inactive, and either value is valid in
Python. The runners then record `quadrature`, and passing
`--ordered-hdp-solver row_ratio` explicitly is an error.

```bash
python examples/cas_colon_mfa_clustering.py --records 14 --dynamic --hmm-switch \
  --transition-topology left_to_right --offline-strategy split_merge
```

`results.json` and `model.ordered_hdp_diagnostics_` report the number of direct
updates, fallback reasons and solver stops without convergence across all fit
branches. The experiment records the solver setting in `settings.json`.

**One integrator per fit.** The solver also integrates the row posterior and
the HDP term of the split/merge score, so the stick update, the posterior and
the score share one objective.
- **With `row_ratio`.** Each row's E[r_i], E[1 - r_i] and expected log
  normalizer come from the same inversion. Two grids must agree within 1e-7,
  or the row uses the quadrature. The 2026-12 study captured 972 states (1,296
  rows) from real fits:
  - no row fell back;
  - the HDP term matched the stick objective within 3e-12;
  - the rows took a twelfth of the quadrature's time. Rows are cached and are
    a small part of a fit, so whole fits take about as long as before.
- **Before this change.** The posterior and score used the quadrature with
  either solver. The study's worst case was a 13-stage state with very
  concentrated sticks, visited by a MoCap fit. There the quadrature HDP term
  was off by 9 at order 128 and by 81 at order 256. The row-ratio term is
  within 2e-6 of the independent integration.
- **Whole fits.** Ten study fits were re-run with and without this change.
  - Nine gave identical labels and scores.
  - The MoCap fit that visited the 13-stage state still ended with 12 stages
    (ARI 0.993 between versions). Its quadrature fallbacks fell from 53 to 28.
- **With `quadrature`.** Nothing changes, including that solver's own audit,
  which is also the `row_ratio` fallback.

## Proper prior on the allowed transitions

The constrained model has a different row prior from the unrestricted HDP-HMM.
It does not fit an unrestricted Dirichlet and mask/renormalize its posterior.
Keep the global GEM stick prior:

\[
v_i\sim\mathrm{Beta}(1,\gamma),\qquad
\beta_i=v_i\prod_{l<i}(1-v_l).
\]

Normalize the global base measure over the two allowed destinations:

\[
r_i=\frac{\beta_i}{\beta_i+\beta_{i+1}}
    =\frac{v_i}{v_i+(1-v_i)v_{i+1}}.
\]

Then the actual row distribution is two-dimensional:

\[
(\pi_{ii},\pi_{i,i+1})\mid v
\sim\mathrm{Dirichlet}\bigl(\alpha r_i+\kappa,\alpha(1-r_i)\bigr),
\quad\alpha=\mathrm{transAlpha}.
\]

Every other transition is structurally zero. This explicitly defines an
ordered hierarchical variant with constant row concentration alpha+kappa;
it is not the unrestricted prior with its old normalizer. Presets retain their
gamma/alpha/kappa values, but the normalized two-destination base changes their
interpretation and effect relative to the unrestricted model.

The initial stage is deterministic. Consequently the old startAlpha variable
is inactive here: no initial Dirichlet KL or expected-log term is omitted.
Each separate record/segment starts a fresh stage numbering.

## Variational updates and ELBO

Use q(v_i)=Beta(a_i,b_i) and q(pi_i)=Dirichlet(theta_i). For expected transition
counts N_ii,N_i,i+1, the exact row coordinate update is

\[
\theta_i=\bigl(\alpha E[r_i]+\kappa+N_{ii},
                 \alpha(1-E[r_i])+N_{i,i+1}\bigr).
\]

Expected log probabilities use digamma(theta_ij)-digamma(sum(theta_i)).
Forbidden edges have log probability minus infinity. Matrix-shaped storage
contains zeros for forbidden entries, but those entries are not dimensions of
a Dirichlet distribution and are never passed to digamma/log-Gamma.

Let A_i(v)=(alpha*r_i+kappa,alpha*(1-r_i)). The assignment linear term is

\[
\begin{aligned}
L_{\rm linear}={}&-\sum_i KL(q(v_i)\Vert\mathrm{Beta}(1,\gamma))\\
&+\sum_i\left\{
E\left[\log\Gamma(\alpha+\kappa)-\sum_j\log\Gamma(A_{ij}(v))\right]
+\sum_j(E[A_{ij}]+N_{ij}-1)E[\log\pi_{ij}]
+H[q(\pi_i)]\right\}.
\end{aligned}
\]

The existing chain entropy is added once, separately. Emission, latent and
LDS parameter terms retain their current definitions, including the existing
optional LDS-dimension scaling for proposal scoring. Raw ELBO reporting retains
the unscaled LDS term.

In particular, E[log Gamma(A)] is **not** replaced by log Gamma(E[A]). The
normalized row base makes the global Beta factors nonconjugate. Their coordinate
step numerically maximizes this ordered model's own ELBO contribution using
L-BFGS-B, not the unrestricted HDP optimizer or its surrogate top-level term.

With the `quadrature` solver, the row posterior and proposal scoring use
deterministic Gauss-Jacobi quadrature with a one-dimensional ratio density and
special handling of logarithmic endpoints. The stick update uses these same
expectations and checks each proposed update with a 128-versus-256-order audit.
If that audit fails, it retains the previous global parameters. With
`row_ratio`, all three use the Fourier grids described
[above](#global-stick-solver).

### Truncation and the end of the record

An active final stage retains a possible advance to the next unoccupied stage.
The next unrepresented stick keeps its prior variational factor. Its transition
count is zero. No artificial exit is counted at the end of the record.

Native transition storage includes an extra reserve row/column. The active last
row's stay/advance probabilities sum to one **including the reserve column**.
The reserve's absorbing bookkeeping row is not an assertion that the physical
process has a known final anatomical region. This permits future stage births
without replacing the prior on the last active stage by a deterministic stay.

## Inference and structural proposals

- Banded, scaled log-domain forward/backward computes consistent state and pair
  marginals on stay/advance edges.
- Hard assignments use Viterbi. Soft inference also reports a Viterbi-decoded
  joint path for final labels. Per-frame marginal argmax can violate ordering
  and is not used as the ordered hard path.
- Hard inference runs Viterbi directly, without building unused soft marginals.
  Soft refinement skips an additional potential-based decoding whose result is
  unused. Canonical posterior-path decoding follows only stay/advance edges;
  a bounded fit-local cache reuses paths while the state/pair tensors and their
  mutation versions are unchanged. It holds weak references to histories and
  is not stored in fitted models. Nonordered inputs retain the generic decoder.
- Splits propose a temporal cut within a stage. The new stage is inserted
  immediately after its parent; model arrays, representers and responsibilities
  follow that ordering.
- Cuts are screened by between-segment appearance gain and boundaries near the
  worst latent-scoring member. Splits initialize valid hard paths even if
  refinement uses soft responsibilities.
- Merges combine adjacent stages only. An empty interior stage cannot be deleted
  by swapping it with the final slot.
- Candidate fitting, parameter updates, shared-parameter handling, full objective
  comparisons, tolerances, cycle prevention and stopping retain the native
  transactional split/merge machinery.

Ordered candidate ranking skips unused projected observation-likelihood scores
and reuses fixed raw merge features within a fit. The HDP optimizer also reuses
the expected logs and entropy of its fixed row posterior within each stick
update. Both stick solvers perform two coordinate updates at each scoring step
and use the same prior normalizers in the objective. Transition pairs are stored
in the dense state-by-state format.

This is ordered segmentation of one sequence. It is not a reusable anatomical
stage model fitted jointly across multiple videos or a model with repeated states.

## Supported combinations and limits

The initial implementation supports **CPU, offline split/merge with HMM
assignments**, for both hard and soft responsibilities. Configurations with
legacy offline proposals, online/online_fast, independent assignments or CUDA
are rejected explicitly. Legacy classify/fit-label utilities and birth-warp
diagnostic capture also reject ordered mode. The unrestricted default paths
remain available with their previous behavior.

No hard minimum duration, arbitrary transition graph or skip-forward topology
is implemented. No inference or cluster-recovery guarantee follows from this
structural prior alone. A tiny real-data smoke example is not a validation of
anatomical segmentation performance.

Focused mathematics, integration, compatibility evidence and example outputs
are recorded under the ignored `agents/tests/transition_topology` folder.
