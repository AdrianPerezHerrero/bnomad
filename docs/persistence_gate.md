# Persistence gate (recurrent HDP-HMM)

The HDP-HMM draws the next regime from a row that depends only on the current
regime. The persistence gate lets the current latent state influence *when*
to draw from this row. Before each transition, regime *i* draws

\[
u_t\sim\mathrm{Bernoulli}\bigl(\sigma(b_i+w_i^\top x_t)\bigr),
\qquad
z_{t+1}=\begin{cases}z_t & u_t=0\\ \sim\pi_i & u_t=1.\end{cases}
\]

With \(u_t=0\) the regime persists. With \(u_t=1\) it is redrawn from its HDP
row, which may return the same regime, so
\(P_{ij}(x_t)=(1-h_i(x_t))\,[i=j]+h_i(x_t)\,\pi_{ij}\). The HDP still chooses the
number of regimes and the destinations. The actual probability of leaving is
\(h_i(x_t)(1-\pi_{ii})\). The gate replaces the sticky mass
`kappa`.

| `persistence_gate` | Probability of a redraw | Use |
|---|---|---|
| `none` (default) | not modelled | the HDP-HMM as before |
| `constant` | \(\sigma(b_i)\), one per regime | control: persistence without the latent state |
| `recurrent` | \(\sigma(b_i+w_i^\top x_t)\) | state-dependent switching |

Compare `recurrent` with `constant` at fixed clock, emission and HDP settings
to isolate the effect of the latent state. The difference between `none` and
`constant` is only how persistence is modelled. The gated modes score one
redraw row per allocated regime. All modes keep the HDP remainder column and
exclude the padding row.

```sh
python examples/mitbih_autoencoder_clustering.py --records 207 \
  --offline-strategy split_merge --hdp-preset max --persistence-gate recurrent
```

```python
from dataclasses import replace

config = replace(config, hdp=replace(config.hdp, hdp_hyp='max', persistence_gate='recurrent'))
gates = HDPGPC(config).fit(X).persistence_gates_   # bias, weights, covariance, redraw_probability
```

The runners save the same arrays in `persistence_gates.npz`. The reported
`redraw_probability` is the plug-in estimate \(\sigma(E[\psi])\).
Default gate settings are omitted from serialized recipes.
The optional [Koopman background gate](koopman_drift.md#background-gate)
adds slow variables to the recurrent logit and smooths them jointly with the signal.
This option requires a drift-separated affine emission and the shared clock.

## Requirements

Offline `split_merge`, HMM assignments, ergodic topology, one output with an
affine Gaussian observation interface (PCA, autoencoder, Fourier, MFA or affine
Koopman), no warping, CPU inference and any clock except `physical-clock`.
[Deep Koopman](deep_koopman.md#recurrence-and-the-shared-path) and
[adaptive Beta–Bernoulli Koopman](adaptive_koopman.md) use this interface in
code space. Under the [shared clock](shared_clock.md),
all gates read the same latent path. Sticky presets require an explicit
`kappa=0` to avoid modelling persistence twice. Other
combinations raise an error. Predictive prior screening does not support gates.

## Prior

Each regime has independent Gaussian priors for the bias and slopes.

- \(b_i\sim\mathcal N(0,5^2)\), which covers dwell times from one frame to many
  thousands.
- \(w_i\sim\mathcal N(0,s^2)\) for a latent coordinate measured in its prior
  standard deviations. \(s\) is `gate_weight_scale` (`--gate-weight-scale`),
  1 by default. Larger values allow a sharper boundary.

A regime with few exits may provide little information about \(w_i\). The
KL penalty can then favour `constant`.

## Estimation

The logistic terms use Pólya–Gamma augmentation. With
\(\psi=b_i+w_i^\top x\) and \(\xi^2=E[\psi^2]\),
\(E[\omega]=\tanh(\xi/2)/(2\xi)\) and each regime's \((b_i,w_i)\) has a Gaussian
posterior, updated from its members' smoothed moments. Every split, merge and
refinement refits the gates. A split child starts from its parent's gate.
For slow updates, a scalar root solve maximizes the bound over the intercept
mean with slopes, covariance and redraw probabilities held fixed and the
local Pólya–Gamma factors optimized.

- **Labels.** The optimized logistic bounds are
  \(L_\pm=\log\sigma(\xi)+(\pm E[\psi]-\xi)/2\).
  Each transition table uses \(L_++E\log\pi_{ij}\) for a change and
  \(\log(e^{L_-}+e^{L_++E\log\pi_{ii}})\) for persistence. The
  forward and backward passes use these tables in log space.
- **HDP counts.** The row counts include every label change plus the share of each
  self-transition that the row explains.
- **Objective.** The score adds the gate likelihood, the entropy of \(u\) and minus
  the gates' KL. Split/merge histories report the sum as `gate`.

### Shared-clock feedback

With `shared-clock` and `recurrent`, each outgoing edge contributes a
Gaussian potential to the state at its source frame. Define
\(r_{ti}=q(z_t=i)\), \(d_{ti}=q(z_t=i,u_t=1)\) and
\(\bar\omega_{ti}=E[\omega_{ti}]\). The added precision and information are

\[
\Delta J_t=\sum_i r_{ti}\bar\omega_{ti}E[w_iw_i^\top],\qquad
\Delta h_t=\sum_i\left[(d_{ti}-r_{ti}/2)E[w_i]
                  -r_{ti}\bar\omega_{ti}E[b_iw_i]\right].
\]

Both moments include the posterior covariance of the gate coefficients.
The last frame has no outgoing potential. Filtering at frame \(t\) excludes
the edge to \(t+1\). Smoothing includes it. Only the diagonal blocks change,
so the solver remains block tridiagonal. The score counts the gate bound once.
The cluster-specific clocks still supply moments to the gate without feedback.

During structural search at fixed assignments the solver alternates gates,
HDP rows and the shared path for up to 50 rounds. It checks both Gaussian means and covariances and
the absolute changes in self-redraw mass, including a check after the row
and path updates. Shared recurrent refinement can continue beyond
`split_merge_refine_steps` while state or pair marginals move by more than
\(10^{-6}\), up to 25 total sweeps or the requested number if larger.
The search keeps its best scored iterate. For recurrent shared-clock fits,
the final solver resumes an unfinished gate update for up to 900 more rounds
from the retained trajectory, self-redraw probabilities and HDP rows. It
then checks the outgoing assignment messages and allows up to 25 improving
reassignments, with the same factor check on each refit. The outer stopping
reason describes structural search before this final pass.

The optional `gate_screen_rounds` sets the number of factor rounds during
proposal scoring and limits assignment refits to `split_merge_refine_steps`.
This can change the selected partition. Compare runs using the same screening
budget. The final pass still uses the original tolerances. Gate diagnostics
report `search_converged` for the pre-finalization factors, `extra_rounds`
for continuation work including rejected refits, and `final_reassignments`
for accepted updates. Check
`model.split_merge_convergence_['gate']['coupled_converged']` and
`assignment_residual` on that retained iterate. A score plateau alone
does not establish convergence of the variational factors. The optional
dimension-scaled LDS KL gives a structure-selection score with a different
weighting from the unscaled objective.

## Choosing a clock for recurrence

With `cluster-clock-jump`, entering another regime restarts the latent state.
This restart can discourage label changes when the observation noise is small.
Use `shared-clock` when the state should carry over between regimes and the
observed switching pattern should inform the smoothed trajectory.

## Earlier experiments (before shared-clock feedback)

**Synthetic, well specified.** Two regimes with the same decoder and noise, eight
seeds, regime count fixed at two, initialized from corrupted reference labels.
With the experimental bout update, `recurrent` scored 43 above `none` when exits depended on the state and
raised ARI from 0.92 to 0.98. When exits were random it scored 6 below `none`
with the same ARI. `constant` stayed within 3 of `none`. On the state-dependent
example the native jump-clock update gave mean ARI 0.558 for all three gates.

**C. elegans, five worms** (`max`, σ=1, γ=0.1, D=10, `cluster-clock-jump`, one fit
per worm). The gate did not improve agreement with the reference states: mean ARI
was 0.298 for `none`, 0.298 for `constant` and 0.285 for `recurrent`. The
separate diagnostic with fixed reference labels and whitened PCA features
treated every exit as a redraw and every self-transition as persistence.
The recurrent gate's bound beat the constant one by 19 to 73 nats across worms
when the diagnostic included the unannotated class.

## Limitations under the jump clock

**Label updates are nearly rigid.** Under `cluster-clock-jump`, a frame outside
regime *k* is scored at *k*'s prior mean. This penalty is large when the
observation noise is small, so message passing moves a boundary by about one frame
per iteration, and split/merge proposals do most of the segmentation. No
transition prior, sticky or gated, can change labels much through this update.
The gate then acts mainly through the score that accepts or rejects proposals.

**Every switch restarts the latent state.** In the *C. elegans* fits a restart cost
17 to 19 nats more per switch than carrying the state into the new regime would
have. The score therefore favours few switches, whatever the transition model.
