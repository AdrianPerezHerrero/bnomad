# Population BNomad implementation handoff

The population implementation and pilot used `2482b9f` on
`recurrent-deep-koopman` as their starting point.
See [Population BNomad](population.md) for a runnable example, mathematical
assumptions, pilot tables and the proposed search experiments.

## Restart from a checkout

Run from the repository root with its Python dependencies installed.
Keep production source unchanged during characterization tests, which
compare source hashes before and after the group.

```bash
export PYTHONPATH="$PWD/hdpgpc:$PWD/tests"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git status --short
git diff --stat
git diff --check
.venv/bin/python -m pytest -q tests/test_population.py
.venv/bin/python tools/check_documentation.py
.venv/bin/python -m hdpgpc.experiments.population --seed 0 --iterations 7 \
  --exploration-steps 5 --window-size 24 --output-dir benchmarks/population_native/recheck
```

The last command takes 1,200 frames and should yield three states, 55
within-record switches and joint ARI about .428 in the tested environment.
The MoCap6 command in [Quick start](population.md#quick-start) gave
eight states, 77 switches and .482 joint ARI. Both repeat runs reproduced
the labels and numerically matched the latent paths. No scratch imports,
global patient maps or changes of clock during training are needed.

## Where the implementation lives

All paths in this section are relative to `hdpgpc/hdpgpc`.

1. `population.py` and `model/_api.py` implement `PopulationConfig`,
   calibration, `fit_population`, detached results and baseline-aware
   predictions. Each model owns a layout of patient IDs, record starts,
   slices and baseline groups. Use `baseline_scope="record"` to fit visit
   offsets while sharing other effects across repeated patient IDs.
2. `dynamics/_shared_state.py` smooths each visit separately and uses the
   corresponding deviations in latent scores and sufficient statistics.
   `model_selection/_noise_base.py`, `inference/_dynamics_proposals.py` and
   `inference/_proposal_search.py` respect boundaries during calibration
   and screening. The decoder uses baseline variance in
   `emissions/_koopman.py` and `emissions/_shared_factor_analysis.py`.
3. `dynamics/_population.py` implements grouped sufficient statistics,
   the Schur-complement solve and shrinkage. `model/_clusters.py` carries
   the current effects into a proposal. Keep the retained soft rows
   identical in the grouped and standard regressions.
4. `inference/_split_merge.py` restarts messages, masks incoming pairs at
   starts, delays personal dynamics and scores proposals. `hdp/_variational.py`
   counts starts and start entropy. `population._fit_rows` fits patient
   rows centered on population rows. `hdp/_recurrence.py` handles time-varying
   redraw rows and optional patient gate intercepts. Score terms are approximate.
5. `inference/_population_search.py` matches labels, proposes within-patient
   merges and implements an optional cross-patient split. New moves should
   preserve joint pair marginals and pass through the complete native refit.
6. `experiments/population.py` runs the built-in synthetic scenario or
   MoCap6. `tests/test_population.py` at the repository root includes dense
   Gaussian, dense regression and enumerated-chain references.

The grouped solve, matching, gate intercepts and synthetic generator were
adapted from the local `benchmarks/shared_states/code/own_dynamics` prototype.
The archived patch targets an older tree. Applying it on top of this
implementation would duplicate changes. The independent patient noise-scale
experiment and long-lag drift remain outside this model.

## Validation checkpoint

The full run recorded 648 passing tests and 7 skips. Its source-integrity
teardown reported one error because the runner was edited while the group
was running. On unchanged sources, the following rerun passed all 162 tests,
including characterization and all 15 population tests.

```bash
.venv/bin/python -m pytest -q tests/characterization tests/test_population.py \
  tests/test_{shared_clock,persistence_gate,koopman,proposal_search,proposal_families,drift_gate,lag_search,adaptive_koopman,noise_prior,noise_defaults,native_architecture}.py
```

## Continue the research

Local reports are in the ignored `benchmarks/population_native` directory.
The names `synthetic-full`, `synthetic-windows`, `synthetic-pooled` and
`synthetic-pooled-windows` denote seed 0. Suffixes `-1` and `-2` denote the
other two seeds. `mocap-record-windows` uses per-visit sensor offsets.
For each run, check `report.json` and `fit.npz` together. Early pilot files
have fewer diagnostics. The current CLI adds per-record ARI, decoder
parameters and posterior support. Rerun a missing or interrupted fit from
its arguments in a new directory. No optimizer checkpoint is saved.

Prioritize matched branch budgets and several record orders. Keep the
pooled window model as a control. Compare joint ARI with record ARI and
cross-person naming, then assess fragmentation against genuine short bouts.
Next try partial matching with an unmatched option and a small set of
competing partitions across warm-up. Never use activity labels in fitting.
