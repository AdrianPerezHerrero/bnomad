# CalMS21 video segmentation

The CalMS21 Task 1 runner uses the same grayscale preprocessing and affine observation
pipeline as the CAS-Colon experiment. It fits each mouse video as a separate
sequence. The default `ergodic` topology allows a previously occupied state to
recur later in the recording. Autoencoder and PCA use fixed affine decoders.
MFA learns the cluster means, loadings and diagonal observation noise, with
dynamic factors and HMM transitions enabled by default for this experiment.

The experimental [Koopman autoencoder](koopman_autoencoder.md) alternates a
shared affine encoder update with a fresh fit using the inferred regimes.

## Data and execution

Install the optional video dependencies and YAML support.

```sh
python -m pip install '.[video,yaml]'
```

Download `task1_videos_mp4.zip` and `task1_classic_classification.zip` from
[CaltechDATA](https://data.caltech.edu/records/s0vdx-0k302). Extract the video
archive into `agents/data/calms21` and place the annotation ZIP in the same
directory. The loader also accepts the extracted `calms21_task1_train.json`
and `calms21_task1_test.json`, or an explicit path via `--annotations`.
For a pilot, extract individual videos into `train/` or `test/`, keeping the
official filenames. Use `--data-dir` to point at a different location.

```sh
python examples/calms21_clustering.py --list-records
python examples/calms21_clustering.py --records 43
python examples/calms21_clustering.py --records 43 --representation mfa
python examples/calms21_clustering.py --records 43 --representation pca
python examples/calms21_clustering.py --records 43 --representation koopman --koopman-rounds 1
python examples/calms21_clustering.py --split test --records all --resume
```

The default retains every frame at the source rate (30 fps in the official videos).
Use `--frame-step 6` to fit at 5 fps or `--max-series 150` for a short prefix.
Inputs are resized to 32×32 grayscale pixels. The autoencoder defaults to 32
latent components, and MFA and PCA default to 10. The autoencoder calibrates on
up to 400 frames by default, and clustering uses every selected frame. The
source-pixel `--crop LEFT TOP RIGHT BOTTOM`
is applied before resizing. `--representation mfa --help` shows the additional MFA
options. Autoencoder and PCA accept `--a-mode fixed` to test (A=0).

## Inference controls

CalMS21 uses the shared bnomad options. For example, this command selects
left-to-right segmentation with soft assignments.

```sh
python examples/calms21_clustering.py --records 43 \
  --sigma-prior 0.1 --gamma-prior 0.1 --hdp-preset balanced \
  --topology left_to_right --ordered-hdp-solver row_ratio \
  --sigma-mode fixed --gamma-mode cluster --components 32 \
  --max-clusters 30 --iterations 30 --epochs 250 \
  --candidate-search combined --hmm-switch --lds-degrees 10 \
  --dynamics-clock cluster-clock --birth-lds-kl-per-dimension --no-hard-assignments
```

`--topology` and `--candidate-search` are aliases for `--transition-topology`
and `--offline-candidate-search`. `--ordered-hpd-solver` also accepts the same
values as `--ordered-hdp-solver`. The `row_ratio` solver requires
`left_to_right`, which uses `--hmm-switch` and `--offline-strategy split_merge`.
`--epochs` sets the autoencoder calibration budget. Autoencoder and PCA require
`--a-mode fixed` when selecting `--gamma-mode fixed`. MFA uses cluster Gamma
with `--dynamic` and fixed identity Gamma with `--no-dynamic`. Its observation
noise uses `--sigma-mode cluster_diagonal` by default or `shared_diagonal` with
`--shared-emission`.

Add `--screen-priors` to save a recommended prior pair from short fits and stop
before full inference. Pass the recommended `--sigma-prior` and `--gamma-prior`
to a full fit.

Use `--dynamics-clock cluster-clock-jump` to learn each state's A and Gamma only
from transitions within its contiguous bouts. When a state returns after a gap,
the first frame starts from a fresh latent prior. See [dynamics clocks](dynamics_clocks.md)
for supported settings and how bout boundaries are determined under soft assignments.

## Results

Runs save assignments, plots, state parameters and metrics under
`agents/calms21_<representation>_runs/`. The assignment table includes the
original zero-based frame index and time in seconds. Human annotations are used
for evaluation. ARI and NMI compare the partitions at the fitted frames.
Boundary F1 uses one-to-one matching at ±0.25 s and ±0.5 s against the original
frame-level annotation changes up to the last fitted frame. It is reported as
undefined if neither series has a boundary. `results.json` also records the
number of occupied states, contiguous segments and cuts inside *other*.

Each fit prints and saves MICE-style scores using the majority reference
behavior within each contiguous inferred segment. The 8-frame pooling scores
use non-overlapping source-frame windows and a two-window tolerance, with both
proximity and one-to-one boundary F1. Use `--frame-step 1` for these pooled
scores. With coarser sampling, segment-majority scores use the fitted frames.
