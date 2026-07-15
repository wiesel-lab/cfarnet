# CFARnet

Reference implementation of the 3 numerical experiments in:

> T. Diskin, Y. Beer, U. Okun, A. Wiesel, "CFARnet: Deep Learning for Target
> Detection with Constant False Alarm Rate," *Signal Processing*, 2024.
> ([paper](https://www.sciencedirect.com/science/article/pii/S0165168424001622))

CFARnet trains neural network detectors that satisfy a Constant False Alarm
Rate (CFAR) constraint, by adding a Maximum Mean Discrepancy (MMD) penalty
that matches detector-score distributions across nuisance-parameter values.
It is compared against classical CFAR detectors (GLRT, Kelly, AMF, ...) and
against an equivalent non-CFAR network (Bnet).

## What's here

Three experiments, each a self-contained directory with the same 3-script
interface (`train.py` -> `evaluate.py` -> `plot.py`):

- **`exp1_uncorrelated_noise/`** — target detection with unknown amplitude and
  unknown noise scale, in i.i.d. non-Gaussian (outlier-contaminated) noise.
  Baselines: Gaussian GLRT, GMM GLRT (EM-fitted). Reproduces **Fig. 1** /
  **Table 1**.
- **`exp2_correlated_noise/`** — known signal, unknown amplitude, in locally
  correlated (AR(1)) Gaussian noise. Baseline: a heuristic "Adaptive"
  covariance-plug-in matched filter. Reproduces **Fig. 2** / **Table 2**.
- **`exp3_secondary_data/`** — known signal, unknown covariance estimated from
  secondary noise-only data (classical adaptive radar detection). Baselines:
  AMF, Kelly, and their diagonally-loaded variants (L-AMF, L-Kelly).
  Reproduces **Fig. 3** / **Table 3** / **Table A.4**.

Every experiment trains two neural detectors with the identical architecture:
**Bnet** (plain BCE classifier) and **CFARnet** (BCE + the CFAR/MMD penalty,
see `common/mmd.py`).

`speed_benchmark.py` reproduces Table 1's SPEED column (inference time of
Experiment 1's 4 detectors on a 10,000-sample test set).

`common/` holds logic shared across all three experiments: the MMD loss and
CFAR penalty, empirical ROC/CFAR/NP metrics, and shared plot styling.

## Setup

```bash
pip install -r requirements.txt   # numpy, torch, matplotlib
```

## Usage

```bash
python exp1_uncorrelated_noise/train.py       # trains Bnet + CFARnet, saves checkpoints
python exp1_uncorrelated_noise/evaluate.py    # sweeps the nuisance parameter, saves results.npz
python exp1_uncorrelated_noise/plot.py        # reproduces the figure + prints the table
```

Same 3 commands for `exp2_correlated_noise/` and `exp3_secondary_data/`. Or
run everything at once:

```bash
./run_all.sh          # paper-scale settings for all 3 experiments + speed benchmark
./run_all.sh --quick  # fast smoke-test settings (seconds/minutes on CPU)
```

Figures land in `results/<experiment>/figures/`; tables print to stdout. All
plotted numbers come from `results/<experiment>/results.npz`, so you can
re-plot without re-training or re-evaluating.

### `--quick` vs. full-scale

Every `train.py`/`evaluate.py`/`plot.py` accepts `--quick`. Full mode uses the
paper's settings (Appendix A.6): large networks, 50k-150k SGD iterations per
training stage, and 100k-200k-sample test sets per nuisance-parameter value —
built for a GPU, and can take hours on CPU. `--quick` swaps in tiny networks,
~100 iterations, and small test sets so the full pipeline can be verified in
under a minute; its output won't visually match the paper's figures.

Each experiment's `config.py` auto-selects GPU (`torch.cuda.is_available()`)
when present.

## Implementation notes

- **Experiment 1 uses a 5-network ensemble** for both Bnet and CFARnet
  (independent MLPs, logits averaged before the sigmoid), matching Appendix
  A.6.1.
- **Table entries are the underlying numbers**, not the paper's qualitative
  check/cross marks: partial AUC (FPR ≤ 0.1), the CFAR gap (|FPR difference|
  at matched threshold across nuisance values), and worst-case TPR at
  FPR ≤ 0.001.
- **ROC curves are computed via sorting + `searchsorted`** (O(n log n))
  rather than a dense threshold-comparison matrix, making full paper-scale
  evaluation (100k+ samples × 10k thresholds) practical without a GPU.
- Not included: a real-hyperspectral-image experiment and a few additional
  baseline/architecture variants explored during development that are not
  part of the paper's numerical-experiments section.
