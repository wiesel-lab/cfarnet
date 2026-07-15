#!/usr/bin/env python
"""Reproduce Fig. 1 and the Experiment-1 rows of Table 1 from results.npz.

Usage:
    python exp1_uncorrelated_noise/plot.py [--quick]

Panels (matches Fig. 1 in the paper):
  (a) ROC at sigma closest to `roc_highlight_sigma` (0.7 in the paper)
  (b) FPR at the same threshold, sigma=sigma_eval_high vs sigma=sigma_eval_low
      ("CFAR" plot -- a perfectly CFAR detector lies on the y=x diagonal)
  (c) TPR at FPR<=fpr_level_np, as a function of sigma ("NP" plot)

Table 1's SPEED column is produced separately by speed_benchmark.py. The
paper's qualitative ROC/CFAR/NP check marks (checkmark/x) are replaced here by
the actual numbers they summarize, which is more informative and does not
require guessing the authors' pass/fail thresholds.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np

from common.plotting import apply_paper_style, new_figure, save_fig
from common.roc import fpr_gap_at_threshold, tpr_at_fixed_fpr
from exp1_uncorrelated_noise.config import get_config

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "exp1"
FIG_DIR = RESULTS_DIR / "figures"
COLORS = ["blue", "orange", "red", "green"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    cfg = get_config(args.quick)

    npz = np.load(RESULTS_DIR / "results.npz", allow_pickle=True)
    sigmas = npz["sigmas"]
    fpr, tpr = npz["fpr"], npz["tpr"]  # [n_sigma, n_models, T]
    model_names = list(npz["model_names"])
    n_models = len(model_names)

    apply_paper_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # (a) ROC at the highlighted sigma
    idx_roc = int(np.argmin(np.abs(sigmas - cfg.roc_highlight_sigma)))
    new_figure()
    for j, name in enumerate(model_names):
        plt.plot(fpr[idx_roc, j], tpr[idx_roc, j], label=name, color=COLORS[j % len(COLORS)])
    plt.legend(loc=3)
    plt.xlim([1e-4, 0.1])
    plt.xscale("log")
    plt.xlabel("fpr")
    plt.ylabel("tpr")
    plt.title(f"ROC $\\sigma$={sigmas[idx_roc]:.2f}")
    save_fig(str(FIG_DIR / "roc.png"))

    # (b) FPR at the same threshold: sigma_high vs sigma_low
    new_figure()
    for j, name in enumerate(model_names):
        plt.plot(fpr[0, j], fpr[-1, j], label=name, color=COLORS[j % len(COLORS)])
    plt.plot([0, 1], [0, 1], "--", label="Perfect", color="black")
    plt.xlim(1e-4, 0.1)
    plt.ylim(1e-4, 0.1)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(f"fpr $\\sigma$={sigmas[0]:.2f}")
    plt.ylabel(f"fpr $\\sigma$={sigmas[-1]:.2f}")
    plt.legend()
    plt.title("FPR at the same threshold")
    save_fig(str(FIG_DIR / "fpr_fpr.png"))

    # (c) TPR at FPR<=fpr_level_np vs sigma
    tpr_curve, _ = tpr_at_fixed_fpr(fpr, tpr, cfg.fpr_level_np)
    new_figure()
    for j, name in enumerate(model_names):
        plt.plot(sigmas, tpr_curve[:, j], label=name, color=COLORS[j % len(COLORS)])
    plt.xlabel("$\\sigma$")
    plt.ylabel("tpr")
    plt.title(f"TPR at FPR$\\leq${cfg.fpr_level_np}")
    plt.legend()
    save_fig(str(FIG_DIR / "tpr_vs_sigma.png"))

    # Table 1 summary numbers
    print("\n=== Table 1 (Experiment 1: uncorrelated non-Gaussian noise) ===")
    print(f"{'Detector':<15}{'partial AUC (fpr<=0.1)':>24}{'CFAR gap':>12}{'worst-case TPR@0.001':>22}")
    fpr_grid_log = np.logspace(-4, -1, 200)
    for j, name in enumerate(model_names):
        # fpr[idx_roc, j] is non-increasing in threshold order; np.interp needs
        # an ascending x-array, so reverse both to match.
        partial_auc = np.mean(np.interp(fpr_grid_log, fpr[idx_roc, j][::-1], tpr[idx_roc, j][::-1]))
        cfar_gap = fpr_gap_at_threshold(fpr[0, j], fpr[-1, j], level=0.01)
        worst_case_tpr = float(np.min(tpr_curve[:, j]))
        print(f"{name:<15}{partial_auc:>24.4f}{cfar_gap:>12.4f}{worst_case_tpr:>22.4f}")
    print(f"\nSee {FIG_DIR} for figures. Run speed_benchmark.py for the SPEED column.")


if __name__ == "__main__":
    main()
