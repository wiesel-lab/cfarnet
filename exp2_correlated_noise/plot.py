#!/usr/bin/env python
"""Reproduce Fig. 2 and the Experiment-2 rows of Table 2 from results.npz.

Usage:
    python exp2_correlated_noise/plot.py [--quick]

Panels (matches Fig. 2 in the paper):
  (a) ROC at alpha closest to `roc_highlight_alpha` (0.8 in the paper)
  (b) FPR at the same threshold, alpha=alpha_eval_high vs alpha=alpha_eval_low
  (c) TPR at FPR<=fpr_level_np, as a function of alpha ("NP" plot)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np

from common.plotting import apply_paper_style, new_figure, save_fig
from common.roc import fpr_gap_at_threshold, tpr_at_fixed_fpr
from exp2_correlated_noise.config import get_config

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "exp2"
FIG_DIR = RESULTS_DIR / "figures"
COLORS = ["blue", "red", "green"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    cfg = get_config(args.quick)

    npz = np.load(RESULTS_DIR / "results.npz", allow_pickle=True)
    alphas = npz["alphas"]
    fpr, tpr = npz["fpr"], npz["tpr"]
    model_names = list(npz["model_names"])

    apply_paper_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    idx_roc = int(np.argmin(np.abs(alphas - cfg.roc_highlight_alpha)))
    new_figure()
    for j, name in enumerate(model_names):
        plt.plot(fpr[idx_roc, j], tpr[idx_roc, j], label=name, color=COLORS[j % len(COLORS)])
    plt.legend()
    plt.xlim([1e-4, 0.1])
    plt.xscale("log")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(rf"ROC $\alpha$={alphas[idx_roc]:.2f}")
    save_fig(str(FIG_DIR / "roc.png"))

    new_figure()
    for j, name in enumerate(model_names):
        plt.plot(fpr[0, j], fpr[-1, j], label=name, color=COLORS[j % len(COLORS)])
    plt.plot([0, 1], [0, 1], "--", label="Perfect", color="black")
    plt.xlim(1e-4, 0.1)
    plt.ylim(1e-4, 0.1)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(rf"FPR $\alpha$={alphas[0]:.2f}")
    plt.ylabel(rf"FPR $\alpha$={alphas[-1]:.2f}")
    plt.legend()
    plt.title("FPR at the same threshold")
    save_fig(str(FIG_DIR / "fpr_fpr.png"))

    tpr_curve, _ = tpr_at_fixed_fpr(fpr, tpr, cfg.fpr_level_np)
    new_figure()
    for j, name in enumerate(model_names):
        plt.plot(alphas, tpr_curve[:, j], label=name, color=COLORS[j % len(COLORS)])
    plt.xlabel(r"$\alpha$")
    plt.ylabel("TPR")
    plt.title(rf"TPR at FPR$\leq${cfg.fpr_level_np}")
    plt.legend()
    save_fig(str(FIG_DIR / "tpr_vs_alpha.png"))

    print("\n=== Table 2 (Experiment 2: locally correlated noise) ===")
    print(f"{'Detector':<12}{'partial AUC (fpr<=0.1)':>24}{'CFAR gap':>12}{'worst-case TPR@0.001':>22}")
    fpr_grid_log = np.logspace(-4, -1, 200)
    for j, name in enumerate(model_names):
        partial_auc = np.mean(np.interp(fpr_grid_log, fpr[idx_roc, j][::-1], tpr[idx_roc, j][::-1]))
        cfar_gap = fpr_gap_at_threshold(fpr[0, j], fpr[-1, j], level=0.01)
        worst_case_tpr = float(np.min(tpr_curve[:, j]))
        print(f"{name:<12}{partial_auc:>24.4f}{cfar_gap:>12.4f}{worst_case_tpr:>22.4f}")
    print(f"\nSee {FIG_DIR} for figures.")


if __name__ == "__main__":
    main()
