"""Reproduces Figure 1 of the paper: uncorrelated non-Gaussian noise.

Usage:
    python experiments/figure1.py [--quick]

Panels: ROC at sigma closest to 0.7; FPR at the same threshold for the two
ends of the sigma range; TPR at FPR <= 0.001 as a function of sigma.
Requires train.py and evaluate.py for --experiment 1.
Output is saved to results/figure1.png
"""
import numpy as np

import plotting
from common import Experiment1, load_results, parse_args, results_dir
from src.roc import tpr_at_fixed_fpr

COLORS = ["blue", "orange", "red", "green"]


def main():
    args = parse_args(__doc__)
    exp = Experiment1(args.quick)
    cfg, names = exp.cfg, exp.model_names
    sigmas, fpr, tpr = load_results(exp, args.quick)
    i = int(np.argmin(np.abs(sigmas - cfg.roc_highlight_sigma)))
    tpr_curve, _ = tpr_at_fixed_fpr(fpr, tpr, cfg.fpr_level_np)

    fig, ax = plotting.new_figure(3)
    plotting.roc_panel(ax[0], fpr[i], tpr[i], names, COLORS, rf"ROC $\sigma$={sigmas[i]:.2f}", [1e-4, 0.1])
    plotting.cfar_panel(ax[1], fpr[0], fpr[-1], names, COLORS,
                        rf"FPR $\sigma$={sigmas[0]:.2f}", rf"FPR $\sigma$={sigmas[-1]:.2f}", [1e-4, 0.1])
    plotting.np_panel(ax[2], sigmas, tpr_curve, names, COLORS, r"$\sigma$", cfg.fpr_level_np)
    plotting.save_figure(fig, results_dir(args.quick) / "figure1.png")


if __name__ == "__main__":
    main()
