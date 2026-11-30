"""Reproduces Figure 2 of the paper: locally correlated AR(1) noise.

Usage:
    python experiments/figure2.py [--quick]

Panels: ROC at alpha closest to 0.8; FPR at the same threshold for the two
ends of the alpha range; TPR at FPR <= 0.001 as a function of alpha.
Requires train.py and evaluate.py for --experiment 2.
Output is saved to results/figure2.png
"""
import numpy as np

import plotting
from common import Experiment2, load_results, parse_args, results_dir
from src.roc import tpr_at_fixed_fpr

COLORS = ["blue", "red", "green"]


def main():
    args = parse_args(__doc__)
    exp = Experiment2(args.quick)
    cfg, names = exp.cfg, exp.model_names
    alphas, fpr, tpr = load_results(exp, args.quick)
    i = int(np.argmin(np.abs(alphas - cfg.roc_highlight_alpha)))
    tpr_curve, _ = tpr_at_fixed_fpr(fpr, tpr, cfg.fpr_level_np)

    fig, ax = plotting.new_figure(3)
    plotting.roc_panel(ax[0], fpr[i], tpr[i], names, COLORS, rf"ROC $\alpha$={alphas[i]:.2f}", [1e-4, 0.1])
    plotting.cfar_panel(ax[1], fpr[0], fpr[-1], names, COLORS,
                        rf"FPR $\alpha$={alphas[0]:.2f}", rf"FPR $\alpha$={alphas[-1]:.2f}", [1e-4, 0.1])
    plotting.np_panel(ax[2], alphas, tpr_curve, names, COLORS, r"$\alpha$", cfg.fpr_level_np)
    plotting.save_figure(fig, results_dir(args.quick) / "figure2.png")


if __name__ == "__main__":
    main()
