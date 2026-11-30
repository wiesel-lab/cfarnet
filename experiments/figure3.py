"""Reproduces Figure 3 of the paper: secondary data, unknown covariance.

Usage:
    python experiments/figure3.py [--quick]

Panels: ROC for one covariance draw; largest against smallest FPR over the
covariance draws at every threshold. The nuisance parameter is the whole
random covariance, so there is no single low/high pair as in Figures 1-2.
Requires train.py and evaluate.py for --experiment 3.
Output is saved to results/figure3.png
"""
import numpy as np

import plotting
from common import Experiment3, load_results, parse_args, results_dir

COLORS = {"Kelly": "yellow", "L-Kelly": "brown", "Bnet": "red", "CFARnet": "green"}


def main():
    args = parse_args(__doc__)
    exp = Experiment3(args.quick)
    _, fpr, tpr = load_results(exp, args.quick)
    fpr, tpr = fpr[:, exp.reported], tpr[:, exp.reported]
    names = [exp.model_names[j] for j in exp.reported]
    colors = [COLORS[name] for name in names]

    fig, ax = plotting.new_figure(2)
    plotting.roc_panel(ax[0], fpr[0], tpr[0], names, colors, r"ROC $\Sigma_1$ (trial 1)", [1e-3, 0.1])
    plotting.cfar_panel(ax[1], np.max(fpr, axis=0), np.min(fpr, axis=0), names, colors,
                        "max FPR over trials", "min FPR over trials", [1e-3, 0.1])
    plotting.save_figure(fig, results_dir(args.quick) / "figure3.png")


if __name__ == "__main__":
    main()
