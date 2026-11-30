"""Reproduces Table 2 of the paper: locally correlated AR(1) noise.

Usage:
    python experiments/table2.py [--quick]

The check marks of the paper are replaced by the numbers they summarize:
partial AUC (ROC), FPR gap (CFAR) and worst-case TPR at FPR <= 0.001 (NP).
Requires train.py and evaluate.py for --experiment 2.
Output is saved to results/table2.csv
"""
import numpy as np

from common import Experiment2, load_results, parse_args, results_dir, summarize, write_table


def main():
    args = parse_args(__doc__)
    exp = Experiment2(args.quick)
    cfg = exp.cfg
    alphas, fpr, tpr = load_results(exp, args.quick)
    i = int(np.argmin(np.abs(alphas - cfg.roc_highlight_alpha)))

    header = ["Detector", "partial AUC (FPR<=0.1)", "CFAR gap", f"worst-case TPR@{cfg.fpr_level_np}"]
    write_table(results_dir(args.quick) / "table2.csv", header, exp.model_names,
                summarize(fpr, tpr, i, -4, cfg.fpr_level_np), "Table 2 (locally correlated noise)")


if __name__ == "__main__":
    main()
