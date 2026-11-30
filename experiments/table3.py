"""Reproduces Table 3 of the paper: secondary data, unknown covariance.

Usage:
    python experiments/table3.py [--quick]

The check marks of the paper are replaced by the numbers they summarize:
partial AUC (ROC), FPR gap (CFAR) and worst-case TPR at FPR <= 0.001 (NP).
Requires train.py and evaluate.py for --experiment 3.
Output is saved to results/table3.csv
"""
from common import Experiment3, load_results, parse_args, results_dir, summarize, write_table


def main():
    args = parse_args(__doc__)
    exp = Experiment3(args.quick)
    cfg = exp.cfg
    _, fpr, tpr = load_results(exp, args.quick)
    rows = summarize(fpr[:, exp.reported], tpr[:, exp.reported], 0, -3, cfg.fpr_level_np)

    header = ["Detector", "partial AUC (FPR<=0.1)", "CFAR gap", f"worst-case TPR@{cfg.fpr_level_np}"]
    write_table(results_dir(args.quick) / "table3.csv", header, [exp.model_names[j] for j in exp.reported], rows,
                "Table 3 (secondary data)")


if __name__ == "__main__":
    main()
