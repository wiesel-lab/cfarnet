"""Reproduces Table A.4 of the paper: TPR at FPR <= 0.001 for each of the
random covariance draws of the secondary-data experiment.

Usage:
    python experiments/table_a4.py [--quick]

Requires train.py and evaluate.py for --experiment 3.
Output is saved to results/table_a4.csv
"""
from common import Experiment3, load_results, parse_args, results_dir, write_table
from src.roc import tpr_at_fixed_fpr


def main():
    args = parse_args(__doc__)
    exp = Experiment3(args.quick)
    trials, fpr, tpr = load_results(exp, args.quick)
    tpr_curve, _ = tpr_at_fixed_fpr(fpr[:, exp.reported], tpr[:, exp.reported], exp.cfg.fpr_level_np)

    write_table(results_dir(args.quick) / "table_a4.csv", ["Detector"] + [f"TPR {t}" for t in trials],
                [exp.model_names[j] for j in exp.reported], tpr_curve.T,
                f"Table A.4 (TPR at FPR<={exp.cfg.fpr_level_np} per covariance draw)")


if __name__ == "__main__":
    main()
