"""Reproduces Table 1 of the paper: uncorrelated non-Gaussian noise.

Usage:
    python experiments/table1.py [--quick] [--n-test 10000] [--repeats 5]

The check marks of the paper are replaced by the numbers they summarize:
partial AUC (ROC), FPR gap (CFAR), worst-case TPR at FPR <= 0.001 (NP) and the
inference time on a test set of 10,000 samples (SPEED). The time depends on
the machine. Requires train.py and evaluate.py for --experiment 1.
Output is saved to results/table1.csv
"""
import time

import numpy as np

from common import Experiment1, load_networks, load_results, parse_args, results_dir, summarize, write_table
from src.exp1_uncorrelated_noise import data


def inference_time_ms(detector, x, repeats):
    detector.soft_predict(x)  # warm-up
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        detector.soft_predict(x)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.mean(times))


def main():
    args = parse_args(__doc__, n_test=10_000, repeats=5)
    exp = Experiment1(args.quick)
    cfg = exp.cfg
    sigmas, fpr, tpr = load_results(exp, args.quick)
    i = int(np.argmin(np.abs(sigmas - cfg.roc_highlight_sigma)))
    rows = summarize(fpr, tpr, i, -4, cfg.fpr_level_np)

    np.random.seed(0)
    x, _ = data.generate_fixed_sigma_data(args.n_test // 2, cfg.d, sigma=0.7, amplitude=cfg.eval_amplitude,
                                          eps=cfg.eps, outlier_var=cfg.outlier_var)
    for row, detector in zip(rows, exp.classical_detectors() + load_networks(exp, args.quick)):
        row.append(inference_time_ms(detector, x, args.repeats))

    header = ["Detector", "partial AUC (FPR<=0.1)", "CFAR gap", f"worst-case TPR@{cfg.fpr_level_np}", "SPEED (msec)"]
    write_table(results_dir(args.quick) / "table1.csv", header, exp.model_names, rows,
                "Table 1 (uncorrelated non-Gaussian noise)")


if __name__ == "__main__":
    main()
