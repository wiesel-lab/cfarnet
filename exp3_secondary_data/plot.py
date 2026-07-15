#!/usr/bin/env python
"""Reproduce Fig. 3, Table 3, and Table A.4 from results.npz.

Usage:
    python exp3_secondary_data/plot.py [--quick]

Panels (matches Fig. 3 in the paper, which only shows Kelly/L-Kelly/Bnet/CFARnet
-- AMF and L-AMF are computed in evaluate.py but not part of the paper's
reported figure/table for this experiment):
  (a) ROC at trial 0 (some specific covariance draw)
  (b) FPR at the same threshold: max-over-trials vs min-over-trials, for each
      threshold -- the CFAR-consistency check across random covariance draws
      (Fig. 3's nuisance parameter here is the whole random Sigma, not a
      scalar, so there is no single "low"/"high" pair to compare like in
      Experiments 1-2).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np

from common.plotting import apply_paper_style, new_figure, save_fig
from common.roc import fpr_gap_at_threshold, tpr_at_fixed_fpr
from exp3_secondary_data.config import get_config

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "exp3"
FIG_DIR = RESULTS_DIR / "figures"
# indices into MODEL_NAMES (evaluate.py) that the paper actually reports for
# this experiment: Kelly, L-Kelly, Bnet, CFARnet (AMF/L-AMF are excluded from
# Table 3 / Fig. 3 in the paper too).
REPORTED = [2, 3, 4, 5]
COLORS = {"Kelly": "yellow", "L-Kelly": "brown", "Bnet": "red", "CFARnet": "green"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    cfg = get_config(args.quick)

    npz = np.load(RESULTS_DIR / "results.npz", allow_pickle=True)
    fpr, tpr = npz["fpr"], npz["tpr"]  # [n_trials, n_models, T]
    all_model_names = list(npz["model_names"])
    model_names = [all_model_names[i] for i in REPORTED]

    apply_paper_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # (a) ROC at trial 0
    new_figure()
    for name, i in zip(model_names, REPORTED):
        plt.plot(fpr[0, i], tpr[0, i], label=name, color=COLORS[name])
    plt.xlim([1e-3, 0.1])
    plt.xscale("log")
    plt.xlabel("fpr")
    plt.ylabel("tpr")
    plt.title(r"ROC $\Sigma_1$ (trial 0)")
    plt.legend(loc=4)
    save_fig(str(FIG_DIR / "roc.png"))

    # (b) FPR at the same threshold: max-over-trials vs min-over-trials
    new_figure()
    for name, i in zip(model_names, REPORTED):
        fpr_max = np.max(fpr[:, i], axis=0)
        fpr_min = np.min(fpr[:, i], axis=0)
        plt.plot(fpr_max, fpr_min, label=name, color=COLORS[name])
    plt.plot([0, 1], [0, 1], "--", label="Perfect", color="black")
    plt.xlim(1e-3, 0.1)
    plt.ylim(1e-3, 0.1)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("max fpr over trials")
    plt.ylabel("min fpr over trials")
    plt.title("FPR at the same threshold")
    plt.legend(loc=4)
    save_fig(str(FIG_DIR / "fpr_fpr.png"))

    # Table 3 summary numbers (only the 4 detectors the paper reports)
    fpr_reported = fpr[:, REPORTED]  # [n_trials, 4, T]
    tpr_reported = tpr[:, REPORTED]
    tpr_curve, _ = tpr_at_fixed_fpr(fpr_reported, tpr_reported, cfg.fpr_level_np)  # [n_trials, 4]

    print("\n=== Table 3 (Experiment 3: secondary data / Kelly) ===")
    print(f"{'Detector':<12}{'partial AUC (fpr<=0.1)':>24}{'CFAR gap':>12}{'worst-case TPR@0.001':>22}")
    fpr_grid_log = np.logspace(-3, -1, 200)
    for col, name in enumerate(model_names):
        partial_auc = np.mean(np.interp(fpr_grid_log, fpr_reported[0, col][::-1], tpr_reported[0, col][::-1]))
        cfar_gap = fpr_gap_at_threshold(fpr_reported[0, col], fpr_reported[-1, col], level=0.01)
        worst_case_tpr = float(np.min(tpr_curve[:, col]))
        print(f"{name:<12}{partial_auc:>24.4f}{cfar_gap:>12.4f}{worst_case_tpr:>22.4f}")

    print(f"\n=== Table A.4 (TPR at FPR<={cfg.fpr_level_np} for each random covariance trial) ===")
    header = "".join(f"{'trial ' + str(t + 1):>10}" for t in range(cfg.n_trials))
    print(f"{'Detector':<12}{header}")
    for col, name in enumerate(model_names):
        row = "".join(f"{tpr_curve[t, col]:>10.3f}" for t in range(cfg.n_trials))
        print(f"{name:<12}{row}")

    print(f"\nSee {FIG_DIR} for figures.")


if __name__ == "__main__":
    main()
