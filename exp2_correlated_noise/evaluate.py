#!/usr/bin/env python
"""Evaluate Experiment 2 detectors (Adaptive baseline + Bnet + CFARnet) across
the alpha sweep and save ROC/FPR/TPR grids to results/exp2/results.npz.

Usage:
    python exp2_correlated_noise/evaluate.py [--quick]

Requires checkpoints from train.py (run with the same --quick setting).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from common.roc import roc_curve
from exp2_correlated_noise import data as data_mod
from exp2_correlated_noise.baselines import AdaptiveMatchedFilter
from exp2_correlated_noise.config import get_config
from exp2_correlated_noise.model import Detector

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "exp2"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"

MODEL_NAMES = ["Adaptive", "Bnet", "CFARnet"]
# baseline is an unbounded quadratic-form statistic; learned detectors output
# the -log10(1-p) transform which saturates near 5.
THRESHOLD_RANGES = [(-50.0, 50.0), (-5.0, 5.0), (-5.0, 5.0)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="must match the setting used for train.py")
    args = parser.parse_args()
    cfg = get_config(args.quick)
    signal = data_mod.make_signal(cfg.d, cfg.signal_seed)

    if not (CHECKPOINT_DIR / "bnet.pt").exists():
        raise SystemExit(f"No checkpoints found in {CHECKPOINT_DIR}. Run train.py first (with the same --quick flag).")

    bnet = Detector(cfg, signal)
    bnet.load(CHECKPOINT_DIR / "bnet.pt")
    cfarnet = Detector(cfg, signal)
    cfarnet.load(CHECKPOINT_DIR / "cfarnet.pt")

    detectors = [AdaptiveMatchedFilter(signal), bnet, cfarnet]

    alphas = cfg.eval_alphas()
    n_models = len(detectors)
    fpr_all = np.zeros((len(alphas), n_models, cfg.num_thresholds))
    tpr_all = np.zeros((len(alphas), n_models, cfg.num_thresholds))

    np.random.seed(2)
    for i, alpha in enumerate(alphas):
        x_test, y_test = data_mod.generate_eval_data(cfg.n_test, cfg.d, signal, alpha, cfg.eval_amplitude)
        for j, detector in enumerate(detectors):
            scores = detector.soft_predict(x_test)
            low, high = THRESHOLD_RANGES[j]
            fpr, tpr, _ = roc_curve(y_test, scores, low, high, cfg.num_thresholds)
            fpr_all[i, j] = fpr
            tpr_all[i, j] = tpr
        print(f"alpha={alpha:.3f} done ({i + 1}/{len(alphas)})")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        RESULTS_DIR / "results.npz",
        alphas=alphas,
        fpr=fpr_all,
        tpr=tpr_all,
        model_names=np.array(MODEL_NAMES),
    )
    print(f"Saved results to {RESULTS_DIR / 'results.npz'}")


if __name__ == "__main__":
    main()
