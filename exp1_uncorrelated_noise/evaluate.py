#!/usr/bin/env python
"""Evaluate Experiment 1 detectors (2 classical baselines + Bnet + CFARnet)
across the sigma sweep and save ROC/FPR/TPR grids to results/exp1/results.npz.

Usage:
    python exp1_uncorrelated_noise/evaluate.py [--quick]

Requires checkpoints from train.py (run with the same --quick setting).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from common.roc import roc_curve
from exp1_uncorrelated_noise import data as data_mod
from exp1_uncorrelated_noise.baselines import GaussianGLRT, GMMGLRT
from exp1_uncorrelated_noise.config import get_config
from exp1_uncorrelated_noise.model import Detector

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "exp1"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"

MODEL_NAMES = ["Gaussian GLRT", "GMM GLRT", "Bnet", "CFARnet"]
# (low, high) threshold range per detector: baselines are unbounded GLRT
# statistics; learned detectors output the -log10(1-p) transform which
# saturates near 5.
THRESHOLD_RANGES = [(-50.0, 50.0), (-50.0, 50.0), (-5.0, 5.0), (-5.0, 5.0)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="must match the setting used for train.py")
    args = parser.parse_args()
    cfg = get_config(args.quick)

    if not (CHECKPOINT_DIR / "bnet.pt").exists():
        raise SystemExit(f"No checkpoints found in {CHECKPOINT_DIR}. Run train.py first (with the same --quick flag).")

    bnet = Detector(cfg)
    bnet.load(CHECKPOINT_DIR / "bnet.pt")
    cfarnet = Detector(cfg)
    cfarnet.load(CHECKPOINT_DIR / "cfarnet.pt")

    detectors = [GaussianGLRT(), GMMGLRT(cfg.eps, cfg.outlier_var), bnet, cfarnet]

    sigmas = cfg.eval_sigmas()
    n_models = len(detectors)
    fpr_all = np.zeros((len(sigmas), n_models, cfg.num_thresholds))
    tpr_all = np.zeros((len(sigmas), n_models, cfg.num_thresholds))

    np.random.seed(2)
    for i, sigma in enumerate(sigmas):
        x_test, y_test = data_mod.generate_fixed_sigma_data(
            cfg.n_test, cfg.d, sigma, cfg.eval_amplitude, cfg.eps, cfg.outlier_var
        )
        for j, detector in enumerate(detectors):
            scores = detector.soft_predict(x_test)
            low, high = THRESHOLD_RANGES[j]
            fpr, tpr, _ = roc_curve(y_test, scores, low, high, cfg.num_thresholds)
            fpr_all[i, j] = fpr
            tpr_all[i, j] = tpr
        print(f"sigma={sigma:.3f} done ({i + 1}/{len(sigmas)})")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        RESULTS_DIR / "results.npz",
        sigmas=sigmas,
        fpr=fpr_all,
        tpr=tpr_all,
        model_names=np.array(MODEL_NAMES),
    )
    print(f"Saved results to {RESULTS_DIR / 'results.npz'}")


if __name__ == "__main__":
    main()
