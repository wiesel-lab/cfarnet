#!/usr/bin/env python
"""Evaluate Experiment 3 detectors (AMF, L-AMF, Kelly, L-Kelly, Bnet, CFARnet)
across `n_trials` random covariance draws and save ROC/FPR/TPR grids to
results/exp3/results.npz.

Usage:
    python exp3_secondary_data/evaluate.py [--quick]

Requires checkpoints from train.py (run with the same --quick setting).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from common.roc import roc_curve
from exp3_secondary_data import data as data_mod
from exp3_secondary_data.baselines import AMFDetector, KellyDetector
from exp3_secondary_data.config import get_config
from exp3_secondary_data.model import Detector

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "exp3"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"

MODEL_NAMES = ["AMF", "L-AMF", "Kelly", "L-Kelly", "Bnet", "CFARnet"]
# classical detectors are unbounded quadratic-form ratios; learned detectors
# output the -log10(1-p) transform which saturates near 5.
THRESHOLD_RANGES = [(-50.0, 50.0)] * 4 + [(-5.0, 5.0)] * 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="must match the setting used for train.py")
    args = parser.parse_args()
    cfg = get_config(args.quick)
    signal = cfg.signal()
    lambdas = cfg.lambdas()

    if not (CHECKPOINT_DIR / "bnet.pt").exists():
        raise SystemExit(f"No checkpoints found in {CHECKPOINT_DIR}. Run train.py first (with the same --quick flag).")

    bnet = Detector(cfg, signal)
    bnet.load(CHECKPOINT_DIR / "bnet.pt")
    cfarnet = Detector(cfg, signal)
    cfarnet.load(CHECKPOINT_DIR / "cfarnet.pt")

    detectors = [
        AMFDetector(cov_ind=0),
        AMFDetector(cov_ind=1),
        KellyDetector(cfg.n_noise, cov_ind=0),
        KellyDetector(cfg.n_noise, cov_ind=1),
        bnet,
        cfarnet,
    ]

    n_models = len(detectors)
    fpr_all = np.zeros((cfg.n_trials, n_models, cfg.num_thresholds))
    tpr_all = np.zeros((cfg.n_trials, n_models, cfg.num_thresholds))

    np.random.seed(2)
    for trial in range(cfg.n_trials):
        cov = data_mod.sample_covariance(cfg.d)
        features, y = data_mod.generate_features(cfg.n_test, cfg.n_test, cfg.d, signal, cfg.n_noise, lambdas, cov=cov)
        for j, detector in enumerate(detectors):
            scores = detector.soft_predict(features)
            low, high = THRESHOLD_RANGES[j]
            fpr, tpr, _ = roc_curve(y, scores, low, high, cfg.num_thresholds)
            fpr_all[trial, j] = fpr
            tpr_all[trial, j] = tpr
        print(f"trial {trial + 1}/{cfg.n_trials} done")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        RESULTS_DIR / "results.npz",
        fpr=fpr_all,
        tpr=tpr_all,
        model_names=np.array(MODEL_NAMES),
    )
    print(f"Saved results to {RESULTS_DIR / 'results.npz'}")


if __name__ == "__main__":
    main()
