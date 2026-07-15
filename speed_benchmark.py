#!/usr/bin/env python
"""Table 1 SPEED column: inference time of Experiment 1's 4 detectors on a
10,000-sample test set. Ported from mesure_time.py, but using the paper's
stated SPEED definition ("inference time on a test set of 10000 samples") and
averaging over a few repeats for a stabler timing.

Usage:
    python speed_benchmark.py [--quick]

Requires exp1 checkpoints (run exp1_uncorrelated_noise/train.py first, with
the same --quick setting).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from exp1_uncorrelated_noise import data as data_mod
from exp1_uncorrelated_noise.baselines import GaussianGLRT, GMMGLRT
from exp1_uncorrelated_noise.config import get_config
from exp1_uncorrelated_noise.model import Detector

CHECKPOINT_DIR = Path(__file__).resolve().parent / "results" / "exp1" / "checkpoints"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="must match the setting used for exp1's train.py")
    parser.add_argument("--n-test", type=int, default=10_000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    cfg = get_config(args.quick)

    if not (CHECKPOINT_DIR / "bnet.pt").exists():
        raise SystemExit(f"No checkpoints found in {CHECKPOINT_DIR}. Run exp1_uncorrelated_noise/train.py first.")

    bnet = Detector(cfg)
    bnet.load(CHECKPOINT_DIR / "bnet.pt")
    cfarnet = Detector(cfg)
    cfarnet.load(CHECKPOINT_DIR / "cfarnet.pt")

    detectors = [
        ("Gaussian GLRT", GaussianGLRT()),
        ("GMM GLRT", GMMGLRT(cfg.eps, cfg.outlier_var)),
        ("Bnet", bnet),
        ("CFARnet", cfarnet),
    ]

    np.random.seed(0)
    x_test, _ = data_mod.generate_fixed_sigma_data(
        args.n_test // 2, cfg.d, sigma=0.7, amplitude=cfg.eval_amplitude, eps=cfg.eps, outlier_var=cfg.outlier_var
    )
    x_test = x_test[: args.n_test]

    print(f"\n=== Table 1 SPEED column (inference time on {len(x_test)} samples) ===")
    for name, detector in detectors:
        detector.soft_predict(x_test)  # warm-up
        times = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            detector.soft_predict(x_test)
            times.append((time.perf_counter() - start) * 1000)
        print(f"{name:<15}{np.mean(times):>8.2f} ms  (min {np.min(times):.2f}, max {np.max(times):.2f})")


if __name__ == "__main__":
    main()
