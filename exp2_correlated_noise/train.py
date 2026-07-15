#!/usr/bin/env python
"""Train Bnet and CFARnet for Experiment 2 (locally correlated AR(1) noise).

Usage:
    python exp2_correlated_noise/train.py [--quick]

Writes checkpoints to results/exp2/checkpoints/{bnet,cfarnet}.pt
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from exp2_correlated_noise import data as data_mod
from exp2_correlated_noise.config import get_config
from exp2_correlated_noise.model import Detector

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "results" / "exp2" / "checkpoints"


def train_detector(name, cfg, signal, schedule, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    detector = Detector(cfg, signal)
    for stage_idx, stage in enumerate(schedule):
        iters, lr = stage[0], stage[1]
        alpha2 = stage[2] if len(stage) > 2 else 0.0
        print(f"[{name}] stage {stage_idx + 1}/{len(schedule)}: iters={iters} lr={lr} alpha2={alpha2}")
        start = time.time()
        detector.fit_stage(cfg.batch_size, iters, lr, alpha2)
        print(f"[{name}] stage {stage_idx + 1} done in {time.time() - start:.1f}s")
    return detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="fast smoke-test settings instead of paper scale")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = get_config(args.quick)
    signal = data_mod.make_signal(cfg.d, cfg.signal_seed)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    bnet = train_detector("Bnet", cfg, signal, cfg.bnet_schedule, args.seed)
    bnet.save(CHECKPOINT_DIR / "bnet.pt")

    cfarnet = train_detector("CFARnet", cfg, signal, cfg.cfarnet_schedule, args.seed + 1)
    cfarnet.save(CHECKPOINT_DIR / "cfarnet.pt")

    print(f"Saved checkpoints to {CHECKPOINT_DIR}")


if __name__ == "__main__":
    main()
