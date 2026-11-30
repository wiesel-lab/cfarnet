"""Stage 1: train Bnet and CFARnet for one experiment.

Usage:
    python experiments/train.py --experiment {1,2,3} [--quick] [--seed 0]

Output is saved to results/exp<k>/checkpoints/{bnet,cfarnet}.pt
"""
import time

import numpy as np
import torch

from common import EXPERIMENTS, ROOT, checkpoint_dir, parse_args


def train(name, exp, schedule, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    network = exp.new_network()
    for k, stage in enumerate(schedule):
        iters, lr = stage[0], stage[1]
        alpha2 = stage[2] if len(stage) > 2 else 0.0
        print(f"[{name}] stage {k + 1}/{len(schedule)}: iters={iters} lr={lr} alpha2={alpha2}")
        start = time.time()
        exp.fit_stage(network, iters, lr, alpha2)
        print(f"[{name}] stage {k + 1} done in {time.time() - start:.1f}s")
    return network


def main():
    args = parse_args(__doc__, experiment=True, seed=0)
    exp = EXPERIMENTS[args.experiment](args.quick)
    out = checkpoint_dir(exp, args.quick)
    out.mkdir(parents=True, exist_ok=True)

    train("Bnet", exp, exp.cfg.bnet_schedule, args.seed).save(out / "bnet.pt")
    train("CFARnet", exp, exp.cfg.cfarnet_schedule, args.seed + 1).save(out / "cfarnet.pt")
    print(f"Saved checkpoints to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
