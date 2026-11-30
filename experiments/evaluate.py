"""Stage 2: FPR and TPR of every detector of one experiment over the nuisance
grid, at every threshold.

Usage:
    python experiments/evaluate.py --experiment {1,2,3} [--quick]

Requires the checkpoints of experiments/train.py (same --quick setting).
Output is saved to results/exp<k>/results.npz
"""
import numpy as np

from common import EXPERIMENTS, ROOT, load_networks, parse_args, results_dir
from src.roc import roc_curve


def main():
    args = parse_args(__doc__, experiment=True)
    exp = EXPERIMENTS[args.experiment](args.quick)
    detectors = exp.classical_detectors() + load_networks(exp, args.quick)
    grid = exp.nuisance_grid()
    n_thresholds = exp.cfg.num_thresholds
    fpr = np.zeros((len(grid), len(detectors), n_thresholds))
    tpr = np.zeros_like(fpr)

    np.random.seed(2)
    for i, value in enumerate(grid):
        x, y = exp.test_data(value)
        for j, detector in enumerate(detectors):
            low, high = exp.threshold_ranges[j]
            fpr[i, j], tpr[i, j], _ = roc_curve(y, detector.soft_predict(x), low, high, n_thresholds)
        print(f"{exp.nuisance}={value:.3g} done ({i + 1}/{len(grid)})")

    out = results_dir(args.quick) / exp.name / "results.npz"
    np.savez(out, grid=grid, fpr=fpr, tpr=tpr, model_names=np.array(exp.model_names))
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
