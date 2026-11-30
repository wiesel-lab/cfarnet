"""Shared plumbing for the experiment scripts: one registry entry per
experiment (detectors, test data, nuisance grid) and the summary metrics of
Tables 1-3.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from src.exp1_uncorrelated_noise import baselines as baselines1, config as config1, data as data1, model as model1
from src.exp2_correlated_noise import baselines as baselines2, config as config2, data as data2, model as model2
from src.exp3_secondary_data import baselines as baselines3, config as config3, data as data3, model as model3
from src.roc import fpr_gap_at_threshold, tpr_at_fixed_fpr

# Classical detectors are unbounded statistics; learned detectors output the
# -log10(1-p) transform, which saturates near 5.
CLASSICAL_RANGE = (-50.0, 50.0)
LEARNED_RANGE = (-5.0, 5.0)


class Experiment1:
    """Uncorrelated non-Gaussian noise (Fig. 1 / Table 1). Nuisance: sigma."""

    name = "exp1"
    nuisance = "sigma"
    model_names = ["Gaussian GLRT", "GMM GLRT", "Bnet", "CFARnet"]
    threshold_ranges = [CLASSICAL_RANGE] * 2 + [LEARNED_RANGE] * 2

    def __init__(self, quick):
        self.cfg = config1.get_config(quick)

    def new_network(self):
        return model1.Detector(self.cfg)

    def fit_stage(self, network, iters, lr, alpha2):
        cfg = self.cfg
        network.fit_stage(cfg.batch_size, iters, lr, alpha2, cfg.train_sigma_low, cfg.train_sigma_high)

    def classical_detectors(self):
        return [baselines1.GaussianGLRT(), baselines1.GMMGLRT(self.cfg.eps, self.cfg.outlier_var)]

    def nuisance_grid(self):
        return self.cfg.eval_sigmas()

    def test_data(self, sigma):
        cfg = self.cfg
        return data1.generate_fixed_sigma_data(cfg.n_test, cfg.d, sigma, cfg.eval_amplitude, cfg.eps, cfg.outlier_var)


class Experiment2:
    """Locally correlated AR(1) noise (Fig. 2 / Table 2). Nuisance: alpha."""

    name = "exp2"
    nuisance = "alpha"
    model_names = ["Adaptive", "Bnet", "CFARnet"]
    threshold_ranges = [CLASSICAL_RANGE] + [LEARNED_RANGE] * 2

    def __init__(self, quick):
        self.cfg = config2.get_config(quick)
        self.signal = data2.make_signal(self.cfg.d, self.cfg.signal_seed)

    def new_network(self):
        return model2.Detector(self.cfg, self.signal)

    def fit_stage(self, network, iters, lr, alpha2):
        network.fit_stage(self.cfg.batch_size, iters, lr, alpha2)

    def classical_detectors(self):
        return [baselines2.AdaptiveMatchedFilter(self.signal)]

    def nuisance_grid(self):
        return self.cfg.eval_alphas()

    def test_data(self, alpha):
        cfg = self.cfg
        return data2.generate_eval_data(cfg.n_test, cfg.d, self.signal, alpha, cfg.eval_amplitude)


class Experiment3:
    """Secondary data / Kelly (Fig. 3 / Table 3 / Table A.4). Nuisance: the
    covariance Sigma, so the grid indexes random covariance draws."""

    name = "exp3"
    nuisance = "trial"
    model_names = ["AMF", "L-AMF", "Kelly", "L-Kelly", "Bnet", "CFARnet"]
    threshold_ranges = [CLASSICAL_RANGE] * 4 + [LEARNED_RANGE] * 2
    # Detectors reported in Fig. 3 and Table 3. AMF and L-AMF are evaluated
    # but not part of the paper's figure and tables.
    reported = [2, 3, 4, 5]

    def __init__(self, quick):
        self.cfg = config3.get_config(quick)
        self.signal = self.cfg.signal()

    def new_network(self):
        return model3.Detector(self.cfg, self.signal)

    def fit_stage(self, network, iters, lr, alpha2):
        network.fit_stage(self.cfg.batch_size, iters, lr, alpha2)

    def classical_detectors(self):
        n = self.cfg.n_noise
        return [
            baselines3.AMFDetector(cov_ind=0),
            baselines3.AMFDetector(cov_ind=1),
            baselines3.KellyDetector(n, cov_ind=0),
            baselines3.KellyDetector(n, cov_ind=1),
        ]

    def nuisance_grid(self):
        return np.arange(1, self.cfg.n_trials + 1)

    def test_data(self, trial):
        cfg = self.cfg
        cov = data3.sample_covariance(cfg.d)
        return data3.generate_features(cfg.n_test, cfg.n_test, cfg.d, self.signal, cfg.n_noise, cfg.lambdas(), cov=cov)


EXPERIMENTS = {1: Experiment1, 2: Experiment2, 3: Experiment3}


def parse_args(doc, experiment=False, **extra):
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    if experiment:
        parser.add_argument("--experiment", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--quick", action="store_true", help="fast smoke-test settings instead of paper scale")
    for name, default in extra.items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    return parser.parse_args()


def results_dir(quick):
    """results/ at paper scale, results/quick/ for the smoke test, so a smoke
    test never overwrites trained checkpoints."""
    path = ROOT / "results" / "quick" if quick else ROOT / "results"
    path.mkdir(parents=True, exist_ok=True)
    return path


def checkpoint_dir(exp, quick):
    return results_dir(quick) / exp.name / "checkpoints"


def load_networks(exp, quick):
    """The trained [Bnet, CFARnet] of one experiment."""
    path = checkpoint_dir(exp, quick)
    networks = []
    for name in ("bnet", "cfarnet"):
        if not (path / f"{name}.pt").exists():
            flag = " --quick" if quick else ""
            raise SystemExit(f"No checkpoints in {path}. Run first: "
                             f"python experiments/train.py --experiment {exp.name[-1]}{flag}")
        network = exp.new_network()
        network.load(path / f"{name}.pt")
        networks.append(network)
    return networks


def load_results(exp, quick):
    """(nuisance grid, fpr, tpr), fpr and tpr of shape [n_nuisance, n_models, n_thresholds]."""
    path = results_dir(quick) / exp.name / "results.npz"
    if not path.exists():
        flag = " --quick" if quick else ""
        raise SystemExit(f"{path} not found. Run first: "
                         f"python experiments/evaluate.py --experiment {exp.name[-1]}{flag}")
    npz = np.load(path)
    return npz["grid"], npz["fpr"], npz["tpr"]


def summarize(fpr, tpr, roc_index, log10_fpr_low, fpr_level):
    """The three criteria of the paper for every detector: partial AUC (ROC),
    FPR gap between the two ends of the nuisance grid (CFAR) and worst-case
    TPR under the FPR constraint (NP)."""
    tpr_curve, _ = tpr_at_fixed_fpr(fpr, tpr, fpr_level)
    grid = np.logspace(log10_fpr_low, -1, 200)
    rows = []
    for j in range(fpr.shape[1]):
        # FPR is non-increasing along the threshold grid; np.interp needs an
        # ascending x-array, so both are reversed.
        auc = float(np.mean(np.interp(grid, fpr[roc_index, j][::-1], tpr[roc_index, j][::-1])))
        gap = float(fpr_gap_at_threshold(fpr[0, j], fpr[-1, j], level=0.01))
        rows.append([auc, gap, float(np.min(tpr_curve[:, j]))])
    return rows


def write_table(path, header, names, rows, title):
    """Print a table and save it as csv."""
    print(f"\n=== {title} ===")
    width = max(len(h) for h in header[1:]) + 3
    print(f"{header[0]:<15}" + "".join(f"{h:>{width}}" for h in header[1:]))
    for name, row in zip(names, rows):
        print(f"{name:<15}" + "".join(f"{v:>{width}.4f}" for v in row))
    with open(path, "w") as f:
        f.write(",".join(header) + "\n")
        for name, row in zip(names, rows):
            f.write(",".join([name] + [f"{v:.6f}" for v in row]) + "\n")
    print(f"Saved {path.relative_to(ROOT)}")
