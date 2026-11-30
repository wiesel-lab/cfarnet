"""Configuration for Experiment 1 (uncorrelated non-Gaussian noise).

FULL matches the settings in the paper (Appendix A.6.1) and Table 1/Fig. 1.
QUICK is a smoke-test scale (small net, few iterations, small test sets) meant
only to verify the pipeline runs end-to-end quickly on a CPU -- it will not
reproduce the paper's actual numbers.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Config:
    # data-generating process
    d: int = 40
    eps: float = 0.1
    outlier_var: float = 100.0
    train_sigma_low: float = 0.3
    train_sigma_high: float = 1.0

    # architecture
    hidden_size: int = 500
    n_hidden_layers: int = 3
    ensemble_size: int = 5

    # training
    batch_size: int = 500
    # (iters, lr) stages for Bnet
    bnet_schedule: list = field(default_factory=lambda: [(60000, 0.01), (10000, 0.001)])
    # (iters, lr, cfar_alpha2) stages for CFARnet -- alpha2=0 stage is a warm start
    cfarnet_schedule: list = field(default_factory=lambda: [
        (10000, 0.01, 0.0),
        (30000, 0.01, 0.1),
        (100000, 0.001, 0.1),
    ])

    # evaluation
    n_sigma_eval: int = 11
    sigma_eval_low: float = 0.5
    sigma_eval_high: float = 1.0
    eval_amplitude: float = 0.5
    n_test: int = 100_000
    num_thresholds: int = 10_000
    fpr_level_np: float = 0.001
    roc_highlight_sigma: float = 0.7  # which sigma to draw the single ROC panel at (Fig. 1 left)

    def eval_sigmas(self):
        return np.linspace(self.sigma_eval_low, self.sigma_eval_high, self.n_sigma_eval)


def get_config(quick: bool) -> Config:
    if not quick:
        return Config()
    return Config(
        hidden_size=64,
        n_hidden_layers=2,
        ensemble_size=2,
        batch_size=32,
        bnet_schedule=[(60, 0.01), (20, 0.001)],
        cfarnet_schedule=[(20, 0.01, 0.0), (40, 0.01, 0.1), (40, 0.001, 0.1)],
        n_sigma_eval=5,
        n_test=1000,
        num_thresholds=2000,
    )
