"""Configuration for Experiment 2 (locally correlated AR(1) noise).

FULL matches Appendix A.6.2 / Table 2 / Fig. 2. QUICK is a fast smoke-test
scale only, not meant to reproduce the paper's numbers.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Config:
    # data-generating process
    d: int = 40
    max_alpha: float = 0.9
    signal_seed: int = 0

    # architecture
    hidden_conv: int = 20
    hidden_fc: int = 400

    # training
    batch_size: int = 100
    bnet_schedule: list = field(default_factory=lambda: [(2000, 0.001), (50000, 0.0001)])
    cfarnet_schedule: list = field(default_factory=lambda: [(2000, 0.001, 0.0), (50000, 0.0001, 0.1)])

    # evaluation
    n_alpha_eval: int = 10
    alpha_eval_low: float = 0.0
    alpha_eval_high: float = 0.9
    eval_amplitude: float = 0.4
    n_test: int = 200_000
    num_thresholds: int = 10_000
    fpr_level_np: float = 0.001
    roc_highlight_alpha: float = 0.8

    def eval_alphas(self):
        return np.linspace(self.alpha_eval_low, self.alpha_eval_high, self.n_alpha_eval)


def get_config(quick: bool) -> Config:
    if not quick:
        return Config()
    return Config(
        hidden_conv=4,
        hidden_fc=32,
        batch_size=16,
        bnet_schedule=[(60, 0.001), (40, 0.0001)],
        cfarnet_schedule=[(40, 0.001, 0.0), (60, 0.0001, 0.1)],
        n_alpha_eval=5,
        n_test=500,
        num_thresholds=2000,
    )
