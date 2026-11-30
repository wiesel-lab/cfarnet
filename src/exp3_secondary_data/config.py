"""Configuration for Experiment 3 (secondary-data / Kelly adaptive detection).

FULL matches Appendix A.6.3 / Table 3 / Table A.4 / Fig. 3. QUICK is a fast
smoke-test scale only, not meant to reproduce the paper's numbers.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Config:
    # data-generating process
    d: int = 5
    n_noise: int = 20  # number of secondary (noise-only) samples per covariance estimate
    n_lambdas: int = 5
    lambda_max: float = 0.3

    # architecture
    hidden_size: int = 100

    # training
    batch_size: int = 500
    bnet_schedule: list = field(default_factory=lambda: [(50000, 0.001)])
    cfarnet_schedule: list = field(default_factory=lambda: [(10000, 0.001, 0.0), (50000, 0.001, 0.5)])

    # evaluation
    n_trials: int = 5  # random covariance draws; also backs the Table A.4-style per-trial TPR table
    n_test: int = 100_000
    num_thresholds: int = 10_000
    fpr_level_np: float = 0.001

    def lambdas(self):
        return np.linspace(0, self.lambda_max, self.n_lambdas)

    def signal(self):
        return np.ones(self.d)


def get_config(quick: bool) -> Config:
    if not quick:
        return Config()
    return Config(
        hidden_size=16,
        batch_size=32,
        bnet_schedule=[(80, 0.001)],
        cfarnet_schedule=[(40, 0.001, 0.0), (60, 0.001, 0.5)],
        n_trials=2,
        n_test=500,
        num_thresholds=2000,
    )
