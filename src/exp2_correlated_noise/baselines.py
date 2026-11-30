"""'Adaptive' baseline for Experiment 2: estimate alpha heuristically, plug
the resulting AR(1) covariance into the known-covariance matched filter.

Ported from correlation/train_new.py's `adaptive()`, vectorized with numpy's
batched matrix inverse instead of a per-sample Python loop / torch batching.
"""
import numpy as np

from . import data as data_mod


class AdaptiveMatchedFilter:
    def __init__(self, signal):
        self.signal = signal

    def soft_predict(self, x):
        s = self.signal
        d = len(s)
        # 1. Estimate amplitude assuming alpha=0 (plain matched filter), form residual.
        amp_hat = (x @ s) / (s @ s)
        z = x - amp_hat[:, None] * s[None, :]
        # 2. Estimate alpha via lag-1 sample autocorrelation of the residual.
        alpha_hat = np.mean(z[:, 1:] * z[:, :-1], axis=1) / np.mean(z ** 2, axis=1)
        alpha_hat = np.clip(alpha_hat, -0.999, 0.999)
        # 3. Plug Sigma(alpha_hat) into the known-covariance matched filter.
        cov = data_mod.ar1_covariance_batch(alpha_hat, d)
        inv_cov = np.linalg.inv(cov)
        inv_cov_x = np.einsum("nij,nj->ni", inv_cov, x)
        inv_cov_s = np.einsum("nij,j->ni", inv_cov, s)
        numerator = np.einsum("j,nj->n", s, inv_cov_x) ** 2
        denominator = np.einsum("j,nj->n", s, inv_cov_s)
        return numerator / denominator
