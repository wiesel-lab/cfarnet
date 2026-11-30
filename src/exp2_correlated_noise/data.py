"""Data generation for Experiment 2: known signal in locally correlated
(AR(1)) Gaussian noise.

    x = A * s + w,   w ~ N(0, Sigma),   Sigma_ij = alpha^|i-j|
    H0: A = 0        H1: A ~ N(0, 1)

`s` is a fixed random signal vector (not all-ones), generated once from a
dedicated seed so training and evaluation always use the identical signal.
Ported from correlation/train_new.py.
"""
import numpy as np


def make_signal(d, seed=0):
    rng = np.random.RandomState(seed)
    return rng.randn(d) / 1.5


def ar1_covariance(alpha, d):
    idx = np.arange(d)
    exponent = np.abs(idx[:, None] - idx[None, :])
    return alpha ** exponent


def ar1_covariance_batch(alpha, d):
    """alpha: array of shape [n]. Returns covariance matrices, shape [n, d, d]."""
    idx = np.arange(d)
    exponent = np.abs(idx[:, None] - idx[None, :]).astype(float)
    return alpha[:, None, None] ** exponent[None, :, :]


def sample_correlated_noise(n, cov):
    """n iid N(0, cov) samples via Cholesky. Any matrix square root gives the
    same distribution; Cholesky is far cheaper per-call than the symmetric
    `scipy.linalg.sqrtm` used in the original repo, which matters here since a
    fresh alpha (and hence a fresh covariance) is drawn every training
    iteration."""
    chol = np.linalg.cholesky(cov)
    z = np.random.randn(n, cov.shape[0])
    return z @ chol.T


def generate_batch(batch_size, d, signal, max_alpha):
    """One training batch: a single random alpha shared by the whole batch,
    per-sample Bernoulli labels and Gaussian amplitudes (matches
    `generate_random_data` in the original script)."""
    alpha = np.random.rand() * max_alpha
    y = (np.random.rand(batch_size) > 0.5).astype(np.float64)
    amplitude = np.random.randn(batch_size)
    cov = ar1_covariance(alpha, d)
    noise = sample_correlated_noise(batch_size, cov)
    x = noise + (amplitude * y)[:, None] * signal[None, :]
    return x, y, alpha


def generate_h0_at_alpha(n, d, alpha):
    """Pure-H0 (noise-only) batch at a single fixed alpha -- used for the CFAR
    MMD penalty during CFARnet training."""
    cov = ar1_covariance(alpha, d)
    return sample_correlated_noise(n, cov)


def generate_eval_data(n, d, signal, alpha, amplitude):
    """Balanced H0/H1 test set at one fixed alpha and H1 amplitude."""
    cov = ar1_covariance(alpha, d)
    x0 = sample_correlated_noise(n, cov)
    y0 = np.zeros(n)
    x1 = sample_correlated_noise(n, cov) + amplitude * signal[None, :]
    y1 = np.ones(n)
    x = np.concatenate([x0, x1], axis=0)
    y = np.concatenate([y0, y1], axis=0)
    return x, y
