"""Data generation for Experiment 1: target detection in i.i.d. non-Gaussian
(outlier-contaminated) noise.

    x = A * 1_d + sigma * n,          n_i ~ (1-eps) N(0,1) + eps N(0, outlier_var)
    H0: A = 0                        H1: A ~ N(0, 1)

Ported from iid/cfar_fc_13_3_24_big_enseble.py.
"""
import numpy as np


def rand_nongaussian(size, eps=0.1, outlier_var=100.0):
    is_outlier = np.random.uniform(size=size) <= eps
    scale = np.where(is_outlier, np.sqrt(outlier_var), 1.0)
    return scale * np.random.normal(size=size)


def generate_x(amplitudes, sigmas, d, eps=0.1, outlier_var=100.0):
    """amplitudes, sigmas: shape [N, 1]. Returns x of shape [N, d]."""
    noise = sigmas * rand_nongaussian(size=(sigmas.shape[0], d), eps=eps, outlier_var=outlier_var)
    return amplitudes * np.ones((1, d)) + noise


def generate_data(n, d, sigma_low, sigma_high, eps=0.1, outlier_var=100.0):
    """Balanced H0/H1 batch. Returns (x [2n, d], y [2n])."""
    sigmas0 = np.random.uniform(sigma_low, sigma_high, size=(n, 1))
    x0 = generate_x(np.zeros((n, 1)), sigmas0, d, eps, outlier_var)
    y0 = np.zeros(n)

    sigmas1 = np.random.uniform(sigma_low, sigma_high, size=(n, 1))
    amplitudes1 = np.random.normal(size=(n, 1))
    x1 = generate_x(amplitudes1, sigmas1, d, eps, outlier_var)
    y1 = np.ones(n)

    x = np.concatenate([x0, x1], axis=0)
    y = np.concatenate([y0, y1], axis=0)
    return x, y


def generate_h0_at_sigma(n, d, sigma, eps=0.1, outlier_var=100.0):
    """Pure-H0 (noise-only) batch at a single fixed sigma value -- used for the
    CFAR MMD penalty during CFARnet training."""
    sigmas = sigma * np.ones((n, 1))
    return generate_x(np.zeros((n, 1)), sigmas, d, eps, outlier_var)


def generate_fixed_sigma_data(n, d, sigma, amplitude=0.5, eps=0.1, outlier_var=100.0):
    """Balanced H0/H1 test set at one fixed sigma and a fixed H1 amplitude,
    used for the evaluation sigma-sweep (paper uses A=0.5)."""
    x0 = generate_x(np.zeros((n, 1)), sigma * np.ones((n, 1)), d, eps, outlier_var)
    y0 = np.zeros(n)
    x1 = generate_x(amplitude * np.ones((n, 1)), sigma * np.ones((n, 1)), d, eps, outlier_var)
    y1 = np.ones(n)
    x = np.concatenate([x0, x1], axis=0)
    y = np.concatenate([y0, y1], axis=0)
    return x, y
