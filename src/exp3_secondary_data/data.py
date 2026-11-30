"""Data generation for Experiment 3: known signal with unknown covariance,
estimated from secondary (noise-only) data -- classical adaptive detection
(Kelly, AMF).

    x = A*s + w0,           w0 ~ N(0, Sigma)
    x_aux = (w1, ..., wN),  wi ~ N(0, Sigma) iid, N=n_noise secondary samples

Sigma itself is a fresh random draw per batch/test-point (sample covariance of
`2d` iid N(0,I_d) draws, matching aux2/cfar_aug.py's `generate_data`).

Both the classical detectors (AMF/Kelly/L-AMF/L-Kelly) and the learned
detectors operate on the same 15-dimensional feature vector: for each of
`n_lambdas` diagonal-loading levels lambda, the quadratic forms
    f1 = x' (Sigma_hat + lambda*I)^-1 x
    f2 = s'  (Sigma_hat + lambda*I)^-1 s
    f3 = x' (Sigma_hat + lambda*I)^-1 s
concatenated as [f1_0, f2_0, f3_0, f1_1, f2_1, f3_1, ...]. Sigma_hat is
estimated independently per sample from its own `n_noise` secondary draws
(matching the original script's per-test-point covariance estimate, not a
single shared estimate for the whole batch).
"""
import numpy as np


def sample_covariance(d):
    return np.cov(np.random.randn(d, 2 * d))


def build_features_batched(x, cov_hat, signal, lambdas):
    """x: [n, d]; cov_hat: [n, d, d] (one covariance estimate per row of x);
    signal: [d]. Returns features of shape [n, 3 * len(lambdas)]."""
    n, d = x.shape
    eye = np.eye(d)
    cols = []
    for lam in lambdas:
        inv_s = np.linalg.inv(cov_hat + lam * eye)  # [n, d, d], batched inverse
        inv_s_x = np.einsum("nij,nj->ni", inv_s, x)
        inv_s_signal = np.einsum("nij,j->ni", inv_s, signal)
        f1 = np.einsum("ni,ni->n", x, inv_s_x)
        f2 = np.einsum("j,nj->n", signal, inv_s_signal)
        f3 = np.einsum("ni,ni->n", x, inv_s_signal)
        cols += [f1, f2, f3]
    return np.stack(cols, axis=1)


def generate_features(n0, n1, d, signal, n_noise, lambdas, cov=None):
    """Balanced-ish batch: n0 H0 samples + n1 H1 samples (n1=0 for a pure-H0
    CFAR-penalty batch), each with its own independently-estimated covariance
    from n_noise secondary noise-only samples. Returns (features, y)."""
    if cov is None:
        cov = sample_covariance(d)
    chol = np.linalg.cholesky(cov)
    n = n0 + n1

    noise0 = np.random.randn(n0, d) @ chol.T
    amplitude = np.random.randn(n1)
    noise1 = np.random.randn(n1, d) @ chol.T
    x = np.concatenate([noise0, noise1 + amplitude[:, None] * signal[None, :]], axis=0)
    y = np.concatenate([np.zeros(n0), np.ones(n1)])

    aux = (np.random.randn(n * n_noise, d) @ chol.T).reshape(n, n_noise, d)
    cov_hat = np.einsum("nki,nkj->nij", aux, aux) / n_noise

    features = build_features_batched(x, cov_hat, signal, lambdas)
    return features, y
