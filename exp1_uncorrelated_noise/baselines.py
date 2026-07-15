"""Classical detectors for Experiment 1.

GaussianGLRT: the (10) known-covariance-family GLRT, assumes Gaussian noise.
GMMGLRT: the exact GLRT for the true (1-eps)N(0,1)+eps*N(0,outlier_var) noise
model, with the two unknown parameters (mu, sigma^2) fitted by a short
hand-rolled EM under H0 and H1. Ported from iid/cfar_fc_13_3_24_big_enseble.py
(`estimate`, `gmm_log_pdf`, `gmm_glrt`).
"""
import numpy as np


class GaussianGLRT:
    """T(x) = d * mean(x)^2 / var(x), the GLRT assuming Gaussian noise with
    unknown variance -- Eq. (10) in the paper."""

    def soft_predict(self, x):
        d = x.shape[1]
        return d * np.mean(x, axis=1) ** 2 / np.var(x, axis=1)


def _gaussian_pdf(x, mu, var):
    var = var.reshape(-1, 1)
    mu = mu.reshape(-1, 1)
    return 1.0 / np.sqrt(2 * np.pi * var) * np.exp(-0.5 * (x - mu) ** 2 / var)


class GMMGLRT:
    """GLRT for the true 2-component-mixture noise model, unknowns (mu, sigma^2)
    fitted by EM separately under H0 (mu fixed at 0) and H1 (mu free)."""

    def __init__(self, eps=0.1, outlier_var=100.0, em_iters=5):
        self.eps = eps
        self.outlier_var = outlier_var
        self.em_iters = em_iters

    def _estimate_mu(self, fracs1, x):
        const = self.outlier_var
        weight = 1 - (1 - 1 / const) * fracs1
        return np.sum(weight * x, axis=1) / np.sum(weight, axis=1)

    def _estimate_sigma(self, fracs1, x, mu):
        const = self.outlier_var
        fracs0 = 1 - fracs1
        return np.mean(fracs0 * (x - mu) ** 2 + (1 / const) * fracs1 * (x - mu) ** 2, axis=1)

    def _em(self, x, fit_mu):
        n = x.shape[0]
        mu_hat = np.random.randn(n) if fit_mu else np.zeros((n, 1))
        sigma_hat = np.random.rand(n) / 2 + 0.5
        for _ in range(self.em_iters):
            p_h0 = (1 - self.eps) * _gaussian_pdf(x, mu_hat, sigma_hat)
            p_h1 = self.eps * _gaussian_pdf(x, mu_hat, self.outlier_var * sigma_hat)
            fracs0 = p_h0 / (p_h0 + p_h1)
            fracs1 = 1 - fracs0
            if fit_mu:
                mu_hat = self._estimate_mu(fracs1, x).reshape(-1, 1)
            else:
                mu_hat = np.zeros((n, 1))
            sigma_hat = self._estimate_sigma(fracs1, x, mu_hat)
        return mu_hat, sigma_hat

    def _log_pdf(self, x, mu, sigma):
        gmm_pdf = (1 - self.eps) * _gaussian_pdf(x, mu, sigma) + self.eps * _gaussian_pdf(x, mu, sigma * self.outlier_var)
        return np.mean(np.log(gmm_pdf), axis=1)

    def soft_predict(self, x):
        mu1, sigma1 = self._em(x, fit_mu=True)
        mu0, sigma0 = self._em(x, fit_mu=False)
        return self._log_pdf(x, mu1, sigma1) - self._log_pdf(x, mu0, sigma0)
