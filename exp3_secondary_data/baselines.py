"""Classical adaptive detectors for Experiment 3, operating on the
precomputed quadratic-form features from data.py (columns
[f1_0,f2_0,f3_0, f1_1,f2_1,f3_1, ...], one triple per diagonal-loading lambda).

AMF (cov_ind=0, lambda=0): f3^2 / f2  -- Robey/Fuhrmann/Kelly/Nitzberg AMF.
Kelly (cov_ind=0, lambda=0): f3^2 / (f2*(1 + f1/n_noise)) -- Kelly's GLRT,
  with the extra (1+f1/n_noise) normalization that makes it CFAR exactly (not
  just asymptotically) for any n_noise.
L-AMF / L-Kelly: the same two formulas evaluated at cov_ind=1 (a nonzero
diagonal-loading level), used as the "regularized, non-asymptotic" variants.
"""


class AMFDetector:
    def __init__(self, cov_ind=0):
        self.cov_ind = cov_ind

    def soft_predict(self, features):
        i = self.cov_ind
        f2, f3 = features[:, i * 3 + 1], features[:, i * 3 + 2]
        return f3 ** 2 / f2


class KellyDetector:
    def __init__(self, n_noise, cov_ind=0):
        self.n_noise = n_noise
        self.cov_ind = cov_ind

    def soft_predict(self, features):
        i = self.cov_ind
        f1, f2, f3 = features[:, i * 3], features[:, i * 3 + 1], features[:, i * 3 + 2]
        return f3 ** 2 / (f2 * (1 + f1 / self.n_noise))
