"""Empirical ROC/CFAR/NP metrics shared by all three experiments.

Ported from the `my_roc_curve` / `calc_fpr_differnce` / `calc_wc_tpr` /
"TPR at FPR<=thresh" helpers that were duplicated (with minor variable-name
drift) across iid/, correlation/ and aux2/ in the original repo.
"""
import numpy as np


def roc_curve(y, yhat, low=-50.0, high=50.0, num_thresholds=10000):
    """Empirical FPR/TPR of a scalar detector score `yhat` over a fixed
    threshold grid `[low, high]`. Matches the paper's ROC definition: FPR/TPR
    are evaluated at every threshold in the grid, not just at the observed
    score values (as sklearn.metrics.roc_curve would do), which is what makes
    the CFAR ("FPR at the same threshold") comparison meaningful.

    The original repo computed this as a dense `scores[None,:] >= thresholds[:,None]`
    boolean matrix (O(n_samples * num_thresholds) memory -- ~1GB per call at
    paper scale of n_samples=100,000, num_thresholds=10,000). We compute the
    identical quantity (mean(scores >= t) for each t) via sorting + searchsorted
    instead, which is bit-for-bit equivalent but O((n_samples + num_thresholds) log n)
    instead of O(n_samples * num_thresholds), making full paper-scale evaluation
    practical on a CPU.
    """
    thresholds = np.linspace(low, high, num_thresholds)
    scores_h0 = np.sort(yhat[y == 0])
    scores_h1 = np.sort(yhat[y == 1])
    n0, n1 = len(scores_h0), len(scores_h1)
    fpr = (n0 - np.searchsorted(scores_h0, thresholds, side="left")) / n0
    tpr = (n1 - np.searchsorted(scores_h1, thresholds, side="left")) / n1
    return fpr, tpr, thresholds


def fpr_gap_at_threshold(fpr_a, fpr_b, level=0.01):
    """|FPR_a - FPR_b| at the threshold where FPR_a is closest to `level`.

    This is the scalar "CFAR gap" reported for Table 1-3's CFAR column: for a
    perfectly CFAR detector this is ~0 for any pair of nuisance-parameter
    values.
    """
    ind = int(np.argmin(np.abs(fpr_a - level)))
    return abs(fpr_a[ind] - fpr_b[ind])


def worst_case_tpr(fpr_a, tpr_a, fpr_b, tpr_b, level=0.01):
    """TPR of both curves at the threshold where the worse of the two FPRs is
    closest to `level` -- i.e. the TPR you actually get if you must pick one
    threshold that is safe under either nuisance-parameter value.
    """
    wc_fpr = np.maximum(fpr_a, fpr_b)
    ind = int(np.argmin(np.abs(wc_fpr - level)))
    return tpr_a[ind], tpr_b[ind]


def tpr_at_fixed_fpr(fpr_grid, tpr_grid, fpr_level=0.001):
    """Neyman-Pearson-style "TPR at FPR<=fpr_level" curve over a nuisance grid.

    fpr_grid, tpr_grid: arrays of shape [n_nuisance, n_models, n_thresholds].
    For each model, finds the single threshold index that is closest to
    fpr_level for every nuisance value, then keeps the most conservative
    (highest-threshold / lowest-actual-FPR) of those indices so the FPR<=level
    constraint holds across the whole nuisance sweep. Returns the resulting
    TPR-vs-nuisance curve for every model plus the chosen indices.
    """
    ind_per_nuisance = np.argmin(np.abs(fpr_grid - fpr_level), axis=2)  # [n_nuisance, n_models]
    ind = np.max(ind_per_nuisance, axis=0)  # [n_models]
    n_models = tpr_grid.shape[1]
    tpr_curve = np.stack([tpr_grid[:, m, ind[m]] for m in range(n_models)], axis=1)
    return tpr_curve, ind
