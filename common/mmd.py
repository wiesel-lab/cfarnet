"""Maximum Mean Discrepancy loss and the CFAR hard-negative-tail penalty.

Ported verbatim (math-wise) from the ~15 duplicate copies of this class across
the original CFAR repo (e.g. iid/cfar_fc_13_3_24_big_enseble.py,
correlation/train_new.py, aux2/cfar_aug.py).
"""
import torch
from torch import nn


class MMDLoss(nn.Module):
    """Multi-kernel Gaussian Maximum Mean Discrepancy (Gretton et al., 2012)."""

    def __init__(self, kernel_mul=2.0, kernel_num=5):
        super().__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul

    def gaussian_kernel(self, source, target):
        n_samples = source.size(0) + target.size(0)
        total = torch.cat([source, target], dim=0)
        total0 = total.unsqueeze(0).expand(total.size(0), total.size(0), total.size(1))
        total1 = total.unsqueeze(1).expand(total.size(0), total.size(0), total.size(1))
        l2_distance = ((total0 - total1) ** 2).sum(2)

        bandwidth = torch.sum(l2_distance.data) / (n_samples ** 2 - n_samples)
        bandwidth /= self.kernel_mul ** (self.kernel_num // 2)
        bandwidth_list = [bandwidth * (self.kernel_mul ** i) for i in range(self.kernel_num)]
        kernel_val = [torch.exp(-l2_distance / bw) for bw in bandwidth_list]
        return sum(kernel_val)

    def forward(self, source, target):
        batch_size = source.size(0)
        kernels = self.gaussian_kernel(source, target)
        xx = kernels[:batch_size, :batch_size]
        yy = kernels[batch_size:, batch_size:]
        xy = kernels[:batch_size, batch_size:]
        yx = kernels[batch_size:, :batch_size]
        return torch.mean(xx + yy - xy - yx)


def cfar_tail_penalty(scores_1, scores_2, mmd_loss, tail_size):
    """The CFAR ("hard-negative-tail") penalty used by every CFARnet in the paper.

    Given detector scores on two independent, pure-H0 batches drawn at two
    different nuisance-parameter values, keep only the top `tail_size` highest
    scores from each (the samples closest to a false alarm) and MMD-match
    their distributions. This is what CFARnet actually optimizes in
    Eq. (25)/Algorithm 2 of the paper -- matching only the low-FPR tail (not
    the full batch) is what makes the low-FPR regime CFAR without requiring a
    huge batch size everywhere.
    """
    tail_1 = torch.sort(scores_1, dim=0)[0][-tail_size:]
    tail_2 = torch.sort(scores_2, dim=0)[0][-tail_size:]
    return mmd_loss(tail_1, tail_2)
