"""Bnet / CFARnet architecture and training loop for Experiment 2.

1D-CNN ported from correlation/train_new.py's `Net`: Conv1d(1,h,3)-ReLU-
Conv1d(h,h,2)-ReLU-Conv1d(h,h,2)-ReLU-Flatten-Linear-ReLU-Linear-Sigmoid.
The flattened width is derived from `d` here instead of the hardcoded
`int_hidden=720` (=20 channels * 36, for d=40) in the original script, so the
architecture also works at the smaller `d`/channel counts used by --quick.
"""
import numpy as np
import torch
from torch import nn

from common.mmd import MMDLoss, cfar_tail_penalty
from . import data as data_mod

device = "cuda" if torch.cuda.is_available() else "cpu"


class Conv1DNet(nn.Module):
    def __init__(self, d, hidden_conv=20, hidden_fc=400):
        super().__init__()
        conv_out_len = d - 2 - 1 - 1  # kernel sizes 3, 2, 2 each shrink length by (k-1)
        self.conv = nn.Sequential(
            nn.Conv1d(1, hidden_conv, 3), nn.ReLU(),
            nn.Conv1d(hidden_conv, hidden_conv, 2), nn.ReLU(),
            nn.Conv1d(hidden_conv, hidden_conv, 2), nn.ReLU(),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_conv * conv_out_len, hidden_fc), nn.ReLU(),
            nn.Linear(hidden_fc, 1),
        )

    def forward(self, x):
        x = x.reshape(-1, 1, x.shape[-1])
        x = self.conv(x)
        return self.fc(x).reshape(-1)


class Detector:
    def __init__(self, cfg, signal):
        self.cfg = cfg
        self.signal = signal
        self.model = Conv1DNet(cfg.d, cfg.hidden_conv, cfg.hidden_fc).to(device)
        self.bce = nn.BCELoss()
        self.mmd = MMDLoss()

    def fit_stage(self, batch_size, iters, lr, cfar_alpha2, log_every=200):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        for it in range(iters):
            x, y, _ = data_mod.generate_batch(batch_size, self.cfg.d, self.signal, self.cfg.max_alpha)
            x_t = torch.from_numpy(x).float().to(device)
            y_t = torch.from_numpy(y).float().to(device)

            optimizer.zero_grad()
            yhat = torch.sigmoid(self.model(x_t))
            loss_cls = self.bce(yhat, y_t)

            if cfar_alpha2:
                tail_pool = batch_size * 100
                alpha_1 = np.random.uniform(0, self.cfg.max_alpha)
                alpha_2 = np.random.uniform(0, self.cfg.max_alpha)
                x1 = data_mod.generate_h0_at_alpha(tail_pool, self.cfg.d, alpha_1)
                x2 = data_mod.generate_h0_at_alpha(tail_pool, self.cfg.d, alpha_2)
                yhat1 = torch.sigmoid(self.model(torch.from_numpy(x1).float().to(device))).reshape(-1, 1)
                yhat2 = torch.sigmoid(self.model(torch.from_numpy(x2).float().to(device))).reshape(-1, 1)
                loss_reg = cfar_tail_penalty(yhat1, yhat2, self.mmd, batch_size)
            else:
                loss_reg = torch.zeros((), device=device)

            if torch.isnan(loss_reg):
                continue
            loss = loss_cls + cfar_alpha2 * loss_reg
            loss.backward()
            optimizer.step()

            if log_every and (it + 1) % log_every == 0:
                print(f"    iter {it + 1}/{iters}  loss_cls={loss_cls.item():.4f}  loss_reg={loss_reg.item():.4f}")

    def soft_predict(self, x):
        self.model.eval()
        with torch.no_grad():
            x_t = torch.from_numpy(x).float().to(device)
            p = torch.sigmoid(self.model(x_t))
            score = -torch.log10(torch.clamp(1 - p, min=1e-5))
        return score.cpu().numpy().reshape(-1)

    def save(self, path):
        torch.save(self.model.state_dict(), path)

    def load(self, path):
        self.model.load_state_dict(torch.load(path, map_location=device))
        self.model.to(device)
