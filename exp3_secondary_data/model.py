"""Bnet / CFARnet architecture and training loop for Experiment 3.

Ported from aux2/cfar_aug.py's `Classifier`: a small MLP operating directly on
the 3*n_lambdas precomputed AMF/Kelly quadratic-form features (not raw x).
"""
import numpy as np
import torch
from torch import nn

from common.mmd import MMDLoss, cfar_tail_penalty
from . import data as data_mod

device = "cuda" if torch.cuda.is_available() else "cpu"


class FeatureMLP(nn.Module):
    def __init__(self, n_features, hidden_size=100):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        return self.net(x).reshape(-1)


class Detector:
    def __init__(self, cfg, signal):
        self.cfg = cfg
        self.signal = signal
        n_features = 3 * len(cfg.lambdas())
        self.model = FeatureMLP(n_features, cfg.hidden_size).to(device)
        self.bce = nn.BCELoss()
        self.mmd = MMDLoss()

    def fit_stage(self, batch_size, iters, lr, cfar_alpha2, log_every=200):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        lambdas = self.cfg.lambdas()
        for it in range(iters):
            feats, y = data_mod.generate_features(batch_size, batch_size, self.cfg.d, self.signal, self.cfg.n_noise, lambdas)
            x_t = torch.from_numpy(feats).float().to(device)
            y_t = torch.from_numpy(y).float().to(device)

            optimizer.zero_grad()
            yhat = torch.sigmoid(self.model(x_t))
            loss_cls = self.bce(yhat, y_t)

            if cfar_alpha2:
                tail_pool = batch_size * 100
                feats1, _ = data_mod.generate_features(tail_pool, 0, self.cfg.d, self.signal, self.cfg.n_noise, lambdas)
                feats2, _ = data_mod.generate_features(tail_pool, 0, self.cfg.d, self.signal, self.cfg.n_noise, lambdas)
                yhat1 = torch.sigmoid(self.model(torch.from_numpy(feats1).float().to(device))).reshape(-1, 1)
                yhat2 = torch.sigmoid(self.model(torch.from_numpy(feats2).float().to(device))).reshape(-1, 1)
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

    def soft_predict(self, features):
        self.model.eval()
        with torch.no_grad():
            x_t = torch.from_numpy(features).float().to(device)
            p = torch.sigmoid(self.model(x_t))
            score = -torch.log10(torch.clamp(1 - p, min=1e-5))
        return score.cpu().numpy().reshape(-1)

    def save(self, path):
        torch.save(self.model.state_dict(), path)

    def load(self, path):
        self.model.load_state_dict(torch.load(path, map_location=device))
        self.model.to(device)
