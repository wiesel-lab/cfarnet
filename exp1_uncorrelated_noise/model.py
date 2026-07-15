"""Bnet / CFARnet architecture and training loop for Experiment 1.

Architecture ported from iid/cfar_fc_13_3_24_big_enseble.py: an ensemble of
`ensemble_size` independent MLPs (each Linear-ReLU stacked `n_hidden_layers`
times, hidden width `hidden_size`) whose output logits are averaged. This
ensemble -- not the single-MLP version in the similarly-named
cfar_fc_13_3_24_big.py -- is what the paper's Appendix A.6.1 describes ("5
copies of the network are performed in parallel and their outputs are
averaged") and is used for both Bnet and CFARnet; only the training loss
differs between the two.
"""
import numpy as np
import torch
from torch import nn

from common.mmd import MMDLoss, cfar_tail_penalty
from . import data as data_mod

device = "cuda" if torch.cuda.is_available() else "cpu"


class EnsembleMLP(nn.Module):
    def __init__(self, d, hidden_size=500, n_hidden_layers=3, ensemble_size=5):
        super().__init__()

        def make_net():
            layers = [nn.Linear(d, hidden_size), nn.ReLU()]
            for _ in range(n_hidden_layers - 1):
                layers += [nn.Linear(hidden_size, hidden_size), nn.ReLU()]
            layers.append(nn.Linear(hidden_size, 1))
            return nn.Sequential(*layers)

        self.nets = nn.ModuleList([make_net() for _ in range(ensemble_size)])

    def forward(self, x):
        return torch.stack([net(x) for net in self.nets], dim=0).mean(dim=0)


class Detector:
    """Bnet when trained with cfar_alpha2=0 at every stage; CFARnet when a
    stage has cfar_alpha2 > 0 (adds the hard-negative-tail MMD penalty)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.model = EnsembleMLP(cfg.d, cfg.hidden_size, cfg.n_hidden_layers, cfg.ensemble_size).to(device)
        self.bce = nn.BCELoss()
        self.mmd = MMDLoss()

    def fit_stage(self, batch_size, iters, lr, cfar_alpha2, sigma_low, sigma_high, log_every=200):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        for it in range(iters):
            x, y = data_mod.generate_data(batch_size, self.cfg.d, sigma_low, sigma_high, self.cfg.eps, self.cfg.outlier_var)
            x_t = torch.from_numpy(x).float().to(device)
            y_t = torch.from_numpy(y).float().to(device).reshape(-1, 1)

            optimizer.zero_grad()
            yhat = torch.sigmoid(self.model(x_t))
            loss_cls = self.bce(yhat, y_t)

            if cfar_alpha2:
                tail_pool = batch_size * 100
                sigma_1 = np.random.uniform(sigma_low, sigma_high)
                sigma_2 = np.random.uniform(sigma_low, sigma_high)
                x1 = data_mod.generate_h0_at_sigma(tail_pool, self.cfg.d, sigma_1, self.cfg.eps, self.cfg.outlier_var)
                x2 = data_mod.generate_h0_at_sigma(tail_pool, self.cfg.d, sigma_2, self.cfg.eps, self.cfg.outlier_var)
                yhat1 = torch.sigmoid(self.model(torch.from_numpy(x1).float().to(device)))
                yhat2 = torch.sigmoid(self.model(torch.from_numpy(x2).float().to(device)))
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
