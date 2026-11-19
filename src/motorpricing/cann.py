"""Combined actuarial neural network (CANN, Schelldorfer and Wuthrich 2019) for claim frequency.

The network does not replace the tariff GLM, it corrects it: the expected claim count of a policy is
    mu = exposure * exp(eta_GLM(x) + NN(x)),
where eta_GLM is the linear predictor of the fitted Poisson GLM and NN is a small network with embeddings for the
categorical features. The last layer starts at zero, so training starts at the GLM and moves away from it only where
the data support it; the loss is the Poisson deviance with exposure as offset. A plain network of the same size
(without the GLM skip) and the ensemble average of several seeds are the comparisons.

Needs PyTorch (CPU is enough): pip install torch.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .model import CATEGORICAL, NUMERIC


def prepare(train: pd.DataFrame, *others: pd.DataFrame):
    """Embedding indices of the categorical features and standardised numerics; levels and scales from `train`."""
    levels = {c: sorted(train[c].astype(str).unique()) for c in CATEGORICAL}
    num_train = np.column_stack([np.log(train["Density"].astype(float)) if c == "Density" else train[c].astype(float).clip(upper=150 if c == "BonusMalus" else None)
                                 for c in NUMERIC])
    mu, sd = num_train.mean(axis=0), num_train.std(axis=0)

    def one(x: pd.DataFrame):
        idx = np.column_stack([pd.Categorical(x[c].astype(str), categories=levels[c]).codes for c in CATEGORICAL]).astype(np.int64)
        idx = np.where(idx < 0, 0, idx)
        num = np.column_stack([np.log(x["Density"].astype(float)) if c == "Density" else x[c].astype(float).clip(upper=150 if c == "BonusMalus" else None)
                               for c in NUMERIC])
        return idx, ((num - mu) / sd).astype(np.float32)

    return levels, one(train), [one(o) for o in others]


@dataclass
class Config:
    hidden: tuple[int, int] = (20, 10)
    embed_dim: int = 2
    lr: float = 2e-3
    batch: int = 4096
    max_epochs: int = 80
    patience: int = 8
    weight_decay: float = 1e-5
    dropout: float = 0.0


def poisson_deviance(y: np.ndarray, mu: np.ndarray, w: np.ndarray | None = None) -> float:
    y, mu = np.asarray(y, dtype=float), np.asarray(mu, dtype=float)
    term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0) - (y - mu)
    d = 2 * term
    return float(np.average(d, weights=w)) if w is not None else float(d.mean())


def fit_predict(levels: dict, train_in, val_in, test_in, y_train, offset_train, w_train, y_val, offset_val, w_val,
                offset_test, cfg: Config = Config(), seed: int = 0, glm_skip: bool = True) -> tuple[np.ndarray, dict]:
    """Train one network and return its predicted claims per unit exposure on the test policies.

    `offset_*` is the GLM linear predictor (log claims per year); with glm_skip False it is replaced by the log of the
    training mean, i.e. a plain network that starts at a constant."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.ModuleList([nn.Embedding(len(levels[c]), cfg.embed_dim) for c in CATEGORICAL])
            d_in = len(CATEGORICAL) * cfg.embed_dim + len(NUMERIC)
            self.body = nn.Sequential(nn.Linear(d_in, cfg.hidden[0]), nn.Tanh(), nn.Dropout(cfg.dropout),
                                      nn.Linear(cfg.hidden[0], cfg.hidden[1]), nn.Tanh())
            self.out = nn.Linear(cfg.hidden[1], 1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self, idx, num):
            z = torch.cat([e(idx[:, j]) for j, e in enumerate(self.emb)] + [num], dim=1)
            return self.out(self.body(z)).squeeze(1)

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    base = (lambda off: off) if glm_skip else (lambda off: np.full_like(off, np.log(np.average(y_train / np.maximum(w_train, 1e-9), weights=w_train))))
    t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt)
    tr = (t(train_in[0], torch.long), t(train_in[1]), t(y_train), t(base(offset_train)), t(w_train))
    va = (t(val_in[0], torch.long), t(val_in[1]), t(y_val), t(base(offset_val)), t(w_val))

    def loss_of(batch):
        idx, num, y, off, w = batch
        mu = w * torch.exp(off + net(idx, num))
        return (2 * (torch.where(y > 0, y * torch.log(torch.clamp(y, min=1e-12) / mu), torch.zeros_like(y)) - (y - mu))).mean()

    best, best_state, bad, history = np.inf, None, 0, []
    n = len(y_train)
    for epoch in range(cfg.max_epochs):
        net.train()
        perm = torch.as_tensor(rng.permutation(n))
        for i in range(0, n, cfg.batch):
            sel = perm[i:i + cfg.batch]
            opt.zero_grad()
            loss_of(tuple(a[sel] for a in tr)).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(loss_of(va))
        history.append(v)
        if v < best - 1e-6:
            best, best_state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        corr = net(t(test_in[0], torch.long), t(test_in[1])).numpy()
    off_test = offset_test if glm_skip else np.full_like(offset_test, np.log(np.average(y_train / np.maximum(w_train, 1e-9), weights=w_train)))
    return np.exp(off_test + corr), {"epochs": len(history), "best_validation_deviance": best}
