"""
tcn_model.py
============
Small Temporal Convolutional Network (TCN) classifier.
Input  : X of shape (N, L, C)  -> L weekly steps, C feature channels
Output : probability of a positive subsequent net trading outcome

Standalone: does not import or modify any existing project file.
"""

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn

TCN_DEVICE = torch.device("cpu")  # model is tiny; CPU avoids touching the GPU cap


class _CausalConv(nn.Module):
    """1D convolution that never looks at future time steps."""

    def __init__(self, c_in, c_out, kernel, dilation):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation, padding=self.pad)

    def forward(self, x):
        out = self.conv(x)
        return out[:, :, : -self.pad] if self.pad > 0 else out


class _Block(nn.Module):
    def __init__(self, c_in, c_out, kernel, dilation, dropout):
        super().__init__()
        self.c1 = _CausalConv(c_in, c_out, kernel, dilation)
        self.c2 = _CausalConv(c_out, c_out, kernel, dilation)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = self.drop(self.act(self.c1(x)))
        h = self.drop(self.act(self.c2(h)))
        return self.act(h + self.res(x))


class TCN(nn.Module):
    def __init__(
        self,
        n_features: int,
        channels: int = 16,
        dilations: Tuple[int, ...] = (1, 2, 4),
        kernel: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        layers, c_in = [], n_features
        for d in dilations:
            layers.append(_Block(c_in, channels, kernel, d, dropout))
            c_in = channels
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(channels, 1)

    def forward(self, x):  # x: (B, C, L)
        h = self.net(x)
        return self.head(h[:, :, -1]).squeeze(-1)  # last time step -> logit


class TCNClassifier:
    """Seed-ensembled TCN with train-only standardisation."""

    def __init__(
        self,
        n_features: int,
        channels: int = 16,
        dilations: Tuple[int, ...] = (1, 2, 4),
        kernel: int = 3,
        dropout: float = 0.2,
        epochs: int = 30,
        lr: float = 1e-3,
        batch_size: int = 256,
        weight_decay: float = 1e-4,
        n_seeds: int = 3,
    ):
        self.n_features = n_features
        self.channels = channels
        self.dilations = dilations
        self.kernel = kernel
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.n_seeds = n_seeds
        self.models: List[TCN] = []
        self.mu = np.zeros((1, 1, n_features), dtype=np.float32)
        self.sd = np.ones((1, 1, n_features), dtype=np.float32)

    def _prep(self, X):
        Z = np.clip((X - self.mu) / self.sd, -5.0, 5.0)  # (N, L, C)
        return torch.tensor(
            Z.transpose(0, 2, 1), dtype=torch.float32, device=TCN_DEVICE
        )

    def fit(self, X, y):
        # Scaler is fitted on TRAINING data only
        self.mu = X.mean(axis=(0, 1), keepdims=True)
        self.sd = X.std(axis=(0, 1), keepdims=True) + 1e-8
        Xt = self._prep(X)
        yt = torch.tensor(y, dtype=torch.float32, device=TCN_DEVICE)

        pos = float(yt.sum().item())
        neg = float(len(yt) - pos)
        pos_weight = torch.tensor([neg / max(pos, 1.0)], device=TCN_DEVICE)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        self.models = []
        for seed in range(self.n_seeds):
            torch.manual_seed(seed)
            model = TCN(
                self.n_features,
                channels=self.channels,
                dilations=self.dilations,
                kernel=self.kernel,
                dropout=self.dropout,
            ).to(TCN_DEVICE)
            opt = torch.optim.Adam(
                model.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
            n = len(yt)
            for _ in range(self.epochs):
                model.train()
                perm = torch.randperm(n)
                for s in range(0, n, self.batch_size):
                    idx = perm[s : s + self.batch_size]
                    opt.zero_grad()
                    loss = loss_fn(model(Xt[idx]), yt[idx])
                    loss.backward()
                    opt.step()
            model.eval()
            self.models.append(model)
        return self

    def predict_proba(self, X):
        Xt = self._prep(X)
        with torch.no_grad():
            p = [torch.sigmoid(m(Xt)).cpu().numpy() for m in self.models]
        return np.mean(p, axis=0)
