"""Shared coordinate decoder for the study DeepSDF and OccNet variants."""
import numpy as np
import torch
from torch import nn


class SineLayer(nn.Module):
    def __init__(self, in_f, out_f, is_first, omega0):
        super().__init__()
        self.omega0 = float(omega0)
        self.lin = nn.Linear(in_f, out_f)
        with torch.no_grad():
            if is_first:
                self.lin.weight.uniform_(-1.0 / in_f, 1.0 / in_f)
            else:
                b = np.sqrt(6.0 / in_f) / self.omega0
                self.lin.weight.uniform_(-b, b)
            self.lin.bias.zero_()

    def forward(self, x):
        return torch.sin(self.omega0 * self.lin(x))


class GlobalDecoder(nn.Module):
    """[z (code_dim), x_tilde (3)] -> Phi in MILLIMETRES.  `layers` = number of hidden layers."""

    def __init__(self, code_dim, hidden=256, layers=4, arch="siren", omega0=30.0):
        super().__init__()
        self.code_dim = int(code_dim)
        self.arch = arch
        d_in = self.code_dim + 3
        mods = []
        if arch == "siren":
            mods.append(SineLayer(d_in, hidden, True, omega0))
            for _ in range(layers - 1):
                mods.append(SineLayer(hidden, hidden, False, omega0))
            last = nn.Linear(hidden, 1)
            with torch.no_grad():
                b = np.sqrt(6.0 / hidden) / omega0
                last.weight.uniform_(-b, b)
                last.bias.zero_()
            mods.append(last)
        elif arch == "relu":
            mods.append(nn.Linear(d_in, hidden))
            mods.append(nn.ReLU())
            for _ in range(layers - 1):
                mods.append(nn.Linear(hidden, hidden))
                mods.append(nn.ReLU())
            mods.append(nn.Linear(hidden, 1))
        else:
            raise ValueError(arch)
        self.net = nn.Sequential(*mods)

    def forward(self, z, x):
        """z: (B, code_dim) already broadcast to the point batch; x: (B, 3)."""
        return self.net(torch.cat([z, x], -1)).squeeze(-1)

    def n_params(self):
        return int(sum(p.numel() for p in self.parameters()))
