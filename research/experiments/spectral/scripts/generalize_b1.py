#!/usr/bin/env python3
"""Does the per-tree code earn its keep, and does the representation generalise to unseen trees?

B1 (EVIDENCE 14) showed a 16-dimensional per-tree code reproduces all ~3000 anchor features to
0.378 voxel, and that growing the code 16x buys only 3%.  That raises a sharper question than
"can an encoder predict the code": is the code needed at all?

Two things are measured here on a held-out split (80 train trees / 20 test trees):

  code_dim = 0   z_i = G(f_i)                 -- no per-tree parameter whatsoever
  code_dim > 0   z_i = G(code_k, f_i)         -- as in B1

For test trees with code_dim > 0 the code is unknown, so it is obtained by TEST-TIME OPTIMISATION
(G and Dec frozen, only the new code is fitted) -- the standard auto-decoder protocol.  With
code_dim = 0 there is nothing to fit, so inference on a new tree is a single forward pass.

If code_dim = 0 matches the coded variants on held-out trees, then local surface shape is fully
determined by centreline geometry, generalisation is free, and the entire per-tree cost is the
centreline itself.  If it does not, the gap quantifies how much individual shape information the
centreline fails to carry.

Precision: fp32 + TF32, no autocast (project rule).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from learned_local import Decoder
from train_b1 import load_tree, blend


class Gen(nn.Module):
    """(optional per-tree code, anchor descriptor) -> per-anchor latent. code_dim=0 is allowed."""

    def __init__(self, code_dim, feat_dim, latent_dim, hidden=128, layers=4):
        super().__init__()
        self.code_dim = code_dim
        dims = [code_dim + feat_dim] + [hidden] * (layers - 1) + [latent_dim]
        mods = []
        for i in range(len(dims) - 1):
            mods.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                mods.append(nn.SiLU())
        self.net = nn.Sequential(*mods)

    def forward(self, code, feat):
        if self.code_dim == 0:
            return self.net(feat)
        return self.net(torch.cat([code.expand(feat.shape[0], -1), feat], -1))


def eval_trees(trees, codes, gen, dec):
    med, rms = [], []
    with torch.no_grad():
        for k, t in enumerate(trees):
            z = gen(None if codes is None else codes[k:k + 1], t["F"])
            s = slice(t["n_train"], t["n_train"] + t["n_eval"])
            p = blend(z, dec, t["idx"][s], t["wgt"][s], t["off"][s], t["rad"][s])
            e = ((p - t["y"][s]).abs() / t["vox"]).cpu().numpy()
            med.append(float(np.median(e))); rms.append(float(np.sqrt(np.mean(e ** 2))))
    return {"median_of_case_medians": float(np.median(med)),
            "median_of_case_rmse": float(np.median(rms)),
            "p90_of_case_medians": float(np.percentile(med, 90)), "n": len(med)}


def fit_test_codes(test, gen, dec, code_dim, steps, lr, pts, dev):
    """Test-time optimisation: only the new codes are trainable; G and Dec stay frozen."""
    if code_dim == 0:
        return None
    codes = nn.Parameter(torch.zeros(len(test), code_dim, device=dev))
    nn.init.normal_(codes, std=0.01)
    for p in list(gen.parameters()) + list(dec.parameters()):
        p.requires_grad_(False)
    opt = torch.optim.Adam([codes], lr=lr)
    for st in range(steps):
        loss = 0.0
        for k in np.random.randint(0, len(test), min(4, len(test))):
            t = test[k]
            b = torch.randint(0, t["n_train"], (pts,), device=dev)
            z = gen(codes[k:k + 1], t["F"])
            pr = blend(z, dec, t["idx"][b], t["wgt"][b], t["off"][b], t["rad"][b])
            loss = loss + (pr - t["y"][b]).abs().mean() / t["vox"]
        opt.zero_grad(set_to_none=True); (loss / 4).backward(); opt.step()
    for p in list(gen.parameters()) + list(dec.parameters()):
        p.requires_grad_(True)
    return codes.detach()
