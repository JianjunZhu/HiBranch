#!/usr/bin/env python3
"""Stage B1: can ONE small per-tree code generate all per-anchor features?

Stage A (EVIDENCE 13) established that 8 free dimensions per anchor already sit at the precision
floor imposed by binary annotation, so stage B is about COMPRESSION, not accuracy:

    z_i = G(code_k, f_i)      f_i = anchor descriptor (normalised position, log radius, tangent)
    Phi_i(x) = Dec(z_i, (x - p_i)/R_i) * R_i
    Phi(x) = sum_i w_i Phi_i / sum_i w_i

`code_k` is a free per-tree vector (auto-decoder); G and Dec are shared across all trees.  The
question is how small `code_k` can get before reconstruction leaves the data floor.

Reference points, both measured on the SAME held-out points:
  * ceiling  : per-anchor free latent (stage A) -- what the architecture can do at all
  * floor    : the binary-annotation quantisation error, ~0.44-0.60 voxel median (EVIDENCE 13.2)

HONEST ACCOUNTING.  The generator sees f_i, which is derived from the centreline (C, R).  The
centreline is NOT compressed here and must be stored separately: 4 numbers per anchor.  So the
per-tree cost is  code_dim + 4 * n_anchors, and any compression ratio must quote that total, not
just code_dim.  This is stated in the output as `total_numbers_per_tree`.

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


class Generator(nn.Module):
    """(tree code, anchor descriptor) -> per-anchor latent."""

    def __init__(self, code_dim, feat_dim, latent_dim, hidden=128, layers=4):
        super().__init__()
        dims = [code_dim + feat_dim] + [hidden] * (layers - 1) + [latent_dim]
        mods = []
        for i in range(len(dims) - 1):
            mods.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                mods.append(nn.SiLU())
        self.net = nn.Sequential(*mods)

    def forward(self, code, feat):
        return self.net(torch.cat([code.expand(feat.shape[0], -1), feat], -1))


XSEC = [False]      # set by --xsec: append cross-section descriptors to the anchor feature


def _feat(d, path):
    """Anchor descriptor.  Default is the 7-d [pos, log r, tangent] the frozen decoder was trained
    on.  With XSEC, append the rotation-minimizing frame's axis U and the scale-free Fourier
    coefficients c1, c2 of the measured angular profile (EVIDENCE 43): without an angular term the
    field is rotationally symmetric about the tangent, i.e. a circular cross-section by
    construction, and that assumption costs Dice 0.10 / TD 12.2 on the same rasteriser."""
    F = d["F"]
    if not XSEC[0]:
        return F
    g = np.load(str(path).replace(".npz", ".graph.npz"))
    if "xsec_c" not in g:
        raise KeyError(f"{path} Missing xsec sidecar; run add_xsec_sidecar.py first")
    n = len(F)
    extra = np.concatenate([g["xsec_U"][:n], g["xsec_c"][:n]], 1).astype(np.float32)
    ok = g["xsec_ok"][:n].astype(np.float32)[:, None]
    extra[:, 3:] *= ok                       # invalid sections fall back to the circle (c=0)
    return np.concatenate([F, extra], 1)


def load_tree(path, device):
    d = np.load(path)
    T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
    n = len(d["C"])
    ne = max(len(d["P"]) // 4, 1)
    return {
        "id": Path(path).stem, "n_anchors": n, "vox": float(d["voxel_mm"]),
        "F": T(_feat(d, path)), "idx": T(d["idx"], torch.int64), "wgt": T(d["wgt"]),
        "off": T(d["off"]), "rad": T(d["rad"]), "y": T(d["y"]),
        "n_train": len(d["P"]) - ne, "n_eval": ne,
        "n_foreground": int(d["n_foreground"]),
    }


def blend(z, dec, idx, wgt, off, rad):
    m = idx >= 0
    phi = dec(z[idx.clamp(min=0)], off) * rad
    w = wgt * m
    return (w * phi).sum(-1) / w.sum(-1).clamp(min=1e-12)


def evaluate(trees, codes, gen, dec):
    out = []
    with torch.no_grad():
        for k, t in enumerate(trees):
            z = gen(codes[k:k + 1], t["F"])
            s = slice(t["n_train"], t["n_train"] + t["n_eval"])
            p = blend(z, dec, t["idx"][s], t["wgt"][s], t["off"][s], t["rad"][s])
            e = ((p - t["y"][s]).abs() / t["vox"]).cpu().numpy()
            out.append((float(np.median(e)), float(np.sqrt(np.mean(e ** 2)))))
    med = np.array([o[0] for o in out]); rms = np.array([o[1] for o in out])
    return {"median_of_case_medians": float(np.median(med)),
            "median_of_case_rmse": float(np.median(rms)),
            "p90_of_case_medians": float(np.percentile(med, 90))}
