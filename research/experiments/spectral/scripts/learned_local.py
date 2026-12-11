#!/usr/bin/env python3
"""Stage A: can a LEARNED local feature beat the analytic basis at equal parameter budget?

EVIDENCE 12.5 established that the centreline-anchored analytic representation (orthonormal
radial polynomials x spherical harmonics, 27 coefficients per anchor) reaches a median error of
about 1/3 voxel and cannot be improved by any of the knobs tried -- the residual is attributed to
low-order spectral truncation smoothing the SDF.  If that attribution is right, replacing the
analytic basis with a learned feature of the SAME WIDTH should break through, because a network
is not constrained to a fixed low-order function space.

The comparison is deliberately tight:
  * same anchors (alpha=1.0, K=2.0, from the same skeleton)
  * same partition-of-unity weights w_i = (1-t^2)^2
  * same evaluation points
  * same per-anchor budget: latent_dim = 27 by default, matching L=2,N=2
The only difference is Phi_i(x) = decoder(z_i, (x-p_i)/R_i) * R_i instead of a basis sum.

The decoder is SHARED across anchors, so its weights are a per-CASE constant, not a per-anchor
cost; its size is reported separately and must be included honestly in any compression claim.
This is an auto-decoder fit to ONE tree (the analytic coefficients are likewise per-tree), so it
measures REPRESENTATION CAPACITY, not generalisation -- stage B is where generalisation enters.

Precision: fp32 + TF32, no autocast (project rule; implicit heads degrade in reduced precision).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import SimpleITK as sitk
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tree_reconstruct import (_largest_component, _anchors, _radial_poly, _fit_patch,
                              _eval_patches)

MAX_PATCH_PER_POINT = 8          # keep the 8 highest-weight patches covering a point


class Decoder(nn.Module):
    """Shared local decoder: (latent, normalised offset) -> SDF in units of the patch radius."""

    def __init__(self, latent_dim, hidden=64, layers=3):
        super().__init__()
        dims = [latent_dim + 3] + [hidden] * (layers - 1) + [1]
        mods = []
        for i in range(len(dims) - 1):
            mods.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                mods.append(nn.SiLU())
        self.net = nn.Sequential(*mods)

    def forward(self, z, off):
        return self.net(torch.cat([z, off], dim=-1)).squeeze(-1)


def build_samples(sdf, spacing, C, R, n_fit, n_eval, seed=0):
    """Precompute, for each sample point, the covering patches and their PU weights."""
    vox = float(np.mean(spacing))
    rng = np.random.default_rng(seed)
    band = np.argwhere(np.abs(sdf) < 2.0 * vox)
    pick = rng.choice(len(band), min(n_fit + n_eval, len(band)), replace=False)
    P = band[pick] * spacing[None, :]
    y = ndi.map_coordinates(sdf, (P / spacing).T, order=1, mode="nearest")

    tree = cKDTree(C)
    idx = np.full((len(P), MAX_PATCH_PER_POINT), -1, np.int64)
    wgt = np.zeros((len(P), MAX_PATCH_PER_POINT), np.float32)
    off = np.zeros((len(P), MAX_PATCH_PER_POINT, 3), np.float32)
    rad = np.zeros((len(P), MAX_PATCH_PER_POINT), np.float32)
    for i, cand in enumerate(tree.query_ball_point(P, float(R.max()))):
        rows = []
        for j in cand:
            d = P[i] - C[j]
            rr = float(np.linalg.norm(d))
            if rr >= R[j]:
                continue
            t = rr / R[j]
            w = (1.0 - t * t) ** 2
            if w <= 1e-12:
                continue
            rows.append((w, j, d / R[j], R[j]))
        rows.sort(key=lambda r: -r[0])
        for k, (w, j, dn, rj) in enumerate(rows[:MAX_PATCH_PER_POINT]):
            idx[i, k] = j; wgt[i, k] = w; off[i, k] = dn; rad[i, k] = rj
    keep = (idx >= 0).any(1)
    return (P[keep], y[keep], idx[keep], wgt[keep], off[keep], rad[keep])


def blend(z, dec, idx, wgt, off, rad):
    """PU blend of decoded local SDFs; masked entries contribute zero weight."""
    m = idx >= 0
    zi = z[idx.clamp(min=0)]                                   # (B, K, d)
    phi = dec(zi, off) * rad                                   # decoder is scale-free
    w = wgt * m
    return (w * phi).sum(-1) / w.sum(-1).clamp(min=1e-12)


def run_case(label_path, latent_dim, hidden, layers, steps, lr, n_fit, n_eval, device, seed=0):
    img = sitk.ReadImage(str(label_path))
    spacing = np.asarray(img.GetSpacing()[::-1], float)
    vox = float(np.mean(spacing))
    mask = _largest_component(sitk.GetArrayFromImage(img) > 0)
    ein = ndi.distance_transform_edt(mask, sampling=spacing)
    eout = ndi.distance_transform_edt(~mask, sampling=spacing)
    sdf = (eout - ein).astype(np.float32)
    skel = skeletonize(mask, method="lee").astype(bool, copy=False)
    C, R = _anchors(skel, ein, spacing, 1.0, 2.0)

    P, y, idx, wgt, off, rad = build_samples(sdf, spacing, C, R, n_fit, n_eval, seed)
    n_ev = min(n_eval, len(P) // 3)
    tr = slice(0, len(P) - n_ev)
    ev = slice(len(P) - n_ev, len(P))

    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(device)
    T = lambda a, d=torch.float32: torch.as_tensor(a, dtype=d, device=dev)
    idx_t, wgt_t, off_t, rad_t, y_t = (T(idx, torch.int64), T(wgt), T(off), T(rad), T(y))

    z = nn.Parameter(torch.zeros(len(C), latent_dim, device=dev))
    nn.init.normal_(z, std=0.01)
    dec = Decoder(latent_dim, hidden, layers).to(dev)
    opt = torch.optim.Adam([{"params": [z], "lr": lr}, {"params": dec.parameters(), "lr": lr}])
    n_tr = tr.stop - tr.start
    bs = min(32768, n_tr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    curve = []
    t0 = time.monotonic()
    for st in range(steps):
        b = torch.randint(tr.start, tr.stop, (bs,), device=dev)
        pred = blend(z, dec, idx_t[b], wgt_t[b], off_t[b], rad_t[b])
        loss = (pred - y_t[b]).abs().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if st % max(steps // 20, 1) == 0 or st == steps - 1:
            curve.append((st, float(loss.detach()) / vox))
    train_sec = time.monotonic() - t0

    with torch.no_grad():
        pe = blend(z, dec, idx_t[ev], wgt_t[ev], off_t[ev], rad_t[ev])
        e_learn = ((pe - y_t[ev]).abs() / vox).cpu().numpy()

    # analytic baseline on the SAME evaluation points
    L, N = 2, 2
    Cp = [_radial_poly(float(r), N) for r in R]
    co = [_fit_patch(sdf, C[j], float(R[j]), spacing, 10, 12, L, N, Cp[j]) for j in range(len(C))]
    tree = cKDTree(C)
    va, ok = _eval_patches(P[ev], C, R, co, Cp, L, N, tree, float(R.max()))
    ya = y[ev]
    g = ok & np.isfinite(va)
    e_ana = np.abs(va[g] - ya[g]) / vox

    dec_params = sum(p.numel() for p in dec.parameters())
    return {
        "spacing_zyx_mm": spacing.tolist(), "voxel_mm_mean": vox,
        "n_anchors": int(len(C)), "latent_dim": latent_dim,
        "decoder_hidden": hidden, "decoder_layers": layers, "decoder_params": int(dec_params),
        "latent_params": int(len(C) * latent_dim),
        "analytic_params": int(len(C) * (N + 1) * (L + 1) ** 2),
        "steps": steps, "train_seconds": round(train_sec, 1),
        "loss_curve_voxels": [[int(a), round(b, 5)] for a, b in curve],
        "n_eval": int(len(e_learn)),
        "learned": {"median_voxels": float(np.median(e_learn)),
                    "rmse_voxels": float(np.sqrt(np.mean(e_learn ** 2))),
                    "p90_voxels": float(np.percentile(e_learn, 90))},
        "analytic": {"median_voxels": float(np.median(e_ana)),
                     "rmse_voxels": float(np.sqrt(np.mean(e_ana ** 2))),
                     "p90_voxels": float(np.percentile(e_ana, 90))},
    }
