#!/usr/bin/env python3
"""Cache anchors + supervision samples for a bank of trees, so stage B trains on GPU without CPU stalls.

Stage A fitted ONE tree with a free latent per anchor and showed that 8 dimensions per anchor is
already at the data's precision floor (EVIDENCE 13).  Stage B asks the compression question: can a
single small per-TREE code generate all of those per-anchor features?

What is cached per tree:
  anchors     C (n,3) mm, R (n,) mm          -- the centreline part of the representation
  anchor feat F (n,7): normalised position (3), log radius (1), local tangent (3)
              These are what the generator sees; they are derived from the centreline, which is
              stored separately anyway, so using them does NOT leak the surface geometry.
  samples     P, y, and for each point the covering patches (idx, weight, offset, radius)

Honesty note for any compression claim: the centreline (C, R) is 4 numbers per anchor and is NOT
compressed by stage B.  Total storage = centreline + code, and both must be reported.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import SimpleITK as sitk
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tree_reconstruct import _largest_component, _anchors

MAX_PATCH = 8


def anchor_features(C, R):
    """Per-anchor descriptor visible to the generator: position, scale, tangent."""
    centroid = C.mean(0)
    scale = float(np.percentile(np.linalg.norm(C - centroid, axis=1), 95)) + 1e-6
    pos = (C - centroid) / scale
    tree = cKDTree(C)
    tang = np.zeros_like(C)
    for i in range(len(C)):
        _, nn = tree.query(C[i], k=min(5, len(C)))
        nb = C[np.atleast_1d(nn)] - C[i]
        if len(nb) > 1:
            u, s, vt = np.linalg.svd(nb - nb.mean(0), full_matrices=False)
            tang[i] = vt[0]
    return np.concatenate([pos, np.log(R[:, None] + 1e-6), tang], 1).astype(np.float32), \
        centroid.astype(np.float32), scale


def build(sdf, spacing, C, R, n_pts, seed=0):
    vox = float(np.mean(spacing))
    rng = np.random.default_rng(seed)
    band = np.argwhere(np.abs(sdf) < 2.0 * vox)
    pick = rng.choice(len(band), min(n_pts, len(band)), replace=False)
    P = band[pick] * spacing[None, :]
    y = ndi.map_coordinates(sdf, (P / spacing).T, order=1, mode="nearest").astype(np.float32)
    tree = cKDTree(C)
    idx = np.full((len(P), MAX_PATCH), -1, np.int32)
    wgt = np.zeros((len(P), MAX_PATCH), np.float32)
    off = np.zeros((len(P), MAX_PATCH, 3), np.float32)
    rad = np.zeros((len(P), MAX_PATCH), np.float32)
    for i, cand in enumerate(tree.query_ball_point(P, float(R.max()))):
        rows = []
        for j in cand:
            d = P[i] - C[j]
            rr = float(np.linalg.norm(d))
            if rr >= R[j]:
                continue
            t = rr / R[j]
            w = (1.0 - t * t) ** 2
            if w > 1e-12:
                rows.append((w, j, d / R[j], R[j]))
        rows.sort(key=lambda r: -r[0])
        for k, (w, j, dn, rj) in enumerate(rows[:MAX_PATCH]):
            idx[i, k] = j; wgt[i, k] = w; off[i, k] = dn; rad[i, k] = rj
    keep = (idx >= 0).any(1)
    return P[keep].astype(np.float32), y[keep], idx[keep], wgt[keep], off[keep], rad[keep]
