#!/usr/bin/env python3
"""point cloud → mask (E3 × PoinTr / AdaPoinTr, EXPERIMENT_LOG E3-PoinTr pre-registration step).
Rule "Closed operation expression" (main rule): output point (normalized coordinates) → patient system mm → original case clipping box;
  (1) Spheno: voxels within distance ≤ ρ of the nearest output point are foreground (EDT, physical distance); (2) binary_fill_holes to fill lumen; (3) erosion back to ρ: retain voxels with distance to external of (2) > ρ − 0.5·min(spacing)
  (Point on the tube surface, (1) push outer surface outward by ρ, (3) push back).
  ρ = f × median(nearest neighbor distance from output point cloud in this case) (mm); f is selected only from the ground truth point cloud in the Train tree (complete mask surface, 16,384 points) with the highest conversion upper limit,
  Do not consider any method output or sel_ref / Val when selecting f (ptr_convert_select.py).
points_to_mask(..., close=False) performs only (1)(2) "sphere union + hole filling" (for testing, not main rule)."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def nn_median(P_mm):
    d, _ = cKDTree(P_mm).query(P_mm, k=2)
    return float(np.median(d[:, 1]))


def points_to_mask(P_norm, shape, sp, center, scale, f, fill=True, close=True):
    sp = np.asarray(sp, np.float64); P = np.asarray(P_norm, np.float64) * scale + center
    rho = f * nn_median(np.unique(P, axis=0))      # Note 10-31: Recent neighbor distance calculated based on deduplicated points (PoinTr outputs a large number of completely coincident points, otherwise median = 0)
    ijk = np.rint(P / sp).astype(np.int64); ok = np.all((ijk >= 0) & (ijk < np.asarray(shape)), 1)
    seed = np.zeros(shape, bool); seed[tuple(ijk[ok].T)] = True
    if not seed.any():
        return seed, rho
    # Compute EDT only within point cloud boundary + ρ
    lo = np.maximum(ijk[ok].min(0) - np.ceil(rho / sp).astype(int) - 2, 0); hi = np.minimum(ijk[ok].max(0) + np.ceil(rho / sp).astype(int) + 3, shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    dist = ndi.distance_transform_edt(~seed[sl], sampling=sp)
    m = np.zeros(shape, bool); m[sl] = dist <= rho
    if fill:
        m = ndi.binary_fill_holes(m)
    if close:
        e = np.zeros(shape, bool); e[sl] = m[sl] & (ndi.distance_transform_edt(m[sl], sampling=sp) > rho - 0.5 * float(np.min(sp)))   # 10-31 Correction: Erosion retains only voxels within m
        m = e
    return m, rho
