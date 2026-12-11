#!/usr/bin/env python3
"""End-to-end: represent a WHOLE airway tree by centreline-anchored SDF patches, and measure it.

EVIDENCE §10 measured single patches in isolation and inferred a whole-tree budget from patch
accuracy times coverage.  That inference skips the partition-of-unity blending, which is where a
patch decomposition usually loses accuracy.  This script closes that gap: it builds the complete
representation and evaluates it against the ground-truth surface, so the reported number is
measured rather than extrapolated.

Representation (the deliverable of stage one of the two-stage plan):

    tree  =  centreline graph (anchor positions)  +  one coefficient vector per anchor

    Phi_i(x) = sum_{n,l,m} c^i_{nlm} q_n(|x-p_i|) Y_lm(omega)          per-anchor local SDF
    Phi(x)   = sum_i w_i(x) Phi_i(x) / sum_i w_i(x),   w_i = (1-t^2)^2, t = |x-p_i| / R_i

The radial basis {q_n} is orthonormal w.r.t. r^2 dr on [0, R_i]; its POLYNOMIAL COEFFICIENTS are
obtained once by Cholesky of the analytic Gram matrix <r^a, r^b> = R^(a+b+3)/(a+b+3), so patches
can be evaluated at arbitrary points rather than only on their quadrature grid.

Metric: at ground-truth surface voxels the true SDF is 0, and |grad Phi| = 1 there, so |Phi(x)|
IS the surface displacement in mm.  Reported in voxels for comparability with §9/§10.

Total parameter count = (number of anchors) x (coefficients per anchor), which is what the
neural stage would have to generate.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import SimpleITK as sitk
from scipy.spatial import cKDTree
from scipy.special import sph_harm
from skimage.morphology import skeletonize

STRUCTURE_26 = np.ones((3, 3, 3), dtype=np.uint8)
NEIGHBORHOOD_26 = STRUCTURE_26.copy()
NEIGHBORHOOD_26[1, 1, 1] = 0


def _largest_component(mask):
    lab, n = ndi.label(mask, structure=STRUCTURE_26)
    if n <= 1:
        return mask.copy()
    s = np.bincount(lab.ravel())
    s[0] = 0
    return lab == int(np.argmax(s))


V_MIN_ABS, V_MIN_REL = 100, 0.01


def keep_components(mask, v_min_abs=V_MIN_ABS, v_min_rel=V_MIN_REL):
    """Every 26-connected component with >= max(v_min_abs, v_min_rel * largest) voxels.

    The U1 replacement for `_largest_component`: coronary arteries are two trees, hepatic veins two
    or three, and keeping only the largest silently drops the rest (median 41% of an ImageCAS mask,
    EXPERIMENT_LOG 77.5).  Specks below the floor are still dropped -- they are annotation noise,
    not anatomy -- and the thresholds are fixed module constants, not tuned per dataset."""
    lab, n = ndi.label(mask, structure=STRUCTURE_26)
    if n <= 1:
        return mask.copy()
    s = np.bincount(lab.ravel())
    s[0] = 0
    keep = np.flatnonzero(s >= max(v_min_abs, v_min_rel * s.max()))
    return np.isin(lab, keep)


def _ordered(coords):
    n = len(coords)
    if n <= 2:
        return coords
    d2 = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1)
    start = int(np.unravel_index(d2.argmax(), d2.shape)[0])
    order, rest = [start], set(range(n)) - {start}
    while rest:
        nxt = min(rest, key=lambda j: d2[order[-1], j])
        order.append(nxt)
        rest.discard(nxt)
    return coords[order]


def _perp(t):
    """Some unit vector perpendicular to t."""
    seed = np.array([0.0, 0.0, 1.0])
    if abs(float(t @ seed)) > 0.9:
        seed = np.array([1.0, 0.0, 0.0])
    u = seed - float(seed @ t) * t
    return u / max(np.linalg.norm(u), 1e-9)


def _anchors(skel, edt, spacing, alpha, K, offset=0.0, seed=0):
    """Anchors along the skeleton.

    `offset` displaces each anchor by offset * r_local PERPENDICULAR to the local centreline, i.e.
    off the medial axis.  This is the test of the EVIDENCE 12.1 claim that the accuracy ceiling
    comes from expanding about a point where the SDF is non-differentiable: if that claim holds,
    moving the expansion centre off the axis should improve the fit at matched patch count and
    matched patch radius.  Radii are unchanged so the comparison is not confounded by patch volume;
    coverage is reported and will drop, so the two schemes are compared on the (coverage, RMSE)
    plane rather than on RMSE alone.
    """
    deg = ndi.convolve(skel.astype(np.uint8), NEIGHBORHOOD_26, mode="constant")
    lab, n = ndi.label(skel & (deg == 2), structure=STRUCTURE_26)
    rng = np.random.default_rng(seed)
    C, R = [], []
    for cid in range(1, n + 1):
        co = np.argwhere(lab == cid)
        if len(co) < 2:
            continue
        path = _ordered(co)
        pmm = path * spacing[None, :]
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pmm, axis=0), axis=1))])
        nxt = 0.0
        for i in range(len(path)):
            if arc[i] < nxt:
                continue
            r = float(edt[tuple(path[i])])
            if r > 1e-6:
                q = pmm[i]
                if offset > 0:
                    a, b = max(i - 1, 0), min(i + 1, len(pmm) - 1)
                    tv = pmm[b] - pmm[a]
                    nrm = float(np.linalg.norm(tv))
                    if nrm > 1e-9:
                        tv = tv / nrm
                        u = _perp(tv); v = np.cross(tv, u)
                        ang = float(rng.uniform(0, 2 * np.pi))
                        q = q + offset * r * (np.cos(ang) * u + np.sin(ang) * v)
                C.append(q); R.append(K * r); nxt = arc[i] + alpha * r
            else:
                nxt = arc[i] + float(np.min(spacing))
    labj, nj = ndi.label(skel & (deg >= 3), structure=STRUCTURE_26)
    if nj:
        for c in ndi.center_of_mass(skel & (deg >= 3), labj, range(1, nj + 1)):
            v = np.array([int(round(t)) for t in c])
            if np.all(v >= 0) and np.all(v < np.array(skel.shape)):
                r = float(edt[tuple(v)])
                if r > 1e-6:
                    q = v * spacing
                    if offset > 0:
                        d = rng.normal(size=3); d /= max(np.linalg.norm(d), 1e-9)
                        q = q + offset * r * d
                    C.append(q); R.append(K * r)
    return np.asarray(C, float), np.asarray(R, float)


def _radial_poly(R_max, n_max):
    """Polynomial coefficients of {q_n} orthonormal w.r.t. r^2 dr on [0, R_max]."""
    a = np.arange(n_max + 1)
    G = R_max ** (a[:, None] + a[None, :] + 3) / (a[:, None] + a[None, :] + 3.0)
    L = np.linalg.cholesky(G)
    return np.linalg.inv(L)                      # row n = coefficients of q_n over {r^k}


def _quad(n_r, n_polar, R_max, l_max):
    xr, wr = np.polynomial.legendre.leggauss(n_r)
    r = 0.5 * R_max * (xr + 1.0)
    wr = 0.5 * R_max * wr
    xp, wp = np.polynomial.legendre.leggauss(n_polar)
    polar = np.arccos(xp)
    n_az = 2 * n_polar
    azim = np.arange(n_az) * (2 * np.pi / n_az)
    P, A = np.meshgrid(polar, azim, indexing="ij")
    W = np.outer(wp, np.full(n_az, 2 * np.pi / n_az))
    dirs = np.stack([np.cos(P), np.sin(P) * np.sin(A), np.sin(P) * np.cos(A)], -1)
    Y = {(l, m): sph_harm(m, l, A, P) for l in range(l_max + 1) for m in range(-l, l + 1)}
    return r, wr, dirs, W, Y


def _fit_patch(sdf, p_mm, R_max, spacing, n_r, n_polar, l_max, n_max, Cpoly):
    r, wr, dirs, W, Y = _quad(n_r, n_polar, R_max, l_max)
    pts = p_mm[None, None, None, :] + r[:, None, None, None] * dirs[None, :, :, :]
    idx = (pts / spacing[None, None, None, :]).reshape(-1, 3).T
    Phi = ndi.map_coordinates(sdf, idx, order=1, mode="nearest").reshape(len(r), *dirs.shape[:2])
    meas_r = wr * r ** 2
    Qv = np.array([sum(Cpoly[n, k] * r ** k for k in range(n_max + 1)) for n in range(n_max + 1)])
    coef = np.zeros((n_max + 1, (l_max + 1) ** 2), complex)
    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            ang = np.sum(Phi * (np.conj(Y[(l, m)]) * W)[None, :, :], axis=(1, 2))
            j = l * l + l + m
            for n in range(n_max + 1):
                coef[n, j] = np.sum(meas_r * Qv[n] * ang)
    return coef


def _eval_patches(x_mm, centres, radii, coefs, Cpolys, l_max, n_max, tree, max_r):
    """Partition-of-unity blend of the anchored local SDFs at arbitrary points."""
    num = np.zeros(len(x_mm))
    den = np.zeros(len(x_mm))
    for i, idx in enumerate(tree.query_ball_point(x_mm, max_r)):
        if not idx:
            continue
        xi = x_mm[i]
        for j in idx:
            d = xi - centres[j]
            rr = float(np.linalg.norm(d))
            if rr >= radii[j]:
                continue
            t = rr / radii[j]
            w = (1.0 - t * t) ** 2
            if w <= 0:
                continue
            polar = np.arccos(np.clip(d[0] / max(rr, 1e-12), -1, 1)) if rr > 1e-12 else 0.0
            azim = np.arctan2(d[1], d[2])
            val = 0.0
            Cp = Cpolys[j]
            qn = np.array([sum(Cp[n, k] * rr ** k for k in range(n_max + 1))
                           for n in range(n_max + 1)])
            for l in range(l_max + 1):
                for m in range(-l, l + 1):
                    jj = l * l + l + m
                    Ylm = sph_harm(m, l, azim, polar)
                    val += float(np.real(np.sum(coefs[j][:, jj] * qn) * Ylm))
            num[i] += w * val
            den[i] += w
    out = np.full(len(x_mm), np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out, ok


def process_case(label_path, alpha, K, l_max, n_max, n_r, n_polar, n_eval, max_anchors,
                 offset=0.0):
    img = sitk.ReadImage(str(label_path))
    spacing = np.asarray(img.GetSpacing()[::-1], float)
    vox = float(np.mean(spacing))
    mask = _largest_component(sitk.GetArrayFromImage(img) > 0)
    edt_in = ndi.distance_transform_edt(mask, sampling=spacing)
    edt_out = ndi.distance_transform_edt(~mask, sampling=spacing)
    sdf = (edt_out - edt_in).astype(np.float32)
    skel = skeletonize(mask, method="lee").astype(bool, copy=False)

    C, R = _anchors(skel, edt_in, spacing, alpha, K, offset=offset)
    if len(C) == 0:
        raise RuntimeError("no anchors")
    rng = np.random.default_rng(0)
    if max_anchors and len(C) > max_anchors:
        keep = rng.choice(len(C), max_anchors, replace=False)
        C, R = C[keep], R[keep]

    Cpolys = [_radial_poly(float(r), n_max) for r in R]
    coefs = [_fit_patch(sdf, C[i], float(R[i]), spacing, n_r, n_polar, l_max, n_max, Cpolys[i])
             for i in range(len(C))]

    er = ndi.binary_erosion(mask, structure=ndi.generate_binary_structure(3, 1))
    surf = np.argwhere(mask & ~er)
    if len(surf) > n_eval:
        surf = surf[rng.choice(len(surf), n_eval, replace=False)]
    x_mm = surf * spacing[None, :]

    tree = cKDTree(C)
    vals, ok = _eval_patches(x_mm, C, R, coefs, Cpolys, l_max, n_max, tree, float(R.max()))
    err = np.abs(vals[ok]) / vox
    n_coeff = (l_max + 1) ** 2 * (n_max + 1)
    return {
        "spacing_zyx_mm": spacing.tolist(), "voxel_mm_mean": vox,
        "alpha": alpha, "K": K, "l_max": l_max, "n_max": n_max, "offset": offset,
        "n_anchors": int(len(C)), "coeff_per_anchor": int(n_coeff),
        "total_parameters": int(len(C) * n_coeff),
        "n_foreground_voxels": int(mask.sum()),
        "n_surface_evaluated": int(len(x_mm)),
        "coverage": float(ok.mean()),
        "surface_rmse_voxels": float(np.sqrt(np.mean(err ** 2))) if err.size else None,
        "surface_median_voxels": float(np.median(err)) if err.size else None,
        "surface_p90_voxels": float(np.percentile(err, 90)) if err.size else None,
    }
