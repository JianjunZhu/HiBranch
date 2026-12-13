#!/usr/bin/env python3
"""Polynomial basis of curves: monomial (current) and Bernstein (new).

Why change basis (EXPERIMENT_LOG 41.2 / 41.5): coefficients are *independently quantified*, while monomial basis at higher orders
Poor conditions—large coefficients with cancellation, quantization damage offset, 8th-order quantization shift reaches 5.7 tube radii,
Thus the encoder can only (correctly) reject higher-order, dynamic order is infeasible.

Four candidate same-criterion measured (COSTA 454 branch, quantified curve RMS offset, normalized unit, tube radius 0.016):

| deg | monomial | Chebyshev | Legendre | **Bernstein** |
|----:|-------:|----------:|---------:|--------------:|
|   2 | 0.00862| 0.00981   | 0.01154  | **0.00659**   |
|   8 | 0.08084| 0.00989   | 0.01226  | **0.00612**   |

Each degree of Bernstein is optimal and nearly independent of degree because it is non-negative and sums to 1 (unit decomposition),
thus sum_k B_k(t)^2 <= 1, error does not amplify pointwise; Legendre's isotropy holds only in L^2 average sense,
At endpoint, sum_k P_k^2 reaches d+1, and we zoom pointwise to sqrt(d+1). Our error is pointwise sensitive
(The curve is offset, so the tube is placed incorrectly); thus, Bernstein is appropriate.

Another three randomly acquired properties:
  · P(0) = b_0, P(1) = b_d **are the coefficients themselves** — endpoint loss and zero-bit fork seam directly read coefficients;
  All coefficients are dimensionally consistent (all control points, unit mm) and share the same average basis function 1/(d+1),
    Thus, the weighted leverage() of each node degrades to a constant — the "misaligned loss" in EXPERIMENT_LOG 33/34 automatically vanishes;
  Convexity property: decoded curve must lie within the control polygon; no bad coefficient will drive the curve to infinity.

Follows rep["basis"] and checkpoint args, no block-level switch—
EVIDENCE 53/56 records eight instances where module-level variable states silently revert to defaults upon import.
"""
from __future__ import annotations

from math import comb

import numpy as np

MONO, BERN = "mono", "bern"
BASES = (MONO, BERN)


def design(t, deg, basis=MONO):
    """(n, deg+1) design matrix. Column order consistent with `np.vander` (higher degrees first) to preserve monomial path alignment bit by bit."""
    t = np.asarray(t, np.float64)
    if basis == MONO:
        return np.vander(t, deg + 1)
    if basis == BERN:
        # Put higher orders first: the j-th column corresponds to k = deg - j
        return np.stack([comb(deg, deg - j) * t ** (deg - j) * (1.0 - t) ** j
                         for j in range(deg + 1)], 1)
    raise ValueError(f"unknown base {basis!r}, optional {BASES}")


def elevate(coef, deg_to, basis=MONO):
    """Rewrite the deg_from degree coefficients exactly as deg_to degree (deg_to >= deg_from) coefficients of the same curve.

    Monomial: higher-order terms padded with zeros (np.vander has higher orders first, thus pad rows at the front).
    Bernstein: standard degree recursion b'_k = (k/d') b_{k-1} + (1 - k/d') b_k (here, sequence index is converted as k = deg - j).
    """
    coef = np.atleast_2d(np.asarray(coef, np.float64))
    d = coef.shape[0] - 1
    if deg_to == d:
        return coef
    assert deg_to > d, f"Degree reduction is unsupported {d} -> {deg_to}"
    if basis == MONO:
        return np.vstack([np.zeros((deg_to - d, coef.shape[1])), coef])
    for dd in range(d, deg_to):                   # Go up one level each time
        b = coef[::-1]                            # change to k-th order: b[k]
        nb = np.empty((dd + 2, coef.shape[1]))
        for k in range(dd + 2):
            lo = b[k - 1] if k >= 1 else 0.0
            hi = b[k] if k <= dd else 0.0
            a = k / (dd + 1.0)
            nb[k] = a * lo + (1.0 - a) * hi
        coef = nb[::-1]
    return coef


def fit(P, deg, basis=MONO, oversample=None):
    """Chord-length parameterized coordinate-wise least squares; return (coef, arclen). Semantically equivalent to `tree_codec._fit`.

    Underdetermined branches (number of anchors <= deg) are fitted to deg_eff = n-1 based on data support, then precisely promoted to deg.
    This replaces the original "complete endpoints row": after completing the row, the system remains rank-deficient, `lstsq` falls back to the **minimum norm** solution,
    The minimum norm solution varies with the basis—deg 2, 2 anchor points: Bernstein sets the middle control point to 0,
    The curve is pulled toward the origin (realized single-anchor or double-anchor branch makes resampling anchor count double).
    B-spline interpolation yields the same curve in both bases, hence the `fit` result is base-independent (nodal values remain equal before and after refinement).

    oversample (EXPERIMENT_LOG §81.13): set to max(1, n // oversample - 1), i.e., each coefficient
    Oversample at least n - 1 distinct points. n - 1 order interpolation passes through all anchors; skeletal anchor points have noise, and high-order interpolation oscillates between points,
    control points are pushed out (coronary 8th order max coefficient 15 m, §81.12); curve still passes through anchors, not visible in zero-learning reconstruction, only appears during encoding.
    Default None matches the original behavior bit by bit.
    """
    P = np.asarray(P, np.float64)
    n = len(P)
    if n == 1:
        # Constant function: a monomial has only a non-zero constant term; Bernstein: all control points equal this constant (unit decomposition).
        c = np.zeros((1, P.shape[1])); c[0] = P[0]
        return elevate(c, deg, basis), 0.0
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    L = float(s[-1]); t = s / max(L, 1e-9)
    # The order is determined by the number of different t values, not the number of anchors: overlapping anchors (arc length degeneration, L ~ 0) cause the design matrix to be rank-deficient,
    # `lstsq` will fall back to the minimum-norm solution, which varies with the basis. Empirical data from 245 branches show that 7 have radius profiles thus branching.
    n_t = len(np.unique(np.round(t, 12)))
    deg_eff = min(deg, n_t - 1)
    if oversample is not None:
        deg_eff = min(deg_eff, max(1, n_t // int(oversample) - 1))
    coef, *_ = np.linalg.lstsq(design(t, deg_eff, basis), P, rcond=None)
    return elevate(coef, deg, basis), L


def endpoint_rows(deg, basis=MONO):
    """P(0) and P(1) as a linear combination with respect to coefficients, (2, deg+1).

    Bernstein's two lines are unit vectors (endpoints are control points), in monomial case P(1) is all 1 (sum of all terms).
    Endpoint loss and bifurcation suturing only require these two lines, no special handling needed for the base.
    """
    return design(np.array([0.0, 1.0]), deg, basis)
