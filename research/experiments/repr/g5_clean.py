#!/usr/bin/env python3
"""§82.42.78 A: Deterministic topological cleanup of the rendering chain (pre-registered write-defined unique correction method).

clean6(P): repeatedly remove foreground voxels in the 6-neighborhood that have no foreground neighbors (voxels connected only by edges or corners to other foreground voxels, or completely isolated voxels) until none remain.
  Note: The removed voxel has no 6-neighbors, so it is not a 6-neighbor of any voxel—removing it does not cause any other voxel to lose its 6-neighbors; the second pass is necessarily 0,
  The loop is implemented literally as "until no more", passes are recorded accurately.
Position in rendering chain (g4_sample.decode_case(clean=True)): Φ < 0 → keep_components → clean6 → save.
  Place after keep_components such that "clean6 the saved mask" is bit-wise equivalent to "re-render with switch" (without introducing GPU re-render floating-point differences, §82.42.76).
Default closed; old products can be reproduced. Only uses numpy; both interpreters work.
"""
import numpy as np


def clean6(P):
    """→ (cleaned_mask (new array, same shape, bool), dict(passes, removed))."""
    P = np.asarray(P, bool)
    out = P.copy()
    if not out.any():
        return out, dict(passes=0, removed=0)
    idx = np.argwhere(out); lo = idx.min(0); hi = idx.max(0) + 1
    sl = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    Q = np.pad(out[sl], 1)
    removed = 0; passes = 0
    while True:
        n = np.zeros(Q.shape, np.uint8)
        n[1:] += Q[:-1]; n[:-1] += Q[1:]
        n[:, 1:] += Q[:, :-1]; n[:, :-1] += Q[:, 1:]
        n[:, :, 1:] += Q[:, :, :-1]; n[:, :, :-1] += Q[:, :, 1:]
        iso = Q & (n == 0); passes += 1; k = int(iso.sum())
        if k == 0:
            break
        Q[iso] = False; removed += k
    out[sl] = Q[1:-1, 1:-1, 1:-1]
    return out, dict(passes=passes, removed=removed)


def n_isolated6(P):
    """Number of voxels in the foreground with no 6 neighbors."""
    P = np.asarray(P, bool)
    if not P.any():
        return 0
    idx = np.argwhere(P); lo = idx.min(0); hi = idx.max(0) + 1
    Q = np.pad(P[tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))], 1)
    n = np.zeros(Q.shape, np.uint8)
    n[1:] += Q[:-1]; n[:-1] += Q[1:]; n[:, 1:] += Q[:, :-1]; n[:, :-1] += Q[:, 1:]; n[:, :, 1:] += Q[:, :, :-1]; n[:, :, :-1] += Q[:, :, 1:]
    return int((Q & (n == 0)).sum())
