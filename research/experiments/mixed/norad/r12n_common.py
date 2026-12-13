"""§82.42.63: R12n anatomical geometry regularization — reversible rewriting of R12 (12 curve control points per branch + s_b), fixed scale, anatomy-standardized.

os2s2 curve stores P0..P3 (P3 = distal connection point) from distal to proximal; parent branch index is always less than child branch (per case assertion), encoded in sequence with child branches referenced by decoding parent's P0 as Q;
Root branch Q = 0, i.e., local coordinate origin, os2s2; root branch P3 located near origin):
  q = [P0 - P1, P1 - P2, P2 - P3, P3 - Q] / s_b (s_b is first cast to float32), z = (q - μ) / σ, z is stored as float32.
  μ, σ divided by anatomy and "root/non-root"; calculate fully in Train once and freeze (STATS, shared, not counted in per-case parameter count).
variant:
  "r12n" lossless: 12 numbers per branch (same as R12), decoding geometry differs from R12 only by float32 rounding;
  "r12ns" shared junction: non-root branches do not exist with P3 − Q three values; decoding sets P3 := Q; root branches remain 12.
Decode: P3 = Q + s·q3, P2 = P3 + s·q2, P1 = P2 + s·q1, P0 = P1 + s·q0 (float64); during encoding, each step uses the previously decoded point as reference (closed loop), error does not accumulate along the tree.
"""
import json, os
from pathlib import Path

import numpy as np

import nr_common as NC

ROOT = Path(__file__).resolve().parents[3]
STATS_PATH = Path(os.environ.get("HIBRANCH_GEOMETRY_STATS", ROOT / "outputs/mixed/r12n/stats.json"))
_STATS = {}


def _feats(curve, par, sb):
    """Original control point → unstandardized q (lossless closed-loop: use original points instead, as they are only used for statistics)."""
    n = len(par); C = curve.reshape(n, 4, 3); q = np.zeros((n, 4, 3))
    q[:, 0] = C[:, 0] - C[:, 1]; q[:, 1] = C[:, 1] - C[:, 2]; q[:, 2] = C[:, 2] - C[:, 3]
    Q = np.where((par >= 0)[:, None], C[np.maximum(par, 0), 0], 0.0)
    q[:, 3] = C[:, 3] - Q
    return (q / sb[:, None, None]).reshape(n, 12)


def compute_stats(reps):
    """reps: Train's os2s2 representation. Returns {anatomy: {"root": {mu, sd}, "child": {mu, sd}}} (12-dimensional)."""
    acc = {}
    for r in reps:
        n = int(r["n_branch"]); par = np.asarray(r["parent_idx"])[:n].astype(np.int64)
        sb = NC.s_b_of(r).astype(np.float32).astype(np.float64)
        q = _feats(np.asarray(r["curve"], np.float64)[:n], par, sb)
        a = acc.setdefault(r["anatomy"], {"root": [], "child": []})
        a["root"].append(q[par < 0]); a["child"].append(q[par >= 0])
    out = {}
    for an, d in acc.items():
        out[an] = {}
        for k, v in d.items():
            x = np.concatenate(v)
            out[an][k] = dict(mu=x.mean(0).tolist(), sd=(x.std(0) + 1e-6).tolist(), n=int(len(x)))
    return out


def stats():
    if not _STATS:
        _STATS.update(json.loads(STATS_PATH.read_text()))
    return _STATS


def encode(curve, par, sb, anatomy, variant):
    """Closed-loop encoding. Return (z(n, 12) float32; non-root branches in r12ns set 9–11 columns to 0, excluded), decode curve (n, 12) float64, n_geo)."""
    assert variant in ("r12n", "r12ns")
    n = len(par); C = np.asarray(curve, np.float64).reshape(n, 4, 3); S = stats()[anatomy]
    assert np.all(par < np.arange(n)), "Parent branch index must be less than child branch"
    D = np.zeros((n, 4, 3)); z = np.zeros((n, 12), np.float32); n_geo = 0
    for i in range(n):
        p = int(par[i]); s = float(sb[i]); st = S["root" if p < 0 else "child"]
        mu = np.asarray(st["mu"]).reshape(4, 3); sd = np.asarray(st["sd"]).reshape(4, 3)
        Q = D[p, 0] if p >= 0 else np.zeros(3)
        zi = np.zeros((4, 3), np.float32)
        if variant == "r12ns" and p >= 0:
            D[i, 3] = Q
        else:
            zi[3] = ((C[i, 3] - Q) / s - mu[3]) / sd[3]; D[i, 3] = Q + s * (zi[3].astype(np.float64) * sd[3] + mu[3]); n_geo += 3
        for k in (2, 1, 0):                         # P2, P1, P0: relative next decoded points
            zi[k] = ((C[i, k] - D[i, k + 1]) / s - mu[k]) / sd[k]
            D[i, k] = D[i, k + 1] + s * (zi[k].astype(np.float64) * sd[k] + mu[k]); n_geo += 3
        z[i] = zi.reshape(12)
    return z, D.reshape(n, 12), n_geo


def decode(z, par, sb, anatomy, variant):
    """Reconstruct curve (float64) from z (float32); for non-root branches under r12ns, ignore z columns 9–11."""
    n = len(par); S = stats()[anatomy]; D = np.zeros((n, 4, 3)); z = np.asarray(z, np.float32).reshape(n, 4, 3)
    for i in range(n):
        p = int(par[i]); s = float(sb[i]); st = S["root" if p < 0 else "child"]
        mu = np.asarray(st["mu"]).reshape(4, 3); sd = np.asarray(st["sd"]).reshape(4, 3)
        Q = D[p, 0] if p >= 0 else np.zeros(3)
        D[i, 3] = Q if (variant == "r12ns" and p >= 0) else Q + s * (z[i, 3].astype(np.float64) * sd[3] + mu[3])
        for k in (2, 1, 0):
            D[i, k] = D[i, k + 1] + s * (z[i, k].astype(np.float64) * sd[k] + mu[k])
    return D.reshape(n, 12)


def raw_geometry(codec, stats_, cfg, P64, r, dev, variant):
    """interface same as r12_common.raw_geometry; g also carries z, n_geo (geometry layer per case, excluding s_b), variant."""
    import nq_geo
    from common import load_rep
    rr0, info = nq_geo.nq_geometry(codec, stats_, cfg, P64, r, dev)
    nq_geo.LAST_Y.pop(r["uid"], None)
    rn = load_rep(r["uid"], "os2s2")
    assert np.array_equal(np.asarray(rr0["parent_idx"]), np.asarray(rn["parent_idx"])) and int(rr0["n_branch"]) == int(rn["n_branch"])
    n = int(rn["n_branch"]); par = np.asarray(rn["parent_idx"])[:n].astype(np.int64)
    c0 = np.asarray(rn["curve"], np.float64)[:n]; assert c0.shape == (n, 12), c0.shape
    sb = NC.s_b_of(rn).astype(np.float32).astype(np.float64)
    z, D, n_geo = encode(c0, par, sb, rn["anatomy"], variant)
    D2 = decode(z, par, sb, rn["anatomy"], variant); assert np.array_equal(D, D2), "Encoding end and decoding end reconstruction inconsistency"
    rp = NC.const_rprof(sb, rn["rdeg"], rn.get("basis"))
    rr = dict(rr0, curve=D, rprof=rp)
    g = dict(rr=rr, y=z, sb=sb.astype(np.float32), cl_new=NC.cl_err(D, rn), cl_old=NC.cl_err(rr0["curve"], rn), mae_cl=0.0, P=12,
             n_geo=int(n_geo), variant=variant)
    return rr, dict(info, mae_cl=0.0, norad=True, r12=True, r12n=variant), g
