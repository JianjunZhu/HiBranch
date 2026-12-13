#!/usr/bin/env python3
"""G11b: Prior anatomy layout sampling (not retrained; EXPERIMENT_LOG §82.42.169 pre-registration). Applied to local spline control points prior to decoding anchors, after root chord constraints,
Only rigid translation / rotation about a point / uniform scaling (subtree shape unchanged). True reference = Train true code level (excluding sel_ref, g11_audit's code_realtrain.pkl).
  Coronary (≥ 2 branches, by identity: anchor root tree = first root):
    1. Main tree scale: Main tree (largest-rooted tree with maximum total length) LPS outer frame maximum edge > true 99% percentile → rescale isotropically to 99% percentile (radius unchanged);
    2. Relative orientation of two trees: if the centroid difference vector v's ccid_knn (to the 5th nearest angle in the true direction set) > true 99% quantile, then translate the other tree such that v points to the nearest direction in the true direction set|v| (unchanged);
    3. Distance between two trees: |v| Beyond real [1 %, 99 %] → translate another tree |v| Truncated to nearest boundary.
  Lung: if split_knn > 99% quantile of true values for the centroid connection line of two child subtrees, rotate all branches below the trunk endpoint around the trunk endpoint such that the connection line points toward the nearest true direction.
Coordinates: LPS vector = M · Fr^T · local vector (M = donor zyx→LPS, Fr = pose frame, row = axis); local = Fr · M^T · LPS."""
import pickle, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr")); sys.path.insert(0, str(ROOT / "scripts"))
import g11_audit as A  # noqa: E402

_REF = {}


def ref(an):
    if an not in _REF:
        sel = {m["sid"] for m in A.load_set("code", "realsel", an)}
        R = [m for m in A.load_set("code", "realtrain", an) if m["sid"] not in sel]
        rv = A._refvecs(R); A._derive(R, an, rv, np.inf)
        q = lambda k, p: float(np.nanquantile(np.array([m.get(k, np.nan) for m in R], float), p))
        _REF[an] = dict(rv=rv, ext99=q("ext_max", 0.99), d01=q("ccid_dist", 0.01), d99=q("ccid_dist", 0.99),
                        ccid99=q("ccid_knn", 0.99), split99=q("split_knn", 0.99))
    return _REF[an]


def _subtree(par, r):
    par = np.asarray(par); s = np.zeros(len(par), bool); s[r] = True
    for i in range(len(par)):
        if par[i] >= 0 and s[par[i]]:
            s[i] = True
    return s


def _metrics(curve, rr, par, an, K, M):
    import g4_common as G4
    rr = dict(rr, curve=curve.reshape(len(par), 12)); C, R, own, t = G4.anchors(rr, K)
    P, r = A.anchors_to_branches(np.asarray(C) @ M.T, np.asarray(R), np.asarray(own), np.asarray(t), len(par), K)
    return A.tree_metrics(P, r, par, an), P


def _trunk_end(P, par):
    """Same trunk identification as g11_audit.tree_metrics → trunk terminal branch number."""
    n = len(par); L = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() if len(p) > 1 else 0 for p in P])
    kids = [[] for _ in range(n)]
    for i in range(n):
        if par[i] >= 0:
            kids[par[i]].append(i)
    sub = L.copy()
    for i in reversed(range(n)):
        if par[i] >= 0:
            sub[par[i]] += sub[i]
    roots = [i for i in range(n) if par[i] < 0]; t = [max(roots, key=lambda i: sub[i])]
    while True:
        ks = sorted(kids[t[-1]], key=lambda i: -sub[i])
        if ks and (len(ks) == 1 or sub[ks[1]] < A.TRUNK_F * sub[ks[0]]) and len(t) < 6:
            t.append(ks[0])
        else:
            return t[-1], kids[t[-1]], P


def apply(curve, rr, par, an, K, M, log=None):
    """curve (n, 12) local system → adjusted curve; log(dict) records which adjustments were made."""
    from g11_render import rot_min
    par = np.asarray(par); D = np.asarray(curve, np.float64).reshape(len(par), 4, 3).copy(); Fr = np.asarray(rr["root_frame"], np.float64)
    toL = lambda v: Fr @ (M.T @ v)                                                   # LPS vector → local
    log = log if log is not None else {}
    if an not in ("coronary", "pulmonary"):
        return D.reshape(len(par), 12)
    rf = ref(an); m, P = _metrics(D, rr, par, an, K, M)
    if an == "coronary" and (par < 0).sum() >= 2:
        rid = list(np.flatnonzero(par < 0))
        # 1. Main tree scale (main tree = root tree with the longest total length)
        sub_len = {r: sum(np.linalg.norm(np.diff(P[i], axis=0), axis=1).sum() for i in np.flatnonzero(_subtree(par, r)) if len(P[i]) > 1) for r in rid}
        R0 = max(rid, key=lambda r: sub_len[r]); ext = float(np.max(m["ext"]))
        if ext > rf["ext99"]:
            f = rf["ext99"] / ext; s = _subtree(par, R0); o = D[R0, 3].copy(); D[s] = o + f * (D[s] - o); log["scale"] = f
            m, P = _metrics(D, rr, par, an, K, M)
        # 2–3. Translation of another tree
        if "ccid_x" in m:
            v = np.array([m["ccid_x"], m["ccid_y"], m["ccid_z"]]); d = np.linalg.norm(v); V, _ = rf["rv"]["ccid"]
            knn = A._knn_ang(v, V, True); tgt = v.copy()
            if knn > rf["ccid99"]:
                u = V[int(np.argmax(V @ (v / d)))]; tgt = u * d; log["dir"] = knn
            dn = float(np.clip(np.linalg.norm(tgt), rf["d01"], rf["d99"]))
            if abs(dn - np.linalg.norm(tgt)) > 1e-6:
                log["dist"] = (float(np.linalg.norm(tgt)), dn)
            tgt = tgt / np.linalg.norm(tgt) * dn
            if np.linalg.norm(tgt - v) > 1e-6:                                       # v = anchor_tree - another_tree: another_tree_move - (tgt - v)
                s = _subtree(par, rid[1]); D[s] += toL(-(tgt - v))
    elif an == "pulmonary" and "split_v" in m and np.isfinite(m.get("split_ang", np.nan)):
        V, _ = rf["rv"]["split"]; v = np.asarray(m["split_v"], float); knn = A._knn_ang(v, V, False)
        if knn > rf["split99"]:
            c = V @ (v / np.linalg.norm(v)); j = int(np.argmax(np.abs(c))); u = V[j] * np.sign(c[j])
            Rw = rot_min(v / np.linalg.norm(v), u)                                   # LPS rotation
            TE, ks, _ = _trunk_end(P, par); Rl = Fr @ M.T @ Rw @ M @ Fr.T            # Local axis rotation (column vector convention)
            piv = D[TE, 0].copy(); s = np.zeros(len(par), bool)
            for k in ks:
                s |= _subtree(par, k)
            D[s] = (D[s] - piv) @ Rl.T + piv; log["split_rot"] = knn
    return D.reshape(len(par), 12)
