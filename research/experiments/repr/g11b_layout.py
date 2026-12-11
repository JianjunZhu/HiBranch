#!/usr/bin/env python3
"""G11b：采样期解剖布局先验（不重训；EXPERIMENT_LOG §82.42.169 预登记）。作用在根弦约束之后、解码锚点之前的局部系曲线控制点上，
只做刚体平移 / 绕点旋转 / 等比缩放（子树内部形状不变）。真实参照 = Train 真实码层（排除 sel_ref，g11_audit 的 code_realtrain.pkl）。
  冠脉（≥ 2 根，按身份：锚点根树 = 第一个根）：
    1. 主树尺度：主树（总长最大的根树）LPS 外框最大边 > 真实 99 % 分位 → 以其根起点为中心等比缩放到 99 % 分位（半径不变）；
    2. 两树相对方位：按身份的质心差向量 v 的 ccid_knn（到真实方向集第 5 近夹角）> 真实 99 % 分位 → 把另一根树平移，使 v 指向真实方向集中最近的方向（|v| 不变）；
    3. 两树间距：|v| 超出真实 [1 %, 99 %] → 平移另一根树把 |v| 截到最近的界。
  肺：主分叉两子树质心连线（不分正负）的 split_knn > 真实 99 % 分位 → 把主干末端以下的全部分支绕主干末端点旋转，使连线指向最近的真实方向。
坐标：LPS 向量 = M · Fr^T · 局部向量（M = 供体 zyx→LPS，Fr = 位姿系，行 = 轴）；局部 = Fr · M^T · LPS。"""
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
    """与 g11_audit.tree_metrics 相同的主干认定 → 主干末端分支号。"""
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
    """curve (n, 12) 局部系 → 调整后的 curve；log（dict）记做了哪些调整。"""
    from g11_render import rot_min
    par = np.asarray(par); D = np.asarray(curve, np.float64).reshape(len(par), 4, 3).copy(); Fr = np.asarray(rr["root_frame"], np.float64)
    toL = lambda v: Fr @ (M.T @ v)                                                   # LPS 向量 → 局部
    log = log if log is not None else {}
    if an not in ("coronary", "pulmonary"):
        return D.reshape(len(par), 12)
    rf = ref(an); m, P = _metrics(D, rr, par, an, K, M)
    if an == "coronary" and (par < 0).sum() >= 2:
        rid = list(np.flatnonzero(par < 0))
        # 1. 主树尺度（主树 = 总长最大的根树）
        sub_len = {r: sum(np.linalg.norm(np.diff(P[i], axis=0), axis=1).sum() for i in np.flatnonzero(_subtree(par, r)) if len(P[i]) > 1) for r in rid}
        R0 = max(rid, key=lambda r: sub_len[r]); ext = float(np.max(m["ext"]))
        if ext > rf["ext99"]:
            f = rf["ext99"] / ext; s = _subtree(par, R0); o = D[R0, 3].copy(); D[s] = o + f * (D[s] - o); log["scale"] = f
            m, P = _metrics(D, rr, par, an, K, M)
        # 2–3. 另一根树的平移
        if "ccid_x" in m:
            v = np.array([m["ccid_x"], m["ccid_y"], m["ccid_z"]]); d = np.linalg.norm(v); V, _ = rf["rv"]["ccid"]
            knn = A._knn_ang(v, V, True); tgt = v.copy()
            if knn > rf["ccid99"]:
                u = V[int(np.argmax(V @ (v / d)))]; tgt = u * d; log["dir"] = knn
            dn = float(np.clip(np.linalg.norm(tgt), rf["d01"], rf["d99"]))
            if abs(dn - np.linalg.norm(tgt)) > 1e-6:
                log["dist"] = (float(np.linalg.norm(tgt)), dn)
            tgt = tgt / np.linalg.norm(tgt) * dn
            if np.linalg.norm(tgt - v) > 1e-6:                                       # v = 锚点树 − 另一树：另一树移动 −(tgt − v)
                s = _subtree(par, rid[1]); D[s] += toL(-(tgt - v))
    elif an == "pulmonary" and "split_v" in m and np.isfinite(m.get("split_ang", np.nan)):
        V, _ = rf["rv"]["split"]; v = np.asarray(m["split_v"], float); knn = A._knn_ang(v, V, False)
        if knn > rf["split99"]:
            c = V @ (v / np.linalg.norm(v)); j = int(np.argmax(np.abs(c))); u = V[j] * np.sign(c[j])
            Rw = rot_min(v / np.linalg.norm(v), u)                                   # LPS 旋转
            TE, ks, _ = _trunk_end(P, par); Rl = Fr @ M.T @ Rw @ M @ Fr.T            # 局部系旋转（列向量约定）
            piv = D[TE, 0].copy(); s = np.zeros(len(par), bool)
            for k in ks:
                s |= _subtree(par, k)
            D[s] = (D[s] - piv) @ Rl.T + piv; log["split_rot"] = knn
    return D.reshape(len(par), 12)
