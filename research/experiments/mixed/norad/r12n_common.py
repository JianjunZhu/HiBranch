"""§82.42.63：R12n 规整化几何——R12（每分支 12 个曲线控制点 + s_b）的可逆改写，固定尺度、按解剖标准化。

os2s2 曲线按远端 → 近端存 P0..P3（P3 = 近端连接点）；父分支序号恒小于子分支（逐例断言），按序号闭环编码（子分支以父分支**解码后**的 P0 为参照 Q；
根分支 Q = 0，即局部坐标原点，os2s2 根分支 P3 落在原点附近）：
  q = [P0 − P1, P1 − P2, P2 − P3, P3 − Q] / s_b（s_b 先过 float32），z = (q − μ) / σ，z 以 float32 存。
  μ、σ 按解剖、按「根 / 非根」分两套，Train 全量算一次后冻结（STATS，共享，不计入每例参数个数）。
变体：
  "r12n"  无损：每分支 12 个数（与 R12 同个数），解码几何与 R12 只差 float32 舍入；
  "r12ns" 共享连接点：非根分支不存 P3 − Q 三个数，解码令 P3 := Q；根分支仍 12 个。
解码：P3 = Q + s·q3，P2 = P3 + s·q2，P1 = P2 + s·q1，P0 = P1 + s·q0（float64）；编码时每一步都用已解码的点做参照（闭环），误差不沿树累积。
"""
import json, os
from pathlib import Path

import numpy as np

import nr_common as NC

ROOT = Path(__file__).resolve().parents[3]
STATS_PATH = Path(os.environ.get("HIBRANCH_GEOMETRY_STATS", ROOT / "outputs/mixed/r12n/stats.json"))
_STATS = {}


def _feats(curve, par, sb):
    """原始控制点 → 未标准化的 q（无损闭环：用原始点即可，因为这里只用于统计）。"""
    n = len(par); C = curve.reshape(n, 4, 3); q = np.zeros((n, 4, 3))
    q[:, 0] = C[:, 0] - C[:, 1]; q[:, 1] = C[:, 1] - C[:, 2]; q[:, 2] = C[:, 2] - C[:, 3]
    Q = np.where((par >= 0)[:, None], C[np.maximum(par, 0), 0], 0.0)
    q[:, 3] = C[:, 3] - Q
    return (q / sb[:, None, None]).reshape(n, 12)


def compute_stats(reps):
    """reps：Train 的 os2s2 表征。返回 {解剖: {"root": {mu, sd}, "child": {mu, sd}}}（12 维）。"""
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
    """闭环编码。返回 (z (n, 12) float32；非根分支在 r12ns 下第 9–11 列置 0、不计数), 解码曲线 (n, 12) float64, n_geo)。"""
    assert variant in ("r12n", "r12ns")
    n = len(par); C = np.asarray(curve, np.float64).reshape(n, 4, 3); S = stats()[anatomy]
    assert np.all(par < np.arange(n)), "父分支序号须小于子分支"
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
        for k in (2, 1, 0):                         # P2、P1、P0：相对已解码的下一个点
            zi[k] = ((C[i, k] - D[i, k + 1]) / s - mu[k]) / sd[k]
            D[i, k] = D[i, k + 1] + s * (zi[k].astype(np.float64) * sd[k] + mu[k]); n_geo += 3
        z[i] = zi.reshape(12)
    return z, D.reshape(n, 12), n_geo


def decode(z, par, sb, anatomy, variant):
    """由 z（float32）还原曲线（float64）；r12ns 下非根分支忽略 z 的第 9–11 列。"""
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
    """接口同 r12_common.raw_geometry；g 另带 z、n_geo（几何层逐例数，不含 s_b）、variant。"""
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
    D2 = decode(z, par, sb, rn["anatomy"], variant); assert np.array_equal(D, D2), "编码端与解码端还原不一致"
    rp = NC.const_rprof(sb, rn["rdeg"], rn.get("basis"))
    rr = dict(rr0, curve=D, rprof=rp)
    g = dict(rr=rr, y=z, sb=sb.astype(np.float32), cl_new=NC.cl_err(D, rn), cl_old=NC.cl_err(rr0["curve"], rn), mae_cl=0.0, P=12,
             n_geo=int(n_geo), variant=variant)
    return rr, dict(info, mae_cl=0.0, norad=True, r12=True, r12n=variant), g
