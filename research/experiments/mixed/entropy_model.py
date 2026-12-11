#!/usr/bin/env python3
"""形状码与 FiLM 系数的熵模型与真实码流（EXPERIMENT_LOG §82.29，v2）。

符号（整数）来自 encode_shape.py 的量化：
  sym      = [round(Zs/q) 按 (分支, 控制点 k, 维 d) 展平, round(Zj[:n_junc]/q) 按 (分叉, 维 d) 展平]
  sym_film = round([g, b]/q_f)，形如 (2, 层数, 宽度)
位置类别（deg 阶、潜码 D 维、隐藏层 L 层）：
  分支码  k·D + d                       共 (deg+1)·D 类
  分叉码  (deg+1)·D + d                 共 D 类
  FiLM    (deg+1)·D + D + (γβ·L + 层)    共 2·L 类
每种解剖、每个类别一个均值为 0 的离散 Laplace：P(k) = F(k+½) − F(k−½)，尺度 b 用 Train 子集的符号按极大似然拟合
（样本少于 min_n 时退回全体解剖的同一类别）。真实码流用 constriction 的 QuantizedLaplace 区间编码。
"""
import json, math, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/pylibs"))

SUPPORT = 255                                             # 符号取值 [−255, 255]；实测 |符号| ≤ 32（§82.29）


def classes(n_branch, n_junc, deg, D, film_shape=None):
    """sym（与 sym_film 展平后）每个符号的位置类别。"""
    nk = deg + 1
    c_s = np.tile(np.arange(nk * D), n_branch)
    c_j = nk * D + np.tile(np.arange(D), n_junc)
    out = [c_s, c_j]
    if film_shape is not None:
        two, L, H = film_shape
        out.append(nk * D + D + np.repeat(np.arange(two * L), H))
    return np.concatenate(out).astype(np.int64)


def n_classes(deg, D, L=2):
    return (deg + 1) * D + D + 2 * L


def _dl_logp(k, b):
    """离散 Laplace（均值 0、尺度 b）的 log P(k)，k 为整数数组。"""
    a = np.abs(k).astype(np.float64)
    p0 = 1.0 - np.exp(-0.5 / b)                           # k = 0
    pk = 0.5 * (np.exp(-(a - 0.5) / b) - np.exp(-(a + 0.5) / b))
    return np.log(np.where(a == 0, p0, np.maximum(pk, 1e-300)))


def fit_scale(k):
    """一维极大似然：在 log b ∈ [log 0.05, log 200] 上做黄金分割搜索。"""
    k = np.asarray(k)
    if len(k) == 0:
        return 1.0
    f = lambda lb: -_dl_logp(k, math.exp(lb)).sum()
    lo, hi = math.log(0.05), math.log(200.0); g = (math.sqrt(5) - 1) / 2
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo); f1, f2 = f(x1), f(x2)
    for _ in range(80):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1; x1 = hi - g * (hi - lo); f1 = f(x1)
        else:
            lo, x1, f1 = x1, x2, f2; x2 = lo + g * (hi - lo); f2 = f(x2)
    return math.exp((lo + hi) / 2)


def fit_prior(samples, nc, min_n=50):
    """samples：{解剖: [(符号数组, 类别数组), …]} → {解剖: 各类尺度 list, "_all": 全体}。"""
    pooled = defaultdict(list); per = defaultdict(lambda: defaultdict(list))
    for an, lst in samples.items():
        for s, c in lst:
            for ci in np.unique(c):
                v = s[c == ci]; per[an][int(ci)].append(v); pooled[int(ci)].append(v)
    allc = [fit_scale(np.concatenate(pooled[ci])) if pooled[ci] else 1.0 for ci in range(nc)]
    prior = {"_all": allc, "_n": {}}
    for an in per:
        sc = []
        for ci in range(nc):
            v = np.concatenate(per[an][ci]) if per[an][ci] else np.zeros(0)
            sc.append(fit_scale(v) if len(v) >= min_n else allc[ci])
        prior[an] = sc; prior["_n"][an] = int(sum(len(np.concatenate(x)) for x in per[an].values()))
    return prior


def scales_for(prior, anatomy, cls):
    sc = np.asarray(prior.get(anatomy, prior["_all"]), np.float64)
    return sc[cls]


def ideal_bits(sym, scales):
    return float(-_dl_logp(np.asarray(sym), np.asarray(scales)).sum() / math.log(2))


def rc_encode(sym, scales):
    """真实码流：constriction 区间编码 + 解码核对。返回 (字节数, 逐位还原与否)。"""
    import constriction
    sym = np.asarray(sym, np.int32)
    if len(sym) == 0:
        return 0, True
    if np.abs(sym).max() > SUPPORT:
        raise ValueError(f"符号超出支撑 ±{SUPPORT}")
    model = constriction.stream.model.QuantizedLaplace(-SUPPORT, SUPPORT)
    means = np.zeros(len(sym)); sc = np.asarray(scales, np.float64)
    enc = constriction.stream.queue.RangeEncoder(); enc.encode(sym, model, means, sc)
    comp = enc.get_compressed()
    dec = constriction.stream.queue.RangeDecoder(comp)
    return int(comp.nbytes), bool(np.array_equal(dec.decode(model, means, sc), sym))


MU_GRID, LS_GRID = 256.0, 64.0      # §82.31.3：概率模型参数的格点（均值 1/256；log2 尺度 1/64）


def qparams(mu, scale):
    """把学习式熵模型的 (均值, 尺度) 放到固定格点上再交给区间编码器。

    编码端与解码端各自算出的浮点参数可能在末位不同（实测：同一例同一模型，两次运行一次解码失败，§82.31.3）；
    格点化后只有落在格点边界 ~1e-15 以内时才会分歧，概率可忽略；码长损失 ~1e-5 bit/符号量级。"""
    mu = np.round(np.asarray(mu, np.float64) * MU_GRID) / MU_GRID
    sc = np.exp2(np.round(np.log2(np.asarray(scale, np.float64)) * LS_GRID) / LS_GRID)
    return mu, sc


def bits_torch(y, b):
    """可导的码率（比特）：离散 Laplace 的 −log2 P(y)，y 为松弛后的实数符号（SGA），b 为同形状的尺度。"""
    import torch
    a = y.abs()
    # |y| ≥ ½：P = ½·exp(−(|y|−½)/b)·(1 − exp(−1/b))
    lpk = math.log(0.5) - (a - 0.5) / b + torch.log1p(-torch.exp(-1.0 / b).clamp(max=1 - 1e-12))
    # |y| < ½：两侧各截去一段，P = 1 − ½[exp(−(½−|y|)/b) + exp(−(½+|y|)/b)]
    lpc = torch.log((1 - 0.5 * (torch.exp(-(0.5 - a.clamp(max=0.5)) / b) + torch.exp(-(0.5 + a) / b))).clamp(min=1e-12))
    lp = torch.where(a >= 0.5, lpk, lpc)
    return -lp.sum() / math.log(2)


def save(prior, path):
    Path(path).write_text(json.dumps(prior, indent=1, ensure_ascii=False))


def load(path):
    return json.loads(Path(path).read_text())
