#!/usr/bin/env python3
"""曲线的多项式基：单项式（现状）与 Bernstein（新）。

为什么换基（EXPERIMENT_LOG 41.2 / 41.5）：系数是**被独立量化**的，而单项式基在高阶
条件极差——系数又大又正负相消，量化破坏抵消，8 阶的量化偏移达 5.7 个管半径，
于是编码器只能（正确地）拒绝用高阶，动态阶无从谈起。

四个候选同判据实测（COSTA 454 分支，量化后曲线 RMS 偏移，归一化单位，管半径 0.016）：

| deg | 单项式 | Chebyshev | Legendre | **Bernstein** |
|----:|-------:|----------:|---------:|--------------:|
|   2 | 0.00862| 0.00981   | 0.01154  | **0.00659**   |
|   8 | 0.08084| 0.00989   | 0.01226  | **0.00612**   |

Bernstein 每个阶数都最好且几乎不随阶数变。原因是它**非负且和为 1**（单位分解），
故 sum_k B_k(t)^2 <= 1，误差**逐点不放大**；Legendre 的各向同性只在 L^2 平均意义上，
端点处 sum_k P_k^2 可达 d+1，逐点放大到 sqrt(d+1)。我们的误差是逐点敏感的
（曲线偏了管子就放错位置），所以 Bernstein 合适。

另外三个白捡的性质：
  · P(0) = b_0、P(1) = b_d **就是系数本身**——端点损失与零比特分叉缝合直接读系数；
  · 所有系数同量纲（都是控制点，单位 mm）且平均基函数相同 1/(d+1)，
    故 `leverage()` 的逐维权重退化为常数——EXPERIMENT_LOG 33/34 的「损失未对齐」自动消失；
  · 凸包性质：解码曲线必在控制多边形内，一个坏系数不会把曲线甩到无穷远。

**基随 rep 走**（`rep["basis"]`）与随 checkpoint args 走，不设模块级开关——
EVIDENCE 53/56 记录了模块级可变状态被 import 时静默退回默认值的八处实例。
"""
from __future__ import annotations

from math import comb

import numpy as np

MONO, BERN = "mono", "bern"
BASES = (MONO, BERN)


def design(t, deg, basis=MONO):
    """(n, deg+1) 设计矩阵。列序与 `np.vander` 一致（高次在前），以便单项式路径逐位不变。"""
    t = np.asarray(t, np.float64)
    if basis == MONO:
        return np.vander(t, deg + 1)
    if basis == BERN:
        # 同样把高次放前面：第 j 列对应 k = deg - j
        return np.stack([comb(deg, deg - j) * t ** (deg - j) * (1.0 - t) ** j
                         for j in range(deg + 1)], 1)
    raise ValueError(f"未知的基 {basis!r}，可选 {BASES}")


def elevate(coef, deg_to, basis=MONO):
    """把 deg_from 阶的系数**精确**改写成 deg_to 阶（deg_to >= deg_from）的同一条曲线。

    单项式：高次项补零（`np.vander` 高次在前，故在前面补行）。
    Bernstein：标准升阶递推 b'_k = (k/d') b_{k-1} + (1 - k/d') b_k（此处按 k = deg - j 换算列序）。
    """
    coef = np.atleast_2d(np.asarray(coef, np.float64))
    d = coef.shape[0] - 1
    if deg_to == d:
        return coef
    assert deg_to > d, f"不支持降阶 {d} -> {deg_to}"
    if basis == MONO:
        return np.vstack([np.zeros((deg_to - d, coef.shape[1])), coef])
    for dd in range(d, deg_to):                   # 每次升一阶
        b = coef[::-1]                            # 换成 k 升序：b[k]
        nb = np.empty((dd + 2, coef.shape[1]))
        for k in range(dd + 2):
            lo = b[k - 1] if k >= 1 else 0.0
            hi = b[k] if k <= dd else 0.0
            a = k / (dd + 1.0)
            nb[k] = a * lo + (1.0 - a) * hi
        coef = nb[::-1]
    return coef


def fit(P, deg, basis=MONO, oversample=None):
    """弧长参数化的逐坐标最小二乘；返回 (coef, arclen)。与 `tree_codec._fit` 同语义。

    欠定分支（锚点数 <= deg）按**数据支持的最高阶** deg_eff = n-1 拟合，再精确升阶到 deg。
    这替换了原来的「补两端点行」：补行后系统仍然缺秩，`lstsq` 退到**最小范数**解，
    而最小范数解随基而变——deg 2、2 锚点时 Bernstein 会把中间控制点取 0，
    曲线被拉向原点（实测单锚点/双锚点分支让重采样锚点数翻倍）。
    升阶写法在两种基下都是**同一条曲线**，故 `fit` 的结果与基无关（升阶前后逐点相等）。

    `oversample`（EXPERIMENT_LOG §81.13）：给定时有效阶再压到 max(1, n // oversample - 1)，即每个系数
    至少 oversample 个不同的点。n - 1 阶是穿过全部锚点的插值，骨架锚点有噪声，高次插值在点间振荡、
    控制点被甩出去（冠脉 8 阶最大系数 15 m，§81.12）；曲线仍过锚点，零学习重建看不到，编码时才出事。
    缺省 None 与原行为逐位相同。
    """
    P = np.asarray(P, np.float64)
    n = len(P)
    if n == 1:
        # 常数函数：单项式只有常数项非零；Bernstein **所有控制点都等于该常数**（单位分解）。
        c = np.zeros((1, P.shape[1])); c[0] = P[0]
        return elevate(c, deg, basis), 0.0
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    L = float(s[-1]); t = s / max(L, 1e-9)
    # 阶数由**不同的 t 的个数**决定，不是锚点数：重合锚点（弧长退化、L ~ 0）让设计矩阵缺秩，
    # `lstsq` 又会退回最小范数解，而那是随基变的。实测 245 个分支里有 7 个半径剖面因此分叉。
    n_t = len(np.unique(np.round(t, 12)))
    deg_eff = min(deg, n_t - 1)
    if oversample is not None:
        deg_eff = min(deg_eff, max(1, n_t // int(oversample) - 1))
    coef, *_ = np.linalg.lstsq(design(t, deg_eff, basis), P, rcond=None)
    return elevate(coef, deg, basis), L


def endpoint_rows(deg, basis=MONO):
    """P(0) 与 P(1) 关于系数的线性组合，(2, deg+1)。

    Bernstein 下这两行是单位向量（端点即控制点），单项式下 P(1) 是全 1（各项求和）。
    端点损失与分叉缝合都只需要这两行，不必再对基做特判。
    """
    return design(np.array([0.0, 1.0]), deg, basis)
