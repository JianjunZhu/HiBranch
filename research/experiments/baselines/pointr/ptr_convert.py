#!/usr/bin/env python3
"""点云 → 掩膜（E3 × PoinTr / AdaPoinTr，EXPERIMENT_LOG E3-PoinTr 预登记节）。
规则「闭运算式」（主规则）：输出点（归一化坐标）→ 病人系 mm → 原例裁剪框；
  (1) 球并：距最近输出点 ≤ ρ 的体素为前景（EDT，物理间距）；(2) binary_fill_holes 填管腔；(3) 腐蚀回 ρ：保留到 (2) 外部的距离 > ρ − 0.5·min(间距) 的体素
  （点在管面上，(1) 把外表面向外推了 ρ，(3) 推回来）。
  ρ = f × 本例输出点云最近邻距离的中位数（mm）；f 只在 Train 树的**真值**点云（完整掩膜表面 16,384 点）上选（转换上限最高者），
  选 f 时不看任何方法输出、不看 sel_ref / Val（ptr_convert_select.py）。
points_to_mask(..., close=False) 为只做 (1)(2) 的「球并 + 填洞」（试探用，非主规则）。"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def nn_median(P_mm):
    d, _ = cKDTree(P_mm).query(P_mm, k=2)
    return float(np.median(d[:, 1]))


def points_to_mask(P_norm, shape, sp, center, scale, f, fill=True, close=True):
    sp = np.asarray(sp, np.float64); P = np.asarray(P_norm, np.float64) * scale + center
    rho = f * nn_median(np.unique(P, axis=0))      # 10-31 补记：最近邻间距按去重后的点算（PoinTr 输出大量完全重合的点，否则中位数 = 0）
    ijk = np.rint(P / sp).astype(np.int64); ok = np.all((ijk >= 0) & (ijk < np.asarray(shape)), 1)
    seed = np.zeros(shape, bool); seed[tuple(ijk[ok].T)] = True
    if not seed.any():
        return seed, rho
    # 只在点云外框 + ρ 内算 EDT
    lo = np.maximum(ijk[ok].min(0) - np.ceil(rho / sp).astype(int) - 2, 0); hi = np.minimum(ijk[ok].max(0) + np.ceil(rho / sp).astype(int) + 3, shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    dist = ndi.distance_transform_edt(~seed[sl], sampling=sp)
    m = np.zeros(shape, bool); m[sl] = dist <= rho
    if fill:
        m = ndi.binary_fill_holes(m)
    if close:
        e = np.zeros(shape, bool); e[sl] = m[sl] & (ndi.distance_transform_edt(m[sl], sampling=sp) > rho - 0.5 * float(np.min(sp)))   # 10-31 修正：腐蚀只保留 m 内的体素
        m = e
    return m, rho
