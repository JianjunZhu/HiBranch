#!/usr/bin/env python3
"""§82.42.78 A：渲染链的确定性拓扑清理（预登记写定的唯一修法）。

clean6(P)：反复删除「6 邻域内没有前景」的前景体素（只靠棱或角与其余前景相连的体素，以及完全孤立的体素），直到没有。
  注：被删体素自身没有 6 邻居，所以它也不是任何体素的 6 邻居——删掉它不会让别的体素失去 6 邻居；第 2 遍必然为 0，
  循环只是按预登记字面实现「直到没有」，passes 如实记录。
在渲染链中的位置（g4_sample.decode_case(clean=True)）：Φ < 0 → keep_components → clean6 → 存盘。
  放在 keep_components 之后，使「对已存盘掩膜做 clean6」与「带开关重渲染」逐位等价（不引入 GPU 重渲染的浮点差，§82.42.76）。
缺省关闭；旧产物照旧可复现。只用 numpy，两个解释器都可。
"""
import numpy as np


def clean6(P):
    """→ (清理后的掩膜（新数组，同形状、bool）, dict(passes, removed))。"""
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
    """前景中没有 6 邻居的体素数（不删，只数）。"""
    P = np.asarray(P, bool)
    if not P.any():
        return 0
    idx = np.argwhere(P); lo = idx.min(0); hi = idx.max(0) + 1
    Q = np.pad(P[tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))], 1)
    n = np.zeros(Q.shape, np.uint8)
    n[1:] += Q[:-1]; n[:-1] += Q[1:]; n[:, 1:] += Q[:, :-1]; n[:, :-1] += Q[:, 1:]; n[:, :, 1:] += Q[:, :, :-1]; n[:, :, :-1] += Q[:, :, 1:]
    return int((Q & (n == 0)).sum())
