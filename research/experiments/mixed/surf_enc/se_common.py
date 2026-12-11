#!/usr/bin/env python3
"""表面层编码器（EXPERIMENT_LOG §82.42.41）：编码器输入的采样（观测张量）——训练缓存与评估端共用同一个函数。

输入只用逐例拟合时同样可见的信息：掩膜（其体素 EDT 符号距离场，与 encode_shape.codec_tree 同式）+ 已解码几何的锚点 (C, R = K·r, owner, t)。
站位 = 已解码几何上的锚点（分支上的锚点按 t 排在各自分支上；缝合锚点各自一个站位）。
每个站位的局部坐标系：轴向 T = 锚点特征里固定符号的局部切向（anchor_features_canon 的后 3 维，读出网络自己的输入）；
参考法向 N = 与 T 最不平行的全局坐标轴在 T 的法平面上的投影（确定性，只依赖解码几何）；B = T × N。
观测张量（每站位）：
  ring  (N_RHO, N_TH)：法平面内 N_TH 个角度 × N_RHO 个径向壳（ρ / r ∈ RHO）处的 SDF / r，截到 [−CLIP, CLIP]
  axial (2, N_RHO)   ：沿 ±T 方向同样的径向壳处的 SDF / r（分支端头 / 盲端的信息）
  ctr   ()           ：站位处的 SDF / r
本模块只依赖 numpy / scipy。
"""
import numpy as np

N_TH = 16
RHO = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5])
N_RHO = len(RHO)
CLIP = 3.0
KNN = 8


def frames(T):
    """T (n, 3)（可为零向量）→ 单位 T, N, B。"""
    T = np.asarray(T, np.float64).copy(); nrm = np.linalg.norm(T, axis=1)
    bad = nrm < 1e-6; T[bad] = np.array([1.0, 0.0, 0.0]); T /= np.linalg.norm(T, axis=1, keepdims=True)
    ax = np.eye(3)[np.abs(T).argmin(1)]
    N = ax - (ax * T).sum(1, keepdims=True) * T; N /= np.linalg.norm(N, axis=1, keepdims=True)
    return T, N, np.cross(T, N)


def observe(sdf, sp, C, R, T, K):
    """sdf：体素网格上的符号距离（mm，+ 在外）；sp：体素间距；C (n, 3) mm；R = K·r；T：切向。→ ring, axial, ctr（float16）。"""
    from scipy import ndimage as ndi
    C = np.asarray(C, np.float64); r = np.asarray(R, np.float64) / K; n = len(C)
    T, N, B = frames(T)
    th = 2 * np.pi * np.arange(N_TH) / N_TH
    dirs = np.cos(th)[None, :, None] * N[:, None, :] + np.sin(th)[None, :, None] * B[:, None, :]          # (n, N_TH, 3)
    rho = RHO[None, :, None, None] * r[:, None, None, None]                                              # (n, N_RHO, 1, 1)
    Pr = C[:, None, None, :] + rho * dirs[:, None, :, :]                                                 # (n, N_RHO, N_TH, 3)
    Pa = C[:, None, None, :] + np.stack([T, -T], 1)[:, :, None, :] * (RHO[None, None, :, None] * r[:, None, None, None])   # (n, 2, N_RHO, 3)
    allp = np.concatenate([Pr.reshape(-1, 3), Pa.reshape(-1, 3), C]) / np.asarray(sp, np.float64)
    v = ndi.map_coordinates(np.asarray(sdf, np.float32), allp.T, order=1, mode="nearest")
    a, b = n * N_RHO * N_TH, n * 2 * N_RHO
    sc = lambda x, rr: np.clip(x / rr, -CLIP, CLIP).astype(np.float16)
    return (sc(v[:a].reshape(n, N_RHO, N_TH), r[:, None, None]), sc(v[a:a + b].reshape(n, 2, N_RHO), r[:, None, None]), sc(v[a + b:], r))


def knn(C, k=KNN):
    """每个锚点在空间上最近的 k 个其他锚点（不足补自己）。(n, k) int32。"""
    from scipy.spatial import cKDTree
    C = np.asarray(C, np.float64); n = len(C); kk = min(k + 1, n)
    _, j = cKDTree(C).query(C, k=kk); j = np.asarray(j).reshape(n, kk)
    out = np.repeat(np.arange(n)[:, None], k, 1)
    for i in range(1, kk):
        out[:, i - 1] = j[:, i]
    return out.astype(np.int32)


def enc_inputs(raw, C, R, sdf, sp, t, K):
    """codec_tree 的 raw + 锚点 + SDF → 编码器输入 dict（numpy）。训练缓存与评估端都走这里。"""
    ring, axial, ctr = observe(sdf, sp, C, R, raw["F"][:, 4:7], K)
    return dict(ring=ring, axial=axial, ctr=ctr, nn=knn(C), F=raw["F"].astype(np.float32), C=np.asarray(C, np.float32), R=np.asarray(R, np.float32),
                owner=raw["owner"].astype(np.int32), jid=raw["jid"].astype(np.int32), B=raw["B"].astype(np.float32),
                deg_b=np.asarray(raw["deg_b"], np.int8), t=np.nan_to_num(np.asarray(t, np.float32), nan=0.0),
                vox=np.float32(raw["vox"]), sp=np.asarray(sp, np.float32), n_branch=np.int32(raw["n_branch"]), n_junc=np.int32(raw["n_junc"]))
