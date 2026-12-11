"""Surface observations sampled at branch and junction supports."""
import numpy as np
import torch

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


ENC_KEYS = ("ring", "axial", "ctr", "nn", "F", "C", "R", "owner", "jid", "B", "deg_b", "t", "vox", "sp", "n_branch", "n_junc")


def to_dev(inp, K, dev):
    """se_common.enc_inputs 的 numpy dict → 设备上的张量 dict。"""
    x = {}
    for k in ENC_KEYS:
        v = torch.as_tensor(np.asarray(inp[k]))
        x[k] = (v.float() if v.dtype in (torch.float16, torch.float64, torch.float32) else v.long() if k not in ("n_branch", "n_junc") else v).to(dev)
    x["K"] = float(K)
    return x


def bern(t, deg=3):
    """deg 阶 Bernstein 基 (n, deg+1)；缝合锚点的 t 为 NaN，按 0 处理（它们不用曲线，用各自的自由残差）。"""
    from math import comb
    t = np.nan_to_num(t, nan=0.0)[:, None]; k = np.arange(deg + 1)[None, :]
    return (np.array([comb(deg, j) for j in range(deg + 1)])[None, :] * t ** k * (1 - t) ** (deg - k)).astype(np.float32)


def cap_basis(t, own, n_branch, deg_c):
    """Select the highest identifiable polynomial degree on each branch, capped at deg_c."""
    nanc = np.bincount(own[own >= 0], minlength=n_branch); db = np.minimum(deg_c, nanc - 1).astype(np.int64)
    Bm = np.zeros((len(own), deg_c + 1), np.float32)
    for d in range(deg_c + 1):
        sel = (own >= 0) & (db[np.maximum(own, 0)] == d)
        if sel.any():
            Bm[sel, :d + 1] = bern(t[sel], d)
    return Bm, db
