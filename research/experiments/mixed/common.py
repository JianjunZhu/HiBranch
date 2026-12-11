"""混合训练共用：读表征库、固定符号的锚点特征、按数据集的温度采样权重。"""
import json, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
sys.path.insert(0, str(ROOT / "experiments/mixed"))
from build_bank import ANATOMY, DEG, KAPPA, BANK            # noqa: E402

ANATS = sorted(set(ANATOMY.values()))                          # 解剖编号固定为字母序
SPLITS = Path(os.environ.get("HIBRANCH_SPLITS", ROOT / "configs/experiments/splits_v2.json"))
REP_KEYS = ("curve", "rprof", "arity", "parent_idx", "n_branch", "deg", "rdeg", "basis", "root_pos",
            "root_frame", "junc_flat", "junc_off", "extra", "extra_bits", "n_components")


def uids(split, datasets=None):
    sp = json.load(open(SPLITS))["datasets"]
    out = []
    for ds, e in sp.items():
        if datasets is None or ds in datasets:
            out += [(ds, f"{ds}__{c.replace('/', '~')}") for c in e[split]]
    return out


REP_SIDECAR = {"v1": None, "os2": "rep_os2",    # os2：短分支过采样拟合（EXPERIMENT_LOG §81.13），旁路只换 curve / rprof
               "os2s": "rep_os2s",                # os2s：os2 + 冠脉 / 主动脉 / 肠系膜重选 (d, kappa)（§81.14），旁路带全部表征字段
               "os2s2": "rep_os2s2"}              # os2s2：os2s + 气道 (3, 20)（§81.15）


def load_rep(uid, rep="v1"):
    """只读表征相关字段（npz 按成员惰性读取，不会把监督样本读进来）。

    `rep` 显式传入、随检查点落盘，不设模块级开关（EVIDENCE 56：模块状态跨 import 静默回到缺省）。
    """
    d = np.load(BANK / f"{uid}.npz")
    r = {k: d[k] for k in REP_KEYS}
    if REP_SIDECAR[rep] is not None:
        s = np.load(BANK / f"{uid}.{REP_SIDECAR[rep]}.npz")
        for k in REP_KEYS:                              # 旁路里有的字段一律以旁路为准（os2 只有 curve / rprof）
            if k in s.files:
                r[k] = s[k]
    r["rep_version"] = rep
    r["deg"], r["rdeg"], r["n_branch"] = int(r["deg"]), int(r["rdeg"]), int(r["n_branch"])
    r["basis"] = str(r["basis"]); r["ladder"] = None
    r["ds"], r["anatomy"], r["uid"] = str(d["ds"]), str(d["anatomy"]), uid
    return r


def junc_of(r):
    jf, jo = r["junc_flat"], r["junc_off"]
    return [[(int(b), int(e)) for b, e in jf[jo[i]:jo[i + 1]]] for i in range(len(jo) - 1)]


def anchor_features_canon(C, R, k=5):
    """读出的 7 维锚点特征：归一化位置 3 + 对数支撑半径 1 + 局部切向 3。

    与 prep_treebank.anchor_features 同定义，只有一处不同：切向取 SVD 第一主方向后**固定符号**
    （绝对值最大的分量取正）。旧实现不固定符号，同一组锚点换个浮点精度就可能整体翻向
    （实测 prep_treebank 与 centreline_precision 两版在同一棵树上最大差 2.0），训练与评估的输入口径因此不一致。
    """
    from scipy.spatial import cKDTree
    C = np.asarray(C, np.float64); R = np.asarray(R, np.float64)
    centroid = C.mean(0)
    scale = float(np.percentile(np.linalg.norm(C - centroid, axis=1), 95)) + 1e-6
    pos = (C - centroid) / scale
    kk = min(k, len(C))
    _, nn = cKDTree(C).query(C, k=kk)
    nn = np.asarray(nn).reshape(len(C), kk)
    nb = C[nn] - C[:, None, :]
    nb = nb - nb.mean(1, keepdims=True)
    tang = np.zeros_like(C)
    if kk > 1:
        _, _, vt = np.linalg.svd(nb, full_matrices=False)
        t = vt[:, 0, :]
        s = np.sign(t[np.arange(len(t)), np.abs(t).argmax(1)]); s[s == 0] = 1.0
        tang = t * s[:, None]
    return np.concatenate([pos, np.log(R[:, None] + 1e-6), tang], 1).astype(np.float32)


def dataset_weights(counts, temp=0.5):
    """按数据集温度采样：p(ds) ∝ n_ds^temp（§81.3 预登记 temp = 0.5）。"""
    ks = sorted(counts)
    w = np.array([counts[k] ** temp for k in ks], np.float64)
    return ks, w / w.sum()


def support_mask(C, R, shape, sp):
    """锚点支撑球（半径 R = K·r）的并集，体素网格上；读出只在这里有定义（query_patches 同一规则 t < 1）。"""
    out = np.zeros(shape, bool)
    for c, r in zip(np.asarray(C, np.float64), np.asarray(R, np.float64)):
        lo = np.maximum(np.floor((c - r) / sp).astype(int), 0); hi = np.minimum(np.ceil((c + r) / sp).astype(int) + 1, shape)
        if (hi <= lo).any():
            continue
        zz, yy, xx = np.meshgrid(*[np.arange(lo[k], hi[k]) * sp[k] for k in range(3)], indexing="ij")
        out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= ((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) < r * r
    return out


def load_mask(d):
    shape = tuple(int(x) for x in d["crop_shape"])
    return np.unpackbits(d["mask_bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)
