"""§82.42.39 B4 DeepSDF / B8 OccNet 官方仓库正式臂的公用部分：划分、Test 硬拦截、读库掩膜、掩膜 → 网格。

路径由环境变量给出（本机与 a6000 共用同一份脚本）：
  OFF_BANK    混合库目录（只读）               缺省 ARBOR_BANK 或 work/mixed_bank_v1
  OFF_SPLITS  划分文件 splits_v2.json          缺省 <仓库>/configs/experiments/splits_v2.json
  OFF_WORK    工作目录（网格、官方格式数据、实验目录）
名单只从划分文件取；任何入口拿到 uid 先过 assert_not_test()。
"""
import json, os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BANK = Path(os.environ.get("OFF_BANK", os.environ.get("ARBOR_BANK", "work/mixed_bank_v1")))
SPLITS = Path(os.environ.get("OFF_SPLITS", os.environ.get("HIBRANCH_SPLITS", HERE.parents[2] / "configs/experiments/splits_v2.json")))
WORK = Path(os.environ.get("OFF_WORK", "outputs/official/work")).resolve()


def split_pairs(split):
    if split not in ("Train", "Val"):
        raise SystemExit(f"拒绝读取划分 {split!r}：只用 Train / Val（Test 不读）")
    sp = json.load(open(SPLITS))["datasets"]
    return [(ds, f"{ds}__{c.replace('/', '~')}") for ds, e in sp.items() for c in e[split]]


def round_robin(split, n, skip=0):
    """按数据集（字母序）轮转各取第 k 例，跳过前 skip 个后取 n 个（小批量用；与 deepsdf_global.train_ids 同规则）。"""
    by = {}
    for ds, u in split_pairs(split):
        by.setdefault(ds, []).append(u)
    out, k = [], 0
    while len(out) < skip + n and k < max(len(v) for v in by.values()):
        for ds in sorted(by):
            if k < len(by[ds]) and len(out) < skip + n:
                out.append(by[ds][k])
        k += 1
    return out[skip:]


_TEST = None


def assert_not_test(ids):
    global _TEST
    if _TEST is None:
        sp = json.load(open(SPLITS))["datasets"]
        _TEST = {f"{ds}__{c.replace('/', '~')}" for ds, e in sp.items() for c in e["Test"]}
    bad = [u for u in ids if u in _TEST]
    if bad:
        raise SystemExit(f"拒绝处理 Test 病例 {len(bad)} 例：{bad[:3]}")
    return list(ids)


def read_uids(path):
    return assert_not_test([l.strip() for l in open(path) if l.strip()])


def load_mask(uid):
    """库中预处理后掩膜 + 间距（与 experiments/mixed/common.load_mask 同式）。"""
    assert_not_test([uid])
    d = np.load(BANK / f"{uid}.npz")
    shape = tuple(int(x) for x in d["crop_shape"])
    m = np.unpackbits(d["mask_bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)
    return m, d["spacing"].astype(np.float64)


def mask_to_mesh(mask, sp):
    """掩膜 → 三角网格（物理 mm；体素中心 = 下标 × 间距，同库约定）。

    marching cubes 取 0/1 掩膜的 0.5 等值面；四周先补一圈 0，使贴边的前景也闭合。朝外法向。
    method = "lorensen"：skimage 缺省的 lewiner 在小批量 160 例里有 16 例出现「4 个面共一条边」（trimesh 判为不闭合），
    而 OccNet 官方 sample_mesh.py 对不闭合的网格直接跳过、不出占据点；lorensen 在同 160 例上全部闭合（2026-10-11 实测）。
    这是「换数据所必需」的一步：两个官方预处理都从网格出发，本项目的数据是掩膜。
    """
    from skimage.measure import marching_cubes
    v, f, _, _ = marching_cubes(np.pad(mask, 1).astype(np.float32), level=0.5, spacing=tuple(float(x) for x in sp),
                                   method="lorensen")
    v = v - np.asarray(sp, np.float64)[None]                       # 去掉补边带来的一个体素平移
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) < 0:   # 有向体积 < 0 → 面朝内，翻转
        f = f[:, ::-1]
    return v.astype(np.float64), np.ascontiguousarray(f).astype(np.int64)


def voxel_centers_mm(shape, sp, lo, hi):
    """C 序平铺下标 [lo, hi) 的体素中心（mm）。"""
    idx = np.arange(lo, hi, dtype=np.int64)
    ijk = np.stack(np.unravel_index(idx, shape), 1).astype(np.float64)
    return ijk * np.asarray(sp, np.float64)[None]
