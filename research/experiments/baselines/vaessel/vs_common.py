"""B2 VAEsselSparse（按论文 arXiv 2605.01382v1 重写，非官方实现）的公用部分：划分、Test 硬拦截、读库掩膜、0.5 mm 重采样。

只依赖 numpy / scipy，conda 环境 pcgc（训练、重建）与 baselines（后处理、评估）都能 import。
不写库目录；库是只读的。

Test 硬拦截：任何入口拿到的 uid 先过 assert_not_test()；Test 名单来自 configs/experiments/splits_v2.json。
所有病例名单只从 splits_v2.json 取（Train / Val），绝不从库目录 ls。
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BANK = (Path(__file__).resolve().parents[3] / "data/mixed_bank_v1")
SPLITS = ROOT / "configs/experiments/splits_v2.json"
OUT = ROOT / "outputs/baselines"
WORK = OUT / "vaessel_work"
AIRWAY_DS = ("ATM22", "CrossAir")                      # 混合库里解剖 = airway 的两个数据集（build_bank.ANATOMY）
ANATOMY = {"CrossAir": "airway", "ATM22": "airway",     # 与 experiments/mixed/build_bank.py 的 ANATOMY 逐项相同（此处复制是因为 pcgc 环境 import 不了 build_bank）
           "COSTA": "cerebral", "TopBrain-CT-A": "cerebral", "TopBrain-MR-A": "cerebral",
           "Lung3D-A": "pulmonary", "Lung3D-V": "pulmonary", "AirRC-A": "pulmonary", "AirRC-V": "pulmonary",
           "HiPaS-A": "pulmonary", "HiPaS-V": "pulmonary", "PARSE2022": "pulmonary",
           "ImageCAS": "coronary",
           "HVM-PV": "liver", "HVM-HV": "liver", "HVA-CT-PV": "liver", "HVA-CT-HV": "liver",
           "TS-Aorta": "aorta", "AVT": "aorta",
           "ColonVessels-A": "mesenteric", "ColonVessels-V": "mesenteric"}
ISO = 0.5                                               # 论文的各向同性间距（mm）


def split_uids(split, datasets=None):
    """splits_v2.json 的病例 → uid（与 experiments/mixed/common.uids 同规则："/" 换成 "~"）。"""
    if split not in ("Train", "Val"):
        raise SystemExit(f"拒绝读取划分 {split!r}：本基线只用 Train / Val（Test 冻结前不读）")
    sp = json.load(open(SPLITS))["datasets"]
    out = []
    for ds, e in sp.items():
        if datasets is None or ds in datasets:
            out += [f"{ds}__{c.replace('/', '~')}" for c in e[split]]
    return out


_TEST = None


def test_uids():
    global _TEST
    if _TEST is None:
        sp = json.load(open(SPLITS))["datasets"]
        _TEST = {f"{ds}__{c.replace('/', '~')}" for ds, e in sp.items() for c in e["Test"]}
    return _TEST


def assert_not_test(ids):
    """硬拦截：名单里只要有一个 Test 病例就整进程退出（在读任何文件之前调用）。"""
    bad = [u for u in ids if u in test_uids()]
    if bad:
        raise SystemExit(f"拒绝处理 Test 病例 {len(bad)} 例：{bad[:3]}")
    return list(ids)


def read_uids(path):
    return assert_not_test([l.strip() for l in open(path) if l.strip()])


def load_mask(uid):
    """库中预处理后掩膜（与 experiments/mixed/common.load_mask 同式）+ 间距。"""
    assert_not_test([uid])
    d = np.load(BANK / f"{uid}.npz")
    shape = tuple(int(x) for x in d["crop_shape"])
    m = np.unpackbits(d["mask_bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)
    return m, d["spacing"].astype(np.float64)


# ---------------- 0.5 mm 各向同性重采样（论文的预处理；只用于气道子集的敏感性分析） ----------------
# 体素中心约定同库：裁剪框内下标 i 的物理坐标 = i · spacing（mm）。0.5 mm 网格的下标 j 的物理坐标 = j · 0.5。
# 正向（原生 → 0.5 mm）：在 0.5 mm 网格点上对原生掩膜（0/1 浮点）做三线性插值，≥ 0.5 记为前景。
# 反向（0.5 mm → 原生）：在原生体素中心上对 0.5 mm 网格的值（概率或 0/1）做三线性插值，> 0.5 记为前景。
# 两个方向都用 scipy.ndimage.affine_transform（3×3 对角矩阵：输入下标 = 矩阵 · 输出下标；order = 1，越界取 0）。

def iso_shape(shape, sp, iso=ISO):
    return tuple(int(np.floor((n - 1) * s / iso + 1e-6)) + 1 for n, s in zip(shape, sp))


def to_iso(mask, sp, iso=ISO):
    from scipy.ndimage import affine_transform
    out_shape = iso_shape(mask.shape, sp, iso)
    v = affine_transform(mask.astype(np.float32), np.diag([iso / s for s in sp]), offset=0.0,
                         output_shape=out_shape, order=1, mode="constant", cval=0.0, prefilter=False)
    return v >= 0.5


def from_iso(vol, native_shape, sp, iso=ISO, thr=0.5):
    """vol：0.5 mm 网格上的浮点（概率）或布尔数组 → 原生网格布尔掩膜。"""
    from scipy.ndimage import affine_transform
    v = affine_transform(np.asarray(vol, np.float32), np.diag([s / iso for s in sp]), offset=0.0,
                         output_shape=tuple(native_shape), order=1, mode="constant", cval=0.0, prefilter=False)
    return v > thr


def pack(mask):
    return np.packbits(np.asarray(mask, bool).ravel())


def unpack(bits, shape):
    return np.unpackbits(bits)[: int(np.prod(shape))].reshape(tuple(int(x) for x in shape)).astype(bool)
