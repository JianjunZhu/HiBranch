#!/usr/bin/env python3
"""结构渲染的统一解剖方向（PROJECT §7 第 5 条，用户 2026-10-29：头上脚下、身体正面朝屏幕外）。

坐标链（EXPERIMENT_LOG 方向一节有详细说明）
  库 / 样本坐标 = 「读入数组」的体素下标 × spacing（mm），轴序 zyx：
    experiments/data_prep/probe_datasets.load 用 SimpleITK.GetArrayFromImage（或 nibabel 数组 .transpose(2, 1, 0)），
    所以数组第 0 / 1 / 2 轴 = 影像索引 k / j / i；build_bank 只裁剪（crop_lo）不重采样、不重定向。
  影像方向：ITK 方向矩阵 D（LPS，列 = 索引轴 i, j, k 的单位方向）。世界 LPS = origin + D · diag(sp_xyz) · (i, j, k)。
    因此库坐标（zyx mm）的方向矩阵 M = D[:, ::-1]（列 = 数组第 0 / 1 / 2 轴在 LPS 里的方向），LPS 向量 = M @ v_zyx。
  生成样本没有自己的影像：根位姿 / 体素间距 / 网格取「供体」（samples_*.jsonl 的 donor 字段；条件为真实病例时是 uid 字段），
    方向沿用该例：pose_uid(rec) = rec["uid"] or rec["donor"]。
  方向来源：sitk 读得到的用 ImageFileReader.ReadImageInformation 的方向；sitk 拒读（TotalSegmentator 部分文件方向不正交）或
    ts8 读法用 nibabel affine（RAS → LPS：前两行取负）；HiPaS 只有 npz 数组、无任何方向信息 → 方向未知（UNVERIFIED_DS）。
  不正交的方向矩阵取极分解的正交部分（只为渲染，不改数据）。

渲染约定（固定相机，不按解剖调视角）
  画图坐标 X = L（患者左）、Y = P（患者后）、Z = S（头侧）；view_init(elev=0, azim=-90, roll=0)：相机在患者前方（−Y）沿前→后看，
  屏幕右 = +X = 患者左（即患者右在屏幕左），屏幕上 = 头侧；正交投影。

缓存：outputs/orient/case_dir_v1.json（uid → LPS 方向 9 个数 + 来源）。只读 Train / Val 的头信息，不读 Test。
用法：python scripts/fig_orient.py build      # 预先写满 Train / Val 全部病例的缓存并打印各数据集方向汇总
"""
import json, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "outputs/orient/case_dir_v1.json"
UNVERIFIED_DS = {"HiPaS-A", "HiPaS-V"}          # 无方向头信息；见 PENDING_NOTE
PENDING_NOTE = ("HiPaS 原始数据只有 npz 数组（无 affine / 方向）：按「npz = DICOM 像素阵 [行, 列, 层]、标准轴位（行→后、列→左、层→头）」的假设渲染；"
                "上下由肺尖形态佐证，左右与前后的正负号 NOT VERIFIED")
# 无方向头信息的数据集的假设方向（LPS，列 = 索引轴 i, j, k；索引轴定义同 probe_datasets.load 的数组轴序 zyx 反过来）。
# HiPaS：probe_datasets.load 把 npz (512, 512, Z) 做 transpose(2, 1, 0)，即 i = npz 第 0 轴、j = npz 第 1 轴。若 npz 是 DICOM pixel_array 的
# [行, 列] 再叠层，则 i = 行 → 患者后（P）、j = 列 → 患者左（L）、k = 层 → 头侧（S，假设层号自足向头）。核对图（D = I 时）显示两肺左右排在
# 前后方向上，证实 i / j 互换；肺尖朝上佐证 k → S；i、j 的正负号无从核对。
ASSUMED_D = {"HiPaS-A": [[0, 1, 0], [1, 0, 0], [0, 0, 1]], "HiPaS-V": [[0, 1, 0], [1, 0, 0], [0, 0, 1]]}
FRONT = dict(elev=0.0, azim=-90.0, roll=0.0)   # 统一前视位
CAPTION = "视角：统一前视位（按影像方向转到 LPS；头上脚下、身体正面朝屏幕外，患者右侧在屏幕左侧；生成样本沿用供体 / 来源病例的方向）"

_cache = None
_manifest = None


def _load_cache():
    global _cache
    if _cache is None:
        _cache = json.load(open(CACHE)) if CACHE.exists() else {}
    return _cache


def _save_cache():
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    cur = json.load(open(CACHE)) if CACHE.exists() else {}
    cur.update(_cache)
    tmp = CACHE.with_suffix(f".{os.getpid()}.tmp")
    json.dump(cur, open(tmp, "w"), indent=0); tmp.replace(CACHE)


def _item(uid):
    global _manifest
    if _manifest is None:
        man = json.load(open(os.environ.get("HIBRANCH_MANIFEST", ROOT / "configs/experiments/data_probe_2026-09-24/manifest.json")))
        _manifest = {f"{it['ds']}__{it['case'].replace('/', '~')}": it for it in man}
    return _manifest[uid]


def _nib_lps(path):
    import nibabel as nib
    A = np.asarray(nib.load(str(path)).affine, float)[:3, :3]
    D = A / np.linalg.norm(A, axis=0, keepdims=True)
    return np.diag([-1.0, -1.0, 1.0]) @ D


def _read_dir(uid):
    it = _item(uid); r = it["reader"]
    if r == "sitk":
        import SimpleITK as sitk
        try:
            rd = sitk.ImageFileReader(); rd.SetFileName(it["path"]); rd.ReadImageInformation()
            D = np.asarray(rd.GetDirection(), float)
            D = D.reshape(3, 3) if D.size == 9 else D.reshape(4, 4)[:3, :3]
            return D, "sitk"
        except RuntimeError:
            return _nib_lps(it["path"]), "nibabel(fallback)"
    if r == "ts8":
        sys.path.insert(0, str(ROOT / "experiments/data_prep"))
        import probe_datasets as PD
        return _nib_lps(Path(it["path"]) / "segmentations" / f"{PD.TS8[0]}.nii.gz"), "nibabel(ts8)"
    if r == "hipas":
        return None, "none(hipas npz)"
    raise ValueError(r)


def _orth(D):
    U, _, Vt = np.linalg.svd(D); return U @ Vt


def lps_dir(uid):
    """uid 的 LPS 方向矩阵 D（列 = 索引轴 i, j, k）与来源。方向未知时返回 (None, 来源)。"""
    c = _load_cache()
    if uid not in c:
        D, src = _read_dir(uid)
        c[uid] = dict(D=None if D is None else [float(x) for x in D.ravel()], src=src); _save_cache()
    e = c[uid]
    return (None if e["D"] is None else np.asarray(e["D"], float).reshape(3, 3)), e["src"]


def zyx_to_lps(uid):
    """库坐标（数组轴 0 / 1 / 2 = k / j / i，mm）→ LPS 的 3×3 旋转 M（LPS = M @ v）。方向未知时用 ASSUMED_D（见 PENDING_NOTE），再无则 D = I。"""
    D, _ = lps_dir(uid)
    if D is None:
        D = np.asarray(ASSUMED_D.get(uid.split("__")[0], np.eye(3)), float)
    return _orth(D)[:, ::-1]


def to_lps(V, uid):
    """(N, 3) zyx mm → (N, 3) LPS mm（只旋转，不平移）。"""
    return np.asarray(V, float) @ zyx_to_lps(uid).T


def mesh_lps(m, uid):
    """(verts zyx, faces) → (verts LPS, faces)；None 透传。"""
    return None if m is None else (to_lps(m[0], uid), m[1])


def pose_uid(rec):
    """生成样本记录 → 决定方向的病例：条件为真实病例时是 uid，否则是供体 donor。"""
    u = rec.get("uid") or rec.get("donor")
    assert u, rec.get("sid")
    return u


def pose_map(gen_dir):
    """生成目录（含 samples_s*.jsonl）→ {sid: 决定方向的病例 uid}。"""
    import glob
    out = {}
    for f in sorted(glob.glob(f"{gen_dir}/samples_s*.jsonl")):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("uid") or r.get("donor"):
                    out[r["sid"]] = pose_uid(r)
    return out


def is_verified(uid):
    return uid.split("__")[0] not in UNVERIFIED_DS


def front(ax, ortho=True):
    """统一前视位：相机在患者前方，屏幕上 = 头侧，屏幕右 = 患者左。画图坐标须为 LPS。"""
    ax.view_init(**FRONT)
    if ortho:
        ax.set_proj_type("ortho")


def frame(ax, V, half, zoom=1.0):
    """以 V 的包围盒中心为中心、半宽 half（mm）设三轴范围，等比例，前视。"""
    c = (V.max(0) + V.min(0)) / 2
    ax.set_xlim(c[0] - half, c[0] + half); ax.set_ylim(c[1] - half, c[1] + half); ax.set_zlim(c[2] - half, c[2] + half)
    ax.set_box_aspect((1, 1, 1), zoom=zoom); front(ax); ax.set_axis_off()


def build():
    sys.path.insert(0, str(ROOT / "experiments/mixed"))
    from common import uids
    from collections import Counter, defaultdict
    us = uids("Train") + uids("Val")                    # 不读 Test
    for n, (_, u) in enumerate(us):
        if u not in _load_cache():
            D, src = _read_dir(u); _cache[u] = dict(D=None if D is None else [float(x) for x in D.ravel()], src=src)
        if n % 500 == 0:
            _save_cache(); print(n, len(us), flush=True)
    _save_cache()
    agg = defaultdict(Counter)
    for ds, u in us:
        e = _cache[u]
        key = "none" if e["D"] is None else ",".join(f"{x:+.0f}" for x in np.round(_orth(np.asarray(e["D"]).reshape(3, 3)).ravel()))
        agg[ds][(key, e["src"])] += 1
    for ds in dict.fromkeys(d for d, _ in us):
        print(ds, dict(agg[ds]))


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
