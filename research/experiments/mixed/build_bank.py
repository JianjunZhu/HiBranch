#!/usr/bin/env python3
"""混合训练的表征库 v1（EXPERIMENT_LOG §81.5 第 1–3 步）：每个病例一个 npz，CPU，可分片、可续跑。

病例来源：`configs/experiments/splits_v2.json`（Train / Val / Test，已剔除正常形态 v1.1 不合格者），
读取与前景规则沿用 `experiments/data_prep/probe_datasets.py`（manifest 里每例的 reader / rule）。
病例统一编号 uid = "<数据集>__<病例>"（病例里的 "/" 换成 "~"），不再从文件名解析 id。

每例写入：
  表征     U1 分解（全边锚点图 + graph_rep 入口根，环记为额外边，多棵树各自成根）；
           Bernstein 阶按解剖（§78.6 / §79.3）；脑血管动脉 3 阶 + 弧长切段 kappa=10
           字段与 prep_graph_bank.py 同名（curve / rprof / arity / parent_idx / junc_flat / junc_off /
           extra / extra_bits / root_pos / root_frame / deg / rdeg / basis / n_branch），order_codec 可直接读
  锚点     C, R（R = K·r，K=2）, E_all；读出的锚点特征 F / centroid / scale（与 prep_treebank 相同）
  监督样本 只对 Train / Val：|SDF| < 2 体素带内取 N 点，y = EDT-SDF，y_mesh = 到 marching-cubes 网格的
           有符号距离（与 add_ref_sidecar 同口径），以及每点的覆盖补丁 idx / wgt / off / rad
  真值     预处理后掩膜（保留分量 → 填洞）按位压缩，评估时直接用
预处理 v1（§81.2，冻结）：keep_components（≥max(100, 最大分量 1%)）→ binary_fill_holes → Lee 骨架；不重采样。
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
sys.path.insert(0, str(ROOT / "experiments/data_prep"))

ANATOMY = {"CrossAir": "airway", "ATM22": "airway",
           "COSTA": "cerebral", "TopBrain-CT-A": "cerebral", "TopBrain-MR-A": "cerebral",
           "Lung3D-A": "pulmonary", "Lung3D-V": "pulmonary", "AirRC-A": "pulmonary", "AirRC-V": "pulmonary",
           "HiPaS-A": "pulmonary", "HiPaS-V": "pulmonary", "PARSE2022": "pulmonary",
           "ImageCAS": "coronary",
           "HVM-PV": "liver", "HVM-HV": "liver", "HVA-CT-PV": "liver", "HVA-CT-HV": "liver",
           "TS-Aorta": "aorta", "AVT": "aorta",
           "ColonVessels-A": "mesenteric", "ColonVessels-V": "mesenteric"}
DEG = {"airway": 4, "cerebral": 3, "pulmonary": 3, "coronary": 8, "liver": 3, "aorta": 6, "mesenteric": 5}
KAPPA = {"cerebral": 10.0}                       # 其余解剖不切段
BANK = Path(os.environ.get("ARBOR_BANK", "work/mixed_bank_v1"))   # 10-21：远端机可用 ARBOR_BANK 指定库路径；本机缺省不变


def items():
    man = {(it["ds"], it["case"]): it for it in json.load(open(os.environ.get("HIBRANCH_MANIFEST", ROOT / "configs/experiments/data_probe_2026-09-24/manifest.json")))}
    sp = json.load(open(os.environ.get("HIBRANCH_SPLITS", ROOT / "configs/experiments/splits_v2.json")))["datasets"]
    out = []
    for ds, e in sp.items():
        for part in ("Train", "Val", "Test"):
            for c in e[part]:
                it = dict(man[(ds, c)]); it["split"] = part; it["anatomy"] = ANATOMY[ds]
                it["uid"] = f"{ds}__{c.replace('/', '~')}"
                out.append(it)
    return out


def one(it, n_pts):
    import probe_datasets as PD
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize
    from skimage.measure import marching_cubes
    from tree_reconstruct import keep_components
    from tree_graph import build_anchor_graph
    from graph_rep import encode_anchor_graph, extra_edge_bits
    from prep_treebank import anchor_features, build
    from gate_g1g2 import mesh_distance
    t0 = time.monotonic()
    a, sp, _ = PD.load(it)
    full_shape = a.shape
    m = PD.foreground(a, it["rule"]); del a
    c, lo = PD._crop(m, pad=8); del m
    mk = ndi.binary_fill_holes(keep_components(c))
    ein = ndi.distance_transform_edt(mk, sampling=sp)
    eout = ndi.distance_transform_edt(~mk, sampling=sp)
    skel = skeletonize(mk, method="lee").astype(bool)
    G = build_anchor_graph(skel, ein, sp, 1.0, 2.0)
    C, R = G["C"].astype(np.float64), G["R"].astype(np.float64)
    an = it["anatomy"]
    rep, _ = encode_anchor_graph(C, R / 2.0, G["E_all"], deg=DEG[an], rdeg=1, basis="bern", split_len_r=KAPPA.get(an))
    flat = [np.asarray(g, np.int64).reshape(-1, 2) for g in rep["junc"]]
    offs = np.cumsum([0] + [len(f) for f in flat]).astype(np.int64)
    F, centroid, scale = anchor_features(C, R)
    out = dict(
        uid=it["uid"], ds=it["ds"], anatomy=an, case=it["case"], subject=str(it["subject"]), split=it["split"],
        curve=rep["curve"].astype(np.float32), rprof=rep["rprof"].astype(np.float32),
        arity=rep["arity"], parent_idx=rep["parent_idx"], n_anchor=rep["n_anchor"],
        root_pos=rep["root_pos"], root_frame=rep["root_frame"], deg=np.int64(rep["deg"]), rdeg=np.int64(rep["rdeg"]),
        basis=rep["basis"], n_branch=np.int64(rep["n_branch"]),
        junc_flat=(np.concatenate(flat) if flat else np.zeros((0, 2), np.int64)), junc_off=offs,
        extra=rep["extra"], extra_bits=np.float64(extra_edge_bits(rep["n_branch"], len(rep["extra"]))),
        n_components=np.int64(rep["n_components"]), n_isolated=np.int64(rep["n_isolated"]), n_cuts=np.int64(rep["n_cuts"]),
        C=C.astype(np.float32), R=R.astype(np.float32), E_all=G["E_all"].astype(np.int32),
        F=F, centroid=centroid, scale=np.float32(scale),
        spacing=sp.astype(np.float32), voxel_mm=np.float32(np.mean(sp)), n_foreground=np.int64(mk.sum()),
        crop_lo=np.asarray(lo, np.int64), crop_shape=np.asarray(mk.shape, np.int64), full_shape=np.asarray(full_shape, np.int64),
        mask_bits=np.packbits(mk.ravel()))
    if it["split"] in ("Train", "Val"):
        sdf = (eout - ein).astype(np.float32)
        P, y, idx, wgt, off, rad = build(sdf, sp, C, R, n_pts)
        verts, faces, _, _ = marching_cubes(mk.astype(np.uint8), level=0.5, spacing=tuple(sp))
        dist = mesh_distance(verts.astype(np.float64), faces.astype(np.int64), P.astype(np.float64))
        inside = ndi.map_coordinates(mk.astype(np.float32), (P / sp).T, order=0, mode="nearest") > 0.5
        out.update(P=P, y=y, y_mesh=np.where(inside, -dist, dist).astype(np.float32),
                   idx=idx, wgt=wgt, off=off, rad=rad)
    out["sec"] = np.float32(time.monotonic() - t0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=1); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-points", type=int, default=60000)
    ap.add_argument("--only", default="", help="逗号分隔的 uid，只跑这些（小批量检查用）")
    a = ap.parse_args()
    BANK.mkdir(parents=True, exist_ok=True)
    its = items()
    if a.only:
        keep = set(a.only.split(",")); its = [it for it in its if it["uid"] in keep]
    its = [it for i, it in enumerate(its) if i % a.shards == a.shard]
    for n, it in enumerate(its, 1):
        dst = BANK / f"{it['uid']}.npz"
        if dst.is_file():
            continue
        try:
            d = one(it, a.n_points)
            tmp = BANK / f"{it['uid']}.{os.getpid()}.tmp.npz"      # 进程独有：补跑与主构建撞同一例也不互相覆盖
            np.savez_compressed(tmp, **d); tmp.replace(dst)
            fl = BANK / f"FAILED_{it['uid']}.txt"
            if fl.exists():
                fl.unlink()
            print(f"[{n}/{len(its)}] {it['uid']} {it['split']} 分支 {int(d['n_branch'])} 锚点 {len(d['C'])} "
                  f"{float(d['sec']):.0f}s", flush=True)
        except Exception:                                    # 记下来，不静默丢
            (BANK / f"FAILED_{it['uid']}.txt").write_text(traceback.format_exc())
            print(f"[{n}/{len(its)}] {it['uid']} FAILED", flush=True)


if __name__ == "__main__":
    main()
