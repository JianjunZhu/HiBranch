#!/usr/bin/env python3
"""E3 × PoinTr / AdaPoinTr 的数据准备（EXPERIMENT_LOG E3-PoinTr 预登记节）。新文件；只读 Train（训练对）与 E3 已构造的 sel_ref / Val 残缺输入；不读 Test。

官方 PCN 设定（third_party/pointr，datasets/PCNDataset.py + cfgs/dataset_configs/PCN.yaml）：每个物体 1 份完整点云（16,384 点，表面采样）+ 8 份部分点云
（不同视角渲染）；训练时每个 epoch 每个物体随机取 1 份部分点云，RandomSamplePoints 取 2,048 点（不足补零）、RandomMirrorPoints；坐标为物体归一化坐标。
本项目对应（适配，不是改进）：
  物体 = 一棵 Train 树；完整点云 = 完整掩膜 L 的 marching cubes 表面（level 0.5，物理间距）上按面积均匀采 16,384 点；
  部分点云 = 同一棵树在 E3 切断规则下的残缺掩膜 O（与 IF-Net 臂同一批切断：3 档 × 2 种子 20261101 / 20261102，只取可行者）的表面按面积均匀采 16,384 点作池
  （官方 RandomSamplePoints 每次从池里随机取 2,048）；归一化 = 原例裁剪框（中心 = 框中心、尺度 = 框最长物理边，与 IF-Net 臂同一 ifn_common.norm_frame）。
子命令：
  train  [--workers N]          → DATA/gt/<uid>.npy、DATA/partial/<uid>~s<种子号>t<档>.npy；清单 DATA/train.jsonl
  inputs --split sel_ref|val    → DATA/inputs/<split>/<cid>.npy（E3 残缺输入 O 的表面池，16,384 点；种子 crc32(cid)）
解释器 pointr（= nnunet_v4 克隆 + 扩展）或 nnunet_v4（只用 numpy / scipy / skimage / trimesh）。
"""
import argparse, json, os, sys, time, zlib
from pathlib import Path

os.environ.setdefault("ARBOR_BANK", "data/e3_bank")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np                                                                   # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
for _p in ("experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/repr", "experiments/data_prep",
           "experiments/baselines/ifnet"):
    sys.path.insert(0, str(ROOT / _p))
import ifn_common as IC                                                              # noqa: E402

DATA = (Path(__file__).resolve().parents[3] / "data/e3_pointr")
N_GT = 16384
N_POOL = 16384
SHARED = (Path(__file__).resolve().parents[3] / "data/mixed_bank_v1")


def surface_points(mask, sp, n, seed):
    """掩膜 → marching cubes 表面（level 0.5，物理间距，体素 i 中心在 i·sp）→ 按面积均匀 n 点（mm）。"""
    import trimesh
    from skimage.measure import marching_cubes
    v, f, _, _ = marching_cubes(np.pad(mask, 1).astype(np.float32), level=0.5, spacing=tuple(sp))
    mesh = trimesh.Trimesh(v - sp, f, process=False)
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=int(seed))
    return pts


def cut_O(u, idx, si, tier, L, sp, rep):
    import e3_cut as EC
    from scipy import ndimage as ndi
    from tree_reconstruct import keep_components
    import ifn_data as ID
    b = np.load(ID.TRAIN_B4 / f"{u}.npz"); par = b["par"].astype(np.int64); sb = b["sb"].astype(np.float64)
    EC.E3_SEED = ID.CUT_SEEDS[si]; r = EC.plan_one(par, sb, tier, idx)
    if not r["feasible"]:
        return None
    rem = EC.descendants(par, r["cuts"]); vox, own = EC.branch_owner(L, sp, rep)
    H = np.zeros_like(L); H[tuple(vox[rem[own]].T)] = True
    return ndi.binary_fill_holes(keep_components(L & ~H))


def tree_one(args):
    an, u, idx = args
    try:
        import e3_cut as EC
        from common import load_mask
        rep, d = EC.shared_rep(u); L = load_mask(d); sp = EC.spacing64(u, d); c, s = IC.norm_frame(L.shape, sp)
        g = DATA / "gt" / f"{u}.npy"; g.parent.mkdir(parents=True, exist_ok=True)
        if not g.exists():
            np.save(g, ((surface_points(L, sp, N_GT, zlib.crc32(u.encode())) - c) / s).astype(np.float32))
        out = []
        for si in range(2):
            for tier in ("t10", "t25", "t50"):
                p = DATA / "partial" / f"{u}~s{si}{tier}.npy"; p.parent.mkdir(parents=True, exist_ok=True)
                if p.exists():
                    out.append(dict(uid=u, an=an, si=si, tier=tier, path=str(p))); continue
                O = cut_O(u, idx, si, tier, L, sp, rep)
                if O is None:
                    continue
                np.save(p, ((surface_points(O, sp, N_POOL, zlib.crc32(p.name.encode())) - c) / s).astype(np.float32))
                out.append(dict(uid=u, an=an, si=si, tier=tier, path=str(p)))
        return dict(uid=u, an=an, partials=out)
    except Exception as e:                                                           # noqa: BLE001
        import traceback
        return dict(uid=u, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1200:])


def cmd_train(a):
    from multiprocessing import Pool
    import ifn_data as ID
    lst = ID.train_list(); jobs = [(an, u, idx) for idx, (an, u) in enumerate(lst)]
    if a.limit:
        jobs = jobs[: a.limit]
    DATA.mkdir(parents=True, exist_ok=True); t0 = time.time()
    with Pool(a.workers) as p, open(DATA / "train.jsonl", "a") as fh:
        for i, r in enumerate(p.imap_unordered(tree_one, jobs, chunksize=1)):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if "error" in r or i % 300 == 0:
                print(i, f"{time.time() - t0:.0f}s", r.get("error", len(r.get("partials", []))), flush=True)


def input_one(args):
    split, cid = args
    try:
        z = np.load(ROOT / "outputs/e3/cut" / split / "cases" / f"{cid}.npz"); sh = tuple(int(x) for x in z["shape"]); sp = z["spacing"].astype(np.float64)
        O = np.unpackbits(z["O"])[: int(np.prod(sh))].reshape(sh).astype(bool); c, s = IC.norm_frame(sh, sp)
        o = DATA / "inputs" / split / f"{cid}.npy"; o.parent.mkdir(parents=True, exist_ok=True)
        np.save(o, ((surface_points(O, sp, N_POOL, zlib.crc32(cid.encode())) - c) / s).astype(np.float32))
        return dict(cid=cid)
    except Exception as e:                                                           # noqa: BLE001
        return dict(cid=cid, error=f"{type(e).__name__}: {e}")


def cmd_inputs(a):
    from multiprocessing import Pool
    cids = [json.loads(l)["cid"] for l in open(ROOT / "outputs/e3/cut" / a.split / "cases.jsonl")]
    cids = [c for c in cids if (ROOT / "outputs/e3/cut" / a.split / "cases" / f"{c}.npz").exists()]
    with Pool(a.workers) as p:
        rs = list(p.imap_unordered(input_one, [(a.split, c) for c in cids], chunksize=4))
    err = [r for r in rs if "error" in r]; print(a.split, "inputs", len(rs), "errors", len(err), err[:3])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "inputs"]); ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--split", default="sel_ref", choices=["sel_ref", "val"])
    a = ap.parse_args()
    dict(train=cmd_train, inputs=cmd_inputs)[a.cmd](a)


if __name__ == "__main__":
    main()
