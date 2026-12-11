#!/usr/bin/env python3
"""E3 × VesselTok infill（§82.42.133 训练的官方流匹配补全）：同一份残缺输入的转换与中心线层评估。新文件。

prep：只取 ATM22 的残缺例（官方 infill 只在 ATM 上设定、训练集按 "ATM" 过滤）。残缺点云 = 残缺掩膜的锚点图点 C（私有库 <cid>.npz 的 C，
      即本方法编码所用的同一份残缺输入的中心线；与 vt_prep 的 vtp 同一来源：库中锚点图），点数 < 1024 时按 vt_prep.densify 加密；
      归一化 = 官方约定：用**完整树**中心线（共享库原例的 C）的包围盒中心与最大半边长（vt_prep.norm_of = 其 load_scaled_vtp），
      残缺点留在完整树的坐标系里（官方 infill 测试集即如此；这让 VesselTok 知道完整树的外框——官方设定本身的信息，照实记录）。
      → outputs/e3/vt/<split>/in/<cid>_partial.npy（float32 (M, 3)）与 norm.json。
eval：VesselTok 输出的占据（<cid>.nii.gz，512³，体素 i ↔ linspace(−1, 1, 512)[i]）→ 病人系 mm（× 尺度 + 中心）→ 原例裁剪框体素（rint(mm / 间距)）→ 掩膜，
      与本方法各臂一样在中心线层比较（定义见 cl_metrics）。
解释器 nnunet_v4（prep / eval）；采样用 vesseltok 环境的 vt_infill.py sample（GPU 0）。
"""
import argparse, json, os, sys
from pathlib import Path

os.environ["ARBOR_BANK"] = str(Path(__file__).resolve().parents[2] / 'data' / 'e3_bank')
ROOT = Path(__file__).resolve().parents[2]
for _p in ("experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/repr", "experiments/baselines/vesseltok"):
    sys.path.insert(0, str(ROOT / _p))
import numpy as np                                                                   # noqa: E402

OUT = ROOT / "outputs/e3"
SHARED = Path(__file__).resolve().parents[2] / 'data' / 'mixed_bank_v1'
E3B = Path(__file__).resolve().parents[2] / 'data' / 'e3_bank'


def atm_cases(split):
    plan = json.loads((OUT / "cut" / split / "plan.json").read_text())
    return [r for r in plan["rows"] if r["feasible"] and r["uid"].startswith("ATM22__") and (OUT / "cut" / split / "cases" / f"{r['cid']}.npz").exists()]


def cmd_prep(a):
    import vt_prep as VP
    o = OUT / "vt" / a.split / "in"; o.mkdir(parents=True, exist_ok=True); norm = {}
    for r in atm_cases(a.split):
        cid = r["cid"]; full = np.load(SHARED / f"{r['uid']}.npz"); part = np.load(E3B / f"{cid}.npz")
        cen, sc = VP.norm_of(full["C"].astype(np.float64))
        C, E, rr = VP.densify(part["C"].astype(np.float64), part["E_all"].astype(np.int64), part["R"].astype(np.float64) / 2.0)
        P = ((C - cen) / sc).astype(np.float32); np.save(o / f"{cid}_partial.npy", P)
        norm[cid] = dict(center=cen.tolist(), scale=sc, n_partial=int(len(C)), n_full=int(len(full["C"])), uid=r["uid"], tier=r["tier"])
    (OUT / "vt" / a.split / "norm.json").write_text(json.dumps(norm, indent=0))
    print(f"prep {len(norm)} 例 → {o}")


TAU_MM = 2.0                                                                         # 中心线容差（预登记 E3-VT 口径）


def skel_mm(M, sp, excl=None):
    """掩膜（裁剪框）→ Lee 骨架点（mm）；excl：排除的体素区域（O⁺）。"""
    from skimage.morphology import skeletonize
    if not M.any():
        return np.zeros((0, 3))
    idx = np.argwhere(M); lo = np.maximum(idx.min(0) - 2, 0); hi = idx.max(0) + 3; sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    S = np.zeros_like(M); S[sl] = skeletonize(M[sl], method="lee").astype(bool)
    if excl is not None:
        S &= ~excl
    return np.argwhere(S) * sp


def cl_metrics(Pmm, Tmm):
    """Pmm：预测中心线点（缺失区外的观测部分已排除），Tmm：真值缺失区中心线点。→ CL_recall_H、CL_precision_H、CL_F1_H（%）。"""
    from scipy.spatial import cKDTree
    if len(Tmm) == 0:
        return dict(CL_recall_H=float("nan"), CL_precision_H=float("nan"), CL_F1_H=float("nan"), n_pred_cl=int(len(Pmm)))
    rec = float((cKDTree(Pmm).query(Tmm)[0] <= TAU_MM).mean()) if len(Pmm) else 0.0
    pre = float((cKDTree(Tmm).query(Pmm)[0] <= TAU_MM).mean()) if len(Pmm) else float("nan")
    f1 = 2 * rec * pre / (rec + pre) if len(Pmm) and rec + pre > 0 else 0.0
    return dict(CL_recall_H=100 * rec, CL_precision_H=100 * pre, CL_F1_H=100 * f1, n_pred_cl=int(len(Pmm)))


def vt_skeleton_mm(nii, cen, sc):
    """VesselTok 占据（512³，体素 i ↔ linspace(−1, 1, res)[i]）→ 在其自身网格上取 Lee 骨架 → 病人系 mm。"""
    import nibabel as nib
    from skimage.morphology import skeletonize
    V = np.asarray(nib.load(str(nii)).dataobj) > 0; res = V.shape[0]; lin = np.linspace(-1, 1, res)
    if not V.any():
        return np.zeros((0, 3)), V
    idx = np.argwhere(V); lo = np.maximum(idx.min(0) - 2, 0); hi = idx.max(0) + 3; sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    S = np.zeros_like(V); S[sl] = skeletonize(V[sl], method="lee").astype(bool); k = np.argwhere(S)
    return lin[k] * sc + np.asarray(cen), V


def eval_one(args):
    split, cid, info, vt_dir = args
    try:
        import e3_eval as EV
        from common import load_mask
        from scipy import ndimage as ndi
        d = np.load(SHARED / f"{info['uid']}.npz"); L = load_mask(d); sp = d["spacing"].astype(np.float64)
        z = np.load(OUT / "cut" / split / "cases" / f"{cid}.npz"); sh = L.shape; O = EV.unpack(z, "O", sh); H = EV.unpack(z, "H", sh)
        Od = ndi.binary_dilation(O, EV.S26, iterations=2); V = H & ~Od; S_L, _ = EV.refcache(info["uid"], L); T = np.argwhere(S_L & V) * sp
        rows = []
        rows.append(dict(arm="none", k=0, **cl_metrics(np.zeros((0, 3)), T)))
        dp = OUT / "enc" / split / "sbneck_R12s_B4_c_nq" / "masks" / f"{cid}.npz"
        if dp.exists():
            rows.append(dict(arm="direct", k=0, **cl_metrics(skel_mm(EV.load_mask_npz(dp, sh), sp, Od), T)))
        for arm, K in (("ours", 4), ("ours_tf", 4), ("oracle", 4), ("nn", 1)):
            for k in range(K):
                mp = OUT / "runs" / split / arm / "masks" / f"{cid}_k{k}.npz"
                if mp.exists():
                    rows.append(dict(arm=arm, k=k, **cl_metrics(skel_mm(EV.load_mask_npz(mp, sh), sp, Od), T)))
        nii = Path(vt_dir) / f"{cid}.nii.gz"
        if nii.exists():
            Pv, _ = vt_skeleton_mm(nii, info["center"], info["scale"])
            vi = np.rint(Pv / sp).astype(np.int64); ok = np.all((vi >= 0) & (vi < np.asarray(sh)), 1); keep = np.ones(len(Pv), bool)
            keep[ok] = ~Od[tuple(vi[ok].T)]
            rows.append(dict(arm="vesseltok", k=0, n_pred_cl_outside_crop=int((~ok).sum()), **cl_metrics(Pv[keep], T)))
        return [dict(r, cid=cid, tier=info["tier"], n_true_cl=int(len(T))) for r in rows]
    except Exception as e:                                                           # noqa: BLE001
        import traceback
        return [dict(cid=cid, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-800:])]


def cmd_eval(a):
    from multiprocessing import Pool
    norm = json.loads((OUT / "vt" / a.split / "norm.json").read_text()); vt_dir = a.vt_dir or str(OUT / "vt" / a.split / "out")
    with Pool(a.workers) as p, open(OUT / "vt" / a.split / f"cl_rows_{a.tag}.jsonl", "w") as fh:
        for rs in p.imap_unordered(eval_one, [(a.split, cid, info, vt_dir) for cid, info in norm.items()], chunksize=1):
            for r in rs:
                fh.write(json.dumps(r) + "\n")
    print("done")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "eval"]); ap.add_argument("--split", default="sel_ref"); ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--vt-dir", default=""); ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    dict(prep=cmd_prep, eval=cmd_eval)[a.cmd](a)


if __name__ == "__main__":
    main()
