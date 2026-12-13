#!/usr/bin/env python3
"""E3 × VesselTok infill (§82.42.133 Completion of official flow matching training): Transformation and centerline layer assessment of the same incomplete input. New file.

prep: select only the damaged cases of ATM22 (official infill is defined only on ATM, training set filtered by "ATM"). damaged point cloud = anchor points from damaged mask C (private bank <cid>.npz's C),
      The centerline of the same incomplete input used in this method's encoding; sourced from vt_prep's vtp: (anchor diagram in the bank), densified by vt_prep.densify when point count < 1024;
      normalization = official convention: use the center of the bounding box and maximum half-extent of the centerline of the **complete tree** (shared bank's original case C) of vt_prep.norm_of = its load_scaled_vtp,
      Missing points remain in the coordinate system of the complete tree (as in the official infill test set; this allows VesselTok to know the outline of the complete tree—officially defined information, recorded faithfully).
      → outputs/e3/vt/<split>/in/<cid>_partial.npy (float32 (M, 3)) and norm.json.
eval: VesselTok output occupancy (<cid>.nii.gz, 512³, voxel i ↔ linspace(-1, 1, 512)[i]) → patient space (× scale + center) → original case cropping box voxels (rint(mm / spacing)) → mask,
      Compared to the centerline layer of each arm (defined see cl_metrics).
Interpreter nnunet_v4 (prep / eval); sampling using vesseltok environment's vt_infill.py sample (GPU 0).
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
    print(f"prep {len(norm)} cases → {o}")


TAU_MM = 2.0                                                                         # Center line tolerance (pre-registration E3-VT protocol)


def skel_mm(M, sp, excl=None):
    """mask (clip box) → Lee skeleton points (mm); excl: excluded voxel regions (O⁺)."""
    from skimage.morphology import skeletonize
    if not M.any():
        return np.zeros((0, 3))
    idx = np.argwhere(M); lo = np.maximum(idx.min(0) - 2, 0); hi = idx.max(0) + 3; sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    S = np.zeros_like(M); S[sl] = skeletonize(M[sl], method="lee").astype(bool)
    if excl is not None:
        S &= ~excl
    return np.argwhere(S) * sp


def cl_metrics(Pmm, Tmm):
    """Pmm: predicted centerline points (excluding observed parts outside missing regions), Tmm: ground truth centerline points in missing regions → CL_recall_H, CL_precision_H, CL_F1_H (%)."""
    from scipy.spatial import cKDTree
    if len(Tmm) == 0:
        return dict(CL_recall_H=float("nan"), CL_precision_H=float("nan"), CL_F1_H=float("nan"), n_pred_cl=int(len(Pmm)))
    rec = float((cKDTree(Pmm).query(Tmm)[0] <= TAU_MM).mean()) if len(Pmm) else 0.0
    pre = float((cKDTree(Tmm).query(Pmm)[0] <= TAU_MM).mean()) if len(Pmm) else float("nan")
    f1 = 2 * rec * pre / (rec + pre) if len(Pmm) and rec + pre > 0 else 0.0
    return dict(CL_recall_H=100 * rec, CL_precision_H=100 * pre, CL_F1_H=100 * f1, n_pred_cl=int(len(Pmm)))


def vt_skeleton_mm(nii, cen, sc):
    """VesselTok occupies (512³, voxel i ↔ linspace(-1, 1, res)[i]) → extract Lee skeleton on its own grid → patient dataset mm."""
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
