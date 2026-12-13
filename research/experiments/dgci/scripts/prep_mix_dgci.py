#!/usr/bin/env python3
"""Mixed bank → DGCI .mat agreement (EXPERIMENT_LOG §82.42.24 pre-registration B, 2026-10-05).

Contract photo third_party/dgci/dataset.py freeze (same as prep_atm_dgci.py):
  <root>/surface_pts_n_normal/<uid>.mat    'p'      -> (N,6) = xyz | Outward normal (normalized unit)
  <root>/free_space_pts/<uid>.mat          'p_sdf'  -> (M,4) = xyz | True untruncated SDF (+ outer / - inner)
  <root>/transinfo/<uid>.json              s / R / t (decode normalized coordinates back to mm)

Differences with prep_atm_dgci.py (§82.42.24 Pre-registration G-item guessing, record item by item):
  G1 Normalization: c = (crop_shape − 1) ⊙ spacing / 2, s = max half-length along axis (same as deepsdf_global.frame),
      xyz_n = (xyz_mm − c)/s × 0.95 (NORM_FACTOR based on prep_atm protocol). sdf_n = y_mm / s × 0.95.
  G2 surface points: skimage marching_cubes (level=0.5, spacing=perceived) vertices, randomly sample 80,000 (take only if insufficient).
      normal = normalize(trilinear_interp(np.gradient(edt_sdf_values, spacing), case))
      Gradient points toward the side of SDF increase, i.e., the outer normal (automatically oriented, no need for mesh face normal: BANK has no existing mesh).
  G3 surface point: BANK thin shell (main npz P/y) fully included (~45,000–56,000) + far (.far.npz) fully included (~20,000) +
      box (outputs/baselines/deepsdf/box, uniform 20,000) full take ≈ 85,000–96,000 points/case,
      All real EDT-SDF, no −1 sentinel (loss intermediate terms naturally dropped, exception for prep_atm's oob).
  G4 per-case random seed: sha1("dgci-surf:<uid>") first 8 hex digits (same protocol as deepsdf_global.seed_of).

Output: data/dgci_mix/<split>/{surface_pts_n_normal,free_space_pts,transinfo}/
Usage: python prep_mix_dgci.py --split Train|Val --workers N [--uids-file f] [--limit K]
"""
import argparse, json, os, sys, time, traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.io import savemat
from skimage.measure import marching_cubes

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/mixed"))
sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
from common import BANK, uids, load_mask                      # noqa: E402

NORM_FACTOR = 0.95
N_SURF = 80_000
BOX = ROOT / "outputs/baselines/deepsdf/box"                  # save location of deepsdf_global.box_one
OUT_ROOT = (Path(__file__).resolve().parents[3] / "data/dgci_mix")


def seed_of(tag, uid):
    import hashlib
    return int(hashlib.sha1(f"{tag}:{uid}".encode()).hexdigest()[:8], 16)


def frame(shape, sp):
    """Normalization of clip box: c = (shape − 1)⊙sp / 2, s = max((shape − 1)⊙sp) / 2 (mm). deepsdf_global.frame same formula."""
    ext = (np.asarray(shape, np.float64) - 1.0) * np.asarray(sp, np.float64)
    return ext / 2.0, float(ext.max() / 2.0)


def prep_one(uid, out_root):
    out_root = Path(out_root)
    t0 = time.monotonic()
    if (out_root / "transinfo" / f"{uid}.json").is_file():
        return dict(uid=uid, skipped=True)
    try:
        d = np.load(BANK / f"{uid}.npz", allow_pickle=True)
        mk = load_mask(d)
        sp = d["spacing"].astype(np.float64)
        shape = mk.shape
        c, s = frame(shape, sp)
        mm2norm = NORM_FACTOR / s

        # 1) Full mesh EDT-SDF (mm): normal-oriented + surface validation shared (edt dual form identical to box_one)
        sdf = ndi.distance_transform_edt(~mk, sampling=sp).astype(np.float64)
        sdf -= ndi.distance_transform_edt(mk, sampling=sp).astype(np.float64)

        # Marching-cubes surface vertices: mm coordinates of array index (z, y, x) output by skimage (axis order verified in small experiment)
        # → Randomly sample N_SURF; keep verts and crd array indices in order, save to disk .mat only after converting to spatial order (x, y, z)
        verts, _, _, _ = marching_cubes(mk.astype(np.float32), level=0.5, spacing=tuple(sp))
        rng = np.random.default_rng(seed_of("dgci-surf", uid))
        if len(verts) > N_SURF:
            verts = verts[rng.choice(len(verts), N_SURF, replace=False)]
        crd = (verts / np.asarray(sp)).T                          # (3, N) voxel index, row order (z, y, x)

        # Normal = trilinear interpolation of SDF numerical gradient at vertex (automatically outward); additionally verify that SDF is larger on the +n side
        # Axis discipline: g[0..2] and crd row order are array orders (z, y, x); save to disk .mat converts to spatial order (x, y, z)
        g = np.gradient(sdf, sp[0], sp[1], sp[2])               # Axis order (z, y, x)
        nrm = np.stack([ndi.map_coordinates(g[i], crd, order=1, mode="nearest") for i in range(3)], 1)
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = nrm / np.maximum(ln, 1e-12)
        chk = rng.choice(len(verts), min(20_000, len(verts)), replace=False)
        step = np.asarray(sp)[:, None]                          # Move 1 voxel along normal (z,y,x) order
        cplus = ndi.map_coordinates(sdf, crd[:, chk] + nrm[chk].T * step, order=1, mode="nearest")
        cminus = ndi.map_coordinates(sdf, crd[:, chk] - nrm[chk].T * step, order=1, mode="nearest")
        frac_out = float((cplus > cminus).mean())
        s_on = ndi.map_coordinates(sdf, crd, order=1, mode="nearest")
        nrm_xyz = nrm[:, [2, 1, 0]]                              # Save space order (x, y, z)

        # 4) Surface point: thin shell fully take + far fully take + box fully take (fully realistic EDT-SDF)
        f = np.load(BANK / f"{uid}.far.npz", allow_pickle=True)
        bx = np.load(BOX / f"{uid}.npz", allow_pickle=True)
        Pts = np.concatenate([d["P"].astype(np.float64), f["P"].astype(np.float64), bx["P"].astype(np.float64)])
        Y = np.concatenate([d["y"].astype(np.float64), f["y"].astype(np.float64), bx["y"].astype(np.float64)])

        # 5) Normalize save to disk (.mat, uncompressed, same as prep_atm); coordinate/normal to spatial order (x, y, z); NaN count validation
        Sn = ((verts - c) / s * NORM_FACTOR).astype(np.float32)             # Array index (z,y,x) mm
        Pn = ((Pts - c) / s * NORM_FACTOR).astype(np.float32)
        Yn = (Y * mm2norm).astype(np.float32)
        n_nan = int(np.isnan(Yn).sum() + np.isnan(Sn).sum() + np.isnan(nrm_xyz).sum())
        (out_root / "surface_pts_n_normal").mkdir(parents=True, exist_ok=True)
        (out_root / "free_space_pts").mkdir(parents=True, exist_ok=True)
        (out_root / "transinfo").mkdir(parents=True, exist_ok=True)
        savemat(out_root / "surface_pts_n_normal" / f"{uid}.mat",
                {"p": np.concatenate([Sn[:, [2, 1, 0]], nrm_xyz], 1).astype(np.float32)}, do_compression=False)
        savemat(out_root / "free_space_pts" / f"{uid}.mat",
                {"p_sdf": np.concatenate([Pn[:, [2, 1, 0]], Yn[:, None]], 1).astype(np.float32)},
                 do_compression=False)
        json.dump({"s": float(s / NORM_FACTOR), "R": np.eye(3).tolist(), "t": c.tolist(),
                   "case": uid, "uid": uid, "ds": uid.split("__")[0],
                   "crop_shape": list(shape), "spacing": sp.tolist()},
                  open(out_root / "transinfo" / f"{uid}.json", "w"), indent=1)
        return dict(uid=uid, n_surf=int(len(verts)), n_free=int(len(Pts)), frac_out=round(frac_out, 4),
                    sdf_on_mean_mm=round(float(np.abs(s_on).mean()), 4), n_nan=n_nan,
                    sec=round(time.monotonic() - t0, 1))
    except Exception as exc:                                    # noqa: BLE001
        return dict(uid=uid, FAILED=True, error=repr(exc)[:200], tb=traceback.format_exc()[-800:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["Train", "Val"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--uids-file", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0, help="Small batch: take only the first K cases")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    a = ap.parse_args()

    test = {u for _, u in uids("Test")}
    if a.uids_file:
        ids = [l.strip() for l in open(a.uids_file) if l.strip()]
    else:
        ids = [u for _, u in uids(a.split)]
    bad = [u for u in ids if u in test]
    assert not bad, f"Refuse to process case Test {bad[:3]}"
    if a.limit:
        # Small-batch cross-dataset rotation (following deepsdf_global.train_ids), avoid loading all from the same dataset
        by = {}
        for u in ids:
            by.setdefault(u.split("__")[0], []).append(u)
        ids, k = [], 0
        while len(ids) < a.limit and k < max(map(len, by.values()), default=0):
            for ds in sorted(by):
                if k < len(by[ds]) and len(ids) < a.limit:
                    ids.append(by[ds][k])
            k += 1
    out_root = a.out_root / a.split.lower()
    (out_root / "surface_pts_n_normal").mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic(); n = 0; n_fail = 0; n_skip = 0
    with Pool(a.workers) as p:
        for r in p.imap_unordered(_prep, [(u, out_root) for u in ids], chunksize=1):
            n += 1
            if "FAILED" in r:
                n_fail += 1
                print(f"[{n}/{len(ids)}] FAILED {r['uid']} {r['error'][:120]}", flush=True)
            elif r.get("skipped"):
                n_skip += 1
            elif n % 50 == 0 or n == len(ids):
                print(f"[{n}/{len(ids)}] {r['uid']} surf {r['n_surf']} free {r['n_free']} "
                      f"frac_out {r['frac_out']} |sdf_on| {r['sdf_on_mean_mm']}mm {r['sec']}s "
                      f"cumulative {time.monotonic()-t0:.0f}s", flush=True)
    print(f"prep {a.split} done: {len(ids)} cases, failures {n_fail}, skipped {n_skip}, {time.monotonic()-t0:.0f}s", flush=True)


def _prep(args):
    return prep_one(*args)


if __name__ == "__main__":
    main()
