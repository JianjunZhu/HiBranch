#!/usr/bin/env python3
"""§82.42.201-recon: Generate supervised samples for Test case for fitting (build_bank.py only generates P / y / y_mesh / idx / wgt / off / rad for Train / Val).

Rules are identical to build_bank.one() train/val branches (same reading, cropping, keep_components → hole-filling, EDT-SDF, prep_treebank.build(seed=0)),
(marching-cubes grid distance), anchor C/R takes from bank (with Val consistent: corrected bank view main npz is also original bank main npz).
Assert that the recomputed mask is bit-wise identical to the mask_bits in the bank. Output: new bank view work/mixed_bank_v1_fix_test——
Test case main npz = original field + supervised sample (new file); all other files are symbolic links to the same item in mixed_bank_v1_fix. Original bank unchanged.
Usage: python rf_test_supervision.py --shards N --shard k (CPU); python rf_test_supervision.py --link (create other symbolic links)
"""
import argparse, os, sys, time, traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/mixed"))
sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
sys.path.insert(0, str(ROOT / "experiments/data_prep"))
os.environ.setdefault("ARBOR_BANK", "work/mixed_bank_v1")
import build_bank as BB  # noqa: E402

SRC = Path(os.environ.get("HIBRANCH_FIXED_BANK", ROOT / "work/mixed_bank_v1_fix")).resolve()
DST = Path(os.environ.get("HIBRANCH_TEST_BANK", ROOT / "work/mixed_bank_v1_fix_test")).resolve()


def sup(it, n_pts):
    import probe_datasets as PD
    from scipy import ndimage as ndi
    from skimage.measure import marching_cubes
    from tree_reconstruct import keep_components
    from prep_treebank import build
    from gate_g1g2 import mesh_distance
    d0 = dict(np.load(SRC / f"{it['uid']}.npz"))
    a, sp, _ = PD.load(it)
    m = PD.foreground(a, it["rule"]); del a
    c, lo = PD._crop(m, pad=8); del m
    mk = ndi.binary_fill_holes(keep_components(c))
    assert np.array_equal(np.packbits(mk.ravel()), d0["mask_bits"]) and np.array_equal(np.asarray(lo), d0["crop_lo"]), "Mask and bank do not match"
    ein = ndi.distance_transform_edt(mk, sampling=sp); eout = ndi.distance_transform_edt(~mk, sampling=sp)
    sdf = (eout - ein).astype(np.float32)
    P, y, idx, wgt, off, rad = build(sdf, sp, d0["C"].astype(np.float64), d0["R"].astype(np.float64), n_pts)
    verts, faces, _, _ = marching_cubes(mk.astype(np.uint8), level=0.5, spacing=tuple(sp))
    dist = mesh_distance(verts.astype(np.float64), faces.astype(np.int64), P.astype(np.float64))
    inside = ndi.map_coordinates(mk.astype(np.float32), (P / sp).T, order=0, mode="nearest") > 0.5
    d0.update(P=P, y=y, y_mesh=np.where(inside, -dist, dist).astype(np.float32), idx=idx, wgt=wgt, off=off, rad=rad)
    return d0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=1); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-points", type=int, default=60000); ap.add_argument("--link", action="store_true")
    a = ap.parse_args(); DST.mkdir(parents=True, exist_ok=True)
    its = [it for it in BB.items() if it["split"] == "Test"]
    if a.link:
        test = {f"{it['uid']}.npz" for it in its}; n = 0
        for f in os.scandir(SRC):
            if f.name in test or (DST / f.name).exists() or (DST / f.name).is_symlink():
                continue
            os.symlink(os.path.realpath(f.path) if f.is_symlink() else f.path, DST / f.name); n += 1
        miss = [t for t in test if not (DST / t).is_file()]
        print(f"links {n} one; Test main npz missing {len(miss)} items"); return
    its = [it for i, it in enumerate(its) if i % a.shards == a.shard]
    for k, it in enumerate(its, 1):
        dst = DST / f"{it['uid']}.npz"
        if dst.is_file() and not dst.is_symlink():
            continue
        t0 = time.monotonic()
        try:
            d = sup(it, a.n_points); tmp = DST / f"{it['uid']}.{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, **d); tmp.replace(dst)
            print(f"[{k}/{len(its)}] {it['uid']} {time.monotonic() - t0:.0f}s", flush=True)
        except Exception:
            (DST / f"FAILED_{it['uid']}.txt").write_text(traceback.format_exc()); print(f"[{k}/{len(its)}] {it['uid']} FAILED", flush=True)


if __name__ == "__main__":
    main()
