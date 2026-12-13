#!/usr/bin/env python3
"""B2 0.5 mm sensitivity data preparation: mask resampling to 0.5 mm isotropic for training and validation subsets (ATM22, CrossAir), export foreground coordinates.

Runnable in conda environments baselines or pcgc (only requires numpy/scipy). Read-only bank; list sourced exclusively from splits_v2.json; Test is always rejected.
Resampling rule see vs_common.to_iso (voxel center alignment, trilinear, ≥ 0.5). No center padding in paper (640 × 640 × 832): sparse representation padding only modifies the origin coordinates,
Do not alter structure; origin coordinate = cropping box origin. Record shape at 0.5 mm down per case, and determine if it exceeds the paper's bounding box (physical range > 320 × 320 × 416 mm).
outputs/baselines/vaessel_work/iso05/pts/<uid>.npz: coords (int16, N×3), shape (0.5 mm grid shape), native_shape, spacing;
     as well as iso05/stats.jsonl.
"""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vs_common import AIRWAY_DS, WORK, assert_not_test, load_mask, split_uids, to_iso   # noqa: E402

PTS = WORK / "iso05" / "pts"


def one(uid):
    f = PTS / f"{uid}.npz"
    if f.is_file():
        return None
    t0 = time.monotonic()
    L, sp = load_mask(uid)
    M = to_iso(L, sp)
    c = np.argwhere(M).astype(np.int16)
    tmp = PTS / f"{uid}.tmp.npz"
    np.savez(tmp, coords=c, shape=np.array(M.shape, np.int32), native_shape=np.array(L.shape, np.int32), spacing=sp); tmp.replace(f)
    ext = sorted([(n - 1) * s for n, s in zip(L.shape, sp)])
    q = c.astype(np.int64) // 8
    n_blk = int(len(np.unique((q[:, 0] << 22) | (q[:, 1] << 11) | q[:, 2]))) if len(c) else 0     # number of bottleneck coordinates (phase 0): r_s = 8
    return dict(uid=uid, ds=uid.split("__")[0], native_shape=list(L.shape), iso_shape=list(M.shape), n_native=int(L.sum()),
                n_iso=int(len(c)), n_blk=n_blk, extent_mm=[round(float(x), 2) for x in ext],
                exceeds_paper_box=bool(ext[2] > 416 or ext[1] > 320), sec=round(time.monotonic() - t0, 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["Train", "Val"])
    ap.add_argument("--uids-file", type=Path, default=None)
    ap.add_argument("--all", action="store_true", help="§82.42.36 Faithful version: all 21 datasets (default exports only airway subset, behavior unchanged)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.uids_file:
        uids = [l.strip() for l in open(a.uids_file) if l.strip()]
    else:
        uids = [u for s in a.splits for u in split_uids(s, None if a.all else AIRWAY_DS)]
    assert_not_test(uids)
    PTS.mkdir(parents=True, exist_ok=True)
    print(f"{len(uids)} cases", flush=True)
    with Pool(a.workers) as pool, open(WORK / "iso05" / "stats.jsonl", "a") as fh:
        for i, r in enumerate(pool.imap_unordered(one, uids)):
            if r is not None:
                fh.write(json.dumps(r) + "\n"); fh.flush()
            if i % 100 == 0:
                print(i, r, flush=True)
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
