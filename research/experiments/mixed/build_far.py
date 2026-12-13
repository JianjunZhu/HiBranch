#!/usr/bin/env python3
"""Output of surface supervision (EXPERIMENT_LOG §81.7): one sidecar file `<uid>.far.npz` per Train/Val case.

The supervisory points in the main bank are only in |SDF| < 2 voxel thin shell (prep_treebank.build). Evaluate over the anchor-support sphere (radius 2r),
The lumen deep within large vessels (aorta, portal vein) and the shell exterior large regions thus receive no supervision and may freely flip (MEMORY: sdf-needs-offsurface-supervision).
Here in the support zone |SDF| Sample uniformly on voxels with >= 2 voxels, store EDT-SDF and coverage patches; during training, apply symbol constraints (hinges, every 2 voxels) only.
The support region of the fine tube is almost entirely within the thin shell; it's normal to not obtain points. Can run in parallel with the main structure: processes only cases already written in the main bank, and when `--wait` is specified, polls until completion.
"""
import argparse, hashlib, os, sys, time, traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/mixed"))
from common import BANK, uids, support_mask, load_mask     # noqa: E402


def one(uid, n_far, seed):
    from scipy import ndimage as ndi
    from tree_graph import query_patches
    d = np.load(BANK / f"{uid}.npz")
    sp = d["spacing"].astype(np.float64); vox = float(np.mean(sp)); mk = load_mask(d)
    C, R = d["C"].astype(np.float64), d["R"].astype(np.float64)
    sdf = ndi.distance_transform_edt(~mk, sampling=sp) - ndi.distance_transform_edt(mk, sampling=sp)
    cand = np.argwhere(support_mask(C, R, mk.shape, sp) & (np.abs(sdf) >= 2.0 * vox))
    rng = np.random.default_rng(seed)
    pick = cand[np.sort(rng.choice(len(cand), min(n_far, len(cand)), replace=False))] if len(cand) else cand
    P = pick * sp
    idx, wgt, off, rad = query_patches(P, C, R, warn=False)
    keep = (idx >= 0).any(1)
    return dict(P=P[keep].astype(np.float32), y=sdf[tuple(pick[keep].T)].astype(np.float32),
                idx=idx[keep], wgt=wgt[keep], off=off[keep], rad=rad[keep],
                n_cand=np.int64(len(cand)), margin_vox=np.float32(2.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", type=int, default=1); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-far", type=int, default=20000); ap.add_argument("--wait", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    ids = [u for _, u in uids("Train") + uids("Val")]
    if a.only:
        keep = set(a.only.split(",")); ids = [u for u in ids if u in keep]
    ids = [u for i, u in enumerate(ids) if i % a.shards == a.shard]
    while True:
        pending = 0
        for u in ids:
            dst = BANK / f"{u}.far.npz"
            if dst.is_file():
                continue
            if not (BANK / f"{u}.npz").is_file():
                pending += 1; continue
            t0 = time.monotonic()
            try:
                out = one(u, a.n_far, seed=int(hashlib.sha1(u.encode()).hexdigest()[:8], 16))
                tmp = BANK / f"{u}.far.{os.getpid()}.tmp.npz"
                np.savez_compressed(tmp, **out); tmp.replace(dst)
                print(f"{u} off-surface points {len(out['y'])}(candidates {int(out['n_cand'])}){time.monotonic()-t0:.0f}s", flush=True)
            except Exception:
                (BANK / f"FAILED_far_{u}.txt").write_text(traceback.format_exc())
                print(f"{u} FAILED", flush=True)
        if not (a.wait and pending):
            break
        time.sleep(60)
    print(f"done, not ready {pending}", flush=True)


if __name__ == "__main__":
    main()
