#!/usr/bin/env python3
"""读出的离表面监督（EXPERIMENT_LOG §81.7）：每个 Train / Val 病例一个旁路文件 `<uid>.far.npz`。

主库的监督点只在 |SDF| < 2 体素的薄壳里（prep_treebank.build）。读出在整个锚点支撑球（半径 2r）上求值，
粗管（主动脉、门静脉）的管腔深处与壳外大片区域因此没有任何监督，可能自由翻号（MEMORY: sdf-needs-offsurface-supervision）。
这里在支撑区内 |SDF| >= 2 体素的体素上均匀取点，存 EDT-SDF 与覆盖补丁；读出训练对它们只加符号约束（铰链，间隔 2 体素）。
细管的支撑区几乎全在薄壳里，取不到点是正常的。可与主构建并行跑：只处理主库已写好的病例，`--wait` 时轮询到全部完成。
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
                print(f"{u} 离表面点 {len(out['y'])}（候选 {int(out['n_cand'])}）{time.monotonic()-t0:.0f}s", flush=True)
            except Exception:
                (BANK / f"FAILED_far_{u}.txt").write_text(traceback.format_exc())
                print(f"{u} FAILED", flush=True)
        if not (a.wait and pending):
            break
        time.sleep(60)
    print(f"done, 未就绪 {pending}", flush=True)


if __name__ == "__main__":
    main()
