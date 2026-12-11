#!/usr/bin/env python3
"""读出库 v2（EXPERIMENT_LOG §82.7）：形状码读出在「表征解码出的锚点」上训练 / 编码所需的数据，旁路 `<uid>.rb2_K<K>.npz`。

与主库的差别：锚点换成表征（`--rep`，缺省 os2s2）经 `decode_graph_meta` 解码出的锚点，支撑半径 R = K·r（K 可选）；
每个锚点带所属分支 owner（缝合锚点为 -1）与分支内参数 t（形状码曲线 z(t) 在此求值）。
监督点：主库的薄壳点 P / y_mesh 取前 --keep 个（主库已随机排列）、按新锚点重算覆盖补丁；离表面点在新支撑内重采；
另存锚点中心自身的覆盖补丁（中心线在管内的约束用）。只处理 Train / Val（编码 Test 须等冻结后另行登记）。
"""
import argparse, os, sys, time, traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/mixed"))
from common import BANK, uids, load_rep, junc_of, load_mask, support_mask       # noqa: E402


def one(uid, rep_v, K, keep, n_far, seed):
    from scipy import ndimage as ndi
    from graph_rep import decode_graph_meta
    from tree_graph import query_patches
    d = np.load(BANK / f"{uid}.npz"); sp = d["spacing"].astype(np.float64); vox = float(np.mean(sp)); mk = load_mask(d)
    r = load_rep(uid, rep_v); r["junc"] = junc_of(r)
    C, R, own, t = decode_graph_meta(r, alpha=1.0, K=K, synth_junc=True)
    P = d["P"][:keep].astype(np.float64); y = d["y_mesh"][:keep]
    ib, wb, ob, rb = query_patches(P, C, R, warn=False, workers=2)
    kb = (ib >= 0).any(1)
    sdf = ndi.distance_transform_edt(~mk, sampling=sp) - ndi.distance_transform_edt(mk, sampling=sp)
    cand = np.argwhere(support_mask(C, R, mk.shape, sp) & (np.abs(sdf) >= 2.0 * vox))
    rng = np.random.default_rng(seed)
    pick = cand[np.sort(rng.choice(len(cand), min(n_far, len(cand)), replace=False))] if len(cand) else cand
    iff, wf, of, rf = query_patches(pick * sp, C, R, warn=False, workers=2)
    kf = (iff >= 0).any(1)
    ic, wc, oc, rc = query_patches(C, C, R, warn=False, workers=2)
    return dict(C=C.astype(np.float32), R=R.astype(np.float32), owner=own.astype(np.int32), t=t.astype(np.float32),
                n_branch=np.int64(r["n_branch"]), K=np.float32(K), rep=rep_v, vox=np.float32(vox),
                b_idx=ib[kb], b_wgt=wb[kb], b_off=ob[kb], b_rad=rb[kb], b_y=y[kb].astype(np.float32),
                f_idx=iff[kf], f_wgt=wf[kf], f_off=of[kf], f_rad=rf[kf], f_y=sdf[tuple(pick[kf].T)].astype(np.float32),
                c_idx=ic, c_wgt=wc, c_off=oc, c_rad=rc, cover_band=np.float32(kb.mean()),
                support_cover=np.float32((support_mask(C, R, mk.shape, sp) & mk).sum() / max(mk.sum(), 1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--K", type=float, required=True); ap.add_argument("--rep", default="os2s2")
    ap.add_argument("--keep", type=int, default=30000); ap.add_argument("--n-far", type=int, default=12000)
    ap.add_argument("--splits", default="Train,Val")
    ap.add_argument("--shards", type=int, default=1); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="每个数据集每个 split 只取前 N 例（小批量用）")
    a = ap.parse_args()
    import hashlib
    ids = []
    for s_ in a.splits.split(","):
        L = uids(s_)
        if a.limit:
            L = [x for ds in sorted({d for d, _ in L}) for x in [y for y in L if y[0] == ds][:a.limit]]
        ids += [u for _, u in L]
    ids = [u for i, u in enumerate(ids) if i % a.shards == a.shard]
    tag = f"rb2_K{a.K:g}"
    for u in ids:
        dst = BANK / f"{u}.{tag}.npz"
        if dst.is_file():
            continue
        t0 = time.monotonic()
        try:
            out = one(u, a.rep, a.K, a.keep, a.n_far, int(hashlib.sha1(u.encode()).hexdigest()[:8], 16))
            tmp = BANK / f"{u}.{tag}.{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, **out); tmp.replace(dst)
            print(f"{u} 锚点 {len(out['C'])} 薄壳 {len(out['b_y'])} 离表面 {len(out['f_y'])} 支撑覆盖 {float(out['support_cover']):.4f} "
                  f"{time.monotonic()-t0:.0f}s", flush=True)
        except Exception:
            (BANK / f"FAILED_{tag}_{u}.txt").write_text(traceback.format_exc())
            print(f"{u} FAILED", flush=True)


if __name__ == "__main__":
    main()
