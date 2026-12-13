#!/usr/bin/env python3
"""Readout network retraining data: sidecar with same format and rules as readout bank v2 (build_rb2.py, rb2_K3), only changed anchor source——
anchor takes 'nr_common.norad_geometry': original geometry bitstream's topology/pose + centerline codec N24's non-metric decoding + per-branch s_b
anchors decoded from decode_graph_meta (α = 1, K = 3, patch radius K·s_b). supervision points rules, count, seeds are identical to build_rb2.one.
Process only Train (not read Val before freezing). Write <--cache>/<uid>.<--tag>.npz, skip if exists (resume); on failure write FAILED_<tag>_<uid>.txt.
Geometry decoding is done on CPU (--device cpu), differing from GPU evaluation only in floating-point precision bits.
"""
import argparse, hashlib, os, sys, time, traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/mixed/norad"))
import nr_common as NC  # noqa: E402


def one(rr, uid, K, keep, n_far, seed):
    """function body of build_rb2.one, representing r replaced by decoded rr (rest identical line by line)."""
    from scipy import ndimage as ndi
    from graph_rep import decode_graph_meta
    from tree_graph import query_patches
    from common import BANK, load_mask, support_mask
    d = np.load(BANK / f"{uid}.npz"); sp = d["spacing"].astype(np.float64); vox = float(np.mean(sp)); mk = load_mask(d)
    C, R, own, t = decode_graph_meta(rr, alpha=1.0, K=K, synth_junc=True)
    P = d["P"][:keep].astype(np.float64); y = d["y_mesh"][:keep]
    ib, wb, ob, rb = query_patches(P, C, R, warn=False, workers=2)
    kb = (ib >= 0).any(1)
    sdf = ndi.distance_transform_edt(~mk, sampling=sp) - ndi.distance_transform_edt(mk, sampling=sp)
    sup = support_mask(C, R, mk.shape, sp)
    cand = np.argwhere(sup & (np.abs(sdf) >= 2.0 * vox))
    rng = np.random.default_rng(seed)
    pick = cand[np.sort(rng.choice(len(cand), min(n_far, len(cand)), replace=False))] if len(cand) else cand
    iff, wf, of, rf = query_patches(pick * sp, C, R, warn=False, workers=2)
    kf = (iff >= 0).any(1)
    ic, wc, oc, rc = query_patches(C, C, R, warn=False, workers=2)
    return dict(C=C.astype(np.float32), R=R.astype(np.float32), owner=own.astype(np.int32), t=t.astype(np.float32),
                n_branch=np.int64(rr["n_branch"]), K=np.float32(K), rep="os2s2+norad", vox=np.float32(vox),
                b_idx=ib[kb], b_wgt=wb[kb], b_off=ob[kb], b_rad=rb[kb], b_y=y[kb].astype(np.float32),
                f_idx=iff[kf], f_wgt=wf[kf], f_off=of[kf], f_rad=rf[kf], f_y=sdf[tuple(pick[kf].T)].astype(np.float32),
                c_idx=ic, c_wgt=wc, c_off=oc, c_rad=rc, cover_band=np.float32(kb.mean()),
                support_cover=np.float32((sup & mk).sum() / max(mk.sum(), 1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nr-codec", type=Path, required=True); ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--tag", default="nr24_K3"); ap.add_argument("--K", type=float, default=3.0)
    ap.add_argument("--keep", type=int, default=30000); ap.add_argument("--n-far", type=int, default=12000)
    ap.add_argument("--codec", type=Path, default=NC.ROOT / "outputs/mixed/codec_os2s2/codec_l1e-3/ckpt_300000.pt")
    ap.add_argument("--geo-cfg", type=Path, default=NC.ROOT / "outputs/mixed/geo/geo_cfg.json")
    ap.add_argument("--shards", type=int, default=1); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="Only take the first N cases (for small batches)")
    ap.add_argument("--uids-file", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1); torch.backends.mha.set_fastpath_enabled(False)
    from common import uids, load_rep
    from evaluate import load_codec
    from mixed_codec import prepare
    from geo_bitstream import load_cfg, Prior64
    dev = torch.device(a.device)
    codec, stats = load_codec(a.codec, dev); cfg, P64 = load_cfg(a.geo_cfg, codec), Prior64(codec)
    new, new_stats = NC.load_cl_codec(a.nr_codec, dev)
    L = uids("Train")
    if a.limit:
        L = [x for ds in sorted({d for d, _ in L}) for x in [y for y in L if y[0] == ds][:a.limit]]
    if a.uids_file:
        want = {l.strip() for l in open(a.uids_file) if l.strip()}; L = [x for x in L if x[1] in want]
    ids = [u for i, (_, u) in enumerate(L) if i % a.shards == a.shard]
    a.cache.mkdir(parents=True, exist_ok=True)
    for u in ids:
        dst = a.cache / f"{u}.{a.tag}.npz"
        if dst.is_file():
            continue
        t0 = time.monotonic()
        try:
            r = load_rep(u, codec.rep_version); prepare([r], stats)
            rr, info, g = NC.norad_geometry(codec, stats, cfg, P64, r, dev, new, new_stats)
            if not info["ok"]:
                raise RuntimeError(f"Geometry bitstream kernel verification failed {info['ok_detail']}")
            out = one(rr, u, a.K, a.keep, a.n_far, int(hashlib.sha1(u.encode()).hexdigest()[:8], 16))
            out["s_b"] = g["sb"]; out["cl_disp_mean"] = np.float32(g["cl_new"]["disp_mean"])
            tmp = a.cache / f"{u}.{a.tag}.{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, **out); tmp.replace(dst)
            print(f"{u} anchors {len(out['C'])} thin shell {len(out['b_y'])} off-surface {len(out['f_y'])} support coverage {float(out['support_cover']):.4f} "
                  f"central ray shift {g['cl_new']['disp_mean']:.3f}r {time.monotonic()-t0:.0f}s", flush=True)
        except Exception:
            (a.cache / f"FAILED_{a.tag}_{u}.txt").write_text(traceback.format_exc())
            print(f"{u} FAILED", flush=True)


if __name__ == "__main__":
    main()
