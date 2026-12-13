#!/usr/bin/env python3
"""B2 VAEsselSparse post-processing (conda environment baselines): original mask → connected components retention (same keep_components as this method) → input to eval_masks.py.

Read <arm>/recon*.jsonl and <arm>/raw/<uid>.npz, write
  <arm>/masks/<uid>.npz      Mask after KC (main protocol, same as other arms)
  <arm>/bytes.jsonl          uid, ds, n_scalars = latent_code_nonzero_voxels × c, bytes = 4 · n_scalars (fp32 nominal values), ok,
                             Note: n_coords, c, coord_bytes_lzma (packed bits + LZMA bytes for bottleneck coordinate set at 1/r_s grid occupancy, for reference only, not counted in bytes),
                             dice / dice_prekeep (KC front-back and bank mask dice, diagnosis), foreground voxel count, elapsed time
  <arm>_raw/masks/<uid>.npz + bytes.jsonl: raw mask (reference) without KC
--roundtrip: skip reconstruction, change to "mask → 0.5 mm → native" (vs_common.to_iso / from_iso), solely to measure resampling distortion; bytes record 0.
Read-only bank, no write to bank directory. Exit if case list contains Test.
"""
import argparse, json, lzma, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "./experiments/spectral/scripts")
from vs_common import WORK, assert_not_test, from_iso, load_mask, pack, read_uids, split_uids, to_iso, unpack   # noqa: E402


def dice(A, L):
    return 2.0 * int(np.logical_and(A, L).sum()) / max(int(A.sum()) + int(L.sum()), 1)


def coord_bytes(q, rs, gshape):
    g = tuple(int(np.ceil(n / rs)) for n in gshape)
    occ = np.zeros(g, bool); occ[tuple(np.asarray(q, np.int64).T)] = True
    return len(lzma.compress(np.packbits(occ.ravel()).tobytes(), preset=9 | lzma.PRESET_EXTREME))


def save(arm, uid, M):
    (arm / "masks").mkdir(parents=True, exist_ok=True)
    tmp = arm / "masks" / f"{uid}.tmp.npz"
    np.savez(tmp, bits=pack(M), shape=np.array(M.shape)); tmp.replace(arm / "masks" / f"{uid}.npz")


def one(args):
    from tree_reconstruct import keep_components
    arm, rec, roundtrip = args
    uid = rec["uid"]; t0 = time.monotonic(); out = dict(rec)
    try:
        L, sp = load_mask(uid)
        if roundtrip:
            raw = from_iso(to_iso(L, sp), L.shape, sp)
        else:
            z = np.load(arm / "raw" / f"{uid}.npz"); raw = unpack(z["bits"], z["shape"])
            assert raw.shape == L.shape, (raw.shape, L.shape)
            zc = np.load(arm / "codes" / f"{uid}.npz")
            gshape = L.shape if rec["data"] == "bank" else tuple(int(x) for x in np.load(WORK / "iso05" / "pts" / f"{uid}.npz")["shape"])
            out["coord_bytes_lzma"] = coord_bytes(zc["q"], int(zc["rs"]), gshape)
            assert len(zc["q"]) == rec["n_coords"] and zc["mu"].shape[1] == rec["c"]
        P = keep_components(raw) if raw.any() else raw
        save(arm, uid, P)
        save(Path(str(arm) + "_raw"), uid, raw)
        out.update(ok=True, dice=round(dice(P, L), 6), dice_prekeep=round(dice(raw, L), 6), n_fg=int(P.sum()),
                   n_fg_raw=int(raw.sum()), n_fg_ref=int(L.sum()), post_sec=round(time.monotonic() - t0, 2))
    except Exception as ex:
        out.update(ok=False, error=repr(ex)[:300])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-dir", type=Path, required=True)
    ap.add_argument("--roundtrip", action="store_true")
    ap.add_argument("--split", default="Val"); ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--uids-file", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    arm = a.arm_dir
    if a.roundtrip:
        uids = read_uids(a.uids_file) if a.uids_file else split_uids(a.split, a.datasets)
        recs = [dict(uid=u, ds=u.split("__")[0], data="roundtrip05", n_scalars=0, bytes=0) for u in uids]
    else:
        recs = {}
        for f in sorted(arm.glob("recon*.jsonl")):
            for l in open(f):
                r = json.loads(l); recs[r["uid"]] = r
        recs = list(recs.values())
    assert_not_test([r["uid"] for r in recs])
    arm.mkdir(parents=True, exist_ok=True); Path(str(arm) + "_raw").mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["uid"] for l in open(arm / "bytes.jsonl") if json.loads(l).get("ok")} if (arm / "bytes.jsonl").is_file() else set()
    todo = [r for r in recs if r["uid"] not in done]
    print(f"{arm}: {len(recs)} Example, to be processed {len(todo)}", flush=True)
    with Pool(a.workers) as pool, open(arm / "bytes.jsonl", "a") as fh, open(Path(str(arm) + "_raw") / "bytes.jsonl", "a") as fr:
        for r in pool.imap_unordered(one, [(arm, r, a.roundtrip) for r in todo]):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            fr.write(json.dumps(dict(r, kc=False)) + "\n"); fr.flush()
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
