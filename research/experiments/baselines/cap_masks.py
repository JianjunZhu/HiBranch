#!/usr/bin/env python3
"""§82.42.2 B5: Explicit centerline + radius model (uncompressed representation + evaluate.py cap arm, zero-learning capsule), export unified format mask.

Per case (default Val all 704 cases, do not read Test):
  load_rep(uid, "os2s2")
  → evaluate.decode_rep(graph_rep.decode_graph(alpha = 1, K = 2, synth_junc = True), merge_junc_groups, zero_bits)
  → anchors C, R = 2r at capsule edge E
  → probe_datasets.rasterise_capsules(C, R / 2, E, shape, sp) (capsule radius r; protocol matching evaluate.py cap arm row by row)
  → tree_reconstruct.keep_components(KC, connected_components_identical_to_this_method_and_per_case_INR)
output (uniform format, readable by eval_masks.py):
  <out>/masks/<uid>.npz   np.savez: bits = np.packbits(reconstruction.ravel()), shape = np.array(shape)
  <out>/bytes.jsonl       each line: uid, ds, n_scalars = 14 × n_branch, bytes = 4 × n_scalars, ok, note diagnostic quantities:
    n_scalars: 12 Bernstein centerline scalars per branch + 2 log-radius polynomial terms (float32); per-case assertion that representation is 14 per branch;
    bytes: fp32 nominal storage (no bitstream). root pose 12 float64, topology (parent branch, fork group, extra edges for cycles) excluded, extra_bits retained as original value;
    ok: reconstruction completed, and mask read-back matches memory reconstruction bit-by-bit (no bitstream, no decoding comparison);
    dice_prekeep / dice: KC front / back / reference mask Dice (0–1, for diagnosis only; official metric calculated by eval_masks.py).
Full CPU. Must run in nnunet_v4 environment (evaluate.py imports torch at module level).
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/mixed"))
sys.path.insert(0, str(ROOT / "experiments/data_prep"))
sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
from common import BANK, load_mask, load_rep, uids                        # noqa: E402
from evaluate import decode_rep                                            # noqa: E402  cap arm's same function (K = 2)
import probe_datasets as PD                                                # noqa: E402
from tree_reconstruct import keep_components                               # noqa: E402

REP = "os2s2"                    # Characterization version of current method (codec_os2s2); seven anatomy types all have deg = 3, rdeg = 1
SCALARS_PER_BRANCH = 14          # 3 × (3 + 1) + (1 + 1)
OUT_DIR = None


def dice(P, L):
    s = int(P.sum()) + int(L.sum())
    return 2.0 * int(np.logical_and(P, L).sum()) / s if s else 1.0


def save_mask(d, u, P):
    tmp = d / f"{u}.npz.tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape))
    tmp.replace(d / f"{u}.npz")


def one(uid):
    t0 = time.monotonic(); out = dict(uid=uid, ds=uid.split("__")[0], rep=REP)
    try:
        d = np.load(BANK / f"{uid}.npz"); sp = d["spacing"].astype(np.float64); L = load_mask(d); shape = L.shape
        r = load_rep(uid, REP)
        nb = int(r["n_branch"]); spb = int(r["curve"].shape[1] + r["rprof"].shape[1])
        assert r["curve"].shape[0] == nb and r["rprof"].shape[0] == nb, (r["curve"].shape, r["rprof"].shape, nb)
        assert spb == SCALARS_PER_BRANCH and 3 * (r["deg"] + 1) + (r["rdeg"] + 1) == spb, (r["deg"], r["rdeg"], spb)
        C, R, E = decode_rep(r, r["curve"], r["rprof"])                       # evaluate.py cap arm: K = 2
        P_raw = PD.rasterise_capsules(C, R / 2.0, E, shape, sp)               # capsule radius r = R / 2
        P = keep_components(P_raw) if P_raw.any() else P_raw
        save_mask(OUT_DIR / "masks", uid, P)
        z = np.load(OUT_DIR / "masks" / f"{uid}.npz")
        back = np.unpackbits(z["bits"])[: P.size].reshape(tuple(int(x) for x in z["shape"])).astype(bool)
        n_scalars = SCALARS_PER_BRANCH * nb
        out.update(n_scalars=n_scalars, bytes=4 * n_scalars, ok=bool(np.array_equal(back, P)),
                   n_branch=nb, deg=int(r["deg"]), rdeg=int(r["rdeg"]), anatomy=str(r["anatomy"]),
                   extra_bits=float(r["extra_bits"]), n_components_rep=int(r["n_components"]),
                   n_anchor=int(len(C)), n_edge=int(len(E)), shape=list(shape),
                   vox_ref=int(L.sum()), vox_raw=int(P_raw.sum()), vox=int(P.sum()), kc_removed=int(P_raw.sum() - P.sum()),
                   dice_prekeep=round(dice(P_raw, L), 6), dice=round(dice(P, L), 6))
    except Exception as ex:
        out.update(ok=False, error=repr(ex)[:300])
    out["sec"] = round(time.monotonic() - t0, 1)
    return out


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/baselines/b5_explicit")
    ap.add_argument("--uids", default="val704", help="val704 (Val all) or comma-separated uid")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    OUT_DIR = a.out; (OUT_DIR / "masks").mkdir(parents=True, exist_ok=True)
    todo = [u for _, u in uids("Val")] if a.uids == "val704" else [u for u in a.uids.split(",") if u]
    f = OUT_DIR / "bytes.jsonl"
    done = {r["uid"] for r in map(json.loads, open(f)) if r.get("ok")} if f.exists() else set()
    todo = [u for u in todo if u not in done]
    print(f"{OUT_DIR}: pending {len(todo)} cases (completed {len(done)})", flush=True)
    with Pool(a.workers) as pool, open(f, "a") as fh:
        for r in pool.imap_unordered(one, todo):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n"); fh.flush()
            print(json.dumps({k: r.get(k) for k in ("uid", "n_branch", "bytes", "ok", "dice_prekeep", "dice", "kc_removed", "sec", "error")},
                             ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
