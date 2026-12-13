#!/usr/bin/env python3
"""§82.41 Unified Assessment: Reconstruction mask for any arm → six metrics + decoupled topology metric, same protocol across all arms.

Directory convention for one arm (--arm-dir):
  masks/<uid>.npz   bits = np.packbits(mask.ravel()), shape = mask.shape. Match the preprocessed bank mask shape and C order
  bytes.jsonl       each line {uid, bytes, ok, ...}: real bitstream / file bytes, ok = decoding verification passed
output metrics.jsonl, one per line:
  Six (matching project main protocol bit by bit: reference = mask from bank after preprocessing and Lee skeleton, metrics_full.score_full);
  Decoupled topological metrics: TD_k / BD_k / clDice_k (refer to kimimaro TEASAR skeleton, independent of Lee skeleton used in encoder);
  β0 / β1 / β2 and their differences from the reference (β0: number of foreground 26-connected components; β2: number of closed cavities (background 6-connected, not touching boundary); β1 = β0 + β2 − χ).
Parse kimimaro skeleton and its branches from --cache (without specifying bank directory). Must be run in conda environment baselines (kimimaro, cc3d).

§82.42.39 Item 1 (2026-10-10): --no-inner-kc = "no inner-kc domain connectivity processing" protocol. Default (omitting this switch) behavior is unchanged output per key.
  Switch: calculate TD / BD / precision / recall / TD_k / BD_k directly on the original predictions, without first applying keep_components,
  Each line carries inner_kc = false; Dice / clDice / clDice_k / β originally use raw predictions, unchanged. Within the same pass, compute KC for original protocol (evaluation) first
  Write another line to --innerkc-out (default <arm>/metrics_innerkc.jsonl, each line with inner_kc = true), for reference.
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/mixed")); sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
from common import BANK, load_mask                                         # noqa: E402
from metrics_full import reference_full, score_full                        # noqa: E402
from atm_metrics import skeleton_parsing, tree_parsing                     # noqa: E402

K6 = ("DSC", "clDice", "TD", "BD", "precision", "recall")
TEASAR = dict(scale=1.5, const=1.0, pdrf_scale=100000, pdrf_exponent=4)     # physical unit mm; fixed before runtime (§82.41)
CACHE = None
NO_INNER_KC = False                                                         # --no-inner-kc; default False = original protocol
KCDEP = ("TD", "BD", "precision", "recall")                                 # in score_full, keep_components is applied to the predictions before the four terms are calculated


def lee_skeleton(uid, mk):
    """Reference Lee skeleton: read cached data from existing bank (project protocol); if not available, recalculate, do not write to bank."""
    p = BANK / f"{uid}.refskel.npz"
    if p.is_file():
        return np.unpackbits(np.load(p)["bits"])[: mk.size].reshape(mk.shape).astype(bool)
    from skimage.morphology import skeletonize
    return skeletonize(mk, method="lee").astype(bool)


def kimi_reference(uid, mk, sp):
    """kimimaro (TEASAR) skeleton voxelization + ATM branch parsing (same as metrics_full.reference_full), cached to CACHE."""
    f = CACHE / f"{uid}.kimi.npz"
    if f.is_file():
        z = np.load(f); sk = np.unpackbits(z["bits"])[: mk.size].reshape(mk.shape).astype(bool); ids_on = z["ids"]
    else:
        import kimimaro
        skels = kimimaro.skeletonize(mk.astype(np.uint8), teasar_params=TEASAR, anisotropy=tuple(float(x) for x in sp),
                                     dust_threshold=0, fix_branching=True, fix_borders=True, progress=False, parallel=1)
        sk = np.zeros(mk.shape, bool)
        for s in skels.values():
            v = np.round(s.vertices / np.asarray(sp)).astype(np.int64)
            for a, b in s.edges:                                          # Complete edge ends with voxel straight line to ensure 26-connectivity
                p, q = v[a], v[b]; n = int(np.abs(q - p).max()) + 1
                for t in np.linspace(0.0, 1.0, n):
                    x = np.round(p + t * (q - p)).astype(np.int64)
                    if np.all(x >= 0) and np.all(x < mk.shape):
                        sk[tuple(x)] = True
        sk &= mk
        parse, cd, _ = skeleton_parsing(sk.astype(np.uint8))
        pars = tree_parsing(parse, mk.astype(np.uint8), cd)
        ids_on = (pars.ravel()[np.flatnonzero(sk)]).astype(np.uint32)
        tmp = CACHE / f"{uid}.kimi.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, bits=np.packbits(sk.ravel()), ids=ids_on); tmp.replace(f)
    idx = np.flatnonzero(sk); counts = np.bincount(ids_on, minlength=1)[1:]
    return dict(label=mk, skeleton=sk, skel_idx=idx, ids_on=ids_on, counts=counts, keep=counts > 0)


def betti(m):
    import cc3d
    from skimage.measure import euler_number
    m = np.asarray(m, bool)
    if not m.any():
        return 0, 0, 0
    b0 = int(cc3d.connected_components(m.astype(np.uint8), connectivity=26).max())
    bg = np.pad(~m, 1, constant_values=True)
    lab = cc3d.connected_components(bg.astype(np.uint8), connectivity=6)
    outer = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    b2 = int(len(set(np.unique(lab).tolist()) - set(outer.tolist()) - {0}))
    chi = int(euler_number(m, connectivity=3))
    return b0, b0 + b2 - chi, b2


def one(args):
    uid, arm_dir = args
    t0 = time.monotonic(); out = dict(uid=uid, ds=uid.split("__")[0])
    try:
        d = np.load(BANK / f"{uid}.npz"); sp = d["spacing"].astype(np.float64); L = load_mask(d)
        z = np.load(arm_dir / "masks" / f"{uid}.npz")
        P = np.unpackbits(z["bits"])[: L.size].reshape(L.shape).astype(bool)
        assert tuple(z["shape"]) == L.shape, (tuple(z["shape"]), L.shape)
        s = score_full(P, reference_full(uid, L, lee_skeleton(uid, L), BANK), with_raw=NO_INNER_KC)
        out.update({k: s[k] for k in K6})
        rk = kimi_reference(uid, L, sp); sk = score_full(P, rk, with_raw=NO_INNER_KC)
        out.update(TD_k=sk["TD"], BD_k=sk["BD"], clDice_k=sk["clDice"], n_branch_k=sk["n_branch_ref"])
        if NO_INNER_KC:                                                       # primary key changed to value without internal KC; original protocol value placed in _innerkc, assigned by main in a separate line
            out["_innerkc"] = dict({k: s[k] for k in KCDEP}, TD_k=sk["TD"], BD_k=sk["BD"])
            out.update({k: s[k + "_raw"] for k in KCDEP}, TD_k=sk["TD_raw"], BD_k=sk["BD_raw"], inner_kc=False)
        bp, br = betti(P), betti(L)
        out.update(b0=bp[0], b1=bp[1], b2=bp[2], b0_ref=br[0], b1_ref=br[1], b2_ref=br[2],
                   db0=abs(bp[0] - br[0]), db1=abs(bp[1] - br[1]))
    except Exception as ex:
        out["error"] = repr(ex)[:300]
    out["sec"] = round(time.monotonic() - t0, 1)
    return out


def main():
    global CACHE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-dir", type=Path, required=True)
    ap.add_argument("--uids-file", type=Path, default=None, help="Default: masks/ below all")
    ap.add_argument("--cache", type=Path, default=ROOT / "outputs/baselines/refcache")
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-inner-kc", action="store_true", help="No connected component processing throughout: TD / BD / precision / recall / TD_k / BD_k on original predictions (§82.42.39)")
    ap.add_argument("--innerkc-out", type=Path, default=None, help="When --no-inner-kc is specified, write the original protocol’s same row here (default <arm>/metrics_innerkc.jsonl)")
    a = ap.parse_args()
    global NO_INNER_KC
    NO_INNER_KC = bool(a.no_inner_kc)
    CACHE = a.cache; CACHE.mkdir(parents=True, exist_ok=True)
    out = a.out or (a.arm_dir / "metrics.jsonl")
    uids = sorted(p.stem for p in (a.arm_dir / "masks").glob("*.npz"))
    if a.uids_file:
        want = {l.strip() for l in open(a.uids_file) if l.strip()}; uids = [u for u in uids if u in want]
    done = {json.loads(l)["uid"] for l in open(out) if "error" not in json.loads(l)} if out.exists() else set()
    todo = [u for u in uids if u not in done]
    print(f"{a.arm_dir}: {len(uids)} cases, pending {len(todo)}", flush=True)
    alt = (a.innerkc_out or (a.arm_dir / "metrics_innerkc.jsonl")) if NO_INNER_KC else None
    have = {json.loads(l)["uid"] for l in open(alt) if "error" not in json.loads(l)} if (alt and alt.exists()) else set()
    with Pool(a.workers) as pool, open(out, "a") as fh:
        for r in pool.imap_unordered(one, [(u, a.arm_dir) for u in todo]):
            ik = r.pop("_innerkc", None)
            if ik is not None and r["uid"] not in have:                       # Original protocol's same row (existing ones not duplicated)
                with open(alt, "a") as fa:
                    fa.write(json.dumps(dict(r, **ik, inner_kc=True)) + "\n")
            fh.write(json.dumps(r) + "\n"); fh.flush()


if __name__ == "__main__":
    main()
