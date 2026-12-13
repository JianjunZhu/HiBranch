#!/usr/bin/env python3
"""Evaluation of E3 subtree completion (pre-registration EXPERIMENT_LOG E3; definition inherited from experiments/mixed/metrics_full.py with ATM'22 ported atm_metrics.py, restricting regions to missing areas / observed areas).

Notation (original case cropping box, voxel): L = ground truth mask of the complete preprocessed truth in the bank; O = incomplete input (post-preprocessed by e3_cut); H = deleted voxels (V_H); P = predicted mask of a specific arm.
  O⁺ = O @ 26 times adjacent expansion 2 times; H⁺ = H @ 26 times adjacent expansion 2 times.
  Missing region assessment domain: V = H \\ O⁺ (remove a 2 voxel shell adjacent to observed parts to avoid observational tube wall thickness errors being included in the missing region); P_H = P \\ O⁺.
  Dice_H = 2|P_H ∧ V| / (|P_H| + |V|); precision_H = |P_H ∧ V| / |P_H|; recall_H = |P_H ∧ V| / |V|.
  clDice_H: S_L = Lee_skeleton(L, cached), S_V = S_L ∧ V; S_P = Lee_skeleton(P, \\ O⁺); tprec = |S_P ∧ V| / |S_P|, tsens = |S_V ∧ P| / |S_V|,
            clDice = 2·tprec·tsens / (tprec + tsens) (P's skeleton within the outer boundary of V ∪ P_H + 10 voxels).
  TD_H = |K ∧ S_V| / |S_V|, K = keep_components(P) (metrics_full main_protocol).
  BD_H: S_L branch parsing according to ATM rules (skeleton_parsing + tree_parsing); branches where ≥ 50% of skeleton voxels fall within V are designated as "missing branches";
        BD_H = proportion of branched skeletons covered by K ≥ 80% in missing branches.
  Branch counts: the target consists of the removed descendants of the cut branch in the original os2s2 tree. n_pred counts added branches from nn / ours / oracle / nopin render records, or zero without completion.
        Branch count error = (n_pred − n_true) / n_true (also report absolute value); Branch recall = shortest distance from midpoint (r12n curve t = 0.5) of missing ground truth branches to the new branch anchor of the arm
        The proportion of cases where ≤ max(2·s_b, 2 voxels).
  Observation region: Dice_O = Dice(P \\ H⁺, O \\ H⁺); compare with "direct reconstruction" (missing input encoded and decoded normally, e3_encode's (c) mask).
  Diversity: mean Dice score among K completed P_H outputs.
  Dice_Onb = Dice(P ∧ O⁺ \\ H⁺, O \\ H⁺)  // supplemental read: Dice_O includes branches previously added elsewhere as observed region false positives,
            Penalize precision_H repeatedly; Dice_Onb only examines the neighborhood of the observed part, measuring whether the observed part itself is corrupted. Primary metric and passed line still use pre-aligned Dice_O.
arm: none (P = O), direct, ours / oracle / nopin (k = 0..3), nn (k = 0).
outputs/e3/eval/<split>/rows_*.jsonl (one line per cid × arm × k), div_*.jsonl. Interpreter: baselines or nnunet_v4 (using only numpy / scipy / skimage).
"""
import argparse, json, os, sys, time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["ARBOR_BANK"] = str(Path(__file__).resolve().parents[2] / 'data' / 'e3_bank')
ROOT = Path(__file__).resolve().parents[2]
for _p in ("experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/repr"):
    sys.path.insert(0, str(ROOT / _p))
import numpy as np                                                                   # noqa: E402
from scipy import ndimage as ndi                                                     # noqa: E402

OUT = ROOT / "outputs/e3"
SHARED = Path(__file__).resolve().parents[2] / 'data' / 'mixed_bank_v1'
S26 = np.ones((3, 3, 3), bool)
ARMS_K = {"ours": 4, "oracle": 4, "nopin": 2, "nn": 1}                    # nopin K = 2 (pre-registration §82.42.135)


def unpack(z, key, shape):
    return np.unpackbits(z[key])[: int(np.prod(shape))].reshape(shape).astype(bool)


def load_mask_npz(p, shape):
    z = np.load(p); sh = tuple(int(x) for x in z["shape"]); assert sh == tuple(shape), (p, sh, shape)
    return np.unpackbits(z["bits"])[: int(np.prod(sh))].reshape(sh).astype(bool)


def refcache(uid, L):
    from skimage.morphology import skeletonize
    from atm_metrics import skeleton_parsing, tree_parsing
    p = OUT / "eval" / "refcache" / f"{uid}.npz"
    if p.exists():
        z = np.load(p); S = unpack(z, "skel", L.shape); ids = np.zeros(L.shape, np.uint32); ids[S] = z["ids_on"]
        return S, ids
    S = skeletonize(L, method="lee").astype(bool); parse, cd, _ = skeleton_parsing(S.astype(np.uint8)); pars = tree_parsing(parse, L.astype(np.uint8), cd)
    ids_on = pars[S].astype(np.uint32); p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, skel=np.packbits(S.ravel()), ids_on=ids_on); os.replace(tmp, p)
    ids = np.zeros(L.shape, np.uint32); ids[S] = ids_on
    return S, ids


def true_removed(uid, cuts, an):
    import e3_cut as EC
    rep, _ = EC.shared_rep(uid); D, par, sb = EC.r12_curve(rep, an); rem = EC.descendants(par, cuts)
    M = (D[:, 0] + 3 * D[:, 1] + 3 * D[:, 2] + D[:, 3]) / 8.0
    return M[rem], sb[rem]


def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return 100.0 * 2 * int((a & b).sum()) / s if s else float("nan")


def score(P, ctx, newC=None, n_new=None):
    from skimage.morphology import skeletonize
    from tree_reconstruct import keep_components
    V, Od, Hd, O, SV, S_L, bid, hid_br, box, sp, Mtrue, sbtrue = (ctx[k] for k in ("V", "Od", "Hd", "O", "SV", "S_L", "bid", "hid_br", "box", "sp", "Mtrue", "sbtrue"))
    PH = P & ~Od; r = {}
    inter = int((PH & V).sum()); r["Dice_H"] = dice(PH, V); r["precision_H"] = 100.0 * inter / max(int(PH.sum()), 1) if PH.any() else float("nan")
    r["recall_H"] = 100.0 * inter / max(int(V.sum()), 1)
    bx = box(PH)
    SP = np.zeros_like(P)
    if P[bx].any():
        SP[bx] = skeletonize(P[bx], method="lee").astype(bool)
    SP &= ~Od
    tprec = float((SP & V).sum() / max(SP.sum(), 1)) if SP.any() else 0.0; tsens = float((SV & P).sum() / max(SV.sum(), 1))
    r["clDice_H"] = 100.0 * (2 * tprec * tsens / (tprec + tsens) if tprec + tsens > 0 else 0.0); r["tprec_H"] = 100 * tprec; r["tsens_H"] = 100 * tsens
    K = keep_components(P) if P.any() else P
    r["TD_H"] = 100.0 * float((K & SV).sum()) / max(int(SV.sum()), 1)
    if len(hid_br):
        cov = np.array([float((K & (bid == b)).sum()) / max(int((bid == b).sum()), 1) for b in hid_br]); r["BD_H"] = 100.0 * float((cov >= 0.8).mean())
    else:
        r["BD_H"] = float("nan")
    r["Dice_O"] = dice(P & ~Hd, O & ~Hd); r["vox_PH"] = int(PH.sum())
    r["Dice_Onb"] = dice(P & Od & ~Hd, O & ~Hd)                                      # Supplemental read (after pre-registration, added after viewing small batch): compare only within the observed neighborhood O⁺, to assess whether the observed part itself has been corrupted
    nt = len(Mtrue); r["n_true_branch"] = nt
    if n_new is not None:
        r["n_pred_branch"] = int(n_new); r["branch_count_err"] = (n_new - nt) / nt if nt else float("nan")
        if newC is not None and len(newC) and nt:
            from scipy.spatial import cKDTree
            d, _ = cKDTree(newC).query(Mtrue); r["branch_recall"] = 100.0 * float((d <= np.maximum(2 * sbtrue, 2 * float(np.mean(sp)))).mean())
        else:
            r["branch_recall"] = 0.0
    return r, PH


def eval_cid(args):
    split, c, arms = args
    try:
        from common import load_mask
        cid, uid, an = c["cid"], c["uid"], c["an"]; t0 = time.monotonic()
        d = np.load(SHARED / f"{uid}.npz"); L = load_mask(d); sp = d["spacing"].astype(np.float64)
        z = np.load(OUT / "cut" / split / "cases" / f"{cid}.npz"); sh = tuple(int(x) for x in z["shape"]); assert sh == L.shape
        O = unpack(z, "O", sh); H = unpack(z, "H", sh)
        Od = ndi.binary_dilation(O, S26, iterations=2); Hd = ndi.binary_dilation(H, S26, iterations=2); V = H & ~Od
        S_L, bid = refcache(uid, L); SV = S_L & V
        ids_all = bid[S_L]; ids_v = bid[SV]
        cnt_all = np.bincount(ids_all, minlength=1); cnt_v = np.bincount(ids_v, minlength=len(cnt_all))
        hid_br = [b for b in range(1, len(cnt_all)) if cnt_all[b] > 0 and cnt_v[b] >= 0.5 * cnt_all[b]]
        Mtrue, sbtrue = true_removed(uid, [int(x) for x in z["cuts"]], an)

        def box(PH):
            m = V | PH
            if not m.any():
                return tuple(slice(0, 1) for _ in sh)
            idx = np.argwhere(m); lo = np.maximum(idx.min(0) - 10, 0); hi = np.minimum(idx.max(0) + 11, sh)
            return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        ctx = dict(V=V, Od=Od, Hd=Hd, O=O, SV=SV, S_L=S_L, bid=bid, hid_br=hid_br, box=box, sp=sp, Mtrue=Mtrue, sbtrue=sbtrue)
        base = dict(cid=cid, uid=uid, an=an, tier=c["tier"], vox_V=int(V.sum()), vox_H=int(H.sum()), skel_V=int(SV.sum()), n_hid_br=len(hid_br),
                    n_stub_fail=int((z["stubs"] < 0).sum()), n_cut=int(len(z["cuts"])))
        rows = []; PHs = {}
        r, _ = score(O, ctx, None, 0); rows.append(dict(base, arm="none", k=0, **r))
        dp = OUT / "enc" / split / "sbneck_R12s_B4_c_nq" / "masks" / f"{cid}.npz"
        if dp.exists():
            r, _ = score(load_mask_npz(dp, sh), ctx, None, None); rows.append(dict(base, arm="direct", k=0, **r))
        for arm in arms:
            for k in range(ARMS_K.get(arm, ARMS_K.get(arm.split("_")[0], 4))):
                mp = OUT / "runs" / split / arm / "masks" / f"{cid}_k{k}.npz"
                if not mp.exists():
                    continue
                dg = np.load(OUT / "runs" / split / arm / "diag" / f"{cid}_k{k}.npz")
                r, PH = score(load_mask_npz(mp, sh), ctx, dg["C_new"].astype(np.float64), int(len(dg["new_stream"])))
                rows.append(dict(base, arm=arm, k=k, **r)); PHs.setdefault(arm, []).append(PH)
        div = {}
        for arm, L_ in PHs.items():
            if len(L_) >= 2:
                ds = [dice(L_[i], L_[j]) for i in range(len(L_)) for j in range(i + 1, len(L_))]; div[arm] = float(np.nanmean(ds))
        return dict(rows=rows, div=dict(cid=cid, an=an, tier=c["tier"], **{f"div_{k}": v for k, v in div.items()}), sec=round(time.monotonic() - t0, 1))
    except Exception as e:                                                           # noqa: BLE001
        import traceback
        return dict(error=f"{type(e).__name__}: {e}", cid=c.get("cid"), tb=traceback.format_exc()[-1500:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="sel_ref"); ap.add_argument("--workers", type=int, default=32); ap.add_argument("--only", default="")
    ap.add_argument("--arms", default="ours,oracle,nopin,nn"); ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    sys.argv = [sys.argv[0]]
    import e3_complete as ECm
    from multiprocessing import Pool
    cs = ECm.cases(a.split, a.only); o = OUT / "eval" / a.split; o.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as p, open(o / f"rows_{a.tag}.jsonl", "w") as fr, open(o / f"div_{a.tag}.jsonl", "w") as fd, open(o / f"err_{a.tag}.jsonl", "w") as fe:
        for r in p.imap_unordered(eval_cid, [(a.split, c, a.arms.split(",")) for c in cs], chunksize=1):
            if "error" in r:
                fe.write(json.dumps(r, ensure_ascii=False) + "\n"); print("ERR", r["cid"], r["error"], flush=True); continue
            for x in r["rows"]:
                fr.write(json.dumps(x, ensure_ascii=False) + "\n")
            fd.write(json.dumps(r["div"], ensure_ascii=False) + "\n"); fr.flush(); fd.flush()
    print("done", flush=True)


if __name__ == "__main__":
    main()
