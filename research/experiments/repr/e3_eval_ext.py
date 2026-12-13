#!/usr/bin/env python3
"""E3 evaluation of external contrast methods (IF-Net / PoinTr / AdaPoinTr etc., only mask, no branch-level diagnosis). New file, do not modify frozen e3_eval.py.

Iterate sequentially using e3_eval.py: evaluate domain, define metrics and score() (direct import call, same code); the only difference is external methods lack 'new branch' diagnosis
(so score(P, ctx, None, None): branch count error and branch recall not reported (NaN), others (Dice_H, clDice_H, TD_H, BD_H),
precision_H, recall_H, Dice_O, Dice_Onb are identical.
outputs/e3/eval/<split>/rows_<tag>.jsonl, div_<tag>.jsonl, err_<tag>.jsonl.
Interpreter nnunet_v4 (CPU).
"""
import argparse, json, os, sys, time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
import e3_eval as EV                                                                 # # noqa: E402 (set ARBOR_BANK with sys.path)
import numpy as np                                                                   # noqa: E402
from scipy import ndimage as ndi                                                     # noqa: E402


def eval_cid(args):
    split, c, arms, K = args
    try:
        from common import load_mask
        cid, uid, an = c["cid"], c["uid"], c["an"]; t0 = time.monotonic()
        d = np.load(EV.SHARED / f"{uid}.npz"); L = load_mask(d); sp = d["spacing"].astype(np.float64)
        z = np.load(EV.OUT / "cut" / split / "cases" / f"{cid}.npz"); sh = tuple(int(x) for x in z["shape"]); assert sh == L.shape
        O = EV.unpack(z, "O", sh); H = EV.unpack(z, "H", sh)
        Od = ndi.binary_dilation(O, EV.S26, iterations=2); Hd = ndi.binary_dilation(H, EV.S26, iterations=2); V = H & ~Od
        S_L, bid = EV.refcache(uid, L); SV = S_L & V
        ids_all = bid[S_L]; ids_v = bid[SV]
        cnt_all = np.bincount(ids_all, minlength=1); cnt_v = np.bincount(ids_v, minlength=len(cnt_all))
        hid_br = [b for b in range(1, len(cnt_all)) if cnt_all[b] > 0 and cnt_v[b] >= 0.5 * cnt_all[b]]
        Mtrue, sbtrue = EV.true_removed(uid, [int(x) for x in z["cuts"]], an)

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
        for arm in arms:
            for k in range(K):
                mp = EV.OUT / "runs" / split / arm / "masks" / f"{cid}_k{k}.npz"
                if not mp.exists():
                    continue
                r, PH = EV.score(EV.load_mask_npz(mp, sh), ctx, None, None)
                rows.append(dict(base, arm=arm, k=k, **r)); PHs.setdefault(arm, []).append(PH)
        div = {}
        for arm, L_ in PHs.items():
            if len(L_) >= 2:
                ds = [EV.dice(L_[i], L_[j]) for i in range(len(L_)) for j in range(i + 1, len(L_))]; div[arm] = float(np.nanmean(ds))
        return dict(rows=rows, div=dict(cid=cid, an=an, tier=c["tier"], **{f"div_{k}": v for k, v in div.items()}), sec=round(time.monotonic() - t0, 1))
    except Exception as e:                                                           # noqa: BLE001
        import traceback
        return dict(error=f"{type(e).__name__}: {e}", cid=c.get("cid"), tb=traceback.format_exc()[-1500:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="sel_ref"); ap.add_argument("--workers", type=int, default=32); ap.add_argument("--only", default="")
    ap.add_argument("--arms", required=True); ap.add_argument("--K", type=int, default=1); ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    sys.argv = [sys.argv[0]]
    import e3_complete as ECm
    from multiprocessing import Pool
    arms = a.arms.split(",")
    cs = [c for c in ECm.cases(a.split, a.only) if any((EV.OUT / "runs" / a.split / x / "masks" / f"{c['cid']}_k0.npz").exists() for x in arms)]
    o = EV.OUT / "eval" / a.split; o.mkdir(parents=True, exist_ok=True); print("eval", len(cs), "inputs", flush=True)
    with Pool(a.workers) as p, open(o / f"rows_{a.tag}.jsonl", "w") as fr, open(o / f"div_{a.tag}.jsonl", "w") as fd, open(o / f"err_{a.tag}.jsonl", "w") as fe:
        for r in p.imap_unordered(eval_cid, [(a.split, c, arms, a.K) for c in cs], chunksize=1):
            if "error" in r:
                fe.write(json.dumps(r, ensure_ascii=False) + "\n"); print("ERR", r["cid"], r["error"], flush=True); continue
            for x in r["rows"]:
                fr.write(json.dumps(x, ensure_ascii=False) + "\n")
            fd.write(json.dumps(r["div"], ensure_ascii=False) + "\n"); fr.flush(); fd.flush()
    print("done", flush=True)


if __name__ == "__main__":
    main()
