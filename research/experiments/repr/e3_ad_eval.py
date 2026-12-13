#!/usr/bin/env python3
"""Evaluation definition always uses the e3_eval.score original function (e3_eval.py freeze, no modification);
This script only does: read new arm mask (runs/<split>/<arm>/masks/<cid>_k0.npz), build evaluation context following e3_eval.eval_cid format, call score(P, ctx, None, None)
(Autoencoder branch-free decomposition: (number of branches / branch recall not counted). Output outputs/e3/eval/<split>/rows_ad.jsonl (contains only new arms).
  eval    --split S [--arms deepsdf,dgci] [--workers N]
  merge --split S rows_adall.jsonl = current main table rows (sel_ref: rows_main_tf; val: rows_main) of none/direct/nn/ours_tf/oracle(+ours) + rows_ad; div similarly
  boot --split S pairing difference (input resampled 1,000 times, seed 0, three tiers each resampled and equally weighted): ours_tf − new_arm, nn − new_arm; Dice_O average protocol over all inputs
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["ARBOR_BANK"] = "data/e3_bank"
ROOT = Path(__file__).resolve().parents[2]
for _p in ("experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/repr"):
    sys.path.insert(0, str(ROOT / _p))
import numpy as np                                                                   # noqa: E402
from scipy import ndimage as ndi                                                     # noqa: E402
import e3_eval as E                                                                  # noqa: E402

OUT = ROOT / "outputs/e3"
TIERS = ["t10", "t25", "t50"]
MAIN_ROWS = {"sel_ref": "rows_main_tf", "val": "rows_main"}
MAIN_DIV = {"sel_ref": "div_main_tf", "val": "div_main"}


def eval_cid(args):
    split, c, arms = args
    try:
        from common import load_mask
        cid, uid, an = c["cid"], c["uid"], c["an"]; t0 = time.monotonic()
        d = np.load(E.SHARED / f"{uid}.npz"); L = load_mask(d); sp = d["spacing"].astype(np.float64)
        z = np.load(OUT / "cut" / split / "cases" / f"{cid}.npz"); sh = tuple(int(x) for x in z["shape"]); assert sh == L.shape
        O = E.unpack(z, "O", sh); H = E.unpack(z, "H", sh)
        Od = ndi.binary_dilation(O, E.S26, iterations=2); Hd = ndi.binary_dilation(H, E.S26, iterations=2); V = H & ~Od
        S_L, bid = E.refcache(uid, L); SV = S_L & V
        ids_all = bid[S_L]; ids_v = bid[SV]
        cnt_all = np.bincount(ids_all, minlength=1); cnt_v = np.bincount(ids_v, minlength=len(cnt_all))
        hid_br = [b for b in range(1, len(cnt_all)) if cnt_all[b] > 0 and cnt_v[b] >= 0.5 * cnt_all[b]]
        Mtrue, sbtrue = E.true_removed(uid, [int(x) for x in z["cuts"]], an)

        def box(PH):
            m = V | PH
            if not m.any():
                return tuple(slice(0, 1) for _ in sh)
            idx = np.argwhere(m); lo = np.maximum(idx.min(0) - 10, 0); hi = np.minimum(idx.max(0) + 11, sh)
            return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        ctx = dict(V=V, Od=Od, Hd=Hd, O=O, SV=SV, S_L=S_L, bid=bid, hid_br=hid_br, box=box, sp=sp, Mtrue=Mtrue, sbtrue=sbtrue)
        base = dict(cid=cid, uid=uid, an=an, tier=c["tier"], vox_V=int(V.sum()), vox_H=int(H.sum()), skel_V=int(SV.sum()), n_hid_br=len(hid_br),
                    n_stub_fail=int((z["stubs"] < 0).sum()), n_cut=int(len(z["cuts"])))
        rows = []
        for arm in arms:
            mp = OUT / "runs" / split / arm / "masks" / f"{cid}_k0.npz"
            if not mp.exists():
                continue
            r, _ = E.score(E.load_mask_npz(mp, sh), ctx, None, None)
            r["n_true_branch"] = len(Mtrue)
            rows.append(dict(base, arm=arm, k=0, **r))
        return dict(rows=rows, sec=round(time.monotonic() - t0, 1))
    except Exception as e:                                                           # noqa: BLE001
        import traceback
        return dict(error=f"{type(e).__name__}: {e}", cid=c.get("cid"), tb=traceback.format_exc()[-1500:])


def cmd_eval(a):
    from multiprocessing import Pool
    sys.path.insert(0, str(ROOT / "experiments/repr")); import e3_ad_common as A
    cs = A.cases(a.split, a.only); o = OUT / "eval" / a.split; o.mkdir(parents=True, exist_ok=True); tag = a.tag
    with Pool(a.workers) as p, open(o / f"rows_{tag}.jsonl", "w") as fr, open(o / f"err_{tag}.jsonl", "w") as fe:
        for r in p.imap_unordered(eval_cid, [(a.split, c, a.arms.split(",")) for c in cs], chunksize=1):
            if "error" in r:
                fe.write(json.dumps(r, ensure_ascii=False) + "\n"); print("ERR", r["cid"], r["error"], flush=True); continue
            for x in r["rows"]:
                fr.write(json.dumps(x, ensure_ascii=False) + "\n")
            fr.flush()
    print("done", flush=True)


def subset(split):
    n = {"sel_ref": 105, "val": 210, "test": 210}[split]
    return set((OUT / "runs" / split / "dgci_order.txt").read_text().splitlines()[:n])


def cmd_merge(a):
    """rows_adall = current_main_table_rows + deepsdf (all inputs; excluding dgci); rows_adsub = all arms in pre-registered DGCI subset (including dgci). div similarly replicated."""
    o = OUT / "eval" / a.split; keep = {"none", "direct", "nn", "ours_tf", "oracle"} | ({"ours"} if a.split == "sel_ref" else set())
    main = ROOT / "outputs/repfix/e3/eval/test" if a.split == "test" else o
    sub = subset(a.split); base = [l for l in open(main / f"{MAIN_ROWS.get(a.split, 'rows_main')}.jsonl") if json.loads(l)["arm"] in keep]
    new = list(open(o / f"rows_{a.tag}.jsonl"))
    with open(o / f"rows_{a.tag}all.jsonl", "w") as fh:
        fh.writelines(base + [l for l in new if json.loads(l)["arm"] != "dgci"])
    with open(o / f"rows_{a.tag}sub.jsonl", "w") as fh:
        fh.writelines([l for l in base + new if json.loads(l)["cid"] in sub])
    for t in ("all", "sub"):
        with open(main / f"{MAIN_DIV.get(a.split, 'div_main')}.jsonl") as src, open(o / f"div_{a.tag}{t}.jsonl", "w") as dst:
            dst.writelines(line for line in src if t == "all" or json.loads(line)["cid"] in sub)
    print("merged", a.split)


def cmd_boot(a):
    from collections import defaultdict
    o = OUT / "eval" / a.split; R = [json.loads(l) for l in open(o / f"rows_{a.tag}.jsonl")]
    per = defaultdict(lambda: defaultdict(list)); meta = {}
    for r in R:
        per[r["arm"]][r["cid"]].append(r); meta[r["cid"]] = r["tier"]
    arms = ["none", "direct", "nn", "ours_tf", "oracle"] + a.arms.split(",")
    cids = sorted(set.intersection(*[set(per[x]) for x in arms]))
    nm = lambda v: float(np.nanmean(np.asarray([np.nan if x is None else x for x in v], float)))
    avg = {x: {c: {k: nm([q.get(k) for q in per[x][c]]) for k in ("clDice_H", "TD_H", "Dice_H", "Dice_O", "BD_H", "precision_H", "recall_H")} for c in cids} for x in arms}
    rng = np.random.default_rng(0); res = dict(n_input=len(cids), pairs={})
    for me, other in [("ours_tf", x) for x in a.arms.split(",")] + [("nn", x) for x in a.arms.split(",")]:
        bm = {}
        for k in ("clDice_H", "TD_H", "Dice_H"):
            d = {t: np.array([avg[me][c][k] - avg[other][c][k] for c in cids if meta[c] == t]) for t in TIERS}
            bs = [np.mean([np.nanmean(d[t][rng.integers(0, len(d[t]), len(d[t]))]) for t in TIERS if len(d[t])]) for _ in range(1000)]
            bm[k] = dict(diff=float(np.mean([np.nanmean(d[t]) for t in TIERS if len(d[t])])), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        d = np.array([avg[me][c]["Dice_O"] - avg[other][c]["Dice_O"] for c in cids]); bs = [np.nanmean(d[rng.integers(0, len(d), len(d))]) for _ in range(1000)]
        bm["Dice_O_all"] = dict(diff=float(np.nanmean(d)), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        res["pairs"][f"{me}-{other}"] = bm
    res["dice_O_all"] = {x: float(np.nanmean([avg[x][c]["Dice_O"] for c in cids])) for x in arms}
    (o / f"boot_{a.tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False)); print(json.dumps(res, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eval", "merge", "boot"]); ap.add_argument("--split", default="sel_ref", choices=["sel_ref", "val"])
    ap.add_argument("--arms", default="deepsdf,dgci"); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", default="")
    ap.add_argument("--tag", default="ad")
    a = ap.parse_args(); sys.argv = [sys.argv[0]]
    dict(eval=cmd_eval, merge=cmd_merge, boot=cmd_boot)[a.cmd](a)


if __name__ == "__main__":
    main()
