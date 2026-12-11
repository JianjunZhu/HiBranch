#!/usr/bin/env python3
"""E3 次读数「穿插比」的参照：原例完整树与残缺输入树的穿插（g5_eval_l2.crossing：中段锚点 t ∈ [0.15, 0.85]，非相邻分支锚点距离 < 0.5·(r_i + r_j)
的卷入分支比例），解码口径同渲染链（g4_common.build_rr，本例量化位姿 + 真实补边，R12s_B4 码库 token）。穿插比 = 臂的平均 / 原例完整树的平均。
→ outputs/e3/eval/<split>/crossref.jsonl。解释器 nnunet_v4（CPU）。"""
import argparse, json, os, sys
from pathlib import Path

os.environ["ARBOR_BANK"] = str(Path(__file__).resolve().parents[2] / 'data' / 'e3_bank')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
import numpy as np                                                                   # noqa: E402


def job(args):
    split, c = args
    try:
        import g4_common as G4
        import g5_eval_l2 as L2
        import e3_cut as EC
        from common import load_rep
        import torch
        K = float(torch.load(G4.SHAPE0, map_location="cpu", weights_only=False)["K"]); out = dict(cid=c["cid"])
        for nm, b, rep in (("orig", np.load(EC.BANK_B4[split] / f"{c['uid']}.npz"), EC.shared_rep(c["uid"])[0]),
                           ("obs", np.load(ROOT / "outputs/e3/bank" / split / f"{c['cid']}.npz"), load_rep(c["cid"], "os2s2"))):
            par = b["par"].astype(np.int64); tok = G4.gen_to_stream_tok(b["tok"].astype(np.float64), b["order"].astype(np.int64)); z, sb, _ = G4.split_tok(tok, par)
            rr = G4.build_rr(par, z, sb, c["an"], rep, True); C, R, own, t = G4.anchors(rr, K); cr = L2.crossing(par, C, own, t, R / K)
            out[f"crossing_{nm}"] = float(cr[0])
        return out
    except Exception as e:                                                           # noqa: BLE001
        return dict(cid=c.get("cid"), error=f"{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="sel_ref"); ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args(); sys.argv = [sys.argv[0]]
    import e3_complete as ECm
    from multiprocessing import Pool
    cs = [c for c in ECm.cases(a.split) if (ROOT / "outputs/e3/bank" / a.split / f"{c['cid']}.npz").exists()]
    o = ROOT / "outputs/e3/eval" / a.split; o.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as p, open(o / "crossref.jsonl", "w") as fh:
        for r in p.imap_unordered(job, [(a.split, c) for c in cs], chunksize=4):
            fh.write(json.dumps(r) + "\n")
    print("done", len(cs))


if __name__ == "__main__":
    main()
