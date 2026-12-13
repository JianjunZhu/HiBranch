#!/usr/bin/env python3
"""§82.42.37 KC reference row: <arm>/masks (main row, no connected components retention) → keep_components (project uniform function) → <arm>_kc/masks with bytes.jsonl.
conda environment baselines. Usage: mv_kc.py --arm medvae_4x_pre [...] [--workers 4]"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "spectral/scripts"))
import mv_common as C                                              # noqa: E402


def one(args):
    src, dst, rec = args
    from tree_reconstruct import keep_components
    uid = rec["uid"]; z = np.load(src / "masks" / f"{uid}.npz"); shape = tuple(int(x) for x in z["shape"])
    raw = np.unpackbits(z["bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)
    P = keep_components(raw) if raw.any() else raw
    L, _ = C.load_mask(uid); C.save_mask(dst, uid, P)
    return dict(rec, dice_prekeep=rec.get("dice"), dice=round(C.dice(P, L), 6), n_fg_raw=int(raw.sum()), n_fg=int(P.sum()), kc=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", nargs="+", required=True); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    with Pool(a.workers) as pool:
        for arm in a.arm:
            src = C.BL / arm; dst = C.BL / f"{arm}_kc"; dst.mkdir(exist_ok=True)
            recs = {r["uid"]: r for r in C.read_jsonl(src / "bytes.jsonl") if r.get("ok")}
            done = {r["uid"] for r in C.read_jsonl(dst / "bytes.jsonl")}
            todo = [(src, dst, r) for u, r in recs.items() if u not in done]
            for r in pool.imap_unordered(one, todo):
                C.append_jsonl(dst / "bytes.jsonl", r)
            print(f"{dst.name}: additional {len(todo)}, total {len(C.read_jsonl(dst / 'bytes.jsonl'))}", flush=True)


if __name__ == "__main__":
    main()
