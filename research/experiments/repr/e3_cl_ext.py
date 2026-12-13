#!/usr/bin/env python3
"""Compute missing-region centerline precision, recall and F1 for IF-Net and other baselines using the same protocol as ours_tf, nn and oracle.
Method: import e3_cl_all; only replace arm table and output directory; sequentially call its one() (defined = e3_vt.cl_metrics, 2 mm; empty prediction F1 = 0, recall = 0, precision = NaN, identical across arms);
Then merge existing e3_cl_all rows (nn / ours / ours_tf / oracle / none / direct) with new arm rows into outputs/e3/cl_ext/<tag>/<split>/rows.jsonl,
generate table using e3_cl_all.cmd_summary (three-tier equal weighting, per-anatomy, F1 bootstrap interval) and e3_cl_all.cmd_diff (paired difference, input resampled 1000 times, three-tier equal weighting) original functions.
  python experiments/repr/e3_cl_ext.py --split sel_ref|val --arms ifnet --tag ifnet --pairs ifnet-ours_tf,ifnet-nn
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "experiments/repr"))
import e3_cl_all as CA                                                               # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True, choices=["sel_ref", "val"]); ap.add_argument("--arms", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--pairs", required=True); ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args(); new = [(x, 1) for x in a.arms.split(",")]; orig = list(CA.ARMS[a.split])
    # 1) New arm input calculation (one() also computes none / direct, discarded during merging, using existing e3_cl_all)
    CA.ARMS[a.split] = new; CA.DST = CA.OUT / "cl_ext" / a.tag / "new"
    CA.cmd_run(argparse.Namespace(split=a.split, only="", workers=a.workers))
    newrows = [json.loads(l) for l in open(CA.DST / a.split / "rows.jsonl") if l.strip()]
    newrows = [r for r in newrows if "error" in r or r["arm"] in {x for x, _ in new}]
    old = [json.loads(l) for l in open(CA.OUT / "cl_all" / a.split / "rows.jsonl") if l.strip()]
    o = CA.OUT / "cl_ext" / a.tag / a.split; o.mkdir(parents=True, exist_ok=True)
    with open(o / "rows.jsonl", "w") as fh:
        for r in old + newrows:
            fh.write(json.dumps(r) + "\n")
    # 2) Summary and pairing difference (e3_cl_all original function)
    CA.ARMS[a.split] = orig + new; CA.DST = CA.OUT / "cl_ext" / a.tag
    CA.cmd_summary(argparse.Namespace(split=a.split)); CA.cmd_diff(argparse.Namespace(split=a.split, pairs=a.pairs))


if __name__ == "__main__":
    main()
