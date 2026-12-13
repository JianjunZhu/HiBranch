#!/usr/bin/env python3
"""Write the GenericDataset split CSV (image_uuid, split) with Train mapped to train, Val to val and Test excluded.
Usage: mv_ft_csv.py <output.csv> [--n-train N] [--n-val N] (take first N cases from each split list for small batches)"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mv_common as C

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--n-train", type=int, default=0); ap.add_argument("--n-val", type=int, default=0)
a = ap.parse_args()
tr = C.uids_of("train"); va = C.uids_of("val")
tr = tr[:a.n_train] if a.n_train else tr; va = va[:a.n_val] if a.n_val else va
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "w") as fh:
    fh.write("image_uuid,split\n")
    for u in tr:
        fh.write(f"{u},train\n")
    for u in va:
        fh.write(f"{u},val\n")
print(f"{a.out}: train {len(tr)}, val {len(va)}")
