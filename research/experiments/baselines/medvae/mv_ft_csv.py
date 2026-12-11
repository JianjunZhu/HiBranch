#!/usr/bin/env python3
"""写官方 GenericDataset 用的划分 CSV（列 image_uuid, split；只含 Train → train、Val → val；Test 不写入）。
用法：mv_ft_csv.py <输出.csv> [--n-train N] [--n-val N]（小批量时取各划分名单的前 N 例）"""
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
print(f"{a.out}：train {len(tr)}，val {len(va)}")
