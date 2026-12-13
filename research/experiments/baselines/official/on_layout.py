#!/usr/bin/env python3
"""B8 OccNet official arm: arrange the output of official scripts/sample_mesh.py into the official dataset layout (equivalent to the step in official install.sh).

  /data/mixed/<uid>/points.npz, pointcloud.npz (symbolic link to output of sample_mesh.py)
  <data>/mixed/{train,val,test}.lst: train = training list; val = official validation split for training loop (taken from Train, not this project's Val);
                                    test = this project's Val (only used for final encoding/decoding; official training loop does not read it).
No blank lines at the end of the list (official Shapes3dDataset by '\n' split, newlines will become an unreadable empty model).
"""
import argparse, os
from pathlib import Path

from off_common import WORK, read_uids


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); a = ap.parse_args()
    L = WORK / "lists" / a.tag; build = WORK / "onet_build"; cat = WORK / "onet_data" / a.tag / "mixed"
    for split, name in (("train", "onet_train"), ("val", "onet_val"), ("test", "val")):
        ids = read_uids(L / f"{name}.txt"); ok = []
        for u in ids:
            d = cat / u; d.mkdir(parents=True, exist_ok=True)
            for sub, fn in (("4_points", "points.npz"), ("4_pointcloud", "pointcloud.npz")):
                src = build / sub / f"{u}.npz"
                if not src.is_file():
                    break
                if not (d / fn).exists():
                    os.symlink(src, d / fn)
            else:
                ok.append(u)
        (cat / f"{split}.lst").write_text("\n".join(ok))
        print(split, len(ids), "available", len(ok))


if __name__ == "__main__":
    main()
