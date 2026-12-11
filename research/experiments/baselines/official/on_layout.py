#!/usr/bin/env python3
"""B8 OccNet 官方臂：把官方 scripts/sample_mesh.py 的输出摆成官方数据集布局（相当于官方 install.sh 的那一步）。

  <data>/mixed/<uid>/points.npz、pointcloud.npz（符号链接到 sample_mesh.py 的输出）
  <data>/mixed/{train,val,test}.lst：train = 训练名单；val = 官方训练循环用的验证划分（取自 Train，不是本项目的 Val）；
                                    test = 本项目的 Val（只给收尾的编码 / 解码用，官方训练循环不读它）。
名单行尾不留空行（官方 Shapes3dDataset 按 '\n' 切分，空行会变成一个读不到的空模型）。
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
        print(split, len(ids), "可用", len(ok))


if __name__ == "__main__":
    main()
