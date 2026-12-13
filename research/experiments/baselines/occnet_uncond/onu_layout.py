#!/usr/bin/env python3
"""§82.42.86 OccNet 无条件生成：在运行机上摆官方数据集布局（相当于官方 install.sh），并写 7 个解剖的配置。

  <work>/data/<解剖>/<uid>/points.npz   → 符号链接到 <work>/../onet_build/4_points/<uid>.npz（§82.42.39 B8 已备好的官方 sample_mesh.py 输出）
  <work>/data/<解剖>/{train,val,test}.lst  ← 本机 onu_lists.py 生成的名单（原样复制）
  <repo>/configs/arbor_uncond/<名字>.yaml：inherit_from 官方 configs/unconditional/onet_chairs.yaml（4 个官方无条件配置
      只在 classes / out_dir 上不同），只改 data.path、data.classes、data.voxels_file = null、training.out_dir。
用法：python onu_layout.py --lists <名单目录> --work <工作目录> --repo <官方仓库工作副本> [--name-prefix ""]
"""
import argparse, json, os
from pathlib import Path

AN_ORDER = ["airway", "cerebral", "pulmonary", "coronary", "liver", "aorta", "mesenteric"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--lists", type=Path, required=True); ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True); ap.add_argument("--name-prefix", default=""); a = ap.parse_args()
    a.work, a.repo = a.work.resolve(), a.repo.resolve()
    build = a.work.parent / "onet_build" / "4_points"; data = a.work / "data"; cdir = a.repo / "configs" / "arbor_uncond"; cdir.mkdir(parents=True, exist_ok=True)
    groups = json.loads((a.lists / "manifest.json").read_text())["anat"]
    for an in AN_ORDER:
        if an not in groups:
            continue
        d = data / an; d.mkdir(parents=True, exist_ok=True)
        lst = {s: [l for l in (a.lists / an / f"{s}.lst").read_text().split("\n") if l] for s in ("train", "val", "test")}
        assert set(lst["val"]) <= set(lst["train"]) and lst["test"] == lst["val"]
        for u in lst["train"]:
            src = build / f"{u}.npz"; assert src.is_file(), src
            (d / u).mkdir(exist_ok=True)
            if not (d / u / "points.npz").exists():
                os.symlink(src, d / u / "points.npz")
        for s, ids in lst.items():
            (d / f"{s}.lst").write_text("\n".join(ids))
        name = f"{a.name_prefix}{an}"
        (cdir / f"{name}.yaml").write_text(
            f"inherit_from: {a.repo}/configs/unconditional/onet_chairs.yaml\n"
            f"data:\n  path: {data}\n  classes: ['{an}']\n  voxels_file: null\n"
            f"training:\n  out_dir: {a.work / 'exp' / name}\n")
        print(an, len(lst["train"]), "->", cdir / f"{name}.yaml")


if __name__ == "__main__":
    main()
