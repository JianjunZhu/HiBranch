#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按 7 类解剖把 Train 4505 例软链成类子目录（§82.42.24.10 分解剖重训的数据组织）。

- ANATOMY 映射逐字照抄 experiments/mixed/build_bank.py:28（uid->类的权威定义）。
- 不动原数据：data/dgci_mix/train/{surface_pts_n_normal,free_space_pts} 原地保留，
  仅在其旁建 train_anat/{cls}/ 软链树；dataset.PointCloudMultitrain 零修改。
- 幂等：已存在的软链跳过；free_space_pts 缺配对的 uid 报错退出（不静默）。
- 最后打印各类例数，须与 §82.42.24.10 预登记表一致，否则非零退出。
"""
import sys
from pathlib import Path

ANATOMY = {"CrossAir": "airway", "ATM22": "airway",
           "COSTA": "cerebral", "TopBrain-CT-A": "cerebral", "TopBrain-MR-A": "cerebral",
           "Lung3D-A": "pulmonary", "Lung3D-V": "pulmonary", "AirRC-A": "pulmonary", "AirRC-V": "pulmonary",
           "HiPaS-A": "pulmonary", "HiPaS-V": "pulmonary", "PARSE2022": "pulmonary",
           "ImageCAS": "coronary",
           "HVM-PV": "liver", "HVM-HV": "liver", "HVA-CT-PV": "liver", "HVA-CT-HV": "liver",
           "TS-Aorta": "aorta", "AVT": "aorta",
           "ColonVessels-A": "mesenteric", "ColonVessels-V": "mesenteric"}

EXPECT = {"airway": 900, "pulmonary": 1894, "coronary": 683, "liver": 380,
          "cerebral": 290, "aorta": 279, "mesenteric": 79}
EXPECT_TOTAL = 4505

SRC = (Path(__file__).resolve().parents[3] / "data/dgci_mix/train")
DST = (Path(__file__).resolve().parents[3] / "data/dgci_mix/train_anat")
KINDS = ("surface_pts_n_normal", "free_space_pts")

counts = {c: 0 for c in EXPECT}
unmapped = []
for mat in sorted((SRC / KINDS[0]).glob("*.mat")):
    uid = mat.stem
    cls = ANATOMY.get(uid.split("__")[0])
    if cls is None:
        unmapped.append(uid)
        continue
    counts[cls] += 1
    for kind in KINDS:
        d = DST / cls / kind
        d.mkdir(parents=True, exist_ok=True)
        tgt = d / (uid + ".mat")
        if tgt.exists():
            continue
        src = SRC / kind / (uid + ".mat")
        if not src.exists():
            print("MISSING PAIR: %s has no %s" % (uid, kind))
            sys.exit(1)
        tgt.symlink_to(src)

total = sum(counts.values())
print("class counts:", counts, "total", total)
if unmapped:
    print("UNMAPPED uids (%d): %s" % (len(unmapped), unmapped[:10]))
    sys.exit(1)
ok = counts == EXPECT and total == EXPECT_TOTAL
print("MATCH PRE-REGISTERED TABLE" if ok else "MISMATCH vs pre-registered %s/%d" % (EXPECT, EXPECT_TOTAL))
sys.exit(0 if ok else 1)
