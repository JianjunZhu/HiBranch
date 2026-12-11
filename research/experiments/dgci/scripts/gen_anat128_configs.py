#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 DGCI 论文设定 128 维潜码正式臂的 7 个分解剖训练 config（§82.42.39 第 4 条）。

模板 = 现有 configs_anat_{cls}1152.yml；只改 latent_dim（1152 → 128）与 experiment_name（anat_{cls}128），
并在文件头加一行说明；其余逐字不变。已存在则不覆盖（内容不同就报错退出）。
"""
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
CLS = ("airway", "pulmonary", "coronary", "liver", "cerebral", "aorta", "mesenteric")
HEAD = "# §82.42.39 第 4 条（2026-10-10）：论文设定 latent_dim 128 的正式臂；由 scripts/gen_anat128_configs.py 从同类 1152 档 config 生成，只改 latent_dim 与 experiment_name。\n"

for c in CLS:
    src = (EXP / f"configs_anat_{c}1152.yml").read_text()
    assert src.count("latent_dim: 1152") == 1 and src.count(f"experiment_name: anat_{c}1152") == 1
    body = HEAD + src.replace("latent_dim: 1152", "latent_dim: 128").replace(f"experiment_name: anat_{c}1152", f"experiment_name: anat_{c}128")
    dst = EXP / f"configs_anat_{c}128.yml"
    if dst.exists():
        assert dst.read_text() == body, f"{dst.name} 已存在且内容不同"
        continue
    dst.write_text(body)
    print("wrote", dst.name)
