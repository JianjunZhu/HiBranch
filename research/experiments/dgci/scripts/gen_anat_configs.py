#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 7 类 × 4 档 = 28 个分解剖训练 config（§82.42.24.10）。

模板 = configs_mix1152.yml（混训放量 config）。仅改 4 字段：
  latent_dim / num_instances（类例数，link_anat_split.py 实测）/ point_cloud_path（类子目录）/
  experiment_name（anat_{cls}{D}）；其余逐字保留（batch 16、epochs 7、lr 1e-4、hidden 128、
  hyper_hidden_layers 3、max_points 300000、on_surface_points 4000、expand -1、model_type sine）。
头两行注释改写为分训口径。幂等（已存在则覆盖，内容确定性）。
"""
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
CLS_N = {"airway": 900, "pulmonary": 1894, "coronary": 683, "liver": 380,
         "cerebral": 290, "aorta": 279, "mesenteric": 79}
DIMS = (1152, 2304, 2880, 3072)

tpl = (EXP / "configs_mix1152.yml").read_text()
assert "num_instances: 4505" in tpl and "latent_dim: 1152" in tpl

head = ("# DGCI 分解剖训练 config（7 类 × 4 档，§82.42.24.10，2026-10-06 预登记）。\n"
        "# 由 scripts/gen_anat_configs.py 从 configs_mix1152.yml 生成；仅改 latent_dim / "
        "num_instances / point_cloud_path / experiment_name。\n"
        "# 其余字段逐字同混训：batch 16、epochs 7、lr 1e-4、hidden 128、hyper_hidden_layers 3、"
        "max_points 300000、on_surface_points 4000、expand -1、model_type sine。\n"
        "# latent_dim D -> fp32 潜码名义 4 x D 字节（超网络摊销不计入）。\n")

n_written = 0
for cls, n in CLS_N.items():
    for D in DIMS:
        body = tpl
        # 先剥掉模板头注释（前 4 行），换成上面的分训头
        body = "\n".join(body.splitlines()[4:]) + "\n"
        body = body.replace("latent_dim: 1152", "latent_dim: %d" % D)
        body = body.replace("num_instances: 4505", "num_instances: %d" % n)
        body = body.replace(
            "point_cloud_path: data/dgci_mix/train/surface_pts_n_normal",
            "point_cloud_path: data/dgci_mix/train_anat/%s/surface_pts_n_normal" % cls)
        body = body.replace("experiment_name: mix1152", "experiment_name: anat_%s%d" % (cls, D))
        (EXP / ("configs_anat_%s%d.yml" % (cls, D))).write_text(head + body)
        n_written += 1
print("wrote %d configs" % n_written)
assert n_written == 28
