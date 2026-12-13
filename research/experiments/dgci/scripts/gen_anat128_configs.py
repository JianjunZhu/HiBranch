#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate 7 anatomy training configs for the formal arm with 128-dimensional latent code as per DGCI paper setting §82.42.39, clause 4.

template = existing configs_anat_{cls}1152.yml; modify latent_dim (1152 → 128) and experiment_name (anat_{cls}128),
Add a comment line at the file header; leave the rest unchanged. Do not overwrite if already exists (exit with error if content differs).
"""
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
CLS = ("airway", "pulmonary", "coronary", "liver", "cerebral", "aorta", "mesenteric")
HEAD = "# Study configuration with latent_dim 128. Only latent_dim and experiment_name differ from the 1152 variant.\n"

for c in CLS:
    src = (EXP / f"configs_anat_{c}1152.yml").read_text()
    assert src.count("latent_dim: 1152") == 1 and src.count(f"experiment_name: anat_{c}1152") == 1
    body = HEAD + src.replace("latent_dim: 1152", "latent_dim: 128").replace(f"experiment_name: anat_{c}1152", f"experiment_name: anat_{c}128")
    dst = EXP / f"configs_anat_{c}128.yml"
    if dst.exists():
        assert dst.read_text() == body, f"{dst.name} Existing and content differs"
        continue
    dst.write_text(body)
    print("wrote", dst.name)
