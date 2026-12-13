#!/usr/bin/env python3
"""Shared component of E3 compared to IF-Net (Chibane et al., CVPR 2020; official code third_party/ifnet, commit 81c3068). New file, no modification to official code.

Official agreement (item-by-item correspondence, source see EXPERIMENT_LOG E3-IF-Net pre-registration section):
  Normalization: shape center → origin, longest edge → 1, i.e., coordinates fall in [−0.5, 0.5]³ (convert_to_scaled_off.py).
    Adaptation: all arms in this project operate within the original case cropping box; normalized box = cropping box (voxel center i·sp, box = [−sp/2, (n − 1/2)·sp]), center = box center, scale = longest physical edge of the box.
  - Input: 128³ grid points linspace(-0.5, 0.5, 128)³ (implicit_waterproofing.create_grid_points_from_bounds, meshgrid indexing='ij'),
    Set the nearest grid point to 1 for each input point (voxelized_pointcloud_sampling.py). Adapt: input points = centers of all foreground voxels in the missing mask (officially sample 300 / 3000 points from the complete grid surface).
  - Network: models.local_model.ShapeNetPoints (official point cloud completion settings, N = 128, 6 feature grids, 4-layer fully connected decoder, d = 0.0722).
  - grid_coords = 2·p, and x / z are swapped (boundary_sampling.py / generation.py).
  - F.grid_sample: official environment pytorch 1.1.0 (if-net_env.yml), at that time grid_sample's semantics were align_corners=True; in the new version, the default value has been changed to False,
    Here explicitly restore 1.1.0 semantics (environment compatible, not modify method).
  - Threshold set to 0.5 (generation.py: Generator(net, 0.5, ...); logit threshold = log(0.5) − log(0.5) = 0).
"""
import functools, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
IFNET = ROOT / "third_party/ifnet"
DATA = (Path(__file__).resolve().parents[3] / "data/e3_ifnet")                     # training input mesh against target sampling (large file, not in git)
OUT = ROOT / "outputs/e3/ifnet"
RES = 128
SIGMAS = (0.15, 0.01)                                    # Supplementary material of the paper: ShapeNet 3000 point completion using σ = 0.01 / 0.15
DIST = (0.5, 0.5)
N_BOUNDARY = 100_000                                     # Each σ pre-samples 100,000 points (boundary_sampling.py sample_num)
N_SUB = 50_000                                           # During training, each shape subsamples 50,000 points (train.py num_sample_points)


def norm_frame(shape, sp):
    """Clipping box → (center mm, scale mm). voxel i's center is at i·sp."""
    shape = np.asarray(shape, np.float64); sp = np.asarray(sp, np.float64)
    center = (shape - 1.0) * sp / 2.0
    scale = float((shape * sp).max())
    return center, scale


def vox_to_norm(ijk, sp, center, scale):
    return (np.asarray(ijk, np.float64) * sp - center) / scale


def norm_to_vox(p, sp, center, scale):
    return (np.asarray(p, np.float64) * scale + center) / sp


def input_grid(mask, sp, center, scale, res=RES):
    """Missing mask → 128³ input occupancy (= official voxelized_pointcloud_sampling applied to the point cloud of "all foreground voxel centers").
    Recent grid points: grid point g_i = −0.5 + i/(res − 1), recent = rint((p + 0.5)·(res − 1)); points outside the box are clamped to the boundary (clipping box ⊂ normalized box, actually does not occur)."""
    vox = np.argwhere(mask)
    p = vox_to_norm(vox, sp, center, scale)
    g = np.clip(np.rint((p + 0.5) * (res - 1)).astype(np.int64), 0, res - 1)
    occ = np.zeros((res, res, res), np.uint8)
    occ[g[:, 0], g[:, 1], g[:, 2]] = 1
    return occ


def grid_coords(p):
    """grid_coords = 2·p, x/z swap. p: (..., 3) normalized coordinates (axis order = mask array's a0, a1, a2)."""
    g = 2.0 * np.asarray(p, np.float32).copy()
    g[..., [0, 2]] = g[..., [2, 0]]
    return g


def load_net(device="cuda"):
    """Official ShapeNetPoints; grid_sample restore PyTorch 1.1.0 semantics (align_corners=True)."""
    import torch
    import torch.nn.functional as F
    if not getattr(F.grid_sample, "_ifn_patched", False):
        orig = F.grid_sample
        f = functools.partial(orig, align_corners=True); f._ifn_patched = True
        F.grid_sample = f
    if str(IFNET) not in sys.path:
        sys.path.insert(0, str(IFNET))
    import models.local_model as LM                                                 # official code, unmodified
    # Conv3d(padding_mode='border'): PyTorch 1.1.0's _ConvNd only recognizes 'circular'; all others are treated as zero padding (F.conv3d(padding=...));
    # New version directly raises ValueError for 'border'. Map 'border' to 'zeros' during construction to replicate 1.1.0 actual behavior (environment compatibility).
    orig_init = torch.nn.Conv3d.__init__

    def init(self, *a, **k):
        if k.get("padding_mode") == "border":
            k["padding_mode"] = "zeros"
        orig_init(self, *a, **k)
    torch.nn.Conv3d.__init__ = init
    try:
        net = LM.ShapeNetPoints().to(device)
    finally:
        torch.nn.Conv3d.__init__ = orig_init
    return net


def sha256(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
