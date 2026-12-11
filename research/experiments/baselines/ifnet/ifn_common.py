#!/usr/bin/env python3
"""E3 对比方法 IF-Net（Chibane et al., CVPR 2020；官方代码 third_party/ifnet，commit 81c3068）的共用部分。新文件，不改官方代码。

官方约定（逐条对应，出处见 EXPERIMENT_LOG E3-IF-Net 预登记节）：
  - 归一化：形状中心 → 原点，最长边 → 1，即坐标落在 [−0.5, 0.5]³（convert_to_scaled_off.py）。
    适配：本项目所有臂都在原例裁剪框里工作，归一化框 = 裁剪框（体素中心 i·sp，框 = [−sp/2, (n − 1/2)·sp]），中心 = 框中心，尺度 = 框的最长物理边。
  - 输入：128³ 网格点 linspace(−0.5, 0.5, 128)³（implicit_waterproofing.create_grid_points_from_bounds，meshgrid indexing='ij'），
    每个输入点的最近网格点置 1（voxelized_pointcloud_sampling.py）。适配：输入点 = 残缺掩膜的全部前景体素中心（官方从完整网格表面采 300 / 3000 点）。
  - 网络：models.local_model.ShapeNetPoints（官方点云补全设置，N = 128、6 个特征网格、4 层全连接解码器、d = 0.0722）。
  - grid_coords = 2·p，且 x / z 互换（boundary_sampling.py / generation.py）。
  - F.grid_sample：官方环境 pytorch 1.1.0（if-net_env.yml），当时 grid_sample 的语义即 align_corners=True；新版默认值改成了 False，
    这里显式恢复 1.1.0 的语义（环境兼容，不是改方法）。
  - 判占据阈值 0.5（generation.py：Generator(net, 0.5, …)；logit 阈 = log(0.5) − log(0.5) = 0）。
"""
import functools, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
IFNET = ROOT / "third_party/ifnet"
DATA = (Path(__file__).resolve().parents[3] / "data/e3_ifnet")                     # 训练对的输入网格与目标采样（大文件，不入 git）
OUT = ROOT / "outputs/e3/ifnet"
RES = 128
SIGMAS = (0.15, 0.01)                                    # 论文补充材料：ShapeNet 3000 点补全用 σ = 0.01 / 0.15
DIST = (0.5, 0.5)
N_BOUNDARY = 100_000                                     # 每个 σ 预采 100,000 点（boundary_sampling.py sample_num）
N_SUB = 50_000                                           # 训练时每个形状子采样 50,000 点（train.py num_sample_points）


def norm_frame(shape, sp):
    """裁剪框 → (中心 mm, 尺度 mm)。体素 i 的中心在 i·sp。"""
    shape = np.asarray(shape, np.float64); sp = np.asarray(sp, np.float64)
    center = (shape - 1.0) * sp / 2.0
    scale = float((shape * sp).max())
    return center, scale


def vox_to_norm(ijk, sp, center, scale):
    return (np.asarray(ijk, np.float64) * sp - center) / scale


def norm_to_vox(p, sp, center, scale):
    return (np.asarray(p, np.float64) * scale + center) / sp


def input_grid(mask, sp, center, scale, res=RES):
    """残缺掩膜 → 128³ 输入占据（= 官方 voxelized_pointcloud_sampling 对「全部前景体素中心」这一点云做的事）。
    最近网格点：网格点 g_i = −0.5 + i/(res − 1)，最近 = rint((p + 0.5)·(res − 1))；落在框外的点夹到边界（裁剪框 ⊂ 归一化框，实际不发生）。"""
    vox = np.argwhere(mask)
    p = vox_to_norm(vox, sp, center, scale)
    g = np.clip(np.rint((p + 0.5) * (res - 1)).astype(np.int64), 0, res - 1)
    occ = np.zeros((res, res, res), np.uint8)
    occ[g[:, 0], g[:, 1], g[:, 2]] = 1
    return occ


def grid_coords(p):
    """官方：grid_coords = 2·p，x / z 互换。p: (..., 3) 归一化坐标（轴次 = 掩膜数组的 a0, a1, a2）。"""
    g = 2.0 * np.asarray(p, np.float32).copy()
    g[..., [0, 2]] = g[..., [2, 0]]
    return g


def load_net(device="cuda"):
    """官方 ShapeNetPoints；grid_sample 恢复 pytorch 1.1.0 语义（align_corners=True）。"""
    import torch
    import torch.nn.functional as F
    if not getattr(F.grid_sample, "_ifn_patched", False):
        orig = F.grid_sample
        f = functools.partial(orig, align_corners=True); f._ifn_patched = True
        F.grid_sample = f
    if str(IFNET) not in sys.path:
        sys.path.insert(0, str(IFNET))
    import models.local_model as LM                                                 # 官方代码，未改
    # Conv3d(padding_mode='border')：pytorch 1.1.0 的 _ConvNd 只认 'circular'，其余一律按零填充（F.conv3d(padding=…)）；
    # 新版对 'border' 直接报 ValueError。构造时把 'border' 映射成 'zeros'，复现 1.1.0 的实际行为（环境兼容）。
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
