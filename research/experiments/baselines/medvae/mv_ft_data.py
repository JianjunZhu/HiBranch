"""§82.42.37 臂 2（微调）的数据接口：官方 GenericDataset + 本文件的 img_transform，把库掩膜接到官方微调流程。

load_bank_mask_3d_finetune 是官方 medvae.utils.loaders.load_ct_3d_finetune 的对应物：只把「读 NIfTI + 朝向 + CT 窗归一化」
换成「读库掩膜 → 背景 −1 / 前景 +1 → 轴序 [y, x, z]（同臂 1）」，其后两步与官方逐项相同：
MonaiPad(size=[64, 64, 64], value=−1) → RandSpatialCrop(roi_size=[64, 64, 64])。
名单来自 mv_ft_csv.py 写的 CSV（只含 Train / Val）；此处对每个 uid 再做一次 Test 硬拦截。
"""
import os, sys
from pathlib import Path

import numpy as np
import torch
from monai.transforms import Compose, RandSpatialCrop

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mv_common as C                                              # noqa: E402
from medvae.utils.loaders import MonaiPad                          # noqa: E402

ROI = int(os.environ.get("MV_FT_ROI", "64"))                       # 官方 64；环境变量只用于小批量时量显存 / 耗时
_T = Compose([MonaiPad(size=[ROI] * 3, value=-1), RandSpatialCrop(roi_size=[ROI] * 3)])


def load_bank_mask_3d_finetune(path: str, dtype: torch.dtype = torch.float32, **kwargs):
    uid = os.path.basename(path)[: -len(".npz")]
    m, _ = C.load_mask(uid)                                         # 内含 Test 硬拦截
    x = torch.from_numpy(np.where(m, np.float32(C.FG), np.float32(C.BG))).permute(1, 2, 0)[None]   # [1, y, x, z]
    out = _T(x)
    return out.as_tensor() if hasattr(out, "as_tensor") else out
