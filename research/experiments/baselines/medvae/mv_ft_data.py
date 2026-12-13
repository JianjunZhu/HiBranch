"""Arm 2 (fine-tuning) data interface: official GenericDataset + this file's img_transform, connect mask to official fine-tuning pipeline.

load_bank_mask_3d_finetune is the counterpart of official medvae.utils.loaders.load_ct_3d_finetune: only "load NIfTI + orientation + CT window normalization"
swap "read bank mask → background −1 / foreground +1 → axis order [y, x, z] (same arm 1)" followed by the next two steps identical to official:
MonaiPad(size=[64, 64, 64], value=−1) → RandSpatialCrop(roi_size=[64, 64, 64]).
The list comes from the CSV written by mv_ft_csv.py (containing only Train/Val); here, a hard test interception is performed for each uid.
"""
import os, sys
from pathlib import Path

import numpy as np
import torch
from monai.transforms import Compose, RandSpatialCrop

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mv_common as C                                              # noqa: E402
from medvae.utils.loaders import MonaiPad                          # noqa: E402

ROI = int(os.environ.get("MV_FT_ROI", "64"))                       # Official 64; environment variables are used only for small batch cases with visible memory / time cost
_T = Compose([MonaiPad(size=[ROI] * 3, value=-1), RandSpatialCrop(roi_size=[ROI] * 3)])


def load_bank_mask_3d_finetune(path: str, dtype: torch.dtype = torch.float32, **kwargs):
    uid = os.path.basename(path)[: -len(".npz")]
    m, _ = C.load_mask(uid)                                         # Contains Test hard interception
    x = torch.from_numpy(np.where(m, np.float32(C.FG), np.float32(C.BG))).permute(1, 2, 0)[None]   # [1, y, x, z]
    out = _T(x)
    return out.as_tensor() if hasattr(out, "as_tensor") else out
