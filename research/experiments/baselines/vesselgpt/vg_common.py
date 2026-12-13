#!/usr/bin/env python3
"""§82.42.87 VesselGPT 共用：路径、GPU 绑定、官方 VQ-VAE 的 Args（逐项照 train-stage1.ipynb）、可续训状态读写。

官方代码 third_party/vesselgpt @ aa379e9 一字不改；本目录的脚本只是把官方 notebook 的单元搬成命令行脚本，
并修 notebook 里跑不起来的两处（只修到能跑，不改方法）：
  (1) notebook 写 `from Etapa1....`，仓库里的包名是 `Stage1`（funciones.py 已用 Stage1）→ 用 Stage1 导入；
  (2) train-stage1.ipynb 以 `IntraDataset(folder, mode=...)` 调用，funciones.IntraDataset 的签名是
      (file_list, root_dir, mode, p, val) → 按新签名传「文件名清单 + 根目录」；mode 取 notebook 的 "post_order"
      （= 不做转换，直接读存好的先序数组；"pre_order" 分支会 print 每例长度并按后序反序列化，与存盘格式不符）。
"""
import os, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
VG = ROOT / "third_party/vesselgpt"
OUT = ROOT / "outputs/gen6/ext/vesselgpt"
VOCAB, EOS, PAD = 258, 256, 257          # train-gpt2.ipynb：256 = EOS，257 = PAD
K = 39                                   # 每节点属性：xyz 3 + 截面 B 样条控制点 3 × 8 + 节点向量 12
TOK_PER_NODE = 16                        # face_quan_num


def pin_gpu():
    """先设 CUDA_VISIBLE_DEVICES 再 import torch；必须显式 --gpu N（不落到缺省 GPU 0）。"""
    assert "torch" not in sys.modules
    gpu = None
    for i, a in enumerate(sys.argv):
        if a.startswith("--gpu="):
            gpu = a.split("=", 1)[1]
        if a == "--gpu" and i + 1 < len(sys.argv):
            gpu = sys.argv[i + 1]
    if gpu is None:
        raise SystemExit("必须用 --gpu N 指定一张卡")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if str(VG) not in sys.path:
        sys.path.insert(0, str(VG))
    return gpu


def add_vg_path():
    if str(VG) not in sys.path:
        sys.path.insert(0, str(VG))


class Args:
    """train-stage1.ipynb 单元 2 的 Args（网络 / 量化 / 训练字段逐项相同；stage 2 的占位字段与模型无关，略去）。"""
    def __init__(self):
        self.quant_loss_weight = 1.
        self.in_dim = 39
        self.hidden_size = 1024
        self.num_hidden_layers = 6
        self.num_attention_heads = 8
        self.intermediate_size = 1536
        self.window_size = 1
        self.quant_factor = 0
        self.face_quan_num = 16
        self.neg = 0.2
        self.INaffine = False
        self.n_embed = 256
        self.zquant_dim = 64
        self.batch_size = 1
        self.base_lr = 0.0001
        self.step_size = 200
        self.gamma = 0.9


def rng_state():
    import numpy as np, torch
    return dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng_state(s):
    import numpy as np, torch
    random.setstate(s["py"]); np.random.set_state(s["np"]); torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def atomic_save(obj, path):
    import torch
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp); tmp.replace(path)
