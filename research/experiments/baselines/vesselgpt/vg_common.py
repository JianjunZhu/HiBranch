#!/usr/bin/env python3
"""§82.42.87 VesselGPT Shared: Path, GPU Binding, Official VQ-VAE Args (item-by-item as in train-stage1.ipynb), Checkpoint Loading and Saving State.

Official code third_party/vesselgpt @ aa379e9 unchanged; scripts in this directory merely convert official notebook cells into command-line scripts,
Fix two issues in the notebook that cause it to fail to run (only fix to enable execution, without modifying the method):
  (1) notebook writes `from Etapa1....`, the package name in the bank is `Stage1` (functions.py already uses Stage1) → use Stage1 to import;
  (2) train-stage1.ipynb calls `IntraDataset(folder, mode=...)`, function signatures of funciones.IntraDataset are
      (file_list, root_dir, mode, p, val) → pass "filename list + root directory" with new signature; mode takes notebook's "post_order"
      (= do not convert; directly read the saved pre-order array; "pre_order" branch will print the length for each case and deserialize in reverse post-order, which does not match the saved format).
"""
import os, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
VG = ROOT / "third_party/vesselgpt"
OUT = ROOT / "outputs/gen6/ext/vesselgpt"
VOCAB, EOS, PAD = 258, 256, 257          # train-gpt2.ipynb: 256 = EOS, 257 = PAD
K = 39                                   # Node properties: xyz 3 + section B-spline control points 3 × 8 + node vector 12
TOK_PER_NODE = 16                        # face_quan_num


def pin_gpu():
    """Set CUDA_VISIBLE_DEVICES first, then import torch; must explicitly use --gpu N (to avoid default GPU 0)."""
    assert "torch" not in sys.modules
    gpu = None
    for i, a in enumerate(sys.argv):
        if a.startswith("--gpu="):
            gpu = a.split("=", 1)[1]
        if a == "--gpu" and i + 1 < len(sys.argv):
            gpu = sys.argv[i + 1]
    if gpu is None:
        raise SystemExit("A GPU must be specified using --gpu N")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if str(VG) not in sys.path:
        sys.path.insert(0, str(VG))
    return gpu


def add_vg_path():
    if str(VG) not in sys.path:
        sys.path.insert(0, str(VG))


class Args:
    """Args (network/quantization/training fields identical between stage 1; stage 2 placeholder fields model-agnostic, omitted)."""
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
