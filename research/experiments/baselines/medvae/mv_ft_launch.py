#!/usr/bin/env python3
"""§82.42.37 arm 2 official fine-tuned entry packaging: set memory limit for this process only before official medvae_finetune.main() (card protection), otherwise keep as is.
Environment variable MV_FT_MEM_GB = upper limit (GB, torch allocator protocol). hydra parameters are passed through unchanged."""
import os, sys

import torch

cap = float(os.environ.get("MV_FT_MEM_GB", "40"))
free, total = torch.cuda.mem_get_info(0)
torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2 ** 30 / total), 0)
print(f"[mv_ft_launch] card {os.environ.get('CUDA_VISIBLE_DEVICES')} free {free / 2 ** 30:.1f} GB, process VRAM limit {cap:.0f} GB", flush=True)
from medvae.medvae_finetune import main                              # noqa: E402

sys.argv[0] = "medvae_finetune"
main()
