#!/usr/bin/env python3
"""§82.42.37 臂 2 正式微调的入口包装：只在官方 medvae_finetune.main() 之前给本进程设显存上限（共卡保护），其余原样。
环境变量 MV_FT_MEM_GB = 上限（GB，torch 分配器口径）。hydra 参数原样透传。"""
import os, sys

import torch

cap = float(os.environ.get("MV_FT_MEM_GB", "40"))
free, total = torch.cuda.mem_get_info(0)
torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2 ** 30 / total), 0)
print(f"[mv_ft_launch] 卡 {os.environ.get('CUDA_VISIBLE_DEVICES')} 空闲 {free / 2 ** 30:.1f} GB，进程显存上限 {cap:.0f} GB", flush=True)
from medvae.medvae_finetune import main                              # noqa: E402

sys.argv[0] = "medvae_finetune"
main()
