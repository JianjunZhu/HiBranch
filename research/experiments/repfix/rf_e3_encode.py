#!/usr/bin/env python3
"""rf_e3_encode：experiments/repr/e3_encode.py 的修正表示版（EXPERIMENT_LOG §82.42.197，方案 §3）。原文件在顶部写死 ARBOR_BANK 与 AR、无法从外部替换，
故逐字复刻，只改这两行：ARBOR_BANK → data/e3_bank_fix（rep_os2s2 = 修正排序旁路，主 npz 链回原私有库）；AR → outputs/repfix/e3/enc/<split>
（E3_ENC_ROOT 可改到小批量目录）。其余旗标逐字相同。GPU：--gpu <物理卡>（本脚本按它设 CUDA_VISIBLE_DEVICES），命令行同时显式设 CUDA_VISIBLE_DEVICES。
以下为原文件说明：
E3：残缺例的表面层编码（= 重建的「照常编码」），只把病例名单换成私有库里的残缺例。新文件，不改任何冻结文件。

调用链与 Val 重建运行完全相同（outputs/mixed/surf_bfinal/run_val_k24/config.txt 的旗标、experiments/mixed/surf_enc/r12_encode.py 入口），区别只有：
  ARBOR_BANK = data/e3_bank（私有库，由 e3_cut.py build 写入）；encode_shape 的 uids(...) 换成 --list 文件里的残缺例；
  --sb-arms 只出 R12s_B4（G9-1a 冻结的表面层臂）；--arm-root = outputs/e3/enc/<split>。
产物：<arm-root>/sbneck_R12s_B4_c_nq/rep/<cid>.npz（(c) 码，= 码库用的那一行）、sbneck_R12s_B4_c_nq/masks/<cid>.npz（= 残缺输入的直接重建）、
      sbneck_R12geo_rep_r12ns/<cid>.npz（几何旁存）、jsonl（逐例 Dice 等，参照 = 残缺掩膜 O）。
用法（GPU 由 CUDA_VISIBLE_DEVICES 之外的 --gpu 指定；nnunet_v4）：
  python experiments/repr/e3_encode.py --gpu 7 --list outputs/e3/cut/sel_ref/enc_list.txt --split sel_ref --shards 4 --shard 0
"""
from pathlib import Path
import os, sys

A = sys.argv[1:]


def _arg(flag, default=None):
    if flag in A:
        i = A.index(flag); v = A[i + 1]; del A[i:i + 2]
        return v
    return default


GPU = _arg("--gpu"); LIST = _arg("--list"); SPLIT = _arg("--split", "sel_ref"); NS = _arg("--shards", "1"); K = _arg("--shard", "0"); MEM = _arg("--mem-gb", "14"); TAG = _arg("--tag", "")
assert GPU is not None and LIST and not A, f"未识别的参数 {A}"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"; os.environ["CUDA_VISIBLE_DEVICES"] = GPU
os.environ["ARBOR_BANK"] = str(Path(__file__).resolve().parents[2] / 'data' / 'e3_bank_fix'); os.environ["R12N_VARIANT"] = "r12ns"   # rf_e3_encode：修正私有库
ROOT = str(Path(__file__).resolve().parents[2]); os.chdir(ROOT)
AR = os.environ.get("E3_ENC_ROOT", "outputs/repfix/e3") + f"/enc/{SPLIT}"; assert "repfix" in AR; os.makedirs(AR, exist_ok=True)   # rf_e3_encode：新命名空间
FLAGS = ("--shape outputs/mixed/norad/readout/shape_150000.pt --arms shape_codec --q 0 --fit-steps 1500 --sched cos --dense-band 400000 --dense-far 200000 "
         "--mine 2 --support-cache --workers 2 --batch 4 --deg-cap --codec outputs/mixed/codec_os2s2/codec_l1e-3/ckpt_300000.pt --geo-cfg outputs/mixed/geo/geo_cfg.json "
         "--deg-code 3 --sb-skip-R --sb-skip-S --sb-ckpts outputs/mixed/surf_bfinal/train --sb-arms R12s_B4").split()
sys.argv = [f"{ROOT}/experiments/mixed/surf_enc/r12_encode.py"] + FLAGS + ["--arm-root", AR, "--sb-mem-gb", MEM, "--shards", NS, "--shard", K,
                                                                          "--out", f"{AR}/enc{('_' + TAG) if TAG else ''}_s{int(K):02d}.jsonl", "--device", "cuda:0", "--split", "Val"]
for p in ("experiments/mixed/norad", "experiments/mixed/surf_enc", "experiments/mixed", "experiments/spectral/scripts"):
    sys.path.insert(0, f"{ROOT}/{p}")
sys.path.insert(0, f"{ROOT}/experiments/mixed/surf_enc")
import r12_encode                                                                    # noqa: E402,F401（import 时装好全部替换）
import sb_encode                                                                     # noqa: E402
import torch                                                                         # noqa: E402

LST = [l.strip() for l in open(LIST) if l.strip()]
sb_encode.ES.uids = lambda split, ds=None: [(u.split("__")[0], u) for u in LST]
print(f"[e3_encode] fastpath_enabled={torch.backends.mha.get_fastpath_enabled()} 臂={sb_encode.ARMS} 库={os.environ['ARBOR_BANK']} 例数={len(LST)} 分片 {K}/{NS}", flush=True)
sb_encode.ES.main()
