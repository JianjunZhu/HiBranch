#!/usr/bin/env python3
"""rf_e3_encode: corrected version of experiments/repr/e3_encode.py (EXPERIMENT_LOG §82.42.197, Scheme §3). Original file hardcodes ARBOR_BANK and AR, unable to be externally replaced,
ARBOR_BANK → data/e3_bank_fix (rep_os2s2 = corrected sidecar, main npz chain redirected to original private bank); AR → outputs/repfix/e3/enc/<split>
(E3_ENC_ROOT can be changed to the small batch directory). All other flags are identical. GPU: --gpu <physical card> (this script sets CUDA_VISIBLE_DEVICES accordingly), CUDA_VISIBLE_DEVICES is explicitly set in the command line as well.
Below is the original file description:
E3: Surface layer encoding for incomplete cases (= reconstructed "normal encoding"), replace only the case list with incomplete cases from the private bank. New file, do not modify any frozen files.

Call chain and Val reconstruction run identically (flags from outputs/mixed/surf_bfinal/run_val_k24/config.txt, entry point experiments/mixed/surf_enc/r12_encode.py), except:
  ARBOR_BANK = data/e3_bank (private bank, written by e3_cut.py); replace encode_shape's uids(...) with missing cases from --list file;
  --sb-arms outputs only R12s_B4 (G9-1a frozen surface layer arm); --arm-root = outputs/e3/enc/<split>.
product: <arm-root>/sbneck_R12s_B4_c_nq/rep/<cid>.npz (c) code, = code bank entry; sbneck_R12s_B4_c_nq/masks/<cid>.npz (= direct reconstruction from incomplete input),
      sbneck_R12geo_rep_r12ns/<cid>.npz (geometry cached), jsonl (per-case Dice scores, reference = missing mask O).
Usage (GPU specified via --gpu outside of CUDA_VISIBLE_DEVICES; nnunet_v4):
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
assert GPU is not None and LIST and not A, f"Unknown parameter {A}"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"; os.environ["CUDA_VISIBLE_DEVICES"] = GPU
os.environ["ARBOR_BANK"] = str(Path(__file__).resolve().parents[2] / 'data' / 'e3_bank_fix'); os.environ["R12N_VARIANT"] = "r12ns"   # rf_e3_encode: correct private bank
ROOT = str(Path(__file__).resolve().parents[2]); os.chdir(ROOT)
AR = os.environ.get("E3_ENC_ROOT", "outputs/repfix/e3") + f"/enc/{SPLIT}"; assert "repfix" in AR; os.makedirs(AR, exist_ok=True)   # rf_e3_encode: new namespace
FLAGS = ("--shape outputs/mixed/norad/readout/shape_150000.pt --arms shape_codec --q 0 --fit-steps 1500 --sched cos --dense-band 400000 --dense-far 200000 "
         "--mine 2 --support-cache --workers 2 --batch 4 --deg-cap --codec outputs/mixed/codec_os2s2/codec_l1e-3/ckpt_300000.pt --geo-cfg outputs/mixed/geo/geo_cfg.json "
         "--deg-code 3 --sb-skip-R --sb-skip-S --sb-ckpts outputs/mixed/surf_bfinal/train --sb-arms R12s_B4").split()
sys.argv = [f"{ROOT}/experiments/mixed/surf_enc/r12_encode.py"] + FLAGS + ["--arm-root", AR, "--sb-mem-gb", MEM, "--shards", NS, "--shard", K,
                                                                          "--out", f"{AR}/enc{('_' + TAG) if TAG else ''}_s{int(K):02d}.jsonl", "--device", "cuda:0", "--split", "Val"]
for p in ("experiments/mixed/norad", "experiments/mixed/surf_enc", "experiments/mixed", "experiments/spectral/scripts"):
    sys.path.insert(0, f"{ROOT}/{p}")
sys.path.insert(0, f"{ROOT}/experiments/mixed/surf_enc")
import r12_encode                                                                    # # noqa: E402,F401 (import statements are properly ordered)
import sb_encode                                                                     # noqa: E402
import torch                                                                         # noqa: E402

LST = [l.strip() for l in open(LIST) if l.strip()]
sb_encode.ES.uids = lambda split, ds=None: [(u.split("__")[0], u) for u in LST]
print(f"[e3_encode] fastpath_enabled={torch.backends.mha.get_fastpath_enabled()} arm ={sb_encode.ARMS} bank ={os.environ['ARBOR_BANK']} number of cases ={len(LST)} shard {K}/{NS}", flush=True)
sb_encode.ES.main()
