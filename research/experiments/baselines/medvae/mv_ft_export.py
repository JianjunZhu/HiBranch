#!/usr/bin/env python3
"""Arm 2: At official fine-tuning end, accelerator.save(model, <run>/model.pt) saves the entire model object (last round's weights).
Here we package its state_dict as {"state_dict": ...} (the official init_from_ckpt format; same as the troubleshooting hint in the official fine-tune documentation) for mv_run.py's 4x_ft tier usage.
conda environment medvae, CPU. Usage: mv_ft_export.py <run directory>/model.pt [output, default = mv_common.MODELS['4x_ft']['ckpt']]"""
import hashlib, json, os, sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mv_common as C

src = Path(sys.argv[1]); dst = Path(sys.argv[2]) if len(sys.argv) > 2 else C.MODELS["4x_ft"]["ckpt"]
m = torch.load(src, map_location="cpu", weights_only=False)
sd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
from medvae.utils.factory import build_model
ref = build_model("medvae_4_1_3d", str(C.MODELS["4x"]["cfg"]), str(C.MODELS["4x"]["ckpt"])).state_dict()
assert set(sd) == set(ref) and all(sd[k].shape == ref[k].shape for k in ref), "Key or shape inconsistent with official 4× tier model"
changed = sum(int(not torch.equal(sd[k], ref[k])) for k in ref)
dst.parent.mkdir(parents=True, exist_ok=True); torch.save({"state_dict": sd}, dst)
h = hashlib.sha256(dst.read_bytes()).hexdigest()
info = dict(src=str(src), dst=str(dst), n_tensors=len(sd), n_tensors_changed_vs_pretrained=changed, sha256=h, bytes=dst.stat().st_size)
Path(str(dst) + ".json").write_text(json.dumps(info, indent=1, ensure_ascii=False)); print(json.dumps(info, ensure_ascii=False))
