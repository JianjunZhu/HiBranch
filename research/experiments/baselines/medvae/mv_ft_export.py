#!/usr/bin/env python3
"""§82.42.37 臂 2：官方微调结束时 accelerator.save(model, <run>/model.pt) 存的是整个模型对象（最后一轮的权重）。
这里取它的 state_dict 包成 {"state_dict": …}（官方 init_from_ckpt 读的格式；官方 finetune 文档的排错提示同此做法），供 mv_run.py 的 4x_ft 档使用。
conda 环境 medvae，CPU。用法：mv_ft_export.py <run 目录>/model.pt [输出，缺省 = mv_common.MODELS['4x_ft']['ckpt']]"""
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
assert set(sd) == set(ref) and all(sd[k].shape == ref[k].shape for k in ref), "键或形状与官方 4× 档模型不一致"
changed = sum(int(not torch.equal(sd[k], ref[k])) for k in ref)
dst.parent.mkdir(parents=True, exist_ok=True); torch.save({"state_dict": sd}, dst)
h = hashlib.sha256(dst.read_bytes()).hexdigest()
info = dict(src=str(src), dst=str(dst), n_tensors=len(sd), n_tensors_changed_vs_pretrained=changed, sha256=h, bytes=dst.stat().st_size)
Path(str(dst) + ".json").write_text(json.dumps(info, indent=1, ensure_ascii=False)); print(json.dumps(info, ensure_ascii=False))
