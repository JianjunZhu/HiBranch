#!/usr/bin/env python3
"""§82.42.86 OccNet 无条件生成：从先验采样 → 官方 Generator3D 提网格（使用官方环境）。

与官方 generate.py 的关系：generate.py 逐条遍历 test 划分，每条调 Generator3D.generate_mesh —— 它对无条件模型就是
  c = encode_inputs(空) ；z = p0_z.sample()（use_sampling: true）；mesh = generate_from_latent(z, c)。
本脚本只把「z = p0_z.sample()」换成按 (解剖, seed, 样本号) 定种子的 N(0, I) 抽样（p0_z 就是 N(0, I)），z 落盘；
其后调用同一个 generate_from_latent（阈值 0.2、MISE 32 → 128³、padding 0.1、不精修、不简化，全取自配置）。
输出（官方归一化坐标：立方体 [-0.55, 0.55]³，形状最长边约为 1）：
  <out>/z.npz（sid → z）、<out>/meshes/<sid>.off、<out>/samples.jsonl（每样本一行统计）
可选 --donor-demo K：对前 K 个样本按「供体约定」落体素掩膜（仅为演示转换可行，**不是评估口径**，评估约定待定）：
  从该解剖训练名单按种子抽一个供体 → 用供体的官方归一化参数 loc / scale（points.npz）与供体掩膜的网格形状 / 间距
  （混合库）→ 体素中心（mm）→ (x − loc) / scale → model.decode 概率 ≥ 阈值（同 B8 官方臂 on_decode.py 的口径）。
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

UPSTREAM = Path(os.environ.get("HIBRANCH_OFFICIAL_ROOT", Path(__file__).resolve().parents[3] / "third_party")).resolve() / "occupancy_networks"
sys.path.insert(0, str(UPSTREAM))


def seed_of(*parts):
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def load_mask(bank, uid):
    d = np.load(bank / f"{uid}.npz"); shape = tuple(int(x) for x in d["crop_shape"])
    return np.unpackbits(d["mask_bits"])[: int(np.prod(shape))].reshape(shape).astype(bool), d["spacing"].astype(np.float64)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--model-file", default="model.pt")
    ap.add_argument("--anat", required=True); ap.add_argument("--n", type=int, required=True); ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--donor-demo", type=int, default=0)
    ap.add_argument("--bank", type=Path, default=Path(os.environ.get("ARBOR_BANK", Path(__file__).resolve().parents[3] / "work/mixed_bank_v1"))); a = ap.parse_args()
    from im2mesh import config
    from im2mesh.checkpoints import CheckpointIO
    cfg = config.load_config(a.config, str(UPSTREAM / "configs/default.yaml")); device = torch.device("cuda")
    assert cfg["data"]["input_type"] is None and cfg["model"]["c_dim"] == 0 and cfg["generation"]["use_sampling"]
    model = config.get_model(cfg, device=device, dataset=None)
    scal = CheckpointIO(cfg["training"]["out_dir"], model=model).load(a.model_file); model.eval()
    gen = config.get_generator(model, cfg, device=device); thr = float(cfg["test"]["threshold"]); ZD = int(cfg["model"]["z_dim"])
    (a.out / "meshes").mkdir(parents=True, exist_ok=True); zs = {}
    data_dir = Path(cfg["data"]["path"]) / a.anat
    train = [l for l in (data_dir / "train.lst").read_text().split("\n") if l]
    fh = open(a.out / "samples.jsonl", "a")
    for i in range(a.n):
        sid = f"{a.anat}_s{a.seed}_{i:04d}"
        g = torch.Generator().manual_seed(seed_of("onu-z", a.anat, a.seed, i))
        z = torch.randn(1, ZD, generator=g).to(device); zs[sid] = z[0].cpu().numpy().astype(np.float32)
        t0 = time.monotonic()
        with torch.no_grad():
            mesh = gen.generate_from_latent(z, torch.empty(1, 0).to(device), stats_dict={})
        mesh.export(str(a.out / "meshes" / f"{sid}.off"))
        v = np.asarray(mesh.vertices); rec = dict(sid=sid, anat=a.anat, seed=a.seed, i=i, ckpt=a.model_file, ckpt_it=int(scal.get("it", -1)),
                                                    threshold=thr, n_vert=int(len(v)), n_face=int(len(mesh.faces)), mesh_sec=round(time.monotonic() - t0, 2),
                                                    finite=bool(np.isfinite(v).all()))
        if len(v):
            rec.update(bbox_min=v.min(0).round(4).tolist(), bbox_max=v.max(0).round(4).tolist())
        if i < a.donor_demo:
            donor = train[np.random.default_rng(seed_of("onu-donor", a.anat, a.seed, i)).integers(len(train))]
            pts = np.load(data_dir / donor / "points.npz"); loc = pts["loc"].astype(np.float64); scale = float(pts["scale"])
            m, sp = load_mask(a.bank, donor); out = np.zeros(m.size, bool); CH = int(cfg["generation"]["batch_size"]); t1 = time.monotonic()
            with torch.no_grad():
                for lo in range(0, m.size, CH):
                    hi = min(lo + CH, m.size); idx = np.arange(lo, hi, dtype=np.int64)
                    xyz = np.stack(np.unravel_index(idx, m.shape), 1).astype(np.float64) * sp[None]
                    p = torch.from_numpy(((xyz - loc) / scale).astype(np.float32))[None].to(device)
                    out[lo:hi] = (model.decode(p, z, None).probs[0] >= thr).cpu().numpy()
            P = out.reshape(m.shape); (a.out / "masks_donor_demo").mkdir(exist_ok=True)
            np.savez(a.out / "masks_donor_demo" / f"{sid}.npz", bits=np.packbits(P.ravel()), shape=np.asarray(m.shape, np.int64), spacing=sp,
                     donor=donor, loc=loc, scale=scale)
            rec.update(donor=donor, donor_scale_mm=round(scale, 2), grid_shape=list(m.shape), spacing=sp.round(4).tolist(),
                       n_fg=int(P.sum()), n_fg_donor=int(m.sum()), mask_sec=round(time.monotonic() - t1, 2))
        fh.write(json.dumps(rec) + "\n"); fh.flush(); print(json.dumps(rec), flush=True)
    np.savez(a.out / f"z_s{a.seed}.npz", **zs)
    print("peak_mem_MiB", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    main()
