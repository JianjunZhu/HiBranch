#!/usr/bin/env python3
"""B8 OccNet official arm: encoder latent vector save to disk + decode mask at native voxel centers across cases (using official environment).

  1. Official data pipeline takes test split (= this project Val) per case input point cloud (official transform: randomly sample pointcloud_n surface points + Gaussian noise)
     pointcloud_noise; random number seeded by uid (for reproducibility), official model.encode_inputs → c (c_dim dimensional),
     Together with the normalized parameters loc(3), scale(1) (computed officially by sample_mesh.py and stored in points.npz) save to <arm>/codes/<uid>.npz.
  Decode voxels center (mm) → (x − loc) / scale → official model.decode(p, z, c)
     (z takes prior mean, same as generate.py's use_sampling: false; empty when z_dim = 0) → probability ≥ cfg.test.threshold is foreground
     (Same as official Trainer.eval_step / Generator3D's threshold protocol). No connected component processing.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

UPSTREAM = Path(os.environ.get("HIBRANCH_OFFICIAL_ROOT", Path(__file__).resolve().parents[3] / "third_party")).resolve() / "occupancy_networks"
sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from off_common import assert_not_test, load_mask, voxel_centers_mm         # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--model-file", default=None, help="Default: cfg.test.model_file")
    ap.add_argument("--arm-dir", required=True); a = ap.parse_args()
    from im2mesh import config
    from im2mesh.checkpoints import CheckpointIO
    arm = Path(a.arm_dir); (arm / "codes").mkdir(parents=True, exist_ok=True); (arm / "masks").mkdir(exist_ok=True)
    cfg = config.load_config(a.config, str(UPSTREAM / "configs/default.yaml")); device = torch.device("cuda")
    dataset = config.get_dataset("test", cfg, return_idx=True)
    model = config.get_model(cfg, device=device, dataset=dataset)
    mf = a.model_file or cfg["test"]["model_file"]
    scal = CheckpointIO(cfg["training"]["out_dir"], model=model).load(mf); model.eval()
    thr = float(cfg["test"]["threshold"]); CH = int(cfg["generation"]["batch_size"]); C = int(cfg["model"]["c_dim"])
    done = {json.loads(l)["uid"] for l in open(arm / "bytes.jsonl")} if (arm / "bytes.jsonl").exists() else set()
    for i in range(len(dataset)):
        uid = dataset.get_model_dict(i)["model"]; assert_not_test([uid])
        if uid in done:
            continue
        np.random.seed(int(hashlib.sha1(f"onet-input:{uid}".encode()).hexdigest()[:8], 16))
        data = dataset[i]
        pts = np.load(os.path.join(cfg["data"]["path"], dataset.get_model_dict(i)["category"], uid, cfg["data"]["points_file"]))
        with torch.no_grad():
            c = model.encode_inputs(torch.from_numpy(data["inputs"])[None].to(device))
        assert c.shape == (1, C)
        np.savez(arm / "codes" / f"{uid}.npz", c=c[0].cpu().numpy().astype(np.float32),
                 loc=pts["loc"].astype(np.float32), scale=np.float32(pts["scale"]))
        # -- only use save representation --
        r = np.load(arm / "codes" / f"{uid}.npz"); t0 = time.monotonic()
        c = torch.from_numpy(r["c"])[None].to(device); loc = r["loc"].astype(np.float64); scale = float(r["scale"])
        m, sp = load_mask(uid); out = np.zeros(m.size, bool)
        with torch.no_grad():
            z = model.get_z_from_prior((1,), sample=cfg["generation"]["use_sampling"]).to(device)
            for lo in range(0, m.size, CH):
                hi = min(lo + CH, m.size)
                p = torch.from_numpy(((voxel_centers_mm(m.shape, sp, lo, hi) - loc) / scale).astype(np.float32))[None].to(device)
                out[lo:hi] = (model.decode(p, z, c).probs[0] >= thr).cpu().numpy()
        P = out.reshape(m.shape)
        np.savez(arm / "masks" / f"{uid}.npz", bits=np.packbits(P.ravel()), shape=np.asarray(m.shape, np.int64))
        dice = 2.0 * (P & m).sum() / max(1, P.sum() + m.sum())
        rec = dict(uid=uid, ds=uid.split("__")[0], n_scalars=C + 4, bytes=4 * (C + 4), latent_scalars=C, norm_scalars=4,
                   model_file=str(mf), ckpt_it=int(scal.get("it", -1)), threshold=thr, decode_sec=round(time.monotonic() - t0, 2),
                   n_vox=int(m.size), n_fg=int(P.sum()), n_fg_ref=int(m.sum()), dice=round(float(dice), 6), ok=True)
        with open(arm / "bytes.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(uid, rec["dice"], rec["decode_sec"], flush=True)
    print("peak_mem_MiB", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    main()
