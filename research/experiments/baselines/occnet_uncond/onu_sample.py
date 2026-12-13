#!/usr/bin/env python3
"""§82.42.86 OccNet unconditional generation: from prior sampling → official Generator3D mesh generation (using official environment).

Relationship with official generate.py: generate.py iterates through each split in test, calling Generator3D.generate_mesh for each — for unconditional models it is
  c = encode_inputs(empty); z = p0_z.sample() (use_sampling: true); mesh = generate_from_latent(z, c).
This script replaces "z = p0_z.sample()" with N(0, I) sampling based on (anatomy, seed, sample_id) for seeding (p0_z is N(0, I)), then saves z to disk;
Then call the same generate_from_latent (threshold 0.2, MISE 32 → 128³, padding 0.1, no refinement, no simplification, all from configuration).
Output (official normalized coordinates: cube [-0.55, 0.55]³, longest side approximately 1):
  <out>/z.npz (sid → z), <out>/meshes/<sid>.off, <out>/samples.jsonl (one statistic per sample)
Optional --donor-demo K: apply donor agreement fall-off mask to first K samples (for demonstration of conversion feasibility only, NOT an evaluation protocol; evaluation agreement pending):
  Draw one donor from the anatomy training list by seed → use donor's official normalized parameters loc/scale (points.npz) with donor mask's grid shape/spacing
  (Mixed bank) → voxel center (mm) → (x − loc) / scale → model.decode probability ≥ threshold (same as B8 official arm on_decode.py's protocol).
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
