#!/usr/bin/env python3
"""B4 DeepSDF official arm: refine latent code and decode mask at native voxel centers across cases (using official environment).

  1. Read the latent code written in official reconstruct.py <exp>/Reconstructions/<epoch>/Codes/<source>/<dataset>/<uid>.pth,
     Save the normalized parameters (center 3 + scale 1) of the case as <arm>/codes/<uid>.npz — each case represents = 256 + 4 fp32.
     Normalized parameters are calculated according to the formula in src/Utils.cpp::BoundingCubeNormalization from the vertices of this case's mesh
     (center = bounding_box_center; scale = max_distance_from_vertex_to_center * 1.03 (fp32): official preprocessing done internally in the program but not saved to disk.
  Decode from voxel center (mm) → (x − center) / scale →
     Official decoder (ws.load_decoder, eval, deep_sdf.utils.decode_sdf) → SDF < 0 is foreground. No connected component processing.
  output <arm>/masks/<uid>.npz (bits, shape), <arm>/bytes.jsonl.
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

UPSTREAM = Path(os.environ.get("HIBRANCH_OFFICIAL_ROOT", Path(__file__).resolve().parents[3] / "third_party")).resolve() / "DeepSDF"
sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from off_common import WORK, read_uids, load_mask, voxel_centers_mm       # noqa: E402

SRC = "mixed"; CHUNK = 1 << 20


def official_norm(uid):
    """BoundingCubeNormalization(geom, fitToUnitSphere = true, buffer = 1.03) identical (fp32)."""
    ds = uid.split("__")[0]; v = []
    with open(WORK / "mesh/obj" / ds / uid / "model.obj") as fh:
        for l in fh:
            if l[0] != "v":
                break
            v.append(l[2:].split())
    v = np.asarray(v, np.float32)
    c = ((v.max(0) + v.min(0)) / np.float32(2.0)).astype(np.float32)
    s = np.float32(np.linalg.norm(v - c, axis=1).max().astype(np.float32) * np.float32(1.03))
    return c, s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--experiment", "-e", required=True); ap.add_argument("--checkpoint", "-c", default="latest")
    ap.add_argument("--uids-file", required=True); ap.add_argument("--arm-dir", required=True)
    a = ap.parse_args()
    import deep_sdf, deep_sdf.workspace as ws
    arm = Path(a.arm_dir); (arm / "codes").mkdir(parents=True, exist_ok=True); (arm / "masks").mkdir(exist_ok=True)
    specs = ws.load_experiment_specifications(a.experiment)
    decoder, epoch = ws.load_decoder(a.experiment, specs, a.checkpoint)        # Official decoder contained in DataParallel
    decoder = decoder.module.cuda().eval()                                      # same as reconstruct.py
    D = specs["CodeLength"]
    done = {json.loads(l)["uid"] for l in open(arm / "bytes.jsonl")} if (arm / "bytes.jsonl").exists() else set()
    for uid in read_uids(a.uids_file):
        if uid in done:
            continue
        ds = uid.split("__")[0]
        f = ws.get_reconstructed_code_filename(a.experiment, epoch, SRC, ds, uid)
        z = torch.load(f, map_location="cpu").detach().reshape(-1).numpy().astype(np.float32); assert z.shape == (D,)
        c, s = official_norm(uid)
        np.savez(arm / "codes" / f"{uid}.npz", z=z, center=c, scale=np.float32(s))
        # -- only use save representation --
        r = np.load(arm / "codes" / f"{uid}.npz"); t0 = time.monotonic()
        lat = torch.from_numpy(r["z"]).cuda()[None]; cc = r["center"].astype(np.float64); ss = float(r["scale"])
        m, sp = load_mask(uid)                                                  # Only shape and spacing (mesh metadata); m is used solely for accompanying Dice self-check
        out = np.zeros(m.size, bool)
        with torch.no_grad():
            for lo in range(0, m.size, CHUNK):
                hi = min(lo + CHUNK, m.size)
                q = torch.from_numpy(((voxel_centers_mm(m.shape, sp, lo, hi) - cc) / ss).astype(np.float32)).cuda()
                out[lo:hi] = (deep_sdf.utils.decode_sdf(decoder, lat, q).squeeze(1) < 0).cpu().numpy()
        P = out.reshape(m.shape)
        np.savez(arm / "masks" / f"{uid}.npz", bits=np.packbits(P.ravel()), shape=np.asarray(m.shape, np.int64))
        dice = 2.0 * (P & m).sum() / max(1, P.sum() + m.sum())
        rec = dict(uid=uid, ds=ds, n_scalars=D + 4, bytes=4 * (D + 4), latent_scalars=D, norm_scalars=4, ckpt_epoch=int(epoch),
                   decode_sec=round(time.monotonic() - t0, 2), n_vox=int(m.size), n_fg=int(P.sum()), n_fg_ref=int(m.sum()),
                   dice=round(float(dice), 6), ok=True)
        with open(arm / "bytes.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(uid, rec["dice"], rec["decode_sec"], flush=True)
    print("peak_mem_MiB", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    main()
