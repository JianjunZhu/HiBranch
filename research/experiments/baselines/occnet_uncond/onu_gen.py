#!/usr/bin/env python3
"""§82.42.86 / §82.82.88 OccNet unconditional generation: full sampling + donor agreement output mask (using official environment).

Agreement (EXPERIMENT_LOG §82.42.88, User consent on 2026-10-26):
  - number of anatomy samples = number of anatomy cases in sel_ref (--counts), sample name tau_<anatomy>_t1_<i:04d> (same protocol as this method's Train reading), seed s = 100.
  - z ~ N(0, I) (= official p0_z), seed by (anatomy, s, i) (sha1), z saved to disk per sample.
  - donor: sample 1 case from (anatomy, s, i) seed in the G1 training set list (3,561 cases of this anatomy, data/<anatomy>/train.lst), save donor ID to disk.
  - Return voxel: donor's official normalized parameters loc/scale (points.npz; bounding box center, longest edge mm) and donor voxel spacing (mixed bank). Query region =
    Official generated cube (edge length 1 + padding 0.1, same as Generator3D) mapped back to mm: loc ± 0.55·scale, voxel centers in donor voxel coordinate system based on donor spacing;
    Voxel center (mm) → (x − loc) / scale → official model.decode(p, z, c=None) occupancy probability ≥ cfg.test.threshold (0.2, official generated threshold) is foreground
    (Same as B8 official arm on_decode.py protocol; no MISE 128³ grid; no any connected component processing).
  - Storage grid = foreground bounding box expanded by 8 voxels (same as the method "sample self-support bounding box expanded by 8 voxels"), grid_lo = the origin index of this grid in the donor voxel coordinate system.
    No cropping to donor's original grid (donor crop's short axis might be narrower than sample; cropping would cause sample truncation). Foreground is empty → record mask_vox as 0 (count as missing/invalid, no supplementary sampling).
Output <out>/samples_s<shard>.jsonl (sample-wise records, fields for gen_eval.validity_pre / Ctx.add), <out>/u_sample/masks/<sid>.npz, <out>/z/<sid>.npy.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

UPSTREAM = Path(os.environ.get("HIBRANCH_OFFICIAL_ROOT", Path(__file__).resolve().parents[3] / "third_party")).resolve() / "occupancy_networks"
sys.path.insert(0, str(UPSTREAM))

MARGIN = 8; PAD = 0.1


def seed_of(*parts):
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def save_mask(path, P, **extra):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape), **extra); tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cfg-dir", default=str(UPSTREAM / "configs/arbor_uncond")); ap.add_argument("--model-file", default="model.pt")
    ap.add_argument("--counts", required=True, help='{’anatomy’: ’sample count’}'); ap.add_argument("--s", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--bank", type=Path, default=Path(os.environ.get("ARBOR_BANK", Path(__file__).resolve().parents[3] / "work/mixed_bank_v1")))
    ap.add_argument("--chunk", type=int, default=1_000_000, help="Number of points fed into decoder (affects only speed, not result)"); ap.add_argument("--cfg-prefix", default="")
    ap.add_argument("--shard", type=int, default=0, help="Log file samples_s<shard>.jsonl (each anatomy process writes its own)")
    ap.add_argument("--expect-it", default="", help='JSON {anatomy: terminal_iteration_count}; if provided, verify model.pt’s it = iteration_count - 1')
    ap.add_argument("--stage", default="tau", choices=["tau", "val", "test"] if os.environ.get("HIBRANCH_FROZEN_GENERATION") == "occnet" else ["tau", "val"], help="Sample name prefix (10-28 §82.42.127 add: val = Val once, sample name val_<anatomy>_t1_<i>; default tau behavior unchanged)"); a = ap.parse_args()
    from im2mesh import config
    from im2mesh.checkpoints import CheckpointIO
    counts = json.loads(a.counts); expect = json.loads(a.expect_it) if a.expect_it else {}
    (a.out / "u_sample" / "masks").mkdir(parents=True, exist_ok=True); (a.out / "z").mkdir(exist_ok=True); device = torch.device("cuda")
    logf = a.out / f"samples_s{a.shard:02d}.jsonl"; done = {json.loads(l)["sid"] for l in open(logf)} if logf.exists() else set()
    for an, n in counts.items():
        cfg = config.load_config(f"{a.cfg_dir}/{a.cfg_prefix}{an}.yaml", str(UPSTREAM / "configs/default.yaml"))
        assert cfg["data"]["input_type"] is None and cfg["model"]["c_dim"] == 0 and cfg["generation"]["use_sampling"] and cfg["data"]["classes"] == [an]
        model = config.get_model(cfg, device=device, dataset=None)
        scal = CheckpointIO(cfg["training"]["out_dir"], model=model).load(a.model_file); model.eval(); it = int(scal.get("it", -1))
        if an in expect:
            assert it == int(expect[an]) - 1, (an, it, expect[an])
        thr = float(cfg["test"]["threshold"]); ZD = int(cfg["model"]["z_dim"]); data_dir = Path(cfg["data"]["path"]) / an
        train = [l for l in (data_dir / "train.lst").read_text().split("\n") if l]
        for i in range(n):
            sid = f"{a.stage}_{an}_t1_{i:04d}"
            if sid in done:
                continue
            t0 = time.monotonic()
            z = torch.randn(1, ZD, generator=torch.Generator().manual_seed(seed_of("onu-z", an, a.s, i))).to(device)
            donor = train[int(np.random.default_rng(seed_of("onu-donor", an, a.s, i)).integers(len(train)))]
            pts = np.load(data_dir / donor / "points.npz"); loc = pts["loc"].astype(np.float64); scale = float(pts["scale"])
            sp = np.load(a.bank / f"{donor}.npz")["spacing"].astype(np.float64)
            half = 0.5 * (1 + PAD) * scale
            ilo = np.floor((loc - half) / sp).astype(np.int64); ihi = np.ceil((loc + half) / sp).astype(np.int64)
            shp = tuple(int(x) for x in (ihi - ilo + 1)); N = int(np.prod(shp)); occ = np.zeros(N, bool)
            # Voxel center coordinates are computed on GPU using float64 (matching original numpy formulation: (ijk + ilo)·sp − loc, ÷ scale, then converted to float32),
            # For speedup on CPU-bound machines (2026-10-26 20:2x mod; bit-wise mask verification before/after modification see EXPERIMENT_LOG §82.42.86 execution record 4).
            ilo_t = torch.as_tensor(ilo, dtype=torch.float64, device=device); sp_t = torch.as_tensor(sp, dtype=torch.float64, device=device)
            loc_t = torch.as_tensor(loc, dtype=torch.float64, device=device); s1, s2 = shp[1] * shp[2], shp[2]
            with torch.no_grad():
                for lo in range(0, N, a.chunk):
                    hi = min(lo + a.chunk, N); idx = torch.arange(lo, hi, dtype=torch.int64, device=device)
                    ijk = torch.stack([idx // s1, (idx % s1) // s2, idx % s2], 1).to(torch.float64)
                    p = (((ijk + ilo_t[None]) * sp_t[None] - loc_t[None]) / scale).to(torch.float32)[None]
                    occ[lo:hi] = (model.decode(p, z, None).probs[0] >= thr).cpu().numpy()
            P = occ.reshape(shp); nz = np.argwhere(P)
            rec = dict(sid=sid, an=an, uid=None, donor=donor, s=a.s, i=i, stage=a.stage, seed_z=seed_of("onu-z", an, a.s, i), generator="occnet_uncond_official",
                       ckpt=str(Path(cfg["training"]["out_dir"]) / a.model_file), ckpt_it=it, threshold=thr, spacing=sp.tolist(),
                       donor_loc_mm=loc.round(3).tolist(), donor_scale_mm=round(scale, 3), query_shape=list(shp), finite=True, n_anchor=1)
            if len(nz):
                a0 = np.maximum(nz.min(0) - MARGIN, 0); a1 = nz.max(0) + 1 + MARGIN
                Q = np.zeros(tuple(int(x) for x in (a1 - a0)), bool)
                b1 = np.minimum(a1, shp); Q[tuple(slice(0, int(b1[k] - a0[k])) for k in range(3))] = P[tuple(slice(int(a0[k]), int(b1[k])) for k in range(3))]
                ext = ((nz.max(0) - nz.min(0) + 1) * sp).tolist(); grid_lo = (ilo + a0).tolist()
                save_mask(a.out / "u_sample" / "masks" / f"{sid}.npz", Q, spacing=sp, donor=donor, grid_lo=np.asarray(grid_lo, np.int64))
                rec.update(grid_lo=grid_lo, grid_shape=list(Q.shape), mask_vox={"u_sample": int(P.sum())}, mask_ext_mm=ext, mask_ext_mm_by={"u_sample": ext},
                           tube_ext_mm=ext)
            else:
                rec.update(grid_lo=None, grid_shape=None, mask_vox={"u_sample": 0}, mask_ext_mm=[0.0, 0.0, 0.0], mask_ext_mm_by={"u_sample": [0.0, 0.0, 0.0]},
                           tube_ext_mm=[0.0, 0.0, 0.0], empty=True)
            np.save(a.out / "z" / f"{sid}.npy", z[0].cpu().numpy().astype(np.float32))
            rec["t_total"] = round(time.monotonic() - t0, 2)
            with open(logf, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(sid, donor, rec["mask_vox"]["u_sample"], rec["t_total"], flush=True)
        del model; torch.cuda.empty_cache()
    print("GEN_DONE", flush=True)


if __name__ == "__main__":
    main()
