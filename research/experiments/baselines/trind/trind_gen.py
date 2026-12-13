#!/usr/bin/env python3
"""§82.42.85 / §82.42.88 TrIND full sampling + donor agreement on mask (A100, conda trind; read-only Train).

Agreement (EXPERIMENT_LOG §82.42.88, four external baselines unified; coordinator 10-26 relayed):
  - number of anatomy samples = number of anatomy cases in sel_ref (outputs/repr/g1/split.json), sample name tau_<anatomy>_t1_<i:04d>, seed s = 100.
  - DDIM start noise x_T ~ N(0, I) (165761-dimensional), seed set by sha1(trind-xT, anatomy, s, i) (CPU torch.Generator), x_T and generated weight x_0 are saved to disk;
    then denoise using official ddim_sample_loop (η=0, clip_denoised=False, all 1000 steps).
  - Donor: the list of actual training cases for this anatomy at Stage 2 (stage2/<anatomy>/uids.txt, = 3,561 case list for this anatomy, excluding exclude.txt) sorted by
    sha1(trind-donor, anatomy, s, i) set seed to 1, case, donor id save to disk.
  - Coordinates: Normalize donor for TrIND Stage 1 (trind_fit.py: donor mask pad 1 ring 0 → 0.5 isosurface grid (mm, voxel center at i·spacing))
    Official normalise: subtract bounding box center c, multiply by 2 / max dimension; c, scale via donor weights/<uid>.pth stored center/scale) reverse infer:
    donor voxel coordinate system: voxel center x = i·spacing (mm) → p = (x − c)·scale → generated INR (official generate_mlp_from_weights) → sigmoid > 0.5
    (Official threshold (≡ logit > 0) as foreground. Query region = official threshold's [-1, 1]³ mapped back to mm (c ± 1/scale); outside region marked as exterior (same as reconstruction decode).
    Do not first generate a mask on the coarse grid in [-1, 1]³ before scaling; do not perform connected component processing.
  - Saved grid = foreground bounding box expanded by 8 voxels (same as this method / OccNet; expanded regions beyond query area are padded with 0, no truncation), grid_lo = grid origin index in donor voxel coordinate system.
    Foreground is empty or weight is non-finite → mask_vox 0 (counted as missing/invalid, no sampling correction, §82.42.88, item 5).
  - Record fields match OccNet (§82.42.86 Execution Record 2): TrIND has no anchor/lumen geometry, n_anchor records 1, tube_ext_mm recorded as mask bounding box (mm),
    finite = all weights are finite; i.e., V1 = finite weights, V3 is judged by mask bounding box ≤ 1.5 × Train max (adaptation to semantic of V1/V3 fields).
output <out>/samples_s<shard>.jsonl, <out>/u_sample/masks/<sid>.npz (bits / shape / spacing / donor / grid_lo), <out>/x0/<sid>.npy, <out>/xT/<sid>.npy.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trind_stage2 as S2                                                    # noqa: E402 (official module imported via it)
import torch                                                                 # noqa: E402

MARGIN = 8; CHUNK = 1 << 20


def seed_of(*parts):
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def save_mask(path, P, **extra):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape), **extra); tmp.replace(path)


@torch.no_grad()
def query(mlp, center, scale, sp):
    half = 1.0 / scale
    ilo = np.floor((center - half) / sp).astype(np.int64); ihi = np.ceil((center + half) / sp).astype(np.int64)
    shp = tuple(int(x) for x in (ihi - ilo + 1)); N = int(np.prod(shp))
    occ = torch.empty(N, dtype=torch.bool, device="cuda")
    spt = torch.tensor(sp, dtype=torch.float64, device="cuda"); ct = torch.tensor(center, dtype=torch.float64, device="cuda")
    lo_t = torch.tensor(ilo, dtype=torch.int64, device="cuda"); H, W = shp[1], shp[2]
    for s0 in range(0, N, CHUNK):
        idx = torch.arange(s0, min(s0 + CHUNK, N), device="cuda", dtype=torch.int64)
        z = torch.div(idx, H * W, rounding_mode="floor"); r = idx - z * (H * W); y = torch.div(r, W, rounding_mode="floor"); x = r - y * W
        p = (((torch.stack([z, y, x], 1) + lo_t).double() * spt - ct) * scale).float()
        occ[s0:s0 + len(idx)] = (mlp(p)[:, 0] > 0) & (p.abs() <= 1.0).all(1)
    return occ.view(*shp).cpu().numpy(), ilo, shp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anat", required=True); ap.add_argument("--run", required=True, type=Path); ap.add_argument("--ckpt", default="final.ckpt")
    ap.add_argument("--out", required=True, type=Path); ap.add_argument("--s", type=int, default=100); ap.add_argument("--n", type=int, default=0, help="0 = sel_ref case count")
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--bank", type=Path, default=Path(os.environ.get("ARBOR_BANK", "data/mixed_bank_v1")))
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--test", action="store_true", help="Only for link verification: no requirement to train for 6000 epochs")
    ap.add_argument("--stage", default="tau", choices=["tau", "val", "test"] if os.environ.get("HIBRANCH_FROZEN_GENERATION") == "trind" else ["tau", "val"], help="Sample name prefix (10-28 §82.42.127 add: val = Val once, must also provide --n = Val for the anatomy case number; default tau behavior unchanged)")
    ap.add_argument("--stage1", type=Path, help="Override the stage-one directory after moving a run")
    a = ap.parse_args()
    an = a.anat; run = a.run
    assert a.stage == "tau" or a.n > 0, "--stage val must be explicitly given --n (Val number of anatomy cases)"
    n = a.n or len(json.loads((S2.ROOT / "outputs/repr/g1/split.json").read_text())["sel_ref"][an])
    done_f = run / "done.json" if (run / "done.json").exists() else run / "done_resume.json"
    done = json.loads(done_f.read_text()); assert a.test or int(done["epoch"]) == 6000, done          # only the final model trained
    diffuser, meta, args, gstep, ep = S2.load_diffuser(run, run / a.ckpt)
    assert meta["anat"] == an
    st1 = a.stage1 or Path(meta["stage1"]); donors = [l.strip() for l in (run / "uids.txt").read_text().splitlines() if l.strip()]   # 10-27 Fix: uid may contain spaces, cannot be split by whitespace
    for sub in ("u_sample/masks", "x0", "xT"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    logf = a.out / f"samples_s{a.shard:02d}.jsonl"
    have = {json.loads(l)["sid"] for l in open(logf)} if logf.exists() else set()
    todo = [i for i in range(n) if f"{a.stage}_{an}_t1_{i:04d}" not in have]
    D = diffuser.image_size[1]; mk = S2.mlp_kwargs_of(args)
    print(f"{an}: {n} A sample, to be done {len(todo)}; ckpt {run / a.ckpt} (epoch {ep}, step {gstep}); donor pool {len(donors)} cases", flush=True)
    for b0 in range(0, len(todo), a.batch):
        ids = todo[b0:b0 + a.batch]; t0 = time.monotonic()
        xT = torch.stack([torch.randn(D, generator=torch.Generator().manual_seed(seed_of("trind-xT", an, a.s, i))) for i in ids])
        X = diffuser.diff.ddim_sample_loop(diffuser.model, (len(ids), D), noise=xT.cuda()).float().cpu() / args.normalization_factor
        t_s = (time.monotonic() - t0) / len(ids)
        for k, i in enumerate(ids):
            t1 = time.monotonic(); sid = f"{a.stage}_{an}_t1_{i:04d}"
            donor = donors[int(np.random.default_rng(seed_of("trind-donor", an, a.s, i)).integers(len(donors)))]
            w = torch.load(st1 / "weights" / f"{donor}.pth", map_location="cpu"); center = np.asarray(w["center"], np.float64); scale = float(w["scale"])
            sp = np.load(a.bank / f"{donor}.npz")["spacing"].astype(np.float64)
            np.save(a.out / "x0" / f"{sid}.npy", X[k].numpy()); np.save(a.out / "xT" / f"{sid}.npy", xT[k].numpy())
            fin = bool(torch.isfinite(X[k]).all())
            rec = dict(sid=sid, an=an, uid=None, donor=donor, s=a.s, i=i, stage=a.stage, seed_xT=seed_of("trind-xT", an, a.s, i), generator="trind_official",
                       ckpt=str(run / a.ckpt), ckpt_epoch=ep, ckpt_step=gstep, threshold="sigmoid>0.5", spacing=sp.tolist(),
                       donor_center_mm=center.round(4).tolist(), donor_scale=scale, donor_length_mm=round(2.0 / scale, 3), finite=fin, n_anchor=1,
                       w_absmax=float(X[k].abs().max()) if fin else None, t_sample_per=round(t_s, 3))
            nz = np.zeros((0, 3), np.int64)
            if fin:
                mlp = S2.generate_mlp_from_weights(X[k], mk).cuda().eval()
                P, ilo, shp = query(mlp, center, scale, sp); nz = np.argwhere(P); rec["query_shape"] = list(shp)
            if len(nz):
                m0 = nz.min(0); m1 = nz.max(0) + 1
                Q = np.zeros(tuple(int(x) for x in (m1 - m0 + 2 * MARGIN)), bool)
                Q[MARGIN:MARGIN + int(m1[0] - m0[0]), MARGIN:MARGIN + int(m1[1] - m0[1]), MARGIN:MARGIN + int(m1[2] - m0[2])] = \
                    P[m0[0]:m1[0], m0[1]:m1[1], m0[2]:m1[2]]
                ext = ((m1 - m0) * sp).tolist(); grid_lo = (ilo + m0 - MARGIN).tolist()
                save_mask(a.out / "u_sample" / "masks" / f"{sid}.npz", Q, spacing=sp, donor=donor, grid_lo=np.asarray(grid_lo, np.int64))
                rec.update(grid_lo=grid_lo, grid_shape=list(Q.shape), mask_vox={"u_sample": int(P.sum())}, mask_ext_mm=ext,
                           mask_ext_mm_by={"u_sample": ext}, tube_ext_mm=ext)
            else:
                rec.update(grid_lo=None, grid_shape=None, mask_vox={"u_sample": 0}, mask_ext_mm=[0.0, 0.0, 0.0],
                           mask_ext_mm_by={"u_sample": [0.0, 0.0, 0.0]}, tube_ext_mm=[0.0, 0.0, 0.0], empty=True)
            rec["t_decode"] = round(time.monotonic() - t1, 2)
            with open(logf, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(sid, donor, rec["mask_vox"]["u_sample"], rec["t_decode"], flush=True)
    print("GEN_DONE", an, flush=True)


if __name__ == "__main__":
    main()
