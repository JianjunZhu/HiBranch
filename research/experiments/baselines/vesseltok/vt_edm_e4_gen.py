#!/usr/bin/env python3
"""E4 external baseline "VesselTok EDM + rejection sampling" additional candidates m ≥ 1 (EXPERIMENT_LOG E4-VT pre-registered node). Copied line by line from vt_edm_gen.py, modified at 3 places:
  (1) add --m (≥ 1); (2) latent code seed sha1(vt-edm-x, anatomy, s, i, m), donor seed sha1(vt-donor, anatomy, s, i, m) (m = 0 corresponds to the original vt_edm_gen sample, no duplication);
  (3) Record add m field. The rest (official model / sampler / decoder / threshold / donor agreement / output mask) are identical word-for-word, with no modifications aiding precision.
Original description:
VesselTok EDM (paper5166) follows the unified protocol §82.42.88: official condition sampling → freeze autoencoder decoding occupancy at donor mesh voxel centers → mask.
(EXPERIMENT_LOG«VesselTok EDM Finalization: Pre-recorded Read and Automatic Driven» section. Do not modify any files in third_party/vessel_tok

Model and sampling follow official functions (via the same runtime adaptation in vt_edm.py: 7-class category table, freeze main_paper autoencoder SHA256 verification, vt_fast equivalent replacement):
  - Loading: its load_diffusion_model_and_optimizer(strict); official Stage 2a has no EMA, checkpoints contain only model_state_dict, load directly.
  - Sampling: its EDMPrecond.sample(cond_dict={"category": category_id}, batch_seeds=..., node_sampler=None, cond_on="category")
    = official edm_sampler (Heun 18 steps, σ ∈ [0.002, 80], ρ 7, S_churn 0), category-conditioned via category embedding, no classifier-free guidance (officially not available).
    Each sample uses a torch.Generator (official StackedRandomGenerator), seed value computed as sha1(vt-edm-x, anatomy, s, i)
    (Official inference uses 0..N−1; only swap seed values to enable independent train s = 100 / val s = 200 streams without affecting distribution).
    Batch size affects only speed (independent generator per sample; forward pass within batch is sample-wise independent).
  - Decoding: ae.decode(latent_code, coordinates, mask=None)["field_out"], logit > 0 indicates interior (as in official run_chunked_inference / save_marching_cubes_mesh)
    threshold with latent_mask = None), skip 256³ grid, directly query at donor voxel centers (same as vt_recon.py --paper decoding protocol),
    i.e. VesselTok early reconstruction configuration vesseltok_<tier>_pseudor main stream: original shape preserved, no connected components retained).
  - Donor (§82.42.88, Clause 1): Sample one case from the anatomy G1 training list (split.json "train", 3,561 cases of this anatomy) using sha1(vt-donor, anatomy, s, i).
    Donor normalization = its official load_scaled_vtp protocol (center = donor centerline.vtp bounding box center, scale = maximum half-length, mm), donor voxel spacing taken from mixed bank.
    Query region = official decode cube [-1, 1]³ back to mm: center ± scale; voxel i center at i·spacing mm (bank clipping grid convention, same as vt_recon).
  - Save grid = foreground bounding box expanded by 8 voxels (same as OccNet / TrIND / this method), grid_lo is the donor voxel coordinate system index; foreground empty → mask_vox 0, counted as invalid, no sampling correction.
record fields same as onu_gen.py (for gen_eval.validity_pre / Ctx.add): n_anchor records 1, tube_ext_mm = mask bounding box, finite = latent code finite.
Output <out>/samples_s<shard>.jsonl, <out>/u_sample/masks/<sid>.npz, <out>/z/<sid>.npy (512 × 4 latent code).

Usage (vesseltok environment; VT_DATA=data/vesseltok_mix ARBOR_BANK=data/mixed_bank_v1):
  python vt_edm_gen.py --gpu 0 --arm paper5166 --ckpt diff_model_epoch_5166.pth --stage tau --s 100 --out DIR --counts '{"airway":179,...}' --shard 0
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", required=True); ap.add_argument("--arm", required=True); ap.add_argument("--ckpt", required=True)
ap.add_argument("--stage", default="tau", choices=["tau", "val"]); ap.add_argument("--s", type=int, default=100)
ap.add_argument("--out", type=Path, required=True); ap.add_argument("--counts", required=True, help="{’anatomy’: ’sample count’}")
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--batch", type=int, default=64, help="EDM sampling batch (affects only speed)")
ap.add_argument("--chunk", type=int, default=1 << 18, help="Number of query points per decoding step (affects only speed and memory usage)")
ap.add_argument("--mem-frac", type=float, default=0.0, help="when >0, torch.cuda.set_per_process_memory_fraction (for small batch memory limit)")
ap.add_argument("--expect-epoch", type=int, default=-1, help="checkpoint epoch validation when ≥0")
ap.add_argument("--m", type=int, required=True, help="Candidate index (≥ 1; m = 0 for original vt_edm_gen sample)")
G = ap.parse_args()
assert G.m >= 1, G.m
G.out = G.out.resolve()                                                 # vt_edm module-level chdir to third_party/vessel_tok, must first convert to absolute path

HERE = Path(__file__).resolve().parent
BANK = Path(os.environ.get("ARBOR_BANK", HERE.parents[2] / "data/mixed_bank_v1")).resolve()
sys.argv = [str(HERE / "vt_edm.py"), "sample", "--gpu", str(G.gpu), "--arm", G.arm, "--ckpt", G.ckpt]
sys.path.insert(0, str(HERE))
import vt_edm as VE                                                     # noqa: E402  module level: set CUDA_VISIBLE_DEVICES, 7 classes, load config
import numpy as np                                                      # noqa: E402
import torch                                                            # noqa: E402
import pyvista as pv                                                    # noqa: E402

RDT = VE.RDT; AN_ORDER = VE.AN_ORDER; MARGIN = 8


def seed_of(*parts):
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def save_mask(path, P, **extra):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape), **extra); tmp.replace(path)


def donor_norm(uid):
    raw = pv.read(str(VE.DATA / "centerlines" / f"{VE.STEMS[uid]}.vtp")); b = np.asarray(raw.bounds, np.float64)
    ctr = np.array([(b[1] + b[0]) / 2, (b[3] + b[2]) / 2, (b[5] + b[4]) / 2])
    return ctr, float(max(b[1] - b[0], b[3] - b[2], b[5] - b[4]) / 2.0)


@torch.inference_mode()
def main():
    counts = json.loads(G.counts)
    VE.check_gpu(); VE.install()
    if G.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(G.mem_frac, 0)
    RDT.set_reproducible_seed(42)
    dev = torch.device("cuda"); cfg = VE.cfg
    ae, im_ckpt_dir, _ = VE.setup_ae_checked(cfg, dev)
    model, _ = RDT.create_diff_model_and_optim(cfg=cfg, device=dev, create_optim=False)
    ep = RDT.load_diffusion_model_and_optimizer(cfg=cfg, model=model, optimizer=None, loss_scaler=None, resume_ckpt_name=G.ckpt,
                                                im_ckpt_dir=im_ckpt_dir) - 1
    ck_path = Path(RDT.get_diffusion_checkpoint_dir(cfg=cfg, im_ckpt_dir=im_ckpt_dir)) / G.ckpt
    if G.expect_epoch >= 0:
        assert ep == G.expect_epoch, (ep, G.expect_epoch)
    model.to(dev).eval(); ae.eval()
    print(f"[Load] {ck_path} epoch {ep}; class {dict(VE.ES.category_id_to_name)}", flush=True)
    split = json.loads(VE.SPLIT.read_text())
    (G.out / "u_sample" / "masks").mkdir(parents=True, exist_ok=True); (G.out / "z").mkdir(exist_ok=True)
    logf = G.out / f"samples_s{G.shard:02d}.jsonl"
    done = {json.loads(l)["sid"] for l in open(logf)} if logf.exists() else set()
    for an, n in counts.items():
        cid = AN_ORDER.index(an); train = split["train"][an]
        todo = [i for i in range(n) if f"{G.stage}_{an}_t1_{i:04d}" not in done]
        print(f"{an}(class {cid}): {n} items, pending {len(todo)}; donor pool {len(train)}", flush=True)
        for b0 in range(0, len(todo), G.batch):
            ids = todo[b0:b0 + G.batch]; t0 = time.monotonic()
            seeds = torch.tensor([seed_of("vt-edm-x", an, G.s, i, G.m) for i in ids], dtype=torch.int64, device=dev)
            Z, lmask = model.sample(cond_dict={"category": torch.full((len(ids),), cid, dtype=torch.long, device=dev)},
                                    node_sampler=None, batch_seeds=seeds, cond_on="category")
            assert lmask is None
            t_s = (time.monotonic() - t0) / len(ids)
            for k, i in enumerate(ids):
                t1 = time.monotonic(); sid = f"{G.stage}_{an}_t1_{i:04d}"
                donor = train[int(np.random.default_rng(seed_of("vt-donor", an, G.s, i, G.m)).integers(len(train)))]
                ctr, scale = donor_norm(donor)
                sp = np.load(BANK / f"{donor}.npz")["spacing"].astype(np.float64)
                z = Z[k:k + 1].float(); fin = bool(torch.isfinite(z).all())
                np.save(G.out / "z" / f"{sid}.npy", z[0].cpu().numpy().astype(np.float32))
                rec = dict(sid=sid, an=an, uid=None, donor=donor, s=G.s, i=i, m=G.m, stage=G.stage, seed_x=seed_of("vt-edm-x", an, G.s, i, G.m),
                           generator="vesseltok_edm_official", ckpt=str(ck_path), ckpt_epoch=ep, threshold="logit>0", spacing=sp.tolist(),
                           donor_center_mm=ctr.round(4).tolist(), donor_scale_mm=round(scale, 4), finite=fin, n_anchor=1,
                           z_absmax=float(z.abs().max()) if fin else None, t_sample_per=round(t_s, 3))
                nzv = np.zeros((0, 3), np.int64)
                if fin:
                    ilo = np.floor((ctr - scale) / sp).astype(np.int64); ihi = np.ceil((ctr + scale) / sp).astype(np.int64)
                    shp = tuple(int(x) for x in (ihi - ilo + 1)); N = int(np.prod(shp)); occ = torch.zeros(N, dtype=torch.bool, device=dev)
                    ilo_t = torch.as_tensor(ilo, dtype=torch.float64, device=dev); sp_t = torch.as_tensor(sp, dtype=torch.float64, device=dev)
                    c_t = torch.as_tensor(ctr, dtype=torch.float64, device=dev); s1, s2 = shp[1] * shp[2], shp[2]
                    for lo in range(0, N, G.chunk):
                        hi = min(lo + G.chunk, N); idx = torch.arange(lo, hi, dtype=torch.int64, device=dev)
                        ijk = torch.stack([idx // s1, (idx % s1) // s2, idx % s2], 1).to(torch.float64)
                        q = (((ijk + ilo_t[None]) * sp_t[None] - c_t[None]) / scale).float()[None]
                        occ[lo:hi] = ae.decode(z, q, None)["field_out"].squeeze(-1)[0] > 0
                    P = occ.view(shp).cpu().numpy(); nzv = np.argwhere(P); rec["query_shape"] = list(shp)
                if len(nzv):
                    a0 = np.maximum(nzv.min(0) - MARGIN, 0); a1 = nzv.max(0) + 1 + MARGIN
                    Q = np.zeros(tuple(int(x) for x in (a1 - a0)), bool)
                    b1 = np.minimum(a1, P.shape)
                    Q[tuple(slice(0, int(b1[d] - a0[d])) for d in range(3))] = P[tuple(slice(int(a0[d]), int(b1[d])) for d in range(3))]
                    ext = ((nzv.max(0) - nzv.min(0) + 1) * sp).tolist(); grid_lo = (ilo + a0).tolist()
                    save_mask(G.out / "u_sample" / "masks" / f"{sid}.npz", Q, spacing=sp, donor=donor, grid_lo=np.asarray(grid_lo, np.int64))
                    rec.update(grid_lo=grid_lo, grid_shape=list(Q.shape), mask_vox={"u_sample": int(P.sum())}, mask_ext_mm=ext,
                               mask_ext_mm_by={"u_sample": ext}, tube_ext_mm=ext)
                else:
                    rec.update(grid_lo=None, grid_shape=None, mask_vox={"u_sample": 0}, mask_ext_mm=[0.0, 0.0, 0.0],
                               mask_ext_mm_by={"u_sample": [0.0, 0.0, 0.0]}, tube_ext_mm=[0.0, 0.0, 0.0], empty=True)
                rec["t_decode"] = round(time.monotonic() - t1, 2); rec["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                with open(logf, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(sid, donor, rec["mask_vox"]["u_sample"], rec.get("query_shape"), rec["t_decode"], rec["peak_gib"], flush=True)
    print("GEN_DONE", flush=True)


if __name__ == "__main__":
    main()
