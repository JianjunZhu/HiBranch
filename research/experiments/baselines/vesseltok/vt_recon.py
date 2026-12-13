#!/usr/bin/env python3
"""B1 VesselTok reconstruction (EXPERIMENT_LOG §82.42.2): trained model → Val per case → bank reference mesh mask, one copy for each of two radius protocols.

Each case: (model, encoding, decoding call original functions; only coordinate mapping and post-processing are handled in this script):
  Input: vtp file exported by vt_prep.py, loaded and normalized via its `load_scaled_vtp` function (center = center of bounding box of centerline, scale = maximum half-length).
  2. Encoding: its `model.encode`, main protocol follows its inference code (train_val.inference → create_chunked_prediction_grid): FPS random start,
     Latent code takes **posterior sampling** from encoder_dict['x']; for reproducibility, before encoding each case, set torch.manual_seed(42 + crc32(uid) % 10⁶) (inference only sets seed once at the beginning to 42).
     --latent mean as sensitivity protocol (FPS fixed origin + posterior mean): on small-batch checkpoint, the measured mean latent code on both grids has logit < 0,
     Sampling latent code only provides positive logit on the reference foreground, so "mean is not worse" does not hold; not main protocol.
     latent code 512 × 4 as fp32 written directly to bitstream file streams/<uid>.bin (8192 B).
  3. Decoding: read the latent code from the bitstream file, with `model.decode` applied at the center of each voxel in the pruned mesh (voxel i center at i·spacing mm),
     map to its normalized coordinates) to compute logit; logit > 0 indicates inner (its threshold, train_val.py:47).
  Two radius protocols (PLAN Section 3.1 "True Radius" and "Pseudo Radius" in paper):
       realr: The previous step's occupancy serves as a mask. The model is trained on the true lumen along path B with a learned lumen radius; no ground truth radius is provided during decoding.
       pseudor: the representation in the paper is "centerline + fixed pseudoradius 0.016 (normalized units)". Take the skeleton of realr mask (skimage Lee, same as its
                 skeletonized extract_surface as the centerline reconstructed by VesselTok, expanded by pseudo-radius r = 0.016 × scale (mm)
                 (Physical distance from voxel center to skeleton voxel center ≤ r.
     Apply keep_components for both protocols (same connected components retention as this method and per-case INR; threshold set to block constant).
     --save-nokc saves realr without KC as a "raw" copy (Section 7.3 of the inventory report).
  --ref-pseudor: reference arm "store alternative reference arm by directly expanding center line according to pseudo-radius" (without VesselTok, i.e., pseudo-radius protocol reaches upper limit),
     Distance calculated precisely along segments (KD-tree with points sampled at ≤0.05 mm step along the segment).

Output (one directory per arm, per eval_masks.py convention):
  outputs/baselines/vesseltok_<tier>_<protocol>/masks/<uid>.npz   bits = np.packbits(mask.ravel()), shape
  outputs/baselines/vesseltok_<tier>_<protocol>/bytes.jsonl       uid, ds, scalar count = token count × token dimension = 2048, bytes = 4 × scalar count, ok, and diagnostic quantities
Diameter: number of latent codes (2048 fp32 = 8192 B, as defined in the task book); normalization requires additionally 4 floats (3 center + 1 scale), single column n_norm_scalars / bytes_with_norm.
--model-type (§82.42.59 capacity-tier, 2026-10-15): the values 512 × 4 / 2048 / 8192 are the default for l4; other tiers follow 512 × latent_dim.
Must run in conda environment vesseltok.
"""
from __future__ import annotations

import argparse, json, os, sys, time, traceback
from pathlib import Path

ROOT = Path(os.environ.get("ARBOR_ROOT", Path(__file__).resolve().parents[3])).resolve()   # Default value unchanged
VT = ROOT / "third_party" / "vessel_tok"
DATA = Path(os.environ.get("VT_DATA", ROOT / "data/vesseltok_mix")).resolve()
PSEUDO_R = 0.016               # its occupancy_radius (configs/base_config.yaml), the fixed pseudo-radius from the paper


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True, help="training run name (runs/<arm>/)")
    p.add_argument("--tier", required=True, help="output name: outputs/baselines/vesseltok_<tier>_<protocol>")
    p.add_argument("--ckpt", default="best_model.pth")
    p.add_argument("--uids-file", type=Path, default=DATA / "lists/val704.txt")
    p.add_argument("--shard", type=int, default=0); p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--radius-channel", action="store_true")
    p.add_argument("--save-nokc", action="store_true")
    p.add_argument("--paper", action="store_true",
                   help="§82.42.38 Rectification Two (--target paper training model): model trained on ’centerline + fixed pseudo-radius 0.016’, whose decoding occupies "
                        "(logit > 0) is inherently a pseudoradius tube. main line vesseltok_<tier>_pseudor = occupies original, no keep_components; "
                        "Save results with KC separately as vesseltok_<tier>_pseudor_kc. Skip realr. Use --save-skel for additional skeleton outputs "
                        "_pseudor_skel (original Lee skeleton expanded by 0.016 × scale, no KC) and _pseudor_skel_kc (KC → skeleton expansion → KC)."
                        "--ref-pseudor writes the input centerline with pseudo-radii to vesseltok_ref_inputcl_pseudor_nokc without KC")
    p.add_argument("--save-skel", action="store_true", help="Valid only under --paper, see above")
    p.add_argument("--ref-pseudor", action="store_true", help="Simultaneously write reference arm vesseltok_ref_inputcl_pseudor")
    p.add_argument("--only-ref", action="store_true", help="Only reference arm (no model loading, no GPU usage)")
    p.add_argument("--chunk", type=int, default=1 << 19)
    p.add_argument("--latent", choices=["sample", "mean"], default="sample",
                   help="sample: its inference protocol (FPS random start + posterior sampling, per case fixed seed); mean: FPS fixed start + posterior mean (sensitivity)")
    p.add_argument("--out-root", type=Path, default=ROOT / "outputs/baselines")
    p.add_argument("--model-type", default="kl_d256_m512_l4", choices=[f"kl_d256_m512_l{c}" for c in (1, 2, 4, 8, 16)],
                   help="Choose a VesselTok configuration from kl_d256_m512_l{1,2,4,8,16}. Only latent_dim varies. The default is l4."
                        "Latent code shape: 512 × latent_dim, n_scalars = 512 × latent_dim, bitstream: 4 × n_scalars bytes")
    return p.parse_args()


A = parse()
TOK, TDIM = 512, int(A.model_type.rsplit("_l", 1)[1])          # Token count, token dimension (default: 512 × 4)
NSC = TOK * TDIM
# When the module is imported, it reads sys.argv.dotlist: only includes items related to model construction and inference, with paths pointing to this project
sys.argv = [sys.argv[0], f"im_configs.model.model_type={A.model_type}", "im_configs.training.model_name=vessel_tok",
            "im_configs.training.is_baseline=false", "im_configs.wandb.wandb_mode=disabled",
            f"setup.ALL_CENTERLINES_PATH={DATA / 'centerlines'}"]
sys.path.insert(0, str(VT))
sys.path.insert(0, str(ROOT / "experiments/mixed"))
sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                                                  # noqa: E402
from scipy import ndimage as ndi                                                    # noqa: E402
from common import BANK, load_mask                                                  # noqa: E402
from build_bank import ANATOMY                                                      # noqa: E402
from tree_reconstruct import keep_components                                        # noqa: E402

STEMS = json.loads((DATA / "lists/stems.json").read_text())


def keep(m):
    return keep_components(m) if m.any() else m


def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else 2.0 * int((a & b).sum()) / s


def bbox(m, pad, shape):
    nz = np.argwhere(m)
    lo = np.maximum(nz.min(0) - pad, 0); hi = np.minimum(nz.max(0) + pad + 1, shape)
    return tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))


def dilate_skeleton(m, sp, r):
    """Lee skeleton expands by physical radius r (mm): distance from voxel center to nearest skeleton voxel center ≤ r."""
    from skimage.morphology import skeletonize
    out = np.zeros_like(m)
    if not m.any():
        return out, 0
    sl = bbox(m, 1, m.shape)
    sk = skeletonize(m[sl]).astype(bool)
    if not sk.any():
        return out, 0
    full = np.zeros_like(m); full[sl] = sk
    pad = np.ceil(r / sp).astype(int) + 2
    sl2 = bbox(full, pad, m.shape)
    dist = ndi.distance_transform_edt(~full[sl2], sampling=sp)
    out[sl2] = dist <= r
    return out, int(sk.sum())


def tube_from_graph(C, E, sp, shape, r):
    """Expand centerline (segmentation) by radius r (mm): voxel center to segment distance ≤ r (sample points on segment at ≤ 0.05 mm step size, error ≤ 0.025 mm)."""
    from scipy.spatial import cKDTree
    P0, P1 = C[E[:, 0]], C[E[:, 1]]
    L = np.linalg.norm(P1 - P0, axis=1)
    n = np.maximum(np.ceil(L / 0.05).astype(int), 1)
    pts = np.concatenate([P0[i] + np.linspace(0, 1, n[i] + 1)[:, None] * (P1[i] - P0[i]) for i in range(len(E))])
    lo = np.maximum(np.floor((pts.min(0) - r) / sp).astype(int) - 1, 0)
    hi = np.minimum(np.ceil((pts.max(0) + r) / sp).astype(int) + 2, shape)
    out = np.zeros(shape, bool)
    seed = np.zeros(shape, bool)
    ij = np.clip(np.rint(pts / sp).astype(int), 0, np.asarray(shape) - 1)
    seed[ij[:, 0], ij[:, 1], ij[:, 2]] = True
    sl = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    cand = ndi.distance_transform_edt(~seed[sl], sampling=sp) <= r + float(np.linalg.norm(sp))   # Candidate (loose)
    idx = np.argwhere(cand) + lo
    tree = cKDTree(pts)
    d, _ = tree.query(idx * sp, k=1, workers=4)
    inside = idx[d <= r]
    out[inside[:, 0], inside[:, 1], inside[:, 2]] = True
    return out


def write_mask(arm_dir, uid, m):
    (arm_dir / "masks").mkdir(parents=True, exist_ok=True)
    tmp = arm_dir / "masks" / f".{uid}.tmp.npz"
    with open(tmp, "wb") as fh:
        np.savez(fh, bits=np.packbits(m.ravel()), shape=np.asarray(m.shape, np.int64))
    tmp.replace(arm_dir / "masks" / f"{uid}.npz")


def append(path, rec):
    with open(path, "a") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    import pyvista as pv
    uids = [l.strip() for l in open(A.uids_file) if l.strip()][A.shard::A.n_shards]
    out = lambda conv: A.out_root / f"vesseltok_{A.tier}_{conv}"
    ref_dir = A.out_root / ("vesseltok_ref_inputcl_pseudor_nokc" if A.paper else "vesseltok_ref_inputcl_pseudor")
    kc = (lambda m: m) if A.paper else keep                      # --paper: reference arm (pseudo-radius tube ground truth) no connected component preservation
    if A.paper:
        assert not A.save_nokc and not A.radius_channel
        arms = [] if A.only_ref else ["pseudor", "pseudor_kc"] + (["pseudor_skel", "pseudor_skel_kc"] if A.save_skel else [])
    else:
        assert not A.save_skel
        arms = [] if A.only_ref else ["realr", "pseudor"] + (["realr_nokc"] if A.save_nokc else [])
    for c in arms:
        out(c).mkdir(parents=True, exist_ok=True)
    if A.ref_pseudor or A.only_ref:
        ref_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if arms and (out("pseudor") / "bytes.jsonl").is_file():
        done = {json.loads(l)["uid"] for l in open(out("pseudor") / "bytes.jsonl") if "error" not in json.loads(l)}
    if A.only_ref and (ref_dir / "bytes.jsonl").is_file():
        done = {json.loads(l)["uid"] for l in open(ref_dir / "bytes.jsonl") if "error" not in json.loads(l)}

    model = dev = None
    if not A.only_ref:
        import torch
        from environment_setup import load_config
        from implicit_fn_attempt.im_training import train_val as TV            # Import TF32 (same as inference)
        from implicit_fn_attempt.im_dataset.sampling_utils import load_scaled_vtp
        cfg = load_config()
        from implicit_fn_attempt.im_models import vessel_tok as VTM
        import vt_fast
        print("runtime equivalent substitution: ", vt_fast.install(VTM), flush=True)                # Same kernel as training (batch FPS, SDPA)
        dev = torch.device("cuda")
        if A.radius_channel:
            import vt_model_r
            model = vt_model_r.build(cfg)
        else:
            model = TV.create_im_model(cfg)
        ck_dir = DATA / "runs" / A.arm / f"ckpt/occupancy/{A.model_type}_vessel_tok/mixbank/no_aug"
        ck = torch.load(ck_dir / A.ckpt, map_location="cpu", weights_only=False)
        res = model.load_state_dict(ck["model_state_dict"], strict=True)
        assert model.proj.in_features == TDIM and model.num_latents == TOK, (A.model_type, model.proj.in_features)
        assert not res.missing_keys and not res.unexpected_keys, res          # §40.9.1: Tolerance loading = Silent degradation
        model.to(dev).eval()
        meta = dict(ckpt=str(ck_dir / A.ckpt), epoch=int(ck.get("epoch", -1)), best_cl_dice=float(ck.get("best_cl_dice", -1)))
        print(f"loading {meta}", flush=True)

    for n, uid in enumerate(uids, 1):
        if uid in done:
            continue
        t0 = time.monotonic()
        base = dict(uid=uid, ds=uid.split("__")[0], anatomy=ANATOMY[uid.split("__")[0]])
        try:
            d = np.load(BANK / f"{uid}.npz"); sp = d["spacing"].astype(np.float64); L = load_mask(d)
            shape = L.shape
            vtp = DATA / "centerlines" / f"{STEMS[uid]}.vtp"
            raw = pv.read(str(vtp)); P = np.asarray(raw.points, np.float64)
            b = np.asarray(raw.bounds, np.float64)
            ctr = np.array([(b[1] + b[0]) / 2, (b[3] + b[2]) / 2, (b[5] + b[4]) / 2])
            scale = float(max(b[1] - b[0], b[3] - b[2], b[5] - b[4]) / 2.0)
            r_pseudo = PSEUDO_R * scale
            vox = np.argwhere(L).astype(np.float64) * sp
            out_cube = float((np.abs((vox - ctr) / scale) > 1.0).any(1).mean())
            info = dict(n_points_in=int(len(P)), n_anchor=int(len(d["R"])), scale_mm=round(scale, 4),
                        r_pseudo_mm=round(r_pseudo, 4), frac_ref_outside_cube=round(out_cube, 5),
                        n_ref=int(L.sum()), shape=list(shape))
            if A.ref_pseudor or A.only_ref:
                lines = np.asarray(raw.lines).reshape(-1, 3)[:, 1:]
                tube = kc(tube_from_graph(P, lines, sp, shape, r_pseudo))
                write_mask(ref_dir, uid, tube)
                append(ref_dir / "bytes.jsonl", dict(base, n_scalars=None, bytes=None, ok=True, dice=round(dice(tube, L), 6),
                                                     note="Reference: input centerline expanded by pseudo-radius, without VesselTok" + ("; skip KC" if A.paper else ""), **info))
            if A.only_ref:
                print(f"[{n}/{len(uids)}] {uid} ref {time.monotonic()-t0:.1f}s", flush=True)
                continue
            import torch
            mesh = load_scaled_vtp(str(vtp))
            pc = torch.as_tensor(np.asarray(mesh.points), dtype=torch.float32)
            if A.radius_channel:
                pc = torch.cat([pc, torch.as_tensor(np.asarray(raw.point_data["radius"], np.float64) / scale,
                                                    dtype=torch.float32)[:, None]], 1)
            pc = pc[None].to(dev)
            mask0 = torch.zeros(pc.shape[:2], dtype=torch.bool, device=dev)
            import zlib
            seed = 42 + zlib.crc32(uid.encode()) % 1_000_000
            torch.manual_seed(seed)
            with torch.inference_mode():
                if A.latent == "sample":                                       # its inference protocol
                    enc = model.encode(pc, mask=mask0, deterministic_fps=False)
                    z = enc["x"].float().cpu().numpy()                          # (1, 512, 4)
                else:
                    enc = model.encode(pc, mask=mask0, deterministic_fps=True)
                    z = enc["mean"].float().cpu().numpy()
            assert z.shape == (1, TOK, TDIM), z.shape
            sdir = out("pseudor" if A.paper else "realr") / "streams"; sdir.mkdir(exist_ok=True)
            blob = z.astype("<f4").tobytes(); (sdir / f"{uid}.bin").write_bytes(blob)
            back = np.frombuffer((sdir / f"{uid}.bin").read_bytes(), dtype="<f4").reshape(1, TOK, TDIM)
            ok_stream = len(blob) == 4 * NSC and np.array_equal(back, z)
            t1 = time.monotonic()
            # Decoding: latent code read back from bitstream, compute logit at center of all voxels on grid pruned in bank
            zt = torch.as_tensor(back.copy(), device=dev)
            ny, nz = shape[1], shape[2]; N = int(np.prod(shape))
            logit = np.empty(N, np.float32)
            with torch.inference_mode():
                for s in range(0, N, A.chunk):
                    e = min(N, s + A.chunk)
                    f = torch.arange(s, e, device=dev, dtype=torch.int64)
                    ijk = torch.stack([f // (ny * nz), (f // nz) % ny, f % nz], 1).double()
                    q = ((ijk * torch.as_tensor(sp, device=dev) - torch.as_tensor(ctr, device=dev)) / scale).float()
                    logit[s:e] = model.decode(zt, q[None], None)["field_out"].squeeze(-1)[0].float().cpu().numpy()
            t2 = time.monotonic()
            occ = (logit > 0).reshape(shape)
            if A.paper:   # Model output is the pseudo-radius tube. Main row = original occupancy, no KC (§82.42.44 revoked clause); save _kc arm as appendix
                occ_kc = keep(occ)
                t3 = time.monotonic()
                common = dict(base, n_tokens=TOK, token_dim=TDIM, n_scalars=NSC, bytes=4 * NSC, n_norm_scalars=4,
                              bytes_with_norm=4 * NSC + 16, ok=bool(ok_stream), latent=A.latent, seed=seed,
                              stream=f"streams/{uid}.bin", **info, logit_pos_frac=round(float((logit > 0).mean()), 6),
                              logit_nan=int(np.isnan(logit).sum()), enc_sec=round(t1 - t0, 2), dec_sec=round(t2 - t1, 2))
                write_mask(out("pseudor_kc"), uid, occ_kc)
                append(out("pseudor_kc") / "bytes.jsonl", dict(common, conv="pseudor_kc", kc=True, n_pred=int(occ_kc.sum()),
                                                               dice=round(dice(occ_kc, L), 6),
                                                               note="Model decoding occupies → keep_components (Appendix protocol)"))
                msg = f"[{n}/{len(uids)}] {uid} Dice (against true mask) pseudor {dice(occ, L):.3f}(after KC {dice(occ_kc, L):.3f})"
                if A.save_skel:                                                # Auxiliary protocol: original pseudor method (skeleton expanded according to pseudo-radius)
                    sk_pre, _ = dilate_skeleton(occ_kc, sp, r_pseudo)
                    sk_kc = keep(sk_pre)                                       # Same workflow as existing pseudor arm: KC → skeleton expansion → KC
                    write_mask(out("pseudor_skel_kc"), uid, sk_kc)
                    append(out("pseudor_skel_kc") / "bytes.jsonl", dict(common, conv="pseudor_skel_kc", kc=True,
                                                                        n_pred=int(sk_kc.sum()), dice=round(dice(sk_kc, L), 6),
                                                                        note="KC → Lee skeleton re-expansion by pseudo-radius → KC (same as existing pseudor arm process)"))
                    sk_raw, n_skel = dilate_skeleton(occ, sp, r_pseudo)
                    write_mask(out("pseudor_skel"), uid, sk_raw)
                    append(out("pseudor_skel") / "bytes.jsonl", dict(common, conv="pseudor_skel", kc=False, n_pred=int(sk_raw.sum()),
                                                                     n_skel=n_skel, dice=round(dice(sk_raw, L), 6),
                                                                     note="Lee scaffold originally occupied is reinflated by pseudo-radius without any KC (auxiliary protocol)"))
                    msg += f" skel {dice(sk_raw, L):.3f}"
                write_mask(out("pseudor"), uid, occ)                           # Final main line written (continue running based on bytes.jsonl)
                append(out("pseudor") / "bytes.jsonl", dict(common, conv="pseudor", kc=False, n_pred=int(occ.sum()),
                                                            dice=round(dice(occ, L), 6), dice_kc=round(dice(occ_kc, L), 6),
                                                            note="Decoder occupies model (pseudo-radius tube supervision), as-is, no KC (main row)"))
                print(msg + f" pseudo-radius {r_pseudo:.2f}mm, encode {t1-t0:.1f}s, decode {t2-t1:.1f}s, postprocessing {time.monotonic()-t3:.1f}s", flush=True)
                continue
            rr = keep(occ)
            ps_raw, n_skel = dilate_skeleton(rr, sp, r_pseudo)
            ps = keep(ps_raw)
            t3 = time.monotonic()
            common = dict(base, n_tokens=TOK, token_dim=TDIM, n_scalars=NSC, bytes=4 * NSC, n_norm_scalars=4, bytes_with_norm=4 * NSC + 16,
                          ok=bool(ok_stream), latent=A.latent, seed=seed,
                          encoding=("Decay encoder one forward pass: inference protocol (FPS random start + posterior sampling, per case fixed seed), fp32 stored as-is"
                                    if A.latent == "sample" else "Amortized encoder forward pass: FPS fixed start + posterior mean (sensitivity), fp32 stored as-is"),
                          stream=f"streams/{uid}.bin", **info, logit_pos_frac=round(float((logit > 0).mean()), 6),
                          logit_nan=int(np.isnan(logit).sum()), enc_sec=round(t1 - t0, 2), dec_sec=round(t2 - t1, 2),
                          post_sec=round(t3 - t2, 2))
            write_mask(out("realr"), uid, rr)
            append(out("realr") / "bytes.jsonl", dict(common, conv="realr", n_pred=int(rr.sum()),
                                                      dice=round(dice(rr, L), 6), dice_prekeep=round(dice(occ, L), 6)))
            if A.save_nokc:
                write_mask(out("realr_nokc"), uid, occ)
                append(out("realr_nokc") / "bytes.jsonl", dict(common, conv="realr_nokc", n_pred=int(occ.sum()),
                                                               dice=round(dice(occ, L), 6)))
            write_mask(out("pseudor"), uid, ps)
            append(out("pseudor") / "bytes.jsonl", dict(common, conv="pseudor", n_pred=int(ps.sum()), n_skel=n_skel,
                                                        dice=round(dice(ps, L), 6), dice_prekeep=round(dice(ps_raw, L), 6)))
            print(f"[{n}/{len(uids)}] {uid} Dice realr {dice(rr, L):.3f}(before KC {dice(occ, L):.3f}) pseudor {dice(ps, L):.3f} "
                  f"pseudo-radius {r_pseudo:.2f}mm, encode {t1-t0:.1f}s, decode {t2-t1:.1f}s, postprocessing {t3-t2:.1f}s", flush=True)
        except Exception as exc:                                                # noqa: BLE001
            for c in (arms or ["ref"]):
                tgt = ref_dir if c == "ref" else out(c)
                append(tgt / "bytes.jsonl", dict(base, ok=False, error=repr(exc)[:300], tb=traceback.format_exc()[-1500:]))
            print(f"[{n}/{len(uids)}] {uid} FAILED {exc!r}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
