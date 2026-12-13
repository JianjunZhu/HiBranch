#!/usr/bin/env python3
"""E3 × DeepSDF Official: fit latent code only from observed portion → decode complete shape → mask (EXPERIMENT_LOG §82.42.156 pre-registered).

  freeze official arm (deepsdf_official, z = 256, 2000th round latest.pth) without retraining.
  Sample: Primary Protocol = §82.42.156 Append A2 (official_t_samples): Official holdout cases are generated on the observation grid, discarded within H⁺, retained to H based on proximity to the observation surface
    External points serve only as free-space hinges in §6.3 of the paper. The original pre-registration make_samples (D_obs pairs ±η + voxel centers) and the added A1 (+ hinges) are validated in the complete observation kernel
    Degenerates into a large cluster, negative result retained (function stays in this file, no longer used in main arm).
  Coordinate system: official normalization of the complete ground truth grid (same as ds_decode.official_norm; follows paper-specified coordinate system).
  Fitting: official reconstruct.py's reconstruct(), with parameters taken from __main__ original values (800 steps, N(0, 0.01²), truncation 0.1, 8000 points, lr 5e-3, l2reg).
  Decode: ds_decode.py same (original cropped box all voxel centers → normalize → decode_sdf → SDF < 0), no connected component processing.
Usage (nnunet_v4; first set CUDA_VISIBLE_DEVICES):
  python e3_ad_deepsdf.py run --split sel_ref [--only cid,...] [--workers-tag w0] launch one process per worker, claim-based assignment
  python e3_ad_deepsdf.py normcheck Val several case checks for consistency between official normalization and frozen arm codes
"""
import argparse, importlib.util, json, os, random, sys, time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "third_party/DeepSDF"
sys.path.insert(0, str(ROOT / "experiments/repr")); sys.path.insert(0, str(ROOT / "experiments/baselines/official")); sys.path.insert(0, str(DS))
import e3_ad_common as A                                                      # noqa: E402
from off_common import mask_to_mesh, voxel_centers_mm                         # noqa: E402

EXP = ROOT / "outputs/baselines/deepsdf_official/resume_pack_e2000"
SPECS = EXP / "config/specs.json"
CKPT = EXP / "state/ModelParameters/latest.pth"
if os.environ.get("HIBRANCH_DEEPSDF_EXP"):
    EXP = Path(os.environ["HIBRANCH_DEEPSDF_EXP"]).resolve()
    SPECS, CKPT = EXP / "specs.json", EXP / "ModelParameters/latest.pth"
N_SURF = 62_500; N_VOL = 125_000; N_DENSE = 2_000_000; CHUNK = 1 << 20
N_FREE = 250_000                                                               # Free space point position = official PreprocessMesh -t distribution (§82.42.156 Appendix A1)
ITERS, STAT, CLAMP, NUM_SAMPLES, LR, L2REG = 800, 0.01, 0.1, 8000, 5e-3, True   # official reconstruct.py __main__ original value


def official_norm_from_verts(v):
    """BoundingCubeNormalization(fitToUnitSphere, buffer 1.03) same (ds_decode.official_norm, fp32)."""
    v = np.asarray(v, np.float32)
    c = ((v.max(0) + v.min(0)) / np.float32(2.0)).astype(np.float32)
    s = np.float32(np.linalg.norm(v - c, axis=1).max().astype(np.float32) * np.float32(1.03))
    return c, s


def area_sample(v, f, n, rng):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(b - a, c - a); area = 0.5 * np.linalg.norm(cr, axis=1)
    fi = rng.choice(len(f), n, p=area / area.sum())
    r1 = np.sqrt(rng.random(n)); r2 = rng.random(n)
    p = (1 - r1)[:, None] * a[fi] + (r1 * (1 - r2))[:, None] * b[fi] + (r1 * r2)[:, None] * c[fi]
    nrm = cr[fi] / np.maximum(np.linalg.norm(cr[fi], axis=1, keepdims=True), 1e-12)
    return p, nrm


def make_samples(case, cid):
    """Return official format [pos(N,4), neg(M,4)] (unnormalized mm) and diagnosis."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(A.seed_of(cid)); O, Hd, Dobs, sp = case["O"], case["Hd"], case["Dobs"], case["sp"]
    v, f = mask_to_mesh(O, sp)
    eta = 0.5 * float(sp.min())
    p, n = area_sample(v, f, N_SURF, rng)
    keep = ~A.in_mask(Hd, p, sp)
    p, n = p[keep], n[keep]
    sa = np.concatenate([np.c_[p + eta * n, np.full(len(p), eta)], np.c_[p - eta * n, np.full(len(p), -eta)]])
    idx = np.flatnonzero(Dobs.ravel())
    if len(idx) > N_VOL:
        idx = np.sort(rng.choice(idx, N_VOL, replace=False))
    ijk = np.stack(np.unravel_index(idx, Dobs.shape), 1)
    q = ijk * sp[None]
    dense, _ = area_sample(v, f, N_DENSE, rng)
    d, _ = cKDTree(dense).query(q, workers=2)
    sgn = np.where(O.ravel()[idx], -1.0, 1.0)
    sb = np.c_[q, sgn * d]
    allp = np.concatenate([sa, sb])
    pos = allp[allp[:, 3] >= 0]; neg = allp[allp[:, 3] < 0]
    diag = dict(n_surf_kept=int(keep.sum()), n_surf_drop_H=int((~keep).sum()), n_vol=int(len(idx)), n_Dobs=int(Dobs.sum()),
                n_pos=int(len(pos)), n_neg=int(len(neg)), eta_mm=eta, n_faces=int(len(f)))
    return pos, neg, diag


def free_space(case, cid, v, f, cc, ss):
    """Appendix A1: Free-space observations in Section 6.3. Observation points are generated on the observation mesh according to the distribution from official PreprocessMesh -t (normalized coordinates):
    45/50 of surface points with N(0, 0.05) and N(0, 0.0005) noise equally, 5/50 from [-1, 1]³ uniform; total 250,000), discard those falling in O⁺ (already covered by SDF sample)
    Points in H⁺ (missing region, no supervision); all others subject only to hinge constraints of "not inside" (when f < 0) |f|), Do not provide distance value. Return mm coordinates."""
    rng = np.random.default_rng(A.seed_of(cid) + 1)
    n_near = int(45 * N_FREE / 50) // 2; n_uni = N_FREE - 2 * n_near
    s1 = (area_sample(v, f, n_near, rng)[0] - cc) / ss; s2 = (area_sample(v, f, n_near, rng)[0] - cc) / ss
    q = np.concatenate([s1 + rng.normal(0, np.sqrt(0.05), s1.shape), s2 + rng.normal(0, np.sqrt(0.0005), s2.shape), rng.uniform(-1, 1, (n_uni, 3))])
    qm = q * float(ss) + cc.astype(np.float64)
    drop_O = A.in_mask(case["Od"], qm, case["sp"]); drop_H = A.in_mask(case["Hd"], qm, case["sp"]) & ~drop_O
    keep = ~(drop_O | drop_H)
    return qm[keep], dict(n_free=int(keep.sum()), n_free_drop_Oplus=int(drop_O.sum()), n_free_drop_H=int(drop_H.sum()))


def reconstruct_fs(decoder, num_iterations, latent_size, test_sdf, free_xyz, stat, clamp_dist, num_samples=30000, lr=5e-4, l2reg=False):
    """official reconstruct.py::reconstruct line-by-line copy, only add the free-space term from Section §6.3 of the paper (at each step, sample additionally num_samples free-space points),
    loss += mean(|clamp(f)| · [f < 0]). The rest (learning rate schedule, initial value, sampling, truncation, L2 regularization) is identical to the official implementation."""
    import torch, deep_sdf

    def adjust_learning_rate(initial_lr, optimizer, num_iterations, decreased_by, adjust_lr_every):
        lr = initial_lr * ((1 / decreased_by) ** (num_iterations // adjust_lr_every))
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

    decreased_by = 10
    adjust_lr_every = int(num_iterations / 2)
    latent = torch.ones(1, latent_size).normal_(mean=0, std=stat).cuda()
    latent.requires_grad = True
    optimizer = torch.optim.Adam([latent], lr=lr)
    loss_num = 0
    loss_l1 = torch.nn.L1Loss()
    nfree = free_xyz.shape[0]
    for e in range(num_iterations):
        decoder.eval()
        sdf_data = deep_sdf.data.unpack_sdf_samples_from_ram(test_sdf, num_samples).cuda()
        xyz = sdf_data[:, 0:3]
        sdf_gt = sdf_data[:, 3].unsqueeze(1)
        sdf_gt = torch.clamp(sdf_gt, -clamp_dist, clamp_dist)
        adjust_learning_rate(lr, optimizer, e, decreased_by, adjust_lr_every)
        optimizer.zero_grad()
        latent_inputs = latent.expand(num_samples, -1)
        inputs = torch.cat([latent_inputs, xyz], 1).cuda()
        pred_sdf = decoder(inputs)
        if e == 0:
            pred_sdf = decoder(inputs)
        pred_sdf = torch.clamp(pred_sdf, -clamp_dist, clamp_dist)
        loss = loss_l1(pred_sdf, sdf_gt)
        if nfree:                                                                          # Paper free space term (new; identical to official original formula when no hinge points)
            fx = free_xyz[torch.randint(0, nfree, (num_samples,))].cuda()
            pf = torch.clamp(decoder(torch.cat([latent.expand(num_samples, -1), fx], 1)), -clamp_dist, clamp_dist)
            loss = loss + torch.mean(torch.relu(-pf))
        if l2reg:
            loss += 1e-4 * torch.mean(latent.pow(2))
        loss.backward()
        optimizer.step()
        loss_num = loss.cpu().data.numpy()
    return loss_num, latent


def official_t_samples(case, cid, cc, ss):
    """§82.42.156 Additional A2 (Main Agreement): Distribution of holdout case data sampling (PreprocessMesh -t: 112,500 uniformly distributed surface points, each augmented with N(0, 0.05))
    N(0, 0.0005) perturbation once [normalized coordinates], another 25,000 uniform points in [-1, 1]³; total 250,000), generated on the observation grid, SDF = signed distance to observation grid
    (Nearest neighbor of 2,000,000 uniformly distributed area points on the grid; symbol = the voxel belongs to O). Missing region handling (no assertion made about H):
      Fall into H⁺ → discard; in O and closer to H than to observation surface (closest surface may be truncation surface) → discard;
      Outside O and closer to H than to the observation surface (distance value would consider H as empty) → free-space hinge only for paper (not internal), no distance value given.
    H is empty when perfectly matching the official holdout case (level 3 check: complete observation reproduces frozen arm at holdout level). Return pos, neg (mm + SDF mm) and hinge point (mm)."""
    from scipy.spatial import cKDTree
    O, Hd, H, sp = case["O"], case["Hd"], case["H"], case["sp"]; rng = np.random.default_rng(A.seed_of(cid))
    v, f = mask_to_mesh(O, sp)
    n_near = 112_500; n_uni = 250_000 - 2 * n_near                                    # Official -t: 45/50 near surface (two perturbations once each) + 5/50 uniform
    s = (area_sample(v, f, n_near, rng)[0] - cc) / ss
    q = np.concatenate([s + rng.normal(0, np.sqrt(0.05), s.shape), s + rng.normal(0, np.sqrt(0.0005), s.shape), rng.uniform(-1, 1, (n_uni, 3))])
    qm = q * float(ss) + cc.astype(np.float64)
    dense, _ = area_sample(v, f, N_DENSE, rng)
    d, _ = cKDTree(dense).query(qm, workers=2)
    ins = A.in_mask(O, qm, sp); sdf = np.where(ins, -d, d)
    if H.any():
        dH, _ = cKDTree(np.argwhere(H) * sp[None]).query(qm, workers=2)
    else:
        dH = np.full(len(qm), np.inf)
    inHd = A.in_mask(Hd, qm, sp)
    drop = inHd | (ins & (dH < d))
    hinge = (~drop) & (~ins) & (dH < d)
    lab = (~drop) & (~hinge)
    allp = np.c_[qm[lab], sdf[lab]]
    pos = allp[allp[:, 3] >= 0]; neg = allp[allp[:, 3] < 0]
    diag = dict(n_total=int(len(qm)), n_drop_Hplus=int(inHd.sum()), n_drop_inside_nearH=int((drop & ~inHd).sum()), n_hinge=int(hinge.sum()),
                n_pos=int(len(pos)), n_neg=int(len(neg)), n_faces=int(len(f)))
    return pos, neg, qm[hinge], diag


def load_decoder():
    import torch
    import deep_sdf.workspace as ws
    specs = json.load(open(SPECS))
    arch = __import__("networks." + specs["NetworkArch"], fromlist=["Decoder"])
    dec = torch.nn.DataParallel(arch.Decoder(specs["CodeLength"], **specs["NetworkSpecs"]))
    st = torch.load(CKPT, map_location="cpu")
    dec.load_state_dict(st["model_state_dict"])
    return dec.module.cuda(), int(st["epoch"]), int(specs["CodeLength"])


def official_reconstruct():
    spec = importlib.util.spec_from_file_location("ds_reconstruct", DS / "reconstruct.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.reconstruct


def one(split, c, dec, epoch, D, recon):
    import torch, deep_sdf
    cid, uid = c["cid"], c["uid"]; t0 = time.monotonic(); seed = A.seed_of(cid)
    case = A.load_case(split, cid)
    L, spL = A.full_mask(uid); assert L.shape == case["shape"] and np.allclose(spL, case["sp"])
    vL, _ = mask_to_mesh(L, spL); cc, ss = official_norm_from_verts(vL)
    pos, neg, fr, diag = official_t_samples(case, cid, cc, ss); t1 = time.monotonic()
    to_t = lambda a: torch.from_numpy(np.c_[(a[:, :3] - cc[None].astype(np.float64)) / float(ss), a[:, 3] / float(ss)].astype(np.float32))
    data = [to_t(pos), to_t(neg)]
    random.seed(seed); np.random.seed(seed % (2 ** 32)); torch.manual_seed(seed)
    data[0] = data[0][torch.randperm(data[0].shape[0])]; data[1] = data[1][torch.randperm(data[1].shape[0])]   # Official __main__
    frt = torch.from_numpy(((fr - cc[None].astype(np.float64)) / float(ss)).astype(np.float32))
    err, lat = reconstruct_fs(dec, ITERS, D, data, frt, STAT, CLAMP, num_samples=NUM_SAMPLES, lr=LR, l2reg=L2REG)
    t2 = time.monotonic()
    z = lat.detach().reshape(-1).cpu().numpy().astype(np.float32)
    cd = OUT_ARM(split) / "codes"; cd.mkdir(parents=True, exist_ok=True)
    np.savez(cd / f"{cid}.npz", z=z, center=cc, scale=np.float32(ss))
    dec.eval(); sh = case["shape"]; sp = case["sp"]; n = int(np.prod(sh)); out = np.zeros(n, bool)
    latc = torch.from_numpy(z).cuda()[None]
    with torch.no_grad():
        for lo in range(0, n, CHUNK):
            hi = min(lo + CHUNK, n)
            q = torch.from_numpy(((voxel_centers_mm(sh, sp, lo, hi) - cc.astype(np.float64)) / float(ss)).astype(np.float32)).cuda()
            out[lo:hi] = (deep_sdf.utils.decode_sdf(dec, latc, q).squeeze(1) < 0).cpu().numpy()
    P = out.reshape(sh)
    A.save_mask(OUT_ARM(split) / "masks" / f"{cid}_k0.npz", P)
    O = case["O"]
    rec = dict(cid=cid, uid=uid, an=c["an"], tier=c["tier"], ok=True, loss=float(err), z_norm=float(np.linalg.norm(z)), ckpt_epoch=epoch,
               center=[float(x) for x in cc], scale=float(ss), seed=seed, vox_P=int(P.sum()), vox_O=int(O.sum()),
               dice_vs_O=round(2.0 * float((P & O).sum()) / max(1, int(P.sum() + O.sum())), 5), t_prep=round(t1 - t0, 1),
               t_fit=round(t2 - t1, 1), t_dec=round(time.monotonic() - t2, 1), **diag)
    return rec


def OUT_ARM(split):
    return A.OUT / "runs" / split / "deepsdf"


def cmd_run(a):
    import torch
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") != "", "Set CUDA_VISIBLE_DEVICES first"
    dec, epoch, D = load_decoder(); recon = official_reconstruct()
    arm = OUT_ARM(a.split); arm.mkdir(parents=True, exist_ok=True)
    done = set()
    if (arm / "meta.jsonl").exists():
        done = {json.loads(l)["cid"] for l in open(arm / "meta.jsonl") if json.loads(l).get("ok")}
    for c in A.cases(a.split, a.only):
        if c["cid"] in done or not A.claim(arm / "claims", c["cid"]):
            continue
        try:
            rec = one(a.split, c, dec, epoch, D, recon)
        except Exception as e:                                                  # noqa: BLE001
            import traceback
            rec = dict(cid=c["cid"], ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1200:])
        rec["pid"] = os.getpid()
        A.append_jsonl(arm / "meta.jsonl", rec)
        print(json.dumps({k: rec.get(k) for k in ("cid", "ok", "loss", "z_norm", "dice_vs_O", "n_pos", "n_neg", "t_prep", "t_fit", "t_dec", "error")},
                         ensure_ascii=False), flush=True)


def cmd_normcheck(a):
    """Compare recomputed upstream normalization with frozen codes/<uid>.npz for the first n distinct validation UIDs in case order."""
    seen = []; base = ROOT / "outputs/baselines/deepsdf_official/codes"
    for c in A.cases("val"):
        if c["uid"] in seen:
            continue
        seen.append(c["uid"])
        L, sp = A.full_mask(c["uid"]); v, _ = mask_to_mesh(L, sp); cc, ss = official_norm_from_verts(v)
        r = np.load(base / f"{c['uid']}.npz")
        print(c["uid"][:40], "Δc", np.abs(cc - r["center"]).max(), "Δs/s", abs(float(ss) - float(r["scale"])) / float(r["scale"]), flush=True)
        if len(seen) >= a.n:
            break


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "normcheck"]); ap.add_argument("--split", default="sel_ref", choices=list(A.SPLITS))
    ap.add_argument("--only", default=""); ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    cwd = os.getcwd(); os.chdir(DS)                                             # Import the upstream package from the repository directory
    try:
        (cmd_run if a.cmd == "run" else cmd_normcheck)(a)
    finally:
        os.chdir(cwd)


if __name__ == "__main__":
    main()
