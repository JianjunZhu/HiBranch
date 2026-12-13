#!/usr/bin/env python3
"""E3 × DGCI (128-dim paper setting, freeze main line dgci_anat128_hv0): fit latent code → decode → mask (EXPERIMENT_LOG §82.42.156 pre-registered; modified usage).

  Data (prep_mix_dgci.prep_one current practice, only replace mask with observed O, points constrained to D_obs = O⁺ \\ H⁺):
    surface points = marching cubes vertices (level 0.5, with spacing) not in H⁺, randomly selected 80,000 (not all taken; seed sha1("dgci-surf:<cid>")), normal = gradient of O's EDT-SDF;
    Distance from surface point = current protocol's shell / far / all three types of points inside the box are generated on O, and additional A2 missing region rules §82.42.156 are applied (H⁺ inside discarded; points closer to H than to observed surface are discarded).
              (Original pre-registration "only keep D_obs" v0 version small batch archived at outputs/e3/archive/ad_mini_v0_Dobs/. Normalization = clipping box (same as training).
  fit = heldout_latent.py (same parameters as fit_anat_orchestrator.fit_cmd: 5000 steps, lr 1e-4, batch 32, workers 0, seed 0, randn, bf16).
  decode = dgci_to_masks.one --no-kc, voxel_offset 0 = _hv0 protocol, mask saved compressed npz (same as replacement in dgci_hv0.py).
Usage (nnunet_v4; first set CUDA_VISIBLE_DEVICES): python e3_ad_dgci.py run --split sel_ref [--only cid,...] (each process starts separately, claims assigned accordingly)
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy import ndimage as ndi
from scipy.io import savemat

ROOT = Path(__file__).resolve().parents[2]
DG = ROOT / "experiments/dgci"
sys.path.insert(0, str(ROOT / "experiments/repr")); sys.path.insert(0, str(DG / "scripts"))
for _p in ("experiments/mixed", "experiments/spectral/scripts"):
    sys.path.insert(0, str(ROOT / _p))
import e3_ad_common as A                                                      # noqa: E402

PY = os.environ.get("HIBRANCH_DGCI_PYTHON", sys.executable)
DATA = ROOT / "data/e3_ad_dgci"
NORM_FACTOR = 0.95; N_SURF = 80_000; N_BOX = 20_000; D = 128


def num_instances(an):
    import yaml
    name = f"configs_anat_{an}{D}.yml"
    local = ROOT / "data/dgci_mix/configs" / name
    with (local if local.is_file() else DG / name).open() as f:
        return int(yaml.safe_load(f)["num_instances"])

FIT_ARGS = ["--steps", "5000", "--lr", "1e-4", "--batch_size", "32", "--num_workers", "0", "--seed", "0", "--init", "randn",
            "--amp", "bf16", "--no-final-decode"]


def sha_seed(tag, key):
    return int(hashlib.sha1(f"{tag}:{key}".encode()).hexdigest()[:8], 16)


def ckpt(an):
    return DG / "logs" / f"anat_{an}{D}" / "checkpoints" / "model_final.pth"


def frame(shape, sp):
    ext = (np.asarray(shape, np.float64) - 1.0) * np.asarray(sp, np.float64)
    return ext / 2.0, float(ext.max() / 2.0)


def prep(split, c):
    from skimage.measure import marching_cubes
    cid = c["cid"]; root = DATA / split; case = A.load_case(split, cid)
    O, Hd, Dobs, sp, shape = case["O"], case["Hd"], case["Dobs"], case["sp"], case["shape"]
    b = np.load(A.E3_BANK / f"{cid}.npz", allow_pickle=True)
    assert np.array_equal(np.unpackbits(b["mask_bits"])[: O.size].reshape(shape).astype(bool), O), "e3_bank mask and cases O inconsistency"
    cc, s = frame(shape, sp)
    sdf = ndi.distance_transform_edt(~O, sampling=sp).astype(np.float64); sdf -= ndi.distance_transform_edt(O, sampling=sp)
    verts, _, _, _ = marching_cubes(O.astype(np.float32), level=0.5, spacing=tuple(sp))
    n_v = len(verts); verts = verts[~A.in_mask(Hd, verts, sp)]
    rng = np.random.default_rng(sha_seed("dgci-surf", cid))
    if len(verts) > N_SURF:
        verts = verts[rng.choice(len(verts), N_SURF, replace=False)]
    crd = (verts / np.asarray(sp)).T
    g = np.gradient(sdf, sp[0], sp[1], sp[2])
    nrm = np.stack([ndi.map_coordinates(g[i], crd, order=1, mode="nearest") for i in range(3)], 1)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    # Surface point (§82.42.156 Appendix A2, same missing region rule as DeepSDF): the three types of points in the current protocol are generated on O—
    # Membrane shell = e3_bank's P / y (same function for creation); far = build_far.one same formula (anchor support region of e3_bank) |SDF| ≥ 2 voxels, 20,000, seed sha1(cid);
    # box_inner = box_one same_style(|SDF| ≥ 2 voxels, 20,000, seed sha1("deepsdf-box:<cid>").
    # Rule: falls into H⁺ → discard; closer to H than to observation surface (|SDF_O| d_H, distance value makes assertion about H → discard (DGCI loss of unsigned hinge, thus discard without transition).
    from common import support_mask
    from tree_graph import query_patches
    dH = ndi.distance_transform_edt(~case["H"], sampling=sp) if case["H"].any() else np.full(shape, np.inf)
    vox = float(np.mean(sp))
    Ps = b["P"].astype(np.float64); ys = b["y"].astype(np.float64)
    C, R = b["C"].astype(np.float64), b["R"].astype(np.float64)
    cand = np.argwhere(support_mask(C, R, shape, sp) & (np.abs(sdf) >= 2.0 * vox))
    rf = np.random.default_rng(int(hashlib.sha1(cid.encode()).hexdigest()[:8], 16))
    pick = cand[np.sort(rf.choice(len(cand), min(N_BOX, len(cand)), replace=False))] if len(cand) else cand
    Pf = pick * sp[None]; idx, _, _, _ = query_patches(Pf, C, R, warn=False); kf0 = (idx >= 0).any(1)
    Pf = Pf[kf0]; yf = sdf[tuple(pick[kf0].T)] if len(pick) else np.zeros(0)
    flat = np.flatnonzero(np.abs(sdf).ravel() >= 2.0 * vox)
    rb = np.random.default_rng(sha_seed("deepsdf-box", cid))
    sel = flat[np.sort(rb.choice(len(flat), min(N_BOX, len(flat)), replace=False))] if len(flat) else np.zeros(0, np.int64)
    Pb = np.stack(np.unravel_index(sel, shape), 1) * sp[None]; yb = sdf.ravel()[sel]

    def rule(P, y):
        ijk = np.clip(np.rint(P / sp[None]).astype(np.int64), 0, np.asarray(shape) - 1)
        return ~A.in_mask(Hd, P, sp) & ~(dH[ijk[:, 0], ijk[:, 1], ijk[:, 2]] < np.abs(y))
    ks, kf, kb = rule(Ps, ys), rule(Pf, yf), rule(Pb, yb)
    Pts = np.concatenate([Ps[ks], Pf[kf], Pb[kb]]); Y = np.concatenate([ys[ks], yf[kf], yb[kb]])
    Sn = ((verts - cc) / s * NORM_FACTOR).astype(np.float32); Pn = ((Pts - cc) / s * NORM_FACTOR).astype(np.float32)
    Yn = (Y * NORM_FACTOR / s).astype(np.float32)
    for sub in ("surface_pts_n_normal", "free_space_pts", "transinfo"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    savemat(root / "surface_pts_n_normal" / f"{cid}.mat", {"p": np.concatenate([Sn[:, [2, 1, 0]], nrm[:, [2, 1, 0]]], 1).astype(np.float32)},
            do_compression=False)
    savemat(root / "free_space_pts" / f"{cid}.mat", {"p_sdf": np.concatenate([Pn[:, [2, 1, 0]], Yn[:, None]], 1).astype(np.float32)},
            do_compression=False)
    json.dump({"s": float(s / NORM_FACTOR), "t": cc.tolist(), "cid": cid, "uid": c["uid"], "crop_shape": list(shape), "spacing": sp.tolist()},
              open(root / "transinfo" / f"{cid}.json", "w"), indent=1)
    return dict(n_verts_all=int(n_v), n_surf=int(len(verts)), n_shell=int(ks.sum()), n_shell_all=int(len(Ps)), n_far=int(kf.sum()), n_far_all=int(len(Pf)), n_box=int(kb.sum()),
                n_box_all=int(len(Pb)), n_free=int(len(Pts)), n_free_neg=int((Y < 0).sum()), n_nan=int(np.isnan(Yn).sum() + np.isnan(Sn).sum()))


def fit(split, c, log):
    cid = c["cid"]; out = A.OUT / "runs" / split / "dgci" / "latents" / cid
    cmd = [PY, "-u", str(DG / "scripts" / "heldout_latent.py"), "--ckpt", str(ckpt(c["an"])), "--case", cid, "--data", str(DATA / split),
           "--out", str(out), "--num_instances", str(num_instances(c["an"])), "--latent_dim", str(D)] + FIT_ARGS
    with open(log, "w") as fh:
        fh.write(" ".join(cmd) + "\n"); fh.flush()
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(DG), env=dict(os.environ, OMP_NUM_THREADS="1"))
    if r.returncode:
        raise RuntimeError(f"DGCI fit exited with {r.returncode}. See {log}")
    return out / f"{cid}_latent.json"


_T = None
_MODELS = {}


def decode(split, c, lj):
    global _T
    if _T is None:
        import dgci_to_masks as T

        def save_mask_compressed(d, u, P):
            tmp = d / f".{u}.{os.getpid()}.tmp.npz"
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape))
            tmp.replace(d / f"{u}.npz")
        T.BANK = A.SHARED
        T.save_mask = save_mask_compressed; _T = T
    T = _T; uid, an, cid = c["uid"], c["an"], c["cid"]
    tmp = A.OUT / "runs" / split / "dgci" / "tmp" / str(os.getpid()); lat = tmp / "lat"; (lat / uid).mkdir(parents=True, exist_ok=True)
    (tmp / "masks").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(lj, lat / uid / f"{uid}_latent.json")
    ns = SimpleNamespace(ckpt=str(ckpt(an)), latent_dim=D, num_instances=num_instances(an), latents=str(lat), no_kc=True, voxel_offset=0.0)
    if an not in _MODELS:
        _MODELS.clear(); import torch; torch.cuda.empty_cache(); _MODELS[an] = T.load_model(ns)
    T.OUT_DIR = tmp
    r = T.one(uid, _MODELS[an], ns)
    assert r.get("ok") and r.get("kc") is False and r["voxel_offset"] == 0.0, r
    dst = A.OUT / "runs" / split / "dgci" / "masks" / f"{cid}_k0.npz"; dst.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp / "masks" / f"{uid}.npz", dst)
    return r


AN_ORDER = ["airway", "cerebral", "pulmonary", "coronary", "liver", "aorta", "mesenteric"]


def cmd_order(a):
    """Appendix A: Layered random processing order. Anatomy × tier 21 grid (AN_ORDER × t10/t25/t50), processed in this order using the same default_rng(20261030)
    Randomly permute the cid (lexicographic order) in each grid, then sequentially extract by grid rotation, write to outputs/e3/runs/<split>/dgci_order.txt. Use only metadata from cases.jsonl."""
    cs = A.cases(a.split); rng = np.random.default_rng(20261030); cells = []
    for an in AN_ORDER:
        for t in ("t10", "t25", "t50"):
            ids = sorted(c["cid"] for c in cs if c["an"] == an and c["tier"] == t)
            cells.append([ids[i] for i in rng.permutation(len(ids))] if ids else [])
    order, k = [], 0
    while any(k < len(x) for x in cells):
        order += [x[k] for x in cells if k < len(x)]; k += 1
    assert len(order) == len(cs) == len(set(order))
    f = A.OUT / "runs" / a.split / "dgci_order.txt"; f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists():
        assert f.read_text().splitlines() == order, "Existing sequence file inconsistent with recalculation"
    f.write_text("\n".join(order) + "\n"); print(f, len(order), order[:3])


def cmd_run(a):
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") != "", "Set CUDA_VISIBLE_DEVICES first"
    arm = A.OUT / "runs" / a.split / "dgci"; (arm / "logs").mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["cid"] for l in open(arm / "meta.jsonl") if json.loads(l).get("ok")} if (arm / "meta.jsonl").exists() else set()
    cs = A.cases(a.split, a.only)
    if a.limit:
        order = (A.OUT / "runs" / a.split / "dgci_order.txt").read_text().splitlines()[: a.limit]
        by = {c["cid"]: c for c in cs}; cs = [by[x] for x in order if x in by]
    for c in cs:
        if c["cid"] in done or not A.claim(arm / "claims", c["cid"]):
            continue
        t0 = time.monotonic(); rec = dict(cid=c["cid"], uid=c["uid"], an=c["an"], tier=c["tier"])
        try:
            rec.update(prep(a.split, c)); t1 = time.monotonic()
            lj = fit(a.split, c, arm / "logs" / f"{c['cid']}.log"); t2 = time.monotonic()
            js = json.load(open(lj)); assert js["frozen_max_delta"] == 0.0 and js["steps"] == 5000
            r = decode(a.split, c, lj)
            rec.update(ok=True, z_norm=js["z_norm"], loss_last=js["history"][-1]["total"], fit_wall=js["wall_clock_s"],
                       dice_vs_full=r.get("dice"), vox=r.get("vox"), vox_ref=r.get("vox_ref"), latent_sha256=hashlib.sha256(open(lj, "rb").read()).hexdigest(),
                       t_prep=round(t1 - t0, 1), t_fit=round(t2 - t1, 1), t_dec=round(time.monotonic() - t2, 1))
        except Exception as e:                                                  # noqa: BLE001
            import traceback
            rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:400], tb=traceback.format_exc()[-1200:])
        rec["pid"] = os.getpid()
        A.append_jsonl(arm / "meta.jsonl", rec)
        print(json.dumps({k: rec.get(k) for k in ("cid", "ok", "n_surf", "n_free", "z_norm", "loss_last", "vox", "t_prep", "t_fit", "t_dec", "error")},
                         ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "order"]); ap.add_argument("--split", default="sel_ref", choices=list(A.SPLITS)); ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0, help="Take the first N items from dgci_order.txt (pre-registered subset: sel_ref 105, val 210)")
    a = ap.parse_args(); (cmd_order if a.cmd == "order" else cmd_run)(a)


if __name__ == "__main__":
    main()
