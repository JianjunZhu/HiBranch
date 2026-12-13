#!/usr/bin/env python3
"""Data preparation for E3 × IF-Net (EXPERIMENT_LOG E3-IF-Net pre-registration phase). New file; read-only Train (training pairs) and E3 constructed sel_ref / Val missing inputs; do not read Test.

Subcommands:
  split                    Train → IF-Net own training / select checkpoint using validation (official train / val pairs; validation = 5% per anatomy, excluding sel_ref from Train trees, seed 20261030)
  pairs [--workers N] Train tree × 3 tier × 2 cut seeds (20261101, 20261102; E3 evaluation using 20261029), cut rule = experiments/repr/e3_cut.py's plan_one
                           (Direct call (only seed changed) + branch_owner + same preprocessing (keep_components → binary_fill_holes) → 128³ input mesh
                           → DATA/pairs/<uid>~s<seed_no>t<tier>.npz (packbits); list DATA/pairs.jsonl
  targets [--workers N]  mask of each Train tree → 100,000 uniformly sampled points on surface (marching cubes, level 0.5, physical spacing),
                           Add N(0, σ²) displacement (σ = 0.15, 0.01, normalized units), occupancy = cubic interpolation of L > 0.5 (0 outside bounding box)
                           → DATA/targets/<uid>.npz (points_<σ> float32, occ_<σ> packbits)
  inputs --split sel_ref|val E3 missing input O (outputs/e3/cut/<split>/cases/<cid>.npz) → 128³ grid → DATA/inputs/<split>/<cid>.npz
Interpreter nnunet_v4 (CPU).
"""
import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("ARBOR_BANK", "data/e3_bank")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np                                                                   # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
for _p in ("experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/repr", "experiments/data_prep",
           "experiments/baselines/ifnet"):
    sys.path.insert(0, str(ROOT / _p))
import ifn_common as IC                                                              # noqa: E402

SPLIT_SEED = 20261030
CUT_SEEDS = (20261101, 20261102)
VAL_FRAC = 0.05
TRAIN_B4 = ROOT / "outputs/gen4/bank_R12s_B4/Train"
SHARED = (Path(__file__).resolve().parents[3] / "data/mixed_bank_v1")


def train_list():
    import g0_common as G
    tr = G.by_anat("Train")
    return [(an, u) for an in G.AN_ORDER for u in tr[an]]


def cmd_split(a):
    import g0_common as G, g1_common as C1
    tr = G.by_anat("Train"); sr = C1.load_split()["sel_ref"]; rng = np.random.default_rng(SPLIT_SEED); out = dict(train=[], val=[])
    for an in G.AN_ORDER:
        pool = [u for u in tr[an] if u not in set(sr[an])]; nv = int(round(VAL_FRAC * len(tr[an])))
        v = set(rng.choice(pool, nv, replace=False).tolist())
        out["val"] += [u for u in tr[an] if u in v]; out["train"] += [u for u in tr[an] if u not in v]
    IC.DATA.mkdir(parents=True, exist_ok=True)
    (IC.DATA / "split.json").write_text(json.dumps(dict(seed=SPLIT_SEED, frac=VAL_FRAC, rule="For each anatomy round(5 %), randomly sample without replacement from training trees without sel_ref", **out), indent=0))
    print("train", len(out["train"]), "val", len(out["val"]))


def pair_one(args):
    an, u, idx, si, tier = args
    try:
        import e3_cut as EC
        from common import load_mask
        from scipy import ndimage as ndi
        from tree_reconstruct import keep_components
        o = IC.DATA / "pairs" / f"{u}~s{si}{tier}.npz"
        b = np.load(TRAIN_B4 / f"{u}.npz"); par = b["par"].astype(np.int64); sb = b["sb"].astype(np.float64)
        EC.E3_SEED = CUT_SEEDS[si]                                                   # plan_one reads the module global seed upon invocation; other rules remain unchanged
        r = EC.plan_one(par, sb, tier, idx)
        rec = dict(uid=u, an=an, tier=tier, seed=CUT_SEEDS[si], si=si, frac=r["frac"], n_cut=len(r["cuts"]), feasible=r["feasible"])
        if not r["feasible"]:
            return rec
        rep, d = EC.shared_rep(u); L = load_mask(d); sp = EC.spacing64(u, d)
        n = int(rep["n_branch"]); par2 = np.asarray(rep["parent_idx"])[:n].astype(np.int64); assert np.array_equal(par2, par)
        rem = EC.descendants(par, r["cuts"]); vox, own = EC.branch_owner(L, sp, rep); hid = rem[own]
        H = np.zeros_like(L); H[tuple(vox[hid].T)] = True
        O = ndi.binary_fill_holes(keep_components(L & ~H))
        c, s = IC.norm_frame(L.shape, sp); g = IC.input_grid(O, sp, c, s)
        o.parent.mkdir(parents=True, exist_ok=True); tmp = o.with_suffix(".tmp.npz")
        np.savez(tmp, occ=np.packbits(g.ravel()), vox_O=int(O.sum()), vox_H=int(H.sum()))
        os.replace(tmp, o)
        rec.update(path=str(o), vox_O=int(O.sum()), vox_H=int(H.sum()), grid_on=int(g.sum()))
        return rec
    except Exception as e:                                                           # noqa: BLE001
        import traceback
        return dict(uid=u, tier=tier, si=si, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1200:])


def cmd_pairs(a):
    from multiprocessing import Pool
    lst = train_list(); jobs = []
    for idx, (an, u) in enumerate(lst):
        for si in range(len(CUT_SEEDS)):
            for tier in ("t10", "t25", "t50"):
                if not (IC.DATA / "pairs" / f"{u}~s{si}{tier}.npz").exists():
                    jobs.append((an, u, idx, si, tier))
    if a.limit:
        jobs = jobs[: a.limit]
    print("pairs jobs", len(jobs), flush=True); t0 = time.time()
    with Pool(a.workers) as p, open(IC.DATA / "pairs.jsonl", "a") as fh:
        for i, r in enumerate(p.imap_unordered(pair_one, jobs, chunksize=1)):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if "error" in r or i % 500 == 0:
                print(i, f"{time.time() - t0:.0f}s", r.get("error", ""), flush=True)


def target_one(u):
    try:
        import trimesh
        from common import load_mask
        from scipy import ndimage as ndi
        from skimage.measure import marching_cubes
        import e3_cut as EC
        o = IC.DATA / "targets" / f"{u}.npz"
        d = np.load(SHARED / f"{u}.npz"); L = load_mask(d); sp = EC.spacing64(u, d)
        c, s = IC.norm_frame(L.shape, sp)
        Lp = np.pad(L, 1).astype(np.float32)
        v, f, _, _ = marching_cubes(Lp, level=0.5, spacing=tuple(sp))
        v = v - sp                                                                   # Remove pad's 1 voxel translation → voxel i center at i·sp
        mesh = trimesh.Trimesh(v, f, process=False)
        import zlib; rng = np.random.default_rng([20261103, zlib.crc32(u.encode())]); out = {}
        for sig in IC.SIGMAS:
            pts, _ = trimesh.sample.sample_surface(mesh, IC.N_BOUNDARY, seed=int(rng.integers(2 ** 31)))
            pn = (pts - c) / s + sig * rng.standard_normal((IC.N_BOUNDARY, 3))      # official: surface + σ·randn (normalized unit)
            vx = IC.norm_to_vox(pn, sp, c, s)                                        # Continuous voxel coordinates
            occ = ndi.map_coordinates(L.astype(np.float32), vx.T, order=1, mode="constant", cval=0.0) > 0.5
            out[f"points_{sig}"] = pn.astype(np.float32); out[f"occ_{sig}"] = np.packbits(occ)
        o.parent.mkdir(parents=True, exist_ok=True); tmp = o.with_suffix(".tmp.npz"); np.savez(tmp, **out); os.replace(tmp, o)
        return dict(uid=u, occ_frac={str(k): float(np.unpackbits(out[f"occ_{k}"])[: IC.N_BOUNDARY].mean()) for k in IC.SIGMAS}, nv=len(v))
    except Exception as e:                                                           # noqa: BLE001
        import traceback
        return dict(uid=u, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1200:])


def cmd_targets(a):
    from multiprocessing import Pool
    us = [u for _, u in train_list() if not (IC.DATA / "targets" / f"{u}.npz").exists()]
    if a.limit:
        us = us[: a.limit]
    print("targets jobs", len(us), flush=True); t0 = time.time()
    with Pool(a.workers) as p, open(IC.DATA / "targets.jsonl", "a") as fh:
        for i, r in enumerate(p.imap_unordered(target_one, us, chunksize=1)):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if "error" in r or i % 500 == 0:
                print(i, f"{time.time() - t0:.0f}s", r.get("error", r.get("occ_frac")), flush=True)


def input_one(args):
    split, cid = args
    try:
        z = np.load(ROOT / "outputs/e3/cut" / split / "cases" / f"{cid}.npz"); sh = tuple(int(x) for x in z["shape"]); sp = z["spacing"].astype(np.float64)
        O = np.unpackbits(z["O"])[: int(np.prod(sh))].reshape(sh).astype(bool)
        c, s = IC.norm_frame(sh, sp); g = IC.input_grid(O, sp, c, s)
        o = IC.DATA / "inputs" / split / f"{cid}.npz"; o.parent.mkdir(parents=True, exist_ok=True)
        np.savez(o, occ=np.packbits(g.ravel()), shape=np.array(sh), spacing=sp, center=c, scale=s)
        return dict(cid=cid, grid_on=int(g.sum()))
    except Exception as e:                                                           # noqa: BLE001
        return dict(cid=cid, error=f"{type(e).__name__}: {e}")


def cmd_inputs(a):
    from multiprocessing import Pool
    cids = [json.loads(l)["cid"] for l in open(ROOT / "outputs/e3/cut" / a.split / "cases.jsonl")]
    cids = [c for c in cids if (ROOT / "outputs/e3/cut" / a.split / "cases" / f"{c}.npz").exists()]
    with Pool(a.workers) as p:
        rs = list(p.imap_unordered(input_one, [(a.split, c) for c in cids], chunksize=4))
    err = [r for r in rs if "error" in r]; print(a.split, "inputs", len(rs), "errors", len(err), err[:3])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["split", "pairs", "targets", "inputs"]); ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--split", default="sel_ref", choices=["sel_ref", "val"])
    a = ap.parse_args()
    dict(split=cmd_split, pairs=cmd_pairs, targets=cmd_targets, inputs=cmd_inputs)[a.cmd](a)


if __name__ == "__main__":
    main()
