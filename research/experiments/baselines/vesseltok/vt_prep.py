#!/usr/bin/env python3
"""B1 VesselTok (EXPERIMENT_LOG §82.42.2) Data Preparation: Mixed Characterization Bank → VesselTok Input and Real Lumen Supervision.

sub-command (all can be sequential; vtp / cache / gt can be parallelized by partitioning):
  split list: train = mixed Train 4505; val32 = Val stratified by anatomy, sample 32 cases (exactly one batch),
          Scoring rule for VesselTok to score only the last val batch equals viewing all val; val704 = all Val.
          create stems.json (uid ↔ filename trunk; in uid, replace characters other than [A-Za-z0-9._~-] with "-"; trunk replaces non-[A-Za-z0-9._~-] characters with "-").
  vtp     Train + Val anchors per case (from bank C, E_all, R) → centerlines/<trunk>.vtp:
            point = C(mm, clip box coordinates, center of voxel i at i·spacing), **stored as float64** (float32 causes heart assertion failure, §72.4);
            line = line segment between two points of E_all; cell_data avg/min/max_radius and point_data radius = lumen radius r = R/2 (mm).
          VesselTok encoder readonly points' xyz (vessel_tok.py:527), radius provided only for sensitivity of "input + radius channel".
          anchors < 1024 (1328 out of 5209 cases) densified to ≥ 1024 points (densify: repeatedly halve longest edge; geometry and bounding box unchanged),
          Since the encoder requires 512 FPS keypoints per case and stacking, cases with ≤512 points (935 cases) will directly fail.
  cache Train + val32 real lumen occupancy cache (path B method, see below) → cache_<tremor_tier>/occupancy/resolution_512/sampled_points/<trunk>.npz
  gt      val32 ground truth on its 512³ normalized grid (checkpoint selection use) → gt_real/occupancy/resolution_512/<trunk>.nii.gz and <trunk>_pc.npy

Supervision target (true lumen practice of path B, extend vt_make_occ_cache.py to mixed bank; specify as follows):
  - coordinate system = VesselTok's `load_scaled_vtp`: center = center of bounding box of centerline, scale = half-maximum bounding box dimension, point → (x - center) / scale.
  - vol_points: [-1,1]³ uniform 500k points; near_points: random 500k voxel centers from surface voxels of the true mask (mask ∧ ¬erode(mask))
    (Reproducible) + isotropic Gaussian jitter N(0, σ²), σ ∈ {0.02, 0.05} (normalized units). Both tiers share the same vol points and same surface indices and
    Same batch of standard normal, only differing in σ, making the difference between tiers come from jitter scale alone.
  - label: point → mm → nearest voxel (rint(mm / spacing)) → value from preprocessed mask in bank; outside cropping frame marked as outer.
    (Path B first resamples the mask to 512³ for lookup; here, directly query the native mesh, avoiding one resampling step, rest remains the same
  - *_sdf stores ±(distance to the nearest surface voxel center, clipped to 0.25), negative inside; VesselTok uses sdf ≤ 0 as label (AbstractDataset.py:224–225),
    Amplitude not in training.
  - surface_points training not read (AbstractVesselDataset readonly vol / near), only store 20k points to save memory (path B stores 500k).
  - Adaptation loss only outside [-1,1]³: no vol points, only near points cover; per case record the proportion of mask voxels falling outside the cube (prep_stats.jsonl).

Runtime environment: conda `vesseltok` (pyvista, nibabel, scipy). Read-only representation bank, no write to bank directory.
"""
from __future__ import annotations

import argparse, hashlib, json, os, re, sys, time, traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/mixed"))
from common import BANK, load_mask, uids as split_uids        # noqa: E402
from build_bank import ANATOMY                                  # noqa: E402

OUT = Path(os.environ.get("VT_DATA", ROOT / "data/vesseltok_mix")).resolve()
N_PT = 500_000
N_SURF_KEEP = 20_000
DCAP = 0.25            # |sdf| truncation (normalized unit); VesselTok uses only sdf ≤ 0 symbols; truncation is for reducing KD-tree query time
N_MIN_PTS = 1024       # Input minimum number of centerline points (densify explanation)
BANDS = {"b02": 0.02, "b05": 0.05}
N_GRID = 512
VAL_SEED = 20261001
PAPER_SEL_SEED = 20261010   # main_paper arm from Train take 32 cases check point (§82.42.38 rectification two)
ANAT_ORDER = ["airway", "pulmonary", "cerebral", "coronary", "liver", "aorta", "mesenteric"]


def stem_of(uid):
    return re.sub(r"[^A-Za-z0-9._~-]", "-", uid) + "_graph"


def norm_of(C):
    """Same as VesselTok `load_scaled_vtp`: bounding box center and maximum half-extent (float64)."""
    C = np.asarray(C, np.float64)
    lo, hi = C.min(0), C.max(0)
    return (hi + lo) / 2.0, float(((hi - lo) / 2.0).max())


def sha16(lines):
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def largest_remainder(weights, total, floor_one=False):
    w = np.asarray(weights, np.float64)
    if not 0 <= total <= w.sum():
        raise ValueError(f"Invalid sample count {total}")
    if not total:
        return np.zeros(len(w), dtype=int)
    q = w / w.sum() * total
    n = np.floor(q).astype(int)
    if floor_one:
        n = np.maximum(n, (w > 0).astype(int))
    rem = q - np.floor(q)
    while n.sum() < total:
        i = int(np.argmax(np.where(n < w, rem, -1)))   # At most the number of cases in this stratum
        n[i] += 1; rem[i] = -1
    while n.sum() > total:                               # floor_one possibly overallocated: from the layer with the smallest remainder, and > 1
        cand = np.where(n > 1, rem, np.inf); i = int(np.argmin(cand)); n[i] -= 1; rem[i] = np.inf
    return n


def check_counts(a, tr, va):
    if not tr or not va or len(set(tr + va)) != len(tr) + len(va):
        raise ValueError("Train and Val must be nonempty with unique, disjoint UIDs")
    if a.paper_counts and (len(tr), len(va)) != (4505, 704):
        raise ValueError(f"Expected paper counts 4505/704, got {len(tr)}/{len(va)}")


def cmd_anchors(a):
    """Collect undensified point counts for the optional --mini sampler."""
    tr, _, _, _ = load_lists()
    counts = {}
    for uid in tr:
        with np.load(BANK / f"{uid}.npz") as record:
            counts[uid] = len(record["C"])
    (OUT / "lists/n_anchor.json").write_text(json.dumps(counts))


def cmd_lists(a):
    tr = [u for _, u in split_uids("Train")]
    va = [u for _, u in split_uids("Val")]
    check_counts(a, tr, va)
    stems = {u: stem_of(u) for u in tr + va}
    assert len(set(stems.values())) == len(stems), "trunk conflict"
    # val32: anatomy layers proportionally (max remainder, at least 1 per layer), within layer by dataset proportion (max remainder), dataset-level random (fixed seed)
    rng = np.random.RandomState(VAL_SEED)
    by_an = {an: [u for u in va if ANATOMY[u.split("__")[0]] == an] for an in ANAT_ORDER}
    target = min(32, len(va))
    n_an = largest_remainder([len(by_an[an]) for an in ANAT_ORDER], target, floor_one=True)
    val32, alloc = [], {}
    for an, k in zip(ANAT_ORDER, n_an):
        dss = sorted({u.split("__")[0] for u in by_an[an]})
        cnt = [sum(u.split("__")[0] == ds for u in by_an[an]) for ds in dss]
        n_ds = largest_remainder(cnt, int(k))
        for ds, m in zip(dss, n_ds):
            pool = sorted(u for u in by_an[an] if u.split("__")[0] == ds)
            pick = sorted(rng.choice(pool, size=int(m), replace=False).tolist()) if m else []
            val32 += pick; alloc[ds] = int(m)
    assert len(val32) == target and len(set(val32)) == target
    d = OUT / "lists"; d.mkdir(parents=True, exist_ok=True)
    for name, L in (("train", tr), ("val32", val32), ("val704", va)):
        (d / f"{name}.txt").write_text("\n".join(L) + "\n")
    (d / "stems.json").write_text(json.dumps(stems, indent=0, ensure_ascii=False))
    meta = dict(seed=VAL_SEED, n_train=len(tr), n_val32=len(val32), n_val704=len(va),
                sha_train=sha16(tr), sha_val32=sha16(val32), sha_val704=sha16(va),
                val32_by_anatomy={an: int(k) for an, k in zip(ANAT_ORDER, n_an)}, val32_by_dataset=alloc,
                rule="Anatomy layers allocated by Val ratio maximum remainder (at least 1 per layer); within layer by dataset ratio maximum remainder; within dataset, RandomState(20261001) without replacement")
    (d / "lists_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(meta, indent=1, ensure_ascii=False))


def load_lists():
    d = OUT / "lists"
    rd = lambda n: [l.strip() for l in open(d / f"{n}.txt") if l.strip()]
    return rd("train"), rd("val32"), rd("val704"), json.loads((d / "stems.json").read_text())


def shard_of(L, a):
    return [u for i, u in enumerate(L) if i % a.num_shards == a.shard_index]


def densify(C, E, r, n_min=N_MIN_PTS):
    """Graphs with fewer than n_min anchors: repeatedly split the current longest edge in half at its midpoint until the number of anchors ≥ n_min.

    Its encoder samples 512 key points from centerline points of each case at FPS and stacks them in batches (vessel_tok.py:31–43), cases with point count ≤ 512
    `perform_fps_safe` returns unchanged if fewer than 512 points; error on stacking; in mixed bank case 5209, 935 cases ≤ 512 (ImageCAS 587),
    TS-Aorta 274, AVT 37, etc. (at least 15 points). New points lie on original segments; geometry and bounding box (i.e., normalized) remain unchanged; new point radius takes the mean of the two endpoints.
    """
    import heapq
    C = [np.asarray(c, np.float64) for c in C]; r = list(np.asarray(r, np.float64)); edges = [tuple(e) for e in E]
    if len(C) >= n_min:
        return np.asarray(C), np.asarray(edges, np.int64), np.asarray(r)
    heap = [(-float(np.linalg.norm(C[i] - C[j])), k) for k, (i, j) in enumerate(edges)]
    heapq.heapify(heap)
    alive = [True] * len(edges)
    while len(C) < n_min:
        _, k = heapq.heappop(heap)
        if not alive[k]:
            continue
        i, j = edges[k]; alive[k] = False
        C.append((C[i] + C[j]) / 2.0); r.append((r[i] + r[j]) / 2.0); m = len(C) - 1
        for e in ((i, m), (m, j)):
            edges.append(e); alive.append(True)
            heapq.heappush(heap, (-float(np.linalg.norm(C[e[0]] - C[e[1]])), len(edges) - 1))
    E2 = np.asarray([e for e, ok in zip(edges, alive) if ok], np.int64)
    return np.asarray(C), E2, np.asarray(r)


def cmd_vtp(a):
    import pyvista as pv
    tr, v32, va, stems = load_lists()
    todo = shard_of(tr + va, a)
    od = OUT / "centerlines"; od.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic(); n_new = 0; n_dense = 0
    for u in todo:
        f = od / f"{stems[u]}.vtp"
        d = np.load(BANK / f"{u}.npz")
        C = d["C"].astype(np.float64); E = d["E_all"].astype(np.int64); r = d["R"].astype(np.float64) / 2.0
        if f.is_file() and not (a.redo_sparse and len(C) < N_MIN_PTS):
            continue
        assert len(E) >= 1 and E.min() >= 0 and E.max() < len(C), (u, len(E))
        if len(C) < N_MIN_PTS:
            C0 = C
            C, E, r = densify(C, E, r)
            assert np.allclose(C.min(0), C0.min(0)) and np.allclose(C.max(0), C0.max(0)), u   # Normalization invariant
            n_dense += 1
        m = pv.PolyData(C, lines=np.hstack([np.full((len(E), 1), 2, np.int64), E]).ravel())
        m.cell_data["avg_radius"] = 0.5 * (r[E[:, 0]] + r[E[:, 1]])
        m.cell_data["min_radius"] = np.minimum(r[E[:, 0]], r[E[:, 1]])
        m.cell_data["max_radius"] = np.maximum(r[E[:, 0]], r[E[:, 1]])
        m.point_data["radius"] = r
        tmp = od / f".{stems[u]}.tmp.vtp"
        m.save(str(tmp)); tmp.replace(f)
        chk = pv.read(str(f))
        assert chk.points.dtype == np.float64 and np.array_equal(np.asarray(chk.points), C), u
        n_new += 1
    print(f"vtp segmentation {a.shard_index}/{a.num_shards}: {len(todo)} cases, new {n_new}(densified {n_dense}), "
          f"{time.monotonic()-t0:.0f}s", flush=True)


def make_one_cache(u, stem, rng, workers):
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    d = np.load(BANK / f"{u}.npz")
    sp = d["spacing"].astype(np.float64); M = load_mask(d)
    ctr, scale = norm_of(d["C"])
    surf = M & ~ndi.binary_erosion(M)
    S = (np.argwhere(surf).astype(np.float64) * sp - ctr) / scale          # Normalized coordinates (float64)
    if len(S) < 100:
        raise ValueError(f"surface voxels {len(S)} too few")
    tree = cKDTree(S)
    shp = np.asarray(M.shape)

    def sdf_of(P32):
        P = P32.astype(np.float64)
        idx = np.rint((P * scale + ctr) / sp).astype(np.int64)
        ok = ((idx >= 0) & (idx < shp)).all(1)
        ins = np.zeros(len(P), bool); j = idx[ok]; ins[ok] = M[j[:, 0], j[:, 1], j[:, 2]]
        dist, _ = tree.query(P, k=1, workers=workers, distance_upper_bound=DCAP)
        dist = np.minimum(dist, DCAP)                     # Far-field amplitude truncation (saves time only; symbol unaffected)
        return np.where(ins, -dist, dist).astype(np.float32)

    vol = rng.uniform(-1.0, 1.0, (N_PT, 3)).astype(np.float32)
    vol_sdf = sdf_of(vol)
    k = rng.randint(0, len(S), N_PT)
    z = rng.normal(0.0, 1.0, (N_PT, 3))
    ks = rng.choice(len(S), size=min(N_SURF_KEEP, len(S)), replace=False)
    surf_pts = S[ks].astype(np.float32)
    out = {}
    for tag, band in BANDS.items():
        near = (S[k] + band * z).astype(np.float32)
        out[tag] = dict(shifts=np.zeros(3, np.float32), scale=np.float32(1.0), vol_points=vol, vol_sdf=vol_sdf,
                        near_points=near, near_sdf=sdf_of(near), surface_points=surf_pts)
    vox = np.argwhere(M).astype(np.float64) * sp
    out_cube = float((np.abs((vox - ctr) / scale) > 1.0).any(1).mean())
    st = dict(uid=u, scale_mm=scale, ctr_mm=ctr.tolist(), n_surf=int(len(S)), n_fg=int(M.sum()),
              frac_fg_outside_cube=out_cube, vol_in=float((vol_sdf <= 0).mean()),
              **{f"near_in_{t}": float((out[t]["near_sdf"] <= 0).mean()) for t in BANDS})
    return out, st


def cmd_cache(a):
    tr, v32, va, stems = load_lists()
    todo = shard_of(tr + v32, a)
    dirs = {t: OUT / f"cache_{t}" / "occupancy" / f"resolution_{N_GRID}" / "sampled_points" for t in BANDS}
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    stf = OUT / "prep_stats" / f"cache_shard{a.shard_index:03d}.jsonl"; stf.parent.mkdir(exist_ok=True)
    t0 = time.monotonic(); n_new = 0
    for n, u in enumerate(todo, 1):
        stem = stems[u]
        if all((dirs[t] / f"{stem}.npz").is_file() for t in BANDS):
            continue
        t1 = time.monotonic()
        try:
            seed = int(hashlib.sha256(u.encode()).hexdigest()[:8], 16)        # Fixed seed per case, independent of slicing
            out, st = make_one_cache(u, stem, np.random.RandomState(seed), a.workers)
            for t in BANDS:
                tmp = dirs[t] / f".{stem}.tmp.npz"
                with open(tmp, "wb") as fh:
                    np.savez(fh, **out[t])
                tmp.replace(dirs[t] / f"{stem}.npz")
            st["sec"] = round(time.monotonic() - t1, 2); st["seed"] = seed
            with open(stf, "a") as fh:
                fh.write(json.dumps(st) + "\n")
            n_new += 1
            if n_new % 20 == 1:
                print(f"[{n}/{len(todo)}] {u} near inner b02 {st['near_in_b02']:.3f} b05 {st['near_in_b05']:.3f} "
                      f"outside cube {st['frac_fg_outside_cube']:.4f} {st['sec']}s", flush=True)
        except Exception as exc:                                              # noqa: BLE001
            (OUT / "prep_stats" / f"FAILED_cache_{stem}.txt").write_text(traceback.format_exc())
            print(f"[{n}/{len(todo)}] {u} FAILED {exc!r}", flush=True)
    print(f"cache shard {a.shard_index}/{a.num_shards}: {len(todo)} cases, new {n_new}, {time.monotonic()-t0:.0f}s", flush=True)


def cmd_gt(a):
    import nibabel as nib
    tr, v32, va, stems = load_lists()
    gd = OUT / "gt_real" / "occupancy" / f"resolution_{N_GRID}"; gd.mkdir(parents=True, exist_ok=True)
    g = np.linspace(-1.0, 1.0, N_GRID)
    for u in shard_of(v32, a):
        stem = stems[u]
        if (gd / f"{stem}.nii.gz").is_file() and (gd / f"{stem}_pc.npy").is_file():
            continue
        d = np.load(BANK / f"{u}.npz"); sp = d["spacing"].astype(np.float64); M = load_mask(d)
        C = d["C"].astype(np.float64); ctr, scale = norm_of(C)
        ax = [np.rint((g * scale + ctr[k]) / sp[k]).astype(np.int64) for k in range(3)]
        ok = [(x >= 0) & (x < M.shape[k]) for k, x in enumerate(ax)]
        cl = [np.clip(x, 0, M.shape[k] - 1) for k, x in enumerate(ax)]
        occ = M[cl[0][:, None, None], cl[1][None, :, None], cl[2][None, None, :]]
        occ &= ok[0][:, None, None] & ok[1][None, :, None] & ok[2][None, None, :]
        tmp = gd / f".{stem}.tmp.nii.gz"
        nib.save(nib.Nifti1Image(occ.astype(np.uint8), np.eye(4)), str(tmp)); tmp.replace(gd / f"{stem}.nii.gz")
        write_pc(u, stem, gd)
        print(f"gt {u} foreground {int(occ.sum())} scale {scale:.1f}", flush=True)


def write_pc(u, stem, gd):
    """Its Chamfer uses ground truth point cloud: its native definition is the dataset's point_cloud, i.e., the input centerline points (normalized) after load_scaled_vtp,
    Same as predicted skeleton (path B previously used mask surface voxels). Only log Chamfer from training period, not checkpoint selection."""
    import pyvista as pv
    m = pv.read(str(OUT / "centerlines" / f"{stem}.vtp"))
    P = np.asarray(m.points, np.float64); ctr, scale = norm_of(P)
    np.save(gd / f"{stem}_pc.npy", ((P - ctr) / scale).astype(np.float32))


def cmd_pc(a):
    tr, v32, va, stems = load_lists()
    gd = OUT / "gt_real" / "occupancy" / f"resolution_{N_GRID}"
    for u in v32:
        write_pc(u, stems[u], gd)
    print("pc rewritten completed", len(v32), flush=True)


def cmd_lists_paper(a):
    """main_paper arm (EXPERIMENT_LOG §82.42.38 correction two) 32 cases for checkpoint selection: changed to take from **Train**, no longer use subset of Val.
    Sampling rule: Same as val32 (anatomy layers by largest remainder ratio, at least 1 per layer; within layer by largest remainder ratio in dataset; no replacement within dataset),
    Just replace the pool with lists/train.txt, seed with PAPER_SEL_SEED. Read only existing lists, write only train32_paper.txt and its meta, leave other files unchanged."""
    tr, v32, va, stems = load_lists()
    check_counts(a, tr, va)
    rng = np.random.RandomState(PAPER_SEL_SEED)
    by_an = {an: [u for u in tr if ANATOMY[u.split("__")[0]] == an] for an in ANAT_ORDER}
    target = min(32, len(tr))
    n_an = largest_remainder([len(by_an[an]) for an in ANAT_ORDER], target, floor_one=True)
    sel, alloc = [], {}
    for an, k in zip(ANAT_ORDER, n_an):
        dss = sorted({u.split("__")[0] for u in by_an[an]})
        cnt = [sum(u.split("__")[0] == ds for u in by_an[an]) for ds in dss]
        n_ds = largest_remainder(cnt, int(k))
        for ds, m in zip(dss, n_ds):
            pool = sorted(u for u in by_an[an] if u.split("__")[0] == ds)
            pick = sorted(rng.choice(pool, size=int(m), replace=False).tolist()) if m else []
            sel += pick; alloc[ds] = int(m)
    assert len(sel) == target and len(set(sel)) == target and set(sel) <= set(tr) and not (set(sel) & set(va))
    d = OUT / "lists"
    f = d / "train32_paper.txt"
    assert not f.exists(), f"{f} Already exists, do not override"
    f.write_text("\n".join(sel) + "\n")
    meta = dict(seed=PAPER_SEL_SEED, pool="lists/train.txt", n=len(sel), sha_train32_paper=sha16(sel),
                sha_train=sha16(tr), by_anatomy={an: int(k) for an, k in zip(ANAT_ORDER, n_an)}, by_dataset=alloc,
                rule="Anatomy layers allocated by Train ratio maximum remainder (at least 1 per layer); within layer by dataset ratio maximum remainder; within dataset "
                     f"RandomState({PAPER_SEL_SEED}) without replacement; this {target} The case remains in the training set",
                written=time.strftime("%Y-%m-%d %H:%M:%S"))
    (d / "train32_paper_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(meta, indent=1, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["anchors", "lists", "vtp", "cache", "gt", "pc", "lists_paper"])
    p.add_argument("--paper-counts", action="store_true", help="Require paper cohort sizes for lists and lists_paper")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--workers", type=int, default=2, help="cKDTree query thread count")
    p.add_argument("--redo-sparse", action="store_true", help="vtp: anchors < N_MIN_PTS cases are rewritten (encrypted) even if files exist")
    a = p.parse_args()
    dict(anchors=cmd_anchors, lists=cmd_lists, vtp=cmd_vtp, cache=cmd_cache, gt=cmd_gt, pc=cmd_pc, lists_paper=cmd_lists_paper)[a.cmd](a)


if __name__ == "__main__":
    main()
