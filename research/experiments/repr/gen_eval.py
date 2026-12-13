#!/usr/bin/env python3
"""Unified measurement pipeline and metrics for G0 (EXPERIMENT_LOG §82.42.1); real sample, generated sample, R1 reconstruction follow the same pipeline.

Subcommands
  write outputs/repr/g0/subsets.json: for each anatomy, take two disjoint, patient-group-disjoint subsets (each with n_val(a) cases) from Train
              sel_ref (selection of reference set for τ) and anchor (B0 = true; R1 = represented and reconstructed by this method).
  measure [baselines environment] mask → CMP measurement, write per sample to meas/<class>/<id>.npz:
                binary_fill_holes → 26 connected components (β0, largest component proportion) → kimimaro TEASAR skeleton (parameters same as eval_masks.py),
                Anisotropy = voxel spacing (on mask's own grid) → retain only the max component skeleton → skeleton graph (vertices with degree ≠ 2 are nodes, chains are branches)
                → Deburr (one-time removal of terminal branches with length < max(3·s_d, r_j); s_d = average voxel spacing, r_j = skeleton radius of connection node; no iteration)
                → Merge degree 2 node → perform BFS (generation) with the thickest terminal branch as root → per branch: length (3-point moving average sum, mm), average radius
                (Branch radius median (excluding ends), mm; tortuosity (length / chord length); per bifurcation: bifurcation angle (angle between directions of two thickest daughter branches, direction taken)
                branch start point to arc length min(L/2, 3 r̄), Murray residual Σr_c³ / r_p³; per tree: maximum generation, log r̄ vs. generation slope;
                Point cloud: sample 2048 points uniformly along branch by arc length (seed = first 8 bits of sha256 of sample id); save PCA-aligned and scale-normalized shape protocol point cloud.
              Note validity: V2 is non-empty, V4 mesh is watertight and manifold (marching cubes + trimesh), V5 has maximum component ratio, V6 CMP succeeds and branch count ≥ 3.
  verify-cache [baselines] for several Val cases, voxelize the kimimaro skeleton of this pipeline according to eval_masks.kimi_reference, and
              bit-by-bit comparison of cache in outputs/baselines/refcache to verify kimimaro configuration is identical.
  r1recon [nnunet_v4] reconstruct mask from R1 encoding (symbol of run_r1_encode.sh): same as recon_from_syms.py (ES.codec_tree → Tree →
              Support.rasterise → KC), scoring off (no reference skeleton read, no bank directory written).
  metrics P1a / P1b (1-NNA, Chamfer, mm & morphology protocol), P2 (morphology score M), S1 / S2 (MMD-match / COV), S6 (stepwise efficiency),
              S9 (replication rate), S10 (diversity); anchor B0, R1 --stage tau | val.
  select-tau: use only the Train reference set (results from stage tau) to select τ according to predefined rules, write tau_select.json.
  summary → summary.json, summary.md.
  figs [nnunet_v4] mask intensity projection maps of example and ground truth masks per anatomy.
Read only Train / Val, do not read Test.
"""
import argparse, glob, hashlib, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
import g0_common as G                                                               # noqa: E402

TEASAR = dict(scale=1.5, const=1.0, pdrf_scale=100000, pdrf_exponent=4)            # = experiments/baselines/eval_masks.py:TEASAR
NPTS = 2048
MEAS = G.OUT / "meas"
REFCACHE = ROOT / "outputs/baselines/refcache"
K7 = ("L", "rbar", "DM", "theta", "depth", "slope", "murray")                         # 7 quantities of P2
K7_ZH = dict(L="Branch length", rbar="Mean radius", DM="Tortuosity", theta="Bifurcation angle", depth="Maximum generation", slope="slope of log r̄ with respect to generation", murray="Murray residual")


# =================================================================================================
# Measurement (CMP)
# =================================================================================================
def kimi(mask, sp):
    import kimimaro
    sk = kimimaro.skeletonize(mask.astype(np.uint8), teasar_params=TEASAR, anisotropy=tuple(float(x) for x in sp), dust_threshold=0,
                              fix_branching=True, fix_borders=True, progress=False, parallel=1)
    if not sk:
        return np.zeros((0, 3)), np.zeros((0, 2), np.int64), np.zeros(0)
    s = list(sk.values())[0]
    return np.asarray(s.vertices, np.float64), np.asarray(s.edges, np.int64), np.asarray(s.radius, np.float64)


def voxelise(V, E, sp, mk):
    """voxelization of eval_masks.kimi_reference: linear completion (26-connectivity) between edge ends, intersect with mask."""
    sk = np.zeros(mk.shape, bool); v = np.round(V / np.asarray(sp)).astype(np.int64)
    for a, b in E:
        p, q = v[a], v[b]; n = int(np.abs(q - p).max()) + 1
        for t in np.linspace(0.0, 1.0, n):
            x = np.round(p + t * (q - p)).astype(np.int64)
            if np.all(x >= 0) and np.all(x < mk.shape):
                sk[tuple(x)] = True
    return sk & mk


def smooth(P):
    if len(P) < 3:
        return P.copy()
    Q = P.copy(); Q[1:-1] = (P[:-2] + P[1:-1] + P[2:]) / 3.0
    return Q


def arclen(P):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]) if len(P) else np.zeros(0)


def branches_of(V, E):
    """Vertices with degree ≠ 2 are nodes; degree-2 chains between nodes are branches (list of vertex indices). For pure cycles, the node is taken as the vertex with the smallest index."""
    n = len(V); adj = [set() for _ in range(n)]
    for a, b in E:
        if a != b:
            adj[a].add(int(b)); adj[b].add(int(a))
    adj = [sorted(x) for x in adj]; deg = np.array([len(x) for x in adj])
    nodes = set(np.flatnonzero(deg != 2).tolist())
    if not nodes and n:
        nodes = {0}
    seen, out = set(), []
    for u in sorted(nodes):
        for w in adj[u]:
            if (u, w) in seen:
                continue
            path = [u, w]; seen.add((u, w)); seen.add((w, u)); prev, cur = u, w
            while cur not in nodes:
                nxt = [x for x in adj[cur] if x != prev]
                if not nxt:
                    break
                nx = nxt[0]; seen.add((cur, nx)); seen.add((nx, cur)); path.append(nx); prev, cur = cur, nx
            out.append(path)
    return out


def end_degree(brs):
    cnt = defaultdict(int)
    for p in brs:
        cnt[p[0]] += 1; cnt[p[-1]] += 1
    return cnt


def merge_deg2(brs):
    """Branches merging at degree 2 nodes (exactly two branches meet) on both sides until none remain (purely preserved)."""
    brs = [list(p) for p in brs]
    while True:
        cnt = end_degree(brs); hit = None
        for v, c in cnt.items():
            if c == 2:
                ix = [i for i, p in enumerate(brs) if p[0] == v or p[-1] == v]
                if len(ix) == 2:
                    hit = (v, ix); break
        if hit is None:
            return brs
        v, (i, j) = hit
        a = brs[i] if brs[i][-1] == v else brs[i][::-1]
        b = brs[j] if brs[j][0] == v else brs[j][::-1]
        new = a + b[1:]
        brs = [p for k, p in enumerate(brs) if k not in (i, j)] + [new]


def skeleton_tree(V, E, rad, sp):
    """Skeleton → Deburr → Merge degree 2 → Root + BFS → Per branch / fork / tree morphology metrics with point cloud as polyline."""
    sd = float(np.mean(sp))
    brs = branches_of(V, E)
    if not brs:
        return None
    rb = lambda p: float(np.median(rad[p[1:-1]])) if len(p) >= 3 else float(np.median(rad[p]))
    Ls = [arclen(smooth(V[p]))[-1] for p in brs]
    cnt = end_degree(brs)
    term = [i for i, p in enumerate(brs) if (cnt[p[0]] == 1) != (cnt[p[-1]] == 1)]
    drop = set()
    for i in term:
        p = brs[i]; j = p[-1] if cnt[p[0]] == 1 else p[0]
        if cnt[j] >= 3 and Ls[i] < max(3.0 * sd, float(rad[j])):
            drop.add(i)
    n_burr = len(drop)
    if len(drop) < len(brs):
        brs = [p for i, p in enumerate(brs) if i not in drop]
    else:
        n_burr = 0
    brs = merge_deg2(brs)
    cnt = end_degree(brs)
    rbar = np.array([rb(p) for p in brs])
    term = [i for i, p in enumerate(brs) if cnt[p[0]] == 1 or cnt[p[-1]] == 1]
    ri = max(term, key=lambda i: rbar[i]) if term else int(np.argmax(rbar))
    p = brs[ri]; root_end = p[0] if cnt[p[0]] == 1 else (p[-1] if cnt[p[-1]] == 1 else p[0])
    at = defaultdict(list)
    for i, q in enumerate(brs):
        at[q[0]].append(i); at[q[-1]].append(i)
    orient = {ri: (p if p[0] == root_end else p[::-1])}; gen = {ri: 0}; kids = defaultdict(list); order = [ri]; qi = 0; n_loop = 0
    while qi < len(order):
        b = order[qi]; qi += 1; tail = orient[b][-1]
        for c in at[tail]:
            if c == b:
                continue
            if c in gen:
                n_loop += 1; continue
            q = brs[c]; orient[c] = q if q[0] == tail else q[::-1]; gen[c] = gen[b] + 1; kids[b].append(c); order.append(c)
    n_loop //= 2
    unreached = len(brs) - len(order)
    br = []
    for b in order:
        P = smooth(V[orient[b]]); s = arclen(P); L = float(s[-1]); ch = float(np.linalg.norm(P[-1] - P[0]))
        br.append(dict(b=b, P=P, s=s, L=L, rbar=float(rbar[b]), DM=(L / ch) if ch > 1e-6 else np.nan, gen=gen[b]))
    idx = {d["b"]: k for k, d in enumerate(br)}
    theta, murray = [], []
    for b in order:
        cs = kids[b]
        if len(cs) >= 2:
            rc = np.array([rbar[c] for c in cs])
            murray.append(float((rc ** 3).sum() / max(rbar[b], 1e-9) ** 3))
            two = [cs[i] for i in np.argsort(-rc)[:2]]; dirs = []
            for c in two:
                d = br[idx[c]]; sstar = min(0.5 * d["L"], 3.0 * d["rbar"])
                k = int(np.searchsorted(d["s"], sstar)); k = min(max(k, 1), len(d["P"]) - 1)
                v = d["P"][k] - d["P"][0]; nv = np.linalg.norm(v); dirs.append(v / nv if nv > 1e-9 else None)
            if dirs[0] is not None and dirs[1] is not None:
                theta.append(float(np.degrees(np.arccos(np.clip(dirs[0] @ dirs[1], -1.0, 1.0)))))
    g = np.array([d["gen"] for d in br], float); lr = np.log(np.maximum([d["rbar"] for d in br], 1e-6))
    slope = float(np.polyfit(g, lr, 1)[0]) if len(br) >= 3 and len(np.unique(g)) >= 2 else np.nan
    # Normalized hash (isomorphism detection) for rooted unordered trees
    hsh = {}
    for b in reversed(order):
        hsh[b] = hashlib.sha1(("(" + "".join(sorted(hsh[c] for c in kids[b])) + ")").encode()).hexdigest()
    return dict(br=br, theta=np.array(theta), murray=np.array(murray), slope=slope, depth=int(max(gen.values())),
                n_branch=len(br), n_burr=n_burr, n_loop=n_loop, unreached=unreached, topo=hsh[ri],
                total_len=float(sum(d["L"] for d in br)))


def sample_cloud(br, sid, n=NPTS):
    segs = [(d["P"][:-1], d["P"][1:]) for d in br if len(d["P"]) >= 2]
    A = np.concatenate([a for a, _ in segs]); B = np.concatenate([b for _, b in segs])
    w = np.linalg.norm(B - A, axis=1); keep = w > 0; A, B, w = A[keep], B[keep], w[keep]
    if not len(w):
        return None
    cw = np.cumsum(w); rng = np.random.default_rng(G.sid_seed(sid)); u = rng.random(n) * cw[-1]
    k = np.minimum(np.searchsorted(cw, u, side="right"), len(w) - 1); f = (u - (cw[k] - w[k])) / w[k]
    return (A[k] + f[:, None] * (B[k] - A[k])).astype(np.float32)


def shape_norm(X):
    """Shape protocol: decenter → PCA axis alignment (variance descending; first two axes take positive third-moment, third axis = cross product, right-hand rule) → divide by RMS radius."""
    X = X.astype(np.float64) - X.mean(0); w, U = np.linalg.eigh(np.cov(X.T)); U = U[:, np.argsort(-w)]
    for i in range(2):
        if np.mean((X @ U[:, i]) ** 3) < 0:
            U[:, i] = -U[:, i]
    U[:, 2] = np.cross(U[:, 0], U[:, 1]); Y = X @ U
    return (Y / max(np.sqrt((Y ** 2).sum(1).mean()), 1e-9)).astype(np.float32)


def betti1(F, b0):
    """Mask after filling holes: β2 = 0 (background 6-connected hollow regions not touching boundary are filled by binary_fill_holes), β1 = β0 − χ; χ is the same as in eval_masks.betti
    (skimage.euler_number(connectivity=3) # only count within 1 voxel expansion outside bounding box."""
    from skimage.measure import euler_number
    idx = np.argwhere(F); lo = idx.min(0); hi = idx.max(0) + 1
    return int(b0 - euler_number(np.pad(F[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], 1), connectivity=3))


def watertight(mask):
    import trimesh
    from skimage.measure import marching_cubes
    idx = np.argwhere(mask); lo = idx.min(0); hi = idx.max(0) + 1
    m = np.pad(mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], 1).astype(np.float32)
    v, f, _, _ = marching_cubes(m, 0.5)
    t = trimesh.Trimesh(vertices=v, faces=f, process=False)
    return bool(t.is_watertight and t.is_winding_consistent)


VOX_GUARD = 2.0                                                              # CMP protection calculation: mask voxel count > 2 × the maximum foreground voxel count of this anatomy train
GRID_FACTOR = 2.0                                                            # Same as gen_g0.GRID_FACTOR: grid > 2 × train max crop voxel count invalid V3
def crop_max(an):
    from train_limits import load
    return load("crop")[an]["max"]


def vox_limit(an):
    from train_limits import load
    return VOX_GUARD * load("vox")[an]["max"]


def anat_of_key(kind, key):
    return key.split("_")[1] if kind.startswith("gen") else G.ANATOMY[G.ds_of(key)]


def measure_mask(P, sp, sid, limit=np.inf):
    """A mask → save measurement record (dict, can be directly np.savez). If voxel count exceeds limit (computation protection), CMP fails, skip skeletonization."""
    import cc3d
    from scipy import ndimage as ndi
    t0 = time.monotonic(); sp = np.asarray(sp, np.float64)
    out = dict(sid=sid, spacing=sp, nonempty=bool(P.any()), ok=False, reason="")
    if not P.any():
        out["reason"] = "empty mask"; return out
    if int(P.sum()) > limit:
        out.update(reason="Voxel count exceeds computation protection (2 × Train max foreground voxel count)", n_vox=int(P.sum())); return out
    F = ndi.binary_fill_holes(P)
    lab = cc3d.connected_components(F.astype(np.uint8), connectivity=26); cnts = np.bincount(lab.ravel()); cnts[0] = 0
    big = int(np.argmax(cnts)); out.update(b0=int((cnts > 0).sum()), largest_frac=float(cnts[big] / cnts.sum()), n_vox=int(cnts.sum()))
    out["b1"] = betti1(F, out["b0"])
    idx = np.argwhere(F); out["bbox_ext_mm"] = ((idx.max(0) - idx.min(0) + 1) * sp).astype(np.float64)
    try:
        out["watertight"] = watertight(F)
    except Exception as ex:
        out["watertight"] = False; out["wt_err"] = repr(ex)[:120]
    V, E, rad = kimi(F, sp); out["t_kimi"] = round(time.monotonic() - t0, 2)
    if len(V):
        vi = np.clip(np.round(V / sp).astype(np.int64), 0, np.array(F.shape) - 1)
        keep = lab[vi[:, 0], vi[:, 1], vi[:, 2]] == big
        new = np.full(len(V), -1, np.int64); new[keep] = np.arange(int(keep.sum()))
        E = E[keep[E[:, 0]] & keep[E[:, 1]]]; V, rad = V[keep], rad[keep]; E = new[E]
    out["n_vert"] = int(len(V))
    if len(V) < 2 or len(E) < 1:
        out["reason"] = "Fewer than 2 vertices in skeleton"; return out
    T = skeleton_tree(V, E, rad, sp)
    if T is None:
        out["reason"] = "Skeleton graph has no branch"; return out
    pc = sample_cloud(T["br"], sid)
    if pc is None:
        out["reason"] = "Skeleton total length is 0"; return out
    br = T["br"]
    out.update(ok=True, pc=pc, pcn=shape_norm(pc), L=np.array([d["L"] for d in br]), rbar=np.array([d["rbar"] for d in br]),
               DM=np.array([d["DM"] for d in br]), gen=np.array([d["gen"] for d in br]), theta=T["theta"], murray=T["murray"],
               slope=T["slope"], depth=T["depth"], n_branch=T["n_branch"], n_burr=T["n_burr"], n_loop=T["n_loop"],
               unreached=T["unreached"], topo=T["topo"], total_len=T["total_len"])
    out["sec"] = round(time.monotonic() - t0, 2)
    return out


def meas_path(kind, key):
    return MEAS / kind / f"{key}.npz"


def _measure_job(job):
    kind, key, src = job
    f = meas_path(kind, key)
    if f.exists():
        return key, "existing"
    limit = vox_limit(anat_of_key(kind, key))
    try:
        if src.startswith("bank:"):
            P, sp = G.bank_mask(src[5:])
        elif src.startswith("r1:"):
            u = src[3:]; P, z = G.read_mask(G.OUT / "r1" / "masks" / f"{u}.npz"); sp = np.load(G.BANK / f"{u}.npz")["spacing"].astype(np.float64)
        else:
            P, z = G.read_mask(src); sp = z["spacing"].astype(np.float64)
        rec = measure_mask(P, sp, key if kind != "r1" else f"r1__{key}", limit=limit)
    except Exception as ex:
        import traceback
        rec = dict(sid=key, ok=False, nonempty=False, reason="error " + repr(ex)[:200], tb=traceback.format_exc()[-600:])
    f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp, **{k: (np.asarray(v) if not isinstance(v, str) else np.array(v)) for k, v in rec.items()}); tmp.replace(f)
    return key, rec.get("reason") or "ok"


def gen_jobs(gen_dir, variant):
    """Generate sample: measure only through V1–V3–V2; others generated intentionally as invalid, do not run skeleton. variant: pv1 / zero."""
    lim = train_max_ext(); jobs, skipped = [], []
    for sid, r in gen_records(gen_dir).items():
        if isinstance(r.get("mask_ext_mm_by"), dict):                      # 10-21: Consistent with g1_eval.Ctx.add, use this variant's own mask bounding box (otherwise V3 determines both sides inconsistent)
            r = dict(r); r["mask_ext_mm"] = r["mask_ext_mm_by"].get(variant)
        mp = Path(gen_dir) / variant / "masks" / f"{sid}.npz"
        if validity_pre(r, lim, variant)["V2"] and mp.exists():
            jobs.append(("gen/" + variant, sid, str(mp)))
        else:
            skipped.append(sid)
    return jobs, skipped


def train_max_ext(workers=12):
    from train_limits import load
    return {"by_anat": load("ext")}


def validity_pre(r, lim, variant="pv1"):
    """V1 (geometry finite, topology closed, with anchor) → V3 (geometry layer: lumen bounding box (anchor ± r) and mask bounding box axis-wise ≤ 1.5 × Train maximum),
    and grid computation protection not triggered) → V2 (mask for this protocol is not empty). V3 performs geometry check before rasterization (uncontrolled geometry not rasterized, gen_g0 records skip_recon),
    Thus, the cumulative order is V1 → V3 → V2 → V4 → V5 → V6; the overall pass rate is independent of order. Grid = sample's self-supporting bounding box expanded by 8 voxels,
    The mask does not touch the grid boundary; real masks typically end at the field of view boundary, so "touching the boundary" is not a criterion for invalidity."""
    lim = lim.get("by_anat", lim)
    v1 = "error" not in r and bool(r.get("finite")) and r.get("n_anchor", 0) > 0
    lm = np.asarray(lim[r["an"]]) * 1.5 if r.get("an") in lim else None
    ok_ext = lambda e: e is None or bool(np.all(np.asarray(e) <= lm))
    grid_ok = r.get("grid_shape") is None or float(np.prod(r["grid_shape"])) <= GRID_FACTOR * crop_max(r["an"])   # Calculation protection, consistent for all samples
    v3 = v1 and lm is not None and "skip_recon" not in r and r.get("tube_ext_mm") is not None and ok_ext(r.get("tube_ext_mm")) \
        and ok_ext(r.get("mask_ext_mm")) and grid_ok
    v2 = v3 and (r.get("mask_vox") or {}).get(variant, 0) > 0
    return dict(V1=v1, V2=v2, V3=v3)


def cmd_measure(a):
    global MEAS
    from multiprocessing import Pool
    if getattr(a, "meas_dir", None):                                        # Optional (G1, §82.42.30): Measurement written to another root directory; default behavior unchanged
        MEAS = Path(a.meas_dir)
    jobs = []
    for spec in a.what:
        kind, _, arg = spec.partition(":")
        if kind == "train":                                                 # All Train (S9 training set side, IQR, V3 upper limit)
            jobs += [("real", u, "bank:" + u) for an in G.AN_ORDER for u in G.by_anat("Train")[an]]
        elif kind == "val":
            jobs += [("real", u, "bank:" + u) for an in G.AN_ORDER for u in G.by_anat("Val")[an]]
        elif kind == "subsets":
            s = G.load_subsets(); jobs += [("real", u, "bank:" + u) for k in ("sel_ref", "anchor") for an in G.AN_ORDER for u in s[k][an]]
        elif kind == "r1":                                                  # R1 blocks and ladders used in reconstruction (already reconstructed)
            bl = load_blocks(); us = [r["uid"] for an in G.AN_ORDER for r in bl["r1"][an]]
            jobs += [("r1", u, "r1:" + u) for u in us if (G.OUT / "r1" / "masks" / f"{u}.npz").exists()]
        elif kind == "blocks":                                              # all real masks referenced in blocks.json (B0, B0', R1 block references)
            bl = load_blocks()
            us = [u for k in ("b0_tau", "b0_val") for an in G.AN_ORDER for u in bl[k][an]] + \
                 [x for an in G.AN_ORDER for r in bl["r1"][an] for x in (r["uid"], r["ref"])]
            jobs += [("real", u, "bank:" + u) for u in us]
        elif kind.startswith("gen"):                                        # gen:<directory>:<pv1>|zero>
            d, _, var = arg.rpartition(":"); j, sk = gen_jobs(d, var); jobs += j
            print(f"{d} {var}: measure {len(j)}, V1–V3 not passed (not assessed) {len(sk)}", flush=True)
    seen = set(); jobs = [j for j in jobs if not ((j[0], j[1]) in seen or seen.add((j[0], j[1])))]
    todo = [j for j in jobs if not meas_path(j[0], j[1]).exists()]
    if a.reverse:                                                            # Processing the same queue bidirectionally from both ends with another forward-measurement process
        todo = todo[::-1]
    print(f"measurement {len(jobs)} items, pending {len(todo)}, process {a.workers}", flush=True)
    t0 = time.monotonic(); n = 0; bad = 0
    with Pool(a.workers, maxtasksperchild=50) as pool:
        for key, msg in pool.imap_unordered(_measure_job, todo, chunksize=1):
            n += 1; bad += msg not in ("ok", "existing")
            if n % 100 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} ({time.monotonic() - t0:.0f}s, not successful {bad})", flush=True)


def _betti_job(job):
    kind, key, src = job; f = meas_path(kind, key)
    try:
        z = dict(np.load(f, allow_pickle=False))
        if "b1" in z or not bool(z.get("nonempty", False)):
            return key, "skip"
        from scipy import ndimage as ndi
        import cc3d
        P, sp = G.bank_mask(src[5:]) if src.startswith("bank:") else (G.read_mask(src)[0], None)
        F = ndi.binary_fill_holes(P); b0 = int(cc3d.connected_components(F.astype(np.uint8), connectivity=26).max())
        z["b1"] = np.asarray(betti1(F, b0)); z["b0"] = np.asarray(b0)
        tmp = f.with_suffix(".tmp.npz"); np.savez(tmp, **z); tmp.replace(f)
        return key, "ok"
    except Exception as ex:
        return key, "error " + repr(ex)[:120]


def cmd_betti(a):
    """Compute β1 for true mask measurements earlier than β1 field (without rerunning skeleton): Val fully referenced from blocks.json true mask."""
    from multiprocessing import Pool
    bl = load_blocks()
    us = [u for an in G.AN_ORDER for u in G.by_anat("Val")[an]] + [u for k in ("b0_tau", "b0_val") for an in G.AN_ORDER for u in bl[k][an]] + \
         [x for an in G.AN_ORDER for r in bl["r1"][an] for x in (r["uid"], r["ref"])]
    jobs = [("real", u, "bank:" + u) for u in dict.fromkeys(us) if meas_path("real", u).exists()]
    print(f"β1 backup candidate {len(jobs)}", flush=True); n = 0
    with Pool(a.workers) as pool:
        for key, msg in pool.imap_unordered(_betti_job, jobs, chunksize=4):
            n += msg == "ok"
    print(f"recompute missing values {n}", flush=True)


def cmd_verify_cache(a):
    """Compare bit-by-bit the kimimaro skeleton (volumetrically processed) of this pipeline with refcache (as written in eval_masks.py)."""
    va = G.by_anat("Val"); rng = np.random.default_rng(0); res = []
    for an in G.AN_ORDER:
        for u in rng.choice(va[an], min(a.n, len(va[an])), replace=False):
            P, sp = G.bank_mask(u); V, E, rad = kimi(P, sp); sk = voxelise(V, E, sp, P)
            z = np.load(REFCACHE / f"{u}.kimi.npz"); ref = np.unpackbits(z["bits"])[: P.size].reshape(P.shape).astype(bool)
            res.append(dict(uid=str(u), an=an, equal=bool(np.array_equal(sk, ref)), n_ref=int(ref.sum()), n_mine=int(sk.sum())))
            print(res[-1], flush=True)
    (G.OUT / "verify_refcache.json").write_text(json.dumps(res, indent=1))
    print(f"bitwise identical {sum(r['equal'] for r in res)}/{len(res)}")


# =================================================================================================
# Subset of R1 (redefined after GPU limitation, see g0_common.R1_RUNS) and reconstruction (nnunet_v4)
# =================================================================================================
def cmd_r1subset(a):
    """For each anatomy: sample n_R1 = min(n_val, available_count) cases (from the union of three sources) with final method coding; if available_count > n_val, use fixed seed
    Randomly sample without replacement). If n_R1 < n_val, randomly select n_R1 cases from Val with fixed seed to serve as reference for R1 block (1-NNA requires equal quantities on both sides).
    Row of block R1: B0' (true mask of same batch of train cases), R1 (representation and reconstruction by this method), G0 (first n_R1 samples), all refer to this reference."""
    from build_bank import ANATOMY
    rows = G.r1_rows(); va = G.by_anat("Val"); out = dict(rule=cmd_r1subset.__doc__.strip(), runs=[str(r) for r in G.R1_RUNS],
                                                         by_anat={}, ref={}, source={})
    for ai, an in enumerate(G.AN_ORDER):
        av = sorted(u for u in rows if ANATOMY[u.split("__")[0]] == an); n = len(va[an])
        rng = np.random.default_rng([G.SUBSET_SEED, ai, 13])
        pick = sorted(rng.choice(av, n, replace=False).tolist()) if len(av) > n else av
        out["by_anat"][an] = pick; out["source"].update({u: rows[u][0] for u in pick})
        out["ref"][an] = sorted(rng.choice(va[an], len(pick), replace=False).tolist()) if len(pick) < n else va[an]
        print(an, "available", len(av), "take", len(pick), "n_val", n)
    (G.OUT / "r1_subset.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))



def cmd_r1recon(a):
    """Same as experiments/mixed/recon_from_syms.py's shape layer reconstruction (codec_tree → Tree → Support.rasterise → KC), no scoring."""
    import torch
    sys.path.insert(0, str(ROOT / "experiments/mixed")); sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
    import encode_shape as ES
    from evaluate import load_codec
    from geo_bitstream import load_cfg, Prior64
    from shape_readout import Tree
    from tree_reconstruct import keep_components
    FC = json.loads((ROOT / "configs/experiments/final_method.json").read_text())["components"]
    ES.QW = a.workers; torch.set_num_threads(2); dev = torch.device(a.device); torch.backends.cuda.matmul.allow_tf32 = True
    gen, dec, ck = ES.load_shape(ROOT / FC["shape_readout"]["path"], dev); K = float(ck["K"]); D = ck["latent_dim"]; A = ck["args"]
    codec, stats = load_codec(ROOT / FC["geometry_codec"]["path"], dev)
    GEO = (load_cfg(ROOT / FC["geometry_stream"]["path"], codec), Prior64(codec)); q, fq = 0.1, 0.02
    rows = {u: r for u, (_, r) in G.r1_rows().items()}                  # Train cases with final code present in all three sources
    od = G.OUT / "r1"; (od / "masks").mkdir(parents=True, exist_ok=True); logf = od / f"recon_s{a.shard:02d}.jsonl"
    todo = [u for i, u in enumerate(sorted(rows)) if i % a.shards == a.shard]
    done = {u for u in todo if (od / "masks" / f"{u}.npz").exists()}
    with open(logf, "a") as fh:
        for u in todo:
            if u in done:
                continue
            t0 = time.monotonic(); e = rows[u]["shape_codec"]; rec = dict(uid=u)
            try:
                z = np.load(e["res"]["0.1"]["sym_file"]); d = np.load(G.BANK / f"{u}.npz"); sp = d["spacing"].astype(np.float64)
                from common import load_mask
                L = load_mask(d)
                raw, C, R, gb = ES.codec_tree(u, codec, stats, K, A["keep_band"], A["keep_far"], dev, int(e["deg_code"]), GEO, True)
                chk = dict(deg=bool(np.array_equal(np.asarray(raw["deg_b"], np.int64), z["sym_deg"].astype(np.int64))),
                           yq=bool(np.array_equal(raw["geo_sym"]["yq"].astype(np.int64), z["geo_yq"].astype(np.int64))),
                           nb=raw["n_branch"] == e["n_branch"], nj=raw["n_junc"] == e["n_junc"])
                tree = Tree(raw, dev, D); Sup = ES.Support(C, R, L.shape, sp)
                sym = torch.as_tensor(z["sym"].astype(np.float32), device=dev); nb, nk = tree.n_branch, int(e["deg_code"]) + 1; ns = nb * nk * D
                Zs = sym[:ns].reshape(nb, nk, D) * q; Zj = torch.zeros(max(tree.n_junc, 1), D, device=dev)
                if tree.n_junc:
                    Zj[:tree.n_junc] = sym[ns:].reshape(tree.n_junc, D) * q
                sf = torch.as_tensor(z["sym_film"].astype(np.float32), device=dev) * fq
                P = Sup.rasterise(tree, gen, dec, Zs, Zj, dev, chunk=50_000, film=(sf[0], sf[1])); P = keep_components(P) if P.any() else P   # Chunking affects only the last digits of floating-point results
                G.save_mask(od / "masks" / f"{u}.npz", P, spacing=sp)
                inter = int((P & L).sum()); rec.update(check=chk, dice=2 * inter / max(1, int(P.sum() + L.sum())), vox=int(P.sum()))
            except Exception as ex:
                rec["error"] = repr(ex)[:300]
            rec["sec"] = round(time.monotonic() - t0, 1); fh.write(json.dumps(rec) + "\n"); fh.flush()


# =================================================================================================
# indicator
# =================================================================================================
class Store:
    """Memory index of measurement results: (Class, id) → record."""

    def __init__(self):
        self.c = {}

    def get(self, kind, key):
        """Protection applies uniformly to all entries: voxels exceeding 2 × maximum foreground voxels in Train are treated as CMP failure even if previously measured."""
        k = (kind, key)
        if k not in self.c:
            p = meas_path(kind, key)
            r = dict(np.load(p, allow_pickle=False)) if p.exists() else None
            if r is not None and "n_vox" in r and int(r["n_vox"]) > vox_limit(anat_of_key(kind, key)):
                r["ok"] = np.asarray(False); r["reason"] = np.array("Voxel count exceeds computation protection (2 × Train max foreground voxel count)")
            self.c[k] = r
        return self.c[k]


def cd_pair(X, Y, tx=None, ty=None):
    from scipy.spatial import cKDTree
    tx = tx or cKDTree(X); ty = ty or cKDTree(Y)
    return 0.5 * (ty.query(X, k=1)[0].mean() + tx.query(Y, k=1)[0].mean())


_CL = None


def _cd_rows(args):
    """A group of row i vs. column j CD (_CL: cloud array list, pre-set before fork); when sym, only count upper triangle where j > i."""
    from scipy.spatial import cKDTree
    rows, cols, sym = args; X = _CL; out = np.full((len(rows), len(cols)), np.nan); tc = {}
    for a_, i in enumerate(rows):
        ti = cKDTree(X[i])
        for b_, j in enumerate(cols):
            if sym and j <= i:
                continue
            if j not in tc:
                tc[j] = cKDTree(X[j])
            out[a_, b_] = 0.5 * (tc[j].query(X[i], k=1)[0].mean() + ti.query(X[j], k=1)[0].mean())
    return rows, out


def dist_matrix(clouds, rows, cols, workers):
    """clouds: list; rows, cols: index lists → (len(rows), len(cols)) CD matrix (parallel, row-blocked).
    when rows == cols, only compute the upper triangle and mirror (CD symmetry), diagonal is 0."""
    global _CL
    from multiprocessing import Pool
    sym = list(rows) == list(cols)
    _CL = clouds; D = np.zeros((len(rows), len(cols))); pos = {r: k for k, r in enumerate(rows)}
    order = list(rows)
    if sym:                                                               # Unequal workload across rows of upper triangle: interleaved blocking for load balancing
        nb = workers * 8; chunks = [(order[k::nb], cols, True) for k in range(nb) if order[k::nb]]
    else:
        blk = max(1, int(math.ceil(len(rows) / (workers * 4)))); chunks = [(order[i:i + blk], cols, False) for i in range(0, len(order), blk)]
    with Pool(workers) as pool:
        for rr, out in pool.imap_unordered(_cd_rows, chunks):
            for a_, r in enumerate(rr):
                D[pos[r]] = out[a_]
    if sym:
        iu = np.triu_indices(len(rows), 1); D[(iu[1], iu[0])] = D[iu]; np.fill_diagonal(D, 0.0)
    return D


def one_nna(D, lab, valid, rng):
    """1-NNA (Leave-one-neighbor; random break tie with finite distance). lab: 0 generated / 1 reference.
    Invalid samples on the generation side (intentional generation) are counted as classification correct and are not considered as neighbors for any sample; samples with measurement failure on the reference side (should not occur) are excluded and not considered as candidates.
    → (Overall Accuracy, Generated Side, Reference Side)"""
    n = len(lab); D = D.copy(); np.fill_diagonal(D, np.inf); D[:, ~valid] = np.inf
    corr = np.zeros(n, bool); use = valid | (lab == 0)
    for i in range(n):
        if not valid[i]:
            corr[i] = True; continue
        m = D[i].min()
        if not np.isfinite(m):
            corr[i] = True; continue
        cand = np.flatnonzero(D[i] == m); j = cand[rng.integers(len(cand))] if len(cand) > 1 else cand[0]
        corr[i] = lab[j] == lab[i]
    return 100 * corr[use].mean(), 100 * corr[lab == 0].mean(), 100 * corr[use & (lab == 1)].mean()


def one_nna_boot(D, lab, valid, B, seed):
    """Bootstrap method excluding homologous copies (GENERATION_PLAN_v1 §3.5): Independent with replacement from both sides, copies of the same original sample are not considered neighbors → 95% confidence interval."""
    rng = np.random.default_rng(seed); g = np.flatnonzero(lab == 0); r = np.flatnonzero((lab == 1) & valid); vals = []
    for _ in range(B):
        I = np.concatenate([rng.choice(g, len(g)), rng.choice(r, len(r))])
        Db = D[np.ix_(I, I)].copy(); Db[I[:, None] == I[None, :]] = np.inf; Db[:, ~valid[I]] = np.inf
        lb = lab[I]; vb = valid[I]; m = Db.min(1); j = Db.argmin(1)
        corr = np.where(~vb | ~np.isfinite(m), True, lb[j] == lb)
        vals.append(100 * corr.mean())
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def mmd_cov(Dgr, gvalid):
    """Dgr: CD of (n_gen, n_ref). S1 MMD-match = reference → average of most recent generated; S2 COV = proportion of references chosen as the most recent reference by some generated sample."""
    Dv = Dgr[gvalid]
    if not len(Dv):
        return np.nan, 0.0
    return float(Dv.min(0).mean()), float(len(np.unique(Dv.argmin(1))) / Dgr.shape[1])


def wquant(x, w, q):
    o = np.argsort(x); x, w = x[o], w[o]; c = np.cumsum(w) - 0.5 * w; c /= w.sum()
    return np.interp(q, c, x)


def wvals(recs, key):
    """The quantity of each tree + weighted average weight (equal weight per tree, total weight per tree is 1)."""
    xs, ws = [], []
    for r in recs:
        if r is None or not bool(r["ok"]):
            continue
        v = np.atleast_1d(np.asarray(r[key], np.float64)); v = v[np.isfinite(v)]
        if len(v):
            xs.append(v); ws.append(np.full(len(v), 1.0 / len(v)))
    return (np.concatenate(xs), np.concatenate(ws)) if xs else (np.zeros(0), np.zeros(0))


def morph_M(gen_recs, ref_recs, iqr):
    from scipy.stats import wasserstein_distance
    out = {}
    for k in K7:
        xg, wg = wvals(gen_recs, k); xr, wr = wvals(ref_recs, k)
        out[k] = float(wasserstein_distance(xg, xr, wg, wr) / iqr[k]) if len(xg) and len(xr) else np.nan
    vals = [v for v in out.values() if np.isfinite(v)]
    out["M"] = float(np.mean(vals)) if len(vals) == len(K7) else np.nan
    return out


def train_iqr(store):
    """P2 IQR: IQR of all anatomy trained with tree equal weighting (determined only by Train)."""
    f = G.OUT / "train_iqr.json"
    if f.exists():
        return json.loads(f.read_text())
    tr = G.by_anat("Train"); out = {}
    for a in G.AN_ORDER:
        recs = [store.get("real", u) for u in tr[a]]; out[a] = {}
        for k in K7:
            x, w = wvals(recs, k); q1, q3 = wquant(x, w, 0.25), wquant(x, w, 0.75)
            out[a][k] = float(q3 - q1) if q3 > q1 else float(np.std(x) + 1e-9)
    f.write_text(json.dumps(out, indent=1))
    return out


def ok_cloud(r, key):
    return None if r is None or not bool(r["ok"]) else r[key].astype(np.float64) - (r[key].astype(np.float64).mean(0) if key == "pc" else 0.0)


class Dists:
    """The CD (mm) and shape protocols for all entries ((class, id)) within an anatomy, calculated only once between every pair; exclude invalid entries (measurement failure or side generation not passing V1–V3–V2)
    The row count is inf. Each comparison takes its child block."""

    def __init__(self, store, items, pre_ok, workers):
        self.items = list(dict.fromkeys(items)); self.ix = {k: i for i, k in enumerate(self.items)}
        recs = [store.get(*k) if (pre_ok is None or pre_ok(*k)) else None for k in self.items]
        self.valid = np.array([r is not None and bool(r["ok"]) for r in recs]); self.D = {}
        idx = np.flatnonzero(self.valid).tolist()
        for mode, key in (("mm", "pc"), ("shape", "pcn")):
            cl = [ok_cloud(r, key) if v else np.zeros((1, 3)) for r, v in zip(recs, self.valid)]
            D = np.full((len(self.items), len(self.items)), np.inf)
            if idx:
                D[np.ix_(idx, idx)] = dist_matrix(cl, idx, idx, workers)
            self.D[mode] = D

    def sub(self, mode, A, B):
        return self.D[mode][np.ix_([self.ix[k] for k in A], [self.ix[k] for k in B])]

    def ok(self, A):
        return self.valid[[self.ix[k] for k in A]]


def compare_sets(store, sets, ref_name, gen_names, an, iqr, dists, B=1000, pre_ok=None):
    """sets: {name: [(class, id)...]}; ref_name is the reference set; gen_names are compared against the reference → {name: metric}. Distance is taken from dists (Dists).
    pre_ok(class, id): generate sample whether passes V1–V3–V2 (all failures are recorded as per protocol as invalid)."""
    res = {n: {} for n in gen_names}; R = sets[ref_name]
    for mode in ("mm", "shape"):
        for n in gen_names:
            Gs = sets[n]; I = Gs + R; lab = np.r_[np.zeros(len(Gs), int), np.ones(len(R), int)]
            Dsub = dists.sub(mode, I, I); vsub = dists.ok(I)
            acc, ag, ar = one_nna(Dsub, lab, vsub, np.random.default_rng(0))
            ci = one_nna_boot(Dsub, lab, vsub, B, 1) if B else None
            res[n]["P1a" if mode == "mm" else "P1b"] = dict(acc=acc, gen_side=ag, ref_side=ar, ci95=ci, n_gen=len(Gs), n_ref=len(R),
                                                           n_gen_valid=int(dists.ok(Gs).sum()), n_ref_valid=int(dists.ok(R).sum()))
            if mode == "mm":
                Dgr = dists.sub("mm", Gs, R); vg = dists.ok(Gs); mmd, cov = mmd_cov(Dgr, vg)
                gg = dists.sub("mm", Gs, Gs)[np.triu_indices(len(Gs), 1)]; rr = dists.sub("mm", R, R)[np.triu_indices(len(R), 1)]
                gg, rr = gg[np.isfinite(gg)], rr[np.isfinite(rr)]
                res[n].update(S1_mmd=mmd, S2_cov=100 * cov, S10_div_ratio=float(gg.mean() / rr.mean()) if len(gg) and len(rr) else np.nan)
                if B:                                                       # Case self-service interval (bidirectional with replacement resampling)
                    rngb = np.random.default_rng(2); mm_, cv_ = [], []
                    for _ in range(B):
                        gi = rngb.choice(len(Gs), len(Gs)); ri = rngb.choice(len(R), len(R))
                        m_, c_ = mmd_cov(Dgr[np.ix_(gi, ri)], vg[gi]); mm_.append(m_); cv_.append(100 * c_)
                    res[n]["S1_ci95"] = [float(np.nanpercentile(mm_, 2.5)), float(np.nanpercentile(mm_, 97.5))]
                    res[n]["S2_ci95"] = [float(np.percentile(cv_, 2.5)), float(np.percentile(cv_, 97.5))]
    get = lambda k: store.get(*k) if (pre_ok is None or pre_ok(*k)) else None
    ref_recs = [get(k) for k in R]
    for n in gen_names:
        g_recs = [get(k) for k in sets[n]]
        res[n]["P2"] = morph_M(g_recs, ref_recs, iqr[an]) if iqr is not None else {"M": np.nan, "pending": "Training not completed, IQR not determined"}
        if B and iqr is not None:
            rngb = np.random.default_rng(3); Ms = []
            for _ in range(min(B, 200)):
                gi = rngb.choice(len(g_recs), len(g_recs)); ri = rngb.choice(len(ref_recs), len(ref_recs))
                Ms.append(morph_M([g_recs[i] for i in gi], [ref_recs[i] for i in ri], iqr[an])["M"])
            res[n]["P2"]["M_ci95"] = [float(np.nanpercentile(Ms, 2.5)), float(np.nanpercentile(Ms, 97.5))]
        ok_ = lambda rs: [r for r in rs if r is not None and bool(r["ok"])]
        tg = [str(r["topo"]) for r in ok_(g_recs)]; tr_ = [str(r["topo"]) for r in ok_(ref_recs)]
        nbg = [int(r["n_branch"]) for r in ok_(g_recs)]; nbr = [int(r["n_branch"]) for r in ok_(ref_recs)]
        iq = lambda v: float(np.subtract(*np.percentile(v, [75, 25]))) if len(v) else np.nan
        b1g = [int(r["b1"]) for r in ok_(g_recs) if "b1" in r]; b1r = [int(r["b1"]) for r in ok_(ref_recs) if "b1" in r]
        res[n].update(S10_unique_topo=100 * len(set(tg)) / max(1, len(sets[n])), S10_unique_topo_ref=100 * len(set(tr_)) / max(1, len(R)),
                      S10_nbranch_iqr_ratio=iq(nbg) / iq(nbr) if nbr and iq(nbr) else np.nan,
                      n_branch_median=float(np.median(nbg)) if nbg else np.nan, n_branch_median_ref=float(np.median(nbr)) if nbr else np.nan,
                      b1_q=[float(q) for q in np.percentile(b1g, [10, 50, 90])] if b1g else None,
                      b1_q_ref=[float(q) for q in np.percentile(b1r, [10, 50, 90])] if b1r else None, b1_n=len(b1g))
    return res


def s9_copy(store, set_keys, train_keys, workers, pre_ok=None):
    """Nearest neighbor CD (mm protocol) from each sample to Train (all anatomy trained); exclude self if sample is in Train; invalid samples recorded as NaN (not counted as copy)."""
    recs = [store.get(*k) if (pre_ok is None or pre_ok(*k)) else None for k in set_keys]; trecs = [store.get("real", u) for u in train_keys]
    cl = [ok_cloud(r, "pc") for r in recs] + [ok_cloud(r, "pc") for r in trecs]
    valid = np.array([c is not None for c in cl]); clouds = [c if c is not None else np.zeros((1, 3)) for c in cl]
    ns = len(recs); rows = [i for i in range(ns) if valid[i]]; cols = [ns + j for j in range(len(trecs)) if valid[ns + j]]
    D = dist_matrix(clouds, rows, cols, workers); out = np.full(ns, np.nan)
    tk = [train_keys[c - ns] for c in cols]
    for a_, i in enumerate(rows):
        d = D[a_].copy()
        if set_keys[i][0] == "real" and set_keys[i][1] in train_keys:
            d[[b for b, u in enumerate(tk) if u == set_keys[i][1]]] = np.inf
        out[i] = d.min()
    return out


LADDER_N = 20


def strat_b0(an, which, used, rng):
    """B0 stratified by dataset: in the reference set (which = val / sel_ref) where dataset D has c(D) cases, take c(D) cases from dataset D for Train:
    First, take the cases from the anchor subset within this dataset (anchor itself is randomly sampled by subject group); if insufficient, supplement from the remaining Train (excluding used) using rng."""
    anc = G.load_subsets()["anchor"][an]; tr = G.train_by_ds(); out = []
    for ds, c in G.strata(an, which):
        a_ = [u for u in anc if G.ds_of(u) == ds]
        rest = [u for u in sorted(tr[ds]) if u not in set(a_) and u not in used]
        out += (a_ + rng.permutation(rest).tolist())[:c]
    return out


def cmd_blocks(a):
    """write blocks.json and ladder.json (fixed before running, all using fixed seed):
      b0_tau / b0_val[an] stratified by dataset (strat_b0; b0_tau excluding reference set sel_ref);
      r1[an]               R1 block: for each dataset m(D) = min(number of finalized-encoded training cases, number of D cases in Val), sample cases without replacement using fixed seed and same dataset
                           Reference Val, and pair with the j-th G0 sample at this layer (anatomy index g = layer start + j);
      ladder[an]           error ladder (post-hoc diagnosis, not pre-registered): take min(20, number of rows) rows from r1[an] with fixed seed."""
    rows = G.r1_rows(); s = G.load_subsets(); out = dict(rule=cmd_blocks.__doc__.strip(), b0_tau={}, b0_val={}, r1={}, ladder={})
    va = G.by_anat("Val")
    for ai, an in enumerate(G.AN_ORDER):
        out["b0_tau"][an] = strat_b0(an, "sel_ref", set(s["sel_ref"][an]), np.random.default_rng([G.SUBSET_SEED, ai, 21]))
        out["b0_val"][an] = strat_b0(an, "val", set(), np.random.default_rng([G.SUBSET_SEED, ai, 22]))
        rng = np.random.default_rng([G.SUBSET_SEED, ai, 23]); blk = []; off = 0
        for ds, c in G.strata(an, "val"):
            av = sorted(u for u in rows if G.ds_of(u) == ds); m = min(len(av), c)
            us = sorted(rng.choice(av, m, replace=False).tolist()) if m else []
            rf = sorted(rng.choice([u for u in va[an] if G.ds_of(u) == ds], m, replace=False).tolist()) if m else []
            blk += [dict(ds=ds, uid=u, ref=r, g=off + j, src=rows[u][0]) for j, (u, r) in enumerate(zip(us, rf))]; off += c
        out["r1"][an] = blk
        k = min(LADDER_N, len(blk)); pick = sorted(np.random.default_rng([G.SUBSET_SEED, ai, 24]).choice(len(blk), k, replace=False).tolist())
        out["ladder"][an] = [blk[i] for i in pick]
        print(an, "B0 val", len(out["b0_val"][an]), "R1 block", len(blk), {ds: sum(r["ds"] == ds for r in blk) for ds, _ in G.strata(an, "val")},
              "ladder", k, flush=True)
    (G.OUT / "blocks.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (G.OUT / "ladder.json").write_text(json.dumps(dict(by_anat={an: [dict(uid=r["uid"], ds=r["ds"]) for r in out["ladder"][an]]
                                                               for an in G.AN_ORDER}), indent=1))


def load_blocks():
    return json.loads((G.OUT / "blocks.json").read_text())


def stage_sets(stage, an, sel):
    """Collection of stages (fully stratified by dataset, equal number of cases on both sides)."""
    s = G.load_subsets(); bl = load_blocks()
    if stage == "tau":
        sets = {"ref": [("real", u) for u in s["sel_ref"][an]], "B0": [("real", u) for u in bl["b0_tau"][an]]}
        n = len(s["sel_ref"][an])
        for t in G.TAUS:
            sets[f"G0_t{t:g}"] = [("gen/pv1", f"tau_{an}_t{t:g}_{i:04d}") for i in range(n)]
        return sets
    tau = sel["tau"]; n = len(G.by_anat("Val")[an])
    if stage == "val":
        return {"ref": [("real", u) for u in G.by_anat("Val")[an]], "B0": [("real", u) for u in bl["b0_val"][an]],
                "G0_pv1": [("gen/pv1", f"val_{an}_t{tau:g}_{i:04d}") for i in range(n)],
                "G0_zero": [("gen/zero", f"val_{an}_t{tau:g}_{i:04d}") for i in range(n)]}
    if stage == "val_r1":
        b = bl["r1"][an]
        return {"ref": [("real", r["ref"]) for r in b], "B0p": [("real", r["uid"]) for r in b], "R1": [("r1", r["uid"]) for r in b],
                "G0_pv1": [("gen/pv1", f"val_{an}_t{tau:g}_{r['g']:04d}") for r in b]}
    if stage == "ladder":                                                    # Post-hoc diagnosis (non-preregistered)
        b = bl["ladder"][an]
        return {"ref": [("real", r["ref"]) for r in b], "B0": [("real", r["uid"]) for r in b], "R1": [("r1", r["uid"]) for r in b],
                "G0_TG": [("gen/pv1", f"condTG_{an}_t{tau:g}_{i:04d}") for i in range(len(b))],
                "G0_T": [("gen/pv1", f"condT_{an}_t{tau:g}_{i:04d}") for i in range(len(b))],
                "G0_pv1": [("gen/pv1", f"val_{an}_t{tau:g}_{r['g']:04d}") for r in b]}
    raise ValueError(stage)


def gen_records(gen_dir):
    """Record sample by sample (for the same sid, take the last row: rows from re-runs appear later). Versions before V3 lacked tube_ext_mm, calculated from anchor points in diagnosis
    (K = 3: lumen radius r = R / 3; same as gen_g0.reconstruct)."""
    out = {}
    for f in sorted(glob.glob(str(Path(gen_dir) / "samples_s*.jsonl"))):
        for l in open(f):
            r = json.loads(l); out[r["sid"]] = r
    for sid, r in out.items():
        if "error" not in r and "tube_ext_mm" not in r and r.get("n_anchor", 0) > 0:
            fd = Path(gen_dir) / "diag" / f"{sid}.npz"
            if fd.exists():
                z = np.load(fd); C = z["C"].astype(np.float64); rr = z["R"].astype(np.float64) / 3.0
                if len(C) and np.isfinite(C).all() and np.isfinite(rr).all():
                    r["tube_ext_mm"] = ((C + rr[:, None]).max(0) - (C - rr[:, None]).min(0)).tolist()
    return out


def validity_cascade(store, kind, keys, gen_rec, lim, tau_cc):
    """S6 Hierarchical efficiency (cumulative): V1 finite and topologically closed → V2 non-empty → V3 bounding box ≤ 1.5 × Train maximum and not clipped → V4 watertight and edge manifold
    → V5 maximum component proportion ≥ τ_cc (R1's p5) → V6 CMP successful and branch count ≥ 3. True and R1 sample's V1/V3 defined to always pass."""
    lv = np.zeros((len(keys), 6), bool)
    for i, key in enumerate(keys):
        r = store.get(kind, key)
        if kind.startswith("gen"):                                     # Order V1 → V3 → V2 (see validity_pre)
            pre = validity_pre(gen_rec[key], lim, kind.split("/")[1]); v = [pre["V1"], pre["V3"], pre["V2"]]
        else:
            v = [True, True, r is not None and bool(r["nonempty"])]
        v4 = r is not None and bool(r.get("watertight", False))
        v5 = r is not None and "largest_frac" in r and float(r["largest_frac"]) >= tau_cc
        v6 = r is not None and bool(r["ok"]) and int(r.get("n_branch", 0)) >= 3
        lv[i] = np.cumprod(v + [v4, v5, v6]).astype(bool)
    names = ["V1", "V1+V3", "V1+V3+V2", "+V4", "+V5", "+V6"]
    return {nm: float(100 * lv[:, k].mean()) for k, nm in enumerate(names)}


def spacing_of(kind, key, grec):
    if kind.startswith("gen"):
        return np.asarray(grec[key]["spacing"]) if key in grec else None
    return np.load(G.BANK / f"{key}.npz")["spacing"].astype(np.float64)


def ds_of_item(kind, key, grec):
    return grec[key].get("stratum") if kind.startswith("gen") else G.ds_of(key)


def balance_by_ds(gen, ref, grec):
    """Align both sides by dataset: take the first min(number_of_cases_on_both_sides) cases from each dataset (maintain original order)."""
    out_g, out_r = [], []
    for ds in dict.fromkeys(ds_of_item(*k, grec) for k in ref):
        g_ = [k for k in gen if ds_of_item(*k, grec) == ds]; r_ = [k for k in ref if ds_of_item(*k, grec) == ds]
        m = min(len(g_), len(r_)); out_g += g_[:m]; out_r += r_[:m]
    return out_g, out_r


def gen_diag(keys, grec, stage):
    rr = [grec.get(k, {}) for k in keys]; ok = [x for x in rr if "nb" in x]
    if not ok:
        return {}
    fo = [x["frac_anchor_outside_donor"] for x in ok if x.get("frac_anchor_outside_donor") is not None]
    bits = lambda x, k: x.get("bits", {}).get(k, 0)
    return dict(n_records=len(ok), reject_rate=float(np.sum([x["n_reject"] for x in ok]) / np.sum([x["n_reject"] + 1 for x in ok])),
                mean_rejects_per_tree=float(np.mean([x["n_reject"] for x in ok])),
                nb_median=float(np.median([x["nb"] for x in ok])), nb_q=[float(q) for q in np.percentile([x["nb"] for x in ok], [10, 25, 75, 90])],
                single_branch_frac=float(100 * np.mean([x["nb"] == 1 for x in ok])), depth_median=float(np.median([x["depth"] for x in ok])),
                skip_recon=float(100 * np.mean(["skip_recon" in x for x in ok])),
                grid_guard=float(100 * np.mean([x.get("skip_recon") == "grid_guard" for x in ok])),
                frac_anchor_outside_donor_median=float(np.median(fo)) if fo else np.nan,
                deg_mismatch=float(np.mean([x.get("deg_mismatch", 0) for x in ok])),
                ar_mean_outside_support=float(100 * np.mean([(bits(x, "n_far_mean_latent") + bits(x, "n_far_mean_shape")) > 0 for x in ok])),
                unique_sampled_topo=float(100 * len({hashlib.sha1(np.load(gdir_of(stage, k) / "diag" / f"{k}.npz")["par"].tobytes()).hexdigest()
                                                     for k in keys if (gdir_of(stage, k) / "diag" / f"{k}.npz").exists()}) / len(keys)))


def cmd_metrics(a):
    """--stage tau: G0 and B0 for each τ against Train reference set (sel_ref);
    val: G0 (pv1 or zero codes) and B0 vs. Val. The R1 block compares B0′, R1 and the first n_R1 G0 samples with a Val subset matched by dataset and count. S9;
         Sensitivity after removing cases with anisotropy > 3 (as donor or reference); P1a/P1b (description) for each dataset where Val case count ≥ 20;
    ladder (post-diagnosis, non-pre-registration): error ladder B0 → R1 → G0|TG → G0|T → G0, and assign per case CD (same coordinate system, no centroid).
    Comprehensive comparison of bilateral sides stratified by dataset, equal number of cases per dataset (Coordinator 2026-10-01 15:16)."""
    store = Store(); lim = train_max_ext(); out = {}
    tr_all = [u for an_ in G.AN_ORDER for u in G.by_anat("Train")[an_]]
    have_iqr = (G.OUT / "train_iqr.json").exists() or all(meas_path("real", u).exists() for u in tr_all)
    if not have_iqr and a.stage != "tau":
        raise SystemExit("Training not fully completed: P2’s IQR and S9’s training set side both require it")
    iqr = train_iqr(store) if have_iqr else None
    sel = json.loads((G.OUT / "tau_select.json").read_text()) if a.stage in ("val", "ladder") else None
    tr = G.by_anat("Train"); grec = {}
    if a.stage == "tau":
        for t in G.TAUS:
            grec.update(gen_records(G.OUT / f"gen_tau/t{t:g}"))
    else:
        grec.update(gen_records(G.OUT / "gen_val"))
        if a.stage == "ladder":
            for c in ("T", "TG"):
                grec.update(gen_records(G.OUT / "gen_cond" / c))
    pre_ok = lambda kind, key: not kind.startswith("gen") or (key in grec and validity_pre(grec[key], lim, kind.split("/")[1])["V2"])
    bl = load_blocks()
    for an in a.anat.split(","):
        t0 = time.monotonic(); sets = stage_sets(a.stage, an, sel); gnames = [n for n in sets if n != "ref"]
        s1 = stage_sets("val_r1", an, sel) if a.stage == "val" else None
        items = [k for v in sets.values() for k in v] + ([k for v in s1.values() for k in v] if s1 else [])
        dists = Dists(store, items, pre_ok, a.workers)
        tau_cc = 0.0                                                         # V5 threshold: the p5 of the maximum component proportion in anatomy R1 block
        if a.stage in ("val", "ladder"):
            fr = [float(store.get("r1", r["uid"])["largest_frac"]) for r in bl["r1"][an]
                  if store.get("r1", r["uid"]) is not None and "largest_frac" in store.get("r1", r["uid"])]
            tau_cc = float(np.percentile(fr, 5)) if fr else 0.0
        res = compare_sets(store, sets, "ref", gnames, an, iqr, dists, B=a.boot, pre_ok=pre_ok)
        for n in gnames:                                                     # S6 and diagnostic generation
            kind = sets[n][0][0]; keys = [k for _, k in sets[n]]
            res[n]["S6"] = validity_cascade(store, kind, keys, grec, lim, tau_cc)
            if kind.startswith("gen"):
                res[n]["gen_diag"] = gen_diag(keys, grec, a.stage)
        if a.stage == "val":
            rb = compare_sets(store, s1, "ref", ["B0p", "R1", "G0_pv1"], an, iqr, dists, B=a.boot, pre_ok=pre_ok)
            for n in ("B0p", "R1"):
                rb[n]["S6"] = validity_cascade(store, s1[n][0][0], [k for _, k in s1[n]], grec, lim, tau_cc)
            res["_r1block"] = dict(n=len(s1["ref"]), ref_is_full_val=len(s1["ref"]) == len(sets["ref"]), **rb)
            # Anisotropy > 3: remove donor (voxel spacing of generated sample taken from donor) or reference, realign both sides by dataset
            hi = lambda k: (lambda sp: sp is not None and G.aniso(sp) > 3.0)(spacing_of(*k, grec))
            if any(hi(k) for v in sets.values() for k in v):
                sens = {}
                for n in ("G0_pv1", "B0"):
                    g_, r_ = balance_by_ds([k for k in sets[n] if not hi(k)], [k for k in sets["ref"] if not hi(k)], grec)
                    rr_ = compare_sets(store, {"ref": r_, n: g_}, "ref", [n], an, iqr, dists, B=200, pre_ok=pre_ok)[n]
                    sens[n] = dict(n=len(r_), P1a=rr_["P1a"]["acc"], P1b=rr_["P1b"]["acc"], M=rr_["P2"]["M"], S1_mmd=rr_["S1_mmd"])
                res["_aniso_gt3_excluded"] = sens
            # Per dataset (Val with ≥20 cases, description)
            per = {}
            for ds, c in G.strata(an, "val"):
                if c < 20:
                    continue
                r_ = [k for k in sets["ref"] if G.ds_of(k[1]) == ds]; per[ds] = {"n": c}
                for n in ("G0_pv1", "B0"):
                    g_ = [k for k in sets[n] if ds_of_item(*k, grec) == ds]
                    rr_ = compare_sets(store, {"ref": r_, n: g_}, "ref", [n], an, None, dists, B=0, pre_ok=pre_ok)[n]
                    per[ds][n] = dict(P1a=rr_["P1a"]["acc"], P1b=rr_["P1b"]["acc"], S1_mmd=rr_["S1_mmd"], S2_cov=rr_["S2_cov"])
            res["_per_dataset"] = per
            # S9: nearest neighbor to Train; τ_copy = p95 of round-trip CD of block R1
            sets9 = dict(sets, R1=s1["R1"]); names = ["G0_pv1", "G0_zero", "ref", "B0", "R1"]
            dtr = {n: s9_copy(store, sets9[n], tr[an], a.workers, pre_ok) for n in names}
            rt = []
            for r in bl["r1"][an]:
                x, y = store.get("real", r["uid"]), store.get("r1", r["uid"])
                if x is not None and y is not None and bool(x["ok"]) and bool(y["ok"]):
                    rt.append(cd_pair(ok_cloud(x, "pc"), ok_cloud(y, "pc")))
            tcopy = float(np.percentile(rt, 95)); res["_s9"] = dict(tau_copy=tcopy, roundtrip_median=float(np.median(rt)), n_roundtrip=len(rt))
            for n in names:
                d = dtr[n]; dd = d[np.isfinite(d)]
                tgt = res["_r1block"]["R1"] if n == "R1" else res.setdefault(n, {})
                tgt["S9"] = dict(copy_rate=float(100 * np.mean(np.where(np.isfinite(d), d <= tcopy, False))), n_measured=int(len(dd)),
                                 dtr_q=[float(q) for q in np.percentile(dd, [5, 25, 50, 75, 95])] if len(dd) else None)
        if a.stage == "ladder":                                              # Per-case pairing: same coordinate system (without centroiding) CD, mm
            pair = {}
            for n, kind in (("R1", "r1"), ("G0_TG", "gen/pv1"), ("G0_T", "gen/pv1")):
                v = []
                for (_, u), (_, k) in zip(sets["B0"], sets[n]):
                    x, y = store.get("real", u), (store.get("r1", u) if kind == "r1" else (store.get(kind, k) if pre_ok(kind, k) else None))
                    v.append(cd_pair(x["pc"].astype(np.float64), y["pc"].astype(np.float64) + (grid_shift(k, grec) if kind != "r1" else 0.0))
                             if x is not None and y is not None and bool(x["ok"]) and bool(y["ok"]) else np.nan)
                v = np.asarray(v)
                pair[n] = dict(cd_median=float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan,
                               cd_q=[float(q) for q in np.nanpercentile(v, [25, 75])] if np.isfinite(v).any() else None,
                               n_valid=int(np.isfinite(v).sum()), n=len(v))
            res["_paired"] = pair
        res["_meta"] = dict(n_ref=len(sets["ref"]), small=len(sets["ref"]) < G.SMALL_N, tau_cc=tau_cc, sec=round(time.monotonic() - t0, 1),
                            tree_only=an in ("cerebral", "mesenteric"))
        out[an] = res; print(an, json.dumps(short(res), ensure_ascii=False), flush=True)
        (G.OUT / f"metrics_{a.stage}{a.tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


def grid_shift(sid, grec):
    """Generated point cloud coordinates are in their own grid (grid origin = donor coordinate system voxel grid_lo); during pairwise comparison, translated back to donor (=conditional case) coordinate system, mm."""
    r = grec[sid]; return np.asarray(r["grid_lo"], np.float64) * np.asarray(r["spacing"], np.float64)


def gdir_of(stage, sid):
    if sid.startswith("tau_"):
        t = sid.split("_t")[1].split("_")[0]; return G.OUT / "gen_tau" / f"t{t}"
    if sid.startswith("cond"):
        return G.OUT / "gen_cond" / sid.split("_")[0][4:]
    return G.OUT / "gen_val"


def short(res):
    o = {}
    for n, r in res.items():
        if n.startswith("_"):
            continue
        o[n] = {k: (round(r[k]["acc"], 1) if isinstance(r.get(k), dict) and "acc" in r[k] else None) for k in ("P1a", "P1b")}
        if "P2" in r:
            o[n]["M"] = round(r["P2"]["M"], 3) if np.isfinite(r["P2"]["M"]) else None
    return o


def cmd_select_tau(a):
    """Rule (defined before execution): primary key = each anatomy |P1a − 50| equal-weight average (smaller preferred); tie (difference < 1e-9) sequentially compared |P1b − 50|, M; still parallel take τ = 1.
    Read only the results (metrics_tau.json) from the Train reference set, not from Val. M is only needed when the first two keys are tied (at that point, all Train evaluations must be complete)."""
    m = json.loads((G.OUT / "metrics_tau.json").read_text()); tab = {}; ans = [an for an in G.AN_ORDER if an in m]
    assert len(ans) == len(G.AN_ORDER), f"metrics_tau missing anatomy: {set(G.AN_ORDER) - set(ans)}"
    for t in G.TAUS:
        n = f"G0_t{t:g}"
        tab[t] = dict(p1a=float(np.mean([abs(m[an][n]["P1a"]["acc"] - 50) for an in ans])),
                      p1b=float(np.mean([abs(m[an][n]["P1b"]["acc"] - 50) for an in ans])),
                      M=float(np.nanmean([m[an][n]["P2"]["M"] for an in ans])) if all(np.isfinite(m[an][n]["P2"]["M"]) for an in ans) else np.nan,
                      per_anat={an: dict(P1a=m[an][n]["P1a"]["acc"], P1b=m[an][n]["P1b"]["acc"], M=m[an][n]["P2"]["M"],
                                         P1a_ci95=m[an][n]["P1a"]["ci95"]) for an in ans})
    r9 = lambda v: round(v, 9)
    best_a = min(r9(tab[t]["p1a"]) for t in G.TAUS); c1 = [t for t in G.TAUS if r9(tab[t]["p1a"]) == best_a]
    decided_by = "P1a"
    if len(c1) > 1:
        best_b = min(r9(tab[t]["p1b"]) for t in c1); c1 = [t for t in c1 if r9(tab[t]["p1b"]) == best_b]; decided_by = "P1b"
    if len(c1) > 1:
        if any(not np.isfinite(tab[t]["M"]) for t in c1):
            raise SystemExit(f"P1a, P1b at τ ∈ {c1} Parallel branches, need M: re-run metrics --stage tau after all Train is completed")
        best_m = min(r9(tab[t]["M"]) for t in c1); c1 = [t for t in c1 if r9(tab[t]["M"]) == best_m]; decided_by = "M"
    if len(c1) > 1:
        c1 = [max(c1)]; decided_by = "Default τ = 1 (all in parallel)" if 1.0 in c1 else decided_by
    best = c1[0]
    out = dict(tau=best, decided_by=decided_by, rule=cmd_select_tau.__doc__.strip(), table={str(t): v for t, v in tab.items()},
               B0_sel={an: dict(P1a=m[an]["B0"]["P1a"]["acc"], P1b=m[an]["B0"]["P1b"]["acc"], M=m[an]["B0"]["P2"]["M"]) for an in ans})
    (G.OUT / "tau_select.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


# =================================================================================================
# Diagnostic layer (without mask): topology and depth-based branch geometry, generated vs. real Train (anchor subset)
# =================================================================================================
DEPTH_BINS = ((0, 0), (1, 1), (2, 3), (4, 7), (8, 10 ** 9))


def branch_geom(curve, rprof, deg, rdeg, basis):
    """Per branch: centerline length (32-point polyline, mm) and average radius (mm), same algorithm as ctx_entropy.GeoFeat."""
    sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
    from curve_basis import design
    t = np.linspace(0.0, 1.0, 32); Ac, Ar = design(t, deg, basis), design(t, rdeg, basis); nb = len(curve)
    cur = np.asarray(curve, np.float64).reshape(nb, deg + 1, 3)
    L = np.array([np.linalg.norm(np.diff(Ac @ cur[i], axis=0), axis=1).sum() for i in range(nb)])
    Rm = np.exp(np.clip(np.asarray(rprof, np.float64) @ Ar.T, -6.0, 6.0)).mean(1)
    return L, Rm


def depth_of(par):
    par = np.asarray(par, np.int64); d = np.zeros(len(par), np.int64)
    for c in range(len(par)):
        if par[c] >= 0:
            d[c] = d[par[c]] + 1
    return d


def cmd_repstats(a):
    """Topology (branch count, depth, leaf proportion, root child branch count) and depth-binned branch lengths / average radius: G0 (sampled representation, geometry from codec decoded values)
    Real representation of the Train anchor subset (os2s2, uncompressed). W1 normalized by Train-side IQR. Read-only: Train and generated output."""
    from scipy.stats import wasserstein_distance
    sys.path.insert(0, str(ROOT / "experiments/mixed"))
    from common import load_rep
    sel = json.loads((G.OUT / "tau_select.json").read_text()); tau = sel["tau"]; s = G.load_subsets(); va = G.by_anat("Val")
    gdir = Path(a.gen_dir); rec = gen_records(gdir); out = {}
    for an in G.AN_ORDER:
        n = len(va[an]); sids = [f"val_{an}_t{tau:g}_{i:04d}" for i in range(n)] if not a.prefix else \
            [k for k in sorted(rec) if k.startswith(a.prefix + "_" + an + "_")]
        real = {"nb": [], "depth": [], "leaf": [], "root_ar": []}; gen = {k: [] for k in real}
        geo_r = {b: ([], []) for b in DEPTH_BINS}; geo_g = {b: ([], []) for b in DEPTH_BINS}
        for u in s["anchor"][an]:
            r = load_rep(u, "os2s2"); par = np.asarray(r["parent_idx"], np.int64); d = depth_of(par)
            ar = np.bincount(par[par >= 0], minlength=len(par))
            real["nb"].append(len(par)); real["depth"].append(int(d.max())); real["leaf"].append(float(np.mean(ar == 0)))
            real["root_ar"].append(int(ar[np.flatnonzero(par < 0)[0]]))
            L, Rm = branch_geom(r["curve"], r["rprof"], r["deg"], r["rdeg"], r["basis"])
            for b in DEPTH_BINS:
                m = (d >= b[0]) & (d <= b[1]); geo_r[b][0].extend(L[m]); geo_r[b][1].extend(Rm[m])
        for sid in sids:
            r = rec.get(sid)
            fd = gdir / "diag" / f"{sid}.npz"
            if r is None or "error" in r or not fd.exists():
                continue
            z = np.load(fd); par = z["par"].astype(np.int64); d = depth_of(par); ar = np.bincount(par[par >= 0], minlength=len(par))
            gen["nb"].append(len(par)); gen["depth"].append(int(d.max())); gen["leaf"].append(float(np.mean(ar == 0)))
            gen["root_ar"].append(int(ar[0]))
            rep = load_rep(r["donor"], "os2s2")
            L, Rm = branch_geom(z["curve"], z["rprof"], rep["deg"], rep["rdeg"], rep["basis"])
            ok = np.isfinite(L) & np.isfinite(Rm)
            for b in DEPTH_BINS:
                m = (d >= b[0]) & (d <= b[1]) & ok; geo_g[b][0].extend(L[m]); geo_g[b][1].extend(Rm[m])
        q = lambda v: [float(x) for x in np.percentile(v, [10, 50, 90])] if len(v) else None
        iqr = lambda v: float(np.subtract(*np.percentile(v, [75, 25]))) or 1.0
        res = dict(topo={k: dict(real=q(real[k]), gen=q(gen[k]), nW1=float(wasserstein_distance(gen[k], real[k]) / iqr(real[k]))
                                 if len(gen[k]) else None) for k in real}, geom={})
        for b in DEPTH_BINS:
            key = f"depth{b[0]}-{b[1] if b[1] < 10 ** 8 else 'inf'}"; e = {}
            for j, nm in enumerate(("length_mm", "radius_mm")):
                xr, xg = np.asarray(geo_r[b][j]), np.asarray(geo_g[b][j])
                e[nm] = dict(real=q(xr), gen=q(xg), n_real=int(len(xr)), n_gen=int(len(xg)),
                             nW1=float(wasserstein_distance(xg, xr) / iqr(xr)) if len(xg) and len(xr) else None)
            res["geom"][key] = e
        out[an] = res
        print(an, json.dumps({k: (v["real"][1] if v["real"] else None, v["gen"][1] if v["gen"] else None) for k, v in res["topo"].items()}), flush=True)
    (G.OUT / f"repstats{('_' + a.prefix) if a.prefix else ''}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


# =================================================================================================
# Summary and Diagram
# =================================================================================================
def fmt(v, d=1):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def _ci(p):
    return f" [{fmt(p['ci95'][0])}, {fmt(p['ci95'][1])}]" if p.get("ci95") else ""


def _q(v, d=0):
    return "—" if not v else f"{fmt(v[1], d)} [{fmt(v[0], d)}, {fmt(v[2], d)}]"


def cmd_summary(a):
    m = json.loads((G.OUT / "metrics_val.json").read_text()); sel = json.loads((G.OUT / "tau_select.json").read_text())
    lad = json.loads((G.OUT / "metrics_ladder.json").read_text()) if (G.OUT / "metrics_ladder.json").exists() else None
    rs = json.loads((G.OUT / "repstats.json").read_text()) if (G.OUT / "repstats.json").exists() else None
    rows = ("B0", "G0_pv1", "G0_zero"); rrows = ("B0p", "R1", "G0_pv1")
    zh = dict(B0="B0 Real (Train, Stratified)", R1="R1 HiBranch reconstruction", B0p="B0′ real", G0_pv1="**G0 Main protocol**",
              G0_zero="G0 branch code / FiLM zero", G0_TG="G0|true topology + geometry", G0_T="G0|True topology")
    H = "| row | P1a | P1b | M | S1 | S2 | S6 | S9 | S10 distance ratio | S10 topology | median branch count |"

    def row_md(x, label):
        s6 = "/".join(fmt(v, 0) for v in x["S6"].values()) if "S6" in x else "—"
        return (f"| {label} | {fmt(x['P1a']['acc'])}{_ci(x['P1a'])} | {fmt(x['P1b']['acc'])}{_ci(x['P1b'])} | {fmt(x['P2']['M'], 3)} | "
                f"{fmt(x['S1_mmd'], 2)} | {fmt(x['S2_cov'])} | {s6} | {fmt(x['S9']['copy_rate']) if 'S9' in x else '—'} | "
                f"{fmt(x['S10_div_ratio'], 2)} | {fmt(x['S10_unique_topo'])} | {fmt(x['n_branch_median'], 0)} |")
    L = ["# G0 unconditional generation of Stage 0 (EXPERIMENT_LOG §82.42.1): Results on Val reference set", "",
         f"- select τ = {sel['tau']:g}(Selection of training reference set only by Train {sel.get('decided_by', '—')} Determine; rules see tau_select.json). Evidence level 4 (Val, single seed, development assessment), phrased as preliminary observation.",
         "Generation: experiments/repr/gen_g0.py; Measurement & metrics: experiments/repr/gen_eval.py. Grid = sample itself, K=3, support bounding box expanded by 8 voxels (voxel spacing and root pose only from donor); "
         "All comparisons stratified by dataset (equal number of cases on each side).",
         "- P1a / P1b: 1-NNA (%; ideal 50; brackets denote bootstrap 95% interval excluding homologous copies); M: morphology score (7-point W1/IQR mean, lower is more similar); "
         "S1: MMD-match (mm); S2: COV (%); S6: stepwise cumulative effectiveness (%, order V1→V3→V2→V4→V5→V6, final term = all passed); "
         "S9: Percentage of samples within Train with nearest-neighbor CD ≤ τ_copy; S10: Ratio of pairwise distances within set, percentage of mutually non-isomorphic topologies (%).",
         "- Cerebral arteries and mesenteric arteries labeled ’generate only tree’: Level 0 does not generate loops, and the β1 medians of these reference masks are 93, 58.", "",
         "## τ selection (Train reference set sel_ref)", "",
         "| τ | average abs(P1a − 50) | average abs(P1b − 50) | Average M (recalculated after selection, not used in selection) |", "|---|---|---|---|"]
    mw = json.loads((G.OUT / "metrics_tau_withM.json").read_text()) if (G.OUT / "metrics_tau_withM.json").exists() else None
    for t, v in sel["table"].items():
        mm = float(np.mean([mw[an][f"G0_t{float(t):g}"]["P2"]["M"] for an in mw])) if mw and len(mw) == len(G.AN_ORDER) else np.nan
        L.append(f"| {float(t):g} | {fmt(v['p1a'], 2)} | {fmt(v['p1b'], 2)} | {fmt(mm, 3)} |")
    if mw:
        L += ["", "B0 (Train stratified subset sel_ref): " + ", ".join(f"{an} P1a {fmt(mw[an]['B0']['P1a']['acc'])}, M {fmt(mw[an]['B0']['P2']['M'], 3)}" for an in G.AN_ORDER if an in mw) + "."]
    ans = [an for an in G.AN_ORDER if an in m]
    L += ["", "Anatomy equal-weight average (Val)", "", "| row | P1a | P1b | M | S1 | S2 | S6 entirely passes through |", "|---|---|---|---|---|---|---|"]
    for n in rows:
        av = lambda f: float(np.nanmean([f(m[an][n]) for an in ans]))
        L.append(f"| {zh[n]} | {fmt(av(lambda x: x['P1a']['acc']))} | {fmt(av(lambda x: x['P1b']['acc']))} | {fmt(av(lambda x: x['P2']['M']), 3)} | "
                 f"{fmt(av(lambda x: x['S1_mmd']), 2)} | {fmt(av(lambda x: x['S2_cov']))} | {fmt(av(lambda x: list(x['S6'].values())[-1]))} |")
    for n in rrows:
        av = lambda f: float(np.nanmean([f(m[an]["_r1block"][n]) for an in ans]))
        s6 = fmt(av(lambda x: list(x["S6"].values())[-1])) if all("S6" in m[a_]["_r1block"][n] for a_ in ans) else "—"
        L.append(f"| {zh[n]}(R1 block{', front n_R1 nodes' if n == 'G0_pv1' else ''}) | {fmt(av(lambda x: x['P1a']['acc']))} | {fmt(av(lambda x: x['P1b']['acc']))} | "
                 f"{fmt(av(lambda x: x['P2']['M']), 3)} | {fmt(av(lambda x: x['S1_mmd']), 2)} | {fmt(av(lambda x: x['S2_cov']))} | {s6} |")
    L += ["", "β1 (rings): ratio with R1 (not with reference mask; no rings generated at stage 0)", "",
          "| anatomy | G0 main protocol β1 median [p10, p90] | R1 block β1 | B0′ (R1 block real) β1 | Val references β1 |", "|---|---|---|---|---|"]
    for an in ans:
        r = m[an]; rb = r["_r1block"]
        L.append(f"| {an}{'(Generate only tree)' if r['_meta'].get('tree_only') else ''} | {_q(r['G0_pv1'].get('b1_q'))} | {_q(rb['R1'].get('b1_q'))} | "
                 f"{_q(rb['B0p'].get('b1_q'))} | {_q(r['G0_pv1'].get('b1_q_ref'))} |")
    for an in ans:
        r = m[an]; meta = r["_meta"]; rb = r["_r1block"]
        L += ["", f"## {G.AN_ZH[an]} ({an}): n = {meta['n_ref']}" + ("(< 50: Describe according to GENERATION_PLAN_v1 §4.4, without drawing generation conclusions)" if meta["small"] else "")
              + ("; generated trees only" if meta.get("tree_only") else ""), "", H, "|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in rows:
            L.append(row_md(r[n], zh[n]))
        for n in rrows:
            L.append(row_md(rb[n], f"{zh[n]}(R1 block, n = {rb['n']})"))
        L += ["", f"Median branch count measured by (Val) {fmt(r['B0']['n_branch_median_ref'], 0)}; τ_copy = {fmt(r['_s9']['tau_copy'], 2)} mm (R1 block round-trip CD p95), "
              f"median round trip {fmt(r['_s9']['roundtrip_median'], 2)} mm, n = {r['_s9']['n_roundtrip']}); Val → Train Replication Rate (control){fmt(r['ref']['S9']['copy_rate'])}%; "
              f"p5 / p50 / p95 to nearest CD of Train: G0 {'/'.join(fmt(v, 1) for v in (r['G0_pv1']['S9']['dtr_q'] or [np.nan] * 5)[::2])}, "
              f"Val {'/'.join(fmt(v, 1) for v in (r['ref']['S9']['dtr_q'] or [np.nan] * 5)[::2])} mm.", ""]
        if "_aniso_gt3_excluded" in r:
            x = r["_aniso_gt3_excluded"]
            L += [f"Cases with anisotropy > 3 (as donor or reference) removed (n = {x['G0_pv1']['n']}): G0 P1a {fmt(x['G0_pv1']['P1a'])}, P1b {fmt(x['G0_pv1']['P1b'])}, "
                  f"M {fmt(x['G0_pv1']['M'], 3)}; B0 P1a {fmt(x['B0']['P1a'])}, M {fmt(x['B0']['M'], 3)}.", ""]
        if r.get("_per_dataset"):
            L += ["| Dataset (Val ≥ 20 cases) | n | G0 P1a | G0 P1b | G0 S1 | B0 P1a | B0 S1 |", "|---|---|---|---|---|---|---|"]
            for ds, x in r["_per_dataset"].items():
                L.append(f"| {ds} | {x['n']} | {fmt(x['G0_pv1']['P1a'])} | {fmt(x['G0_pv1']['P1b'])} | {fmt(x['G0_pv1']['S1_mmd'], 2)} | "
                         f"{fmt(x['B0']['P1a'])} | {fmt(x['B0']['S1_mmd'], 2)} |")
            L.append("")
        L += ["| Morphology quantity W1 / IQR| " + " | ".join(K7_ZH[k] for k in K7) + " |", "|---|" + "---|" * len(K7)]
        for n in rows:
            L.append(f"| {zh[n]} | " + " | ".join(fmt(r[n]["P2"][k], 2) for k in K7) + " |")
        for n in ("B0p", "R1"):
            L.append(f"| {zh[n]}(R1 block)| " + " | ".join(fmt(rb[n]["P2"][k], 2) for k in K7) + " |")
        gd = r["G0_pv1"].get("gen_diag", {})
        L += ["", f"G0 Diagnosis Generation: Rejection Rate {fmt(100 * gd.get('reject_rate', np.nan), 2)}% (average bootstrap weight per accepted tree) {fmt(gd.get('mean_rejects_per_tree'), 3)} ), "
              f"median number of sampled branches {fmt(gd.get('nb_median'), 0)} (p10–p90 {fmt((gd.get('nb_q') or [np.nan] * 4)[0], 0)}–{fmt((gd.get('nb_q') or [np.nan] * 4)[3], 0)}), "
              f"single-branch tree {fmt(gd.get('single_branch_frac'))}%, sampling topology differs {fmt(gd.get('unique_sampled_topo'))}%, "
              f"Geometry instability not rasterized {fmt(gd.get('skip_recon'))}%, median ratio of anchor to donor clipping box {fmt(100 * gd.get('frac_anchor_outside_donor_median', np.nan))}%, "
              f"Autoregressive mean falls outside symbol support in sample {fmt(gd.get('ar_mean_outside_support'))}%."]
    if lad:
        L += ["", "Error ladder (post-hoc diagnosis, not pre-registered): R1 block, n = min(20, rows) cases taken with fixed seed; reference is from the same dataset’s Val", "",
              "| anatomy | row | P1a | P1b | M | S1 | Per-case pairing CD median (mm, same coordinate system) |", "|---|---|---|---|---|---|---|"]
        for an in [x for x in G.AN_ORDER if x in lad]:
            for n in ("B0", "R1", "G0_TG", "G0_T", "G0_pv1"):
                x = lad[an][n]; pc = lad[an]["_paired"].get(n, {}).get("cd_median")
                L.append(f"| {an} | {zh[n]} | {fmt(x['P1a']['acc'])} | {fmt(x['P1b']['acc'])} | {fmt(x['P2']['M'], 3)} | {fmt(x['S1_mmd'], 2)} | {fmt(pc, 2)} |")
    if rs:
        L += ["", "Layer-wise diagnosis (without mask): G0-sampled representation vs. true representation of train anchor subset", "",
              "| anatomy | median branch number real / G0 | Median depth real / G0 | median number of root branch offspring real / G0 | branch length W1/IQR (depth 0 / 1 / 2–3) | Radius W1/IQR (depth 0 / 1 / 2–3) |",
              "|---|---|---|---|---|---|"]
        for an in [x for x in G.AN_ORDER if x in rs]:
            t = rs[an]["topo"]; g = rs[an]["geom"]; ks = list(g)[:3]
            md = lambda k: f"{fmt(t[k]['real'][1], 0) if t[k]['real'] else '—'} / {fmt(t[k]['gen'][1], 0) if t[k]['gen'] else '—'}"
            L.append(f"| {an} | {md('nb')} | {md('depth')} | {md('root_ar')} | " + " / ".join(fmt(g[k]['length_mm']['nW1'], 2) for k in ks) +
                     " | " + " / ".join(fmt(g[k]['radius_mm']['nW1'], 2) for k in ks) + " |")
    (G.OUT / "summary.md").write_text("\n".join(L) + "\n")
    (G.OUT / "summary.json").write_text(json.dumps(dict(tau=sel["tau"], tau_select=sel, metrics=m, ladder=lad, repstats=rs), indent=1,
                                                   ensure_ascii=False, default=float))
    print("\n".join(L))


def cmd_figs(a):
    """For each anatomy: generate example on top row, real (Val) example on bottom row; mask intensity projection along y-axis (anterior-posterior), maintain physical proportion according to voxel spacing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Droid Sans Fallback", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    if a.stage == "ladder":
        return figs_ladder(a, plt)
    sel = json.loads((G.OUT / "tau_select.json").read_text()) if a.stage == "val" else None
    va = G.by_anat("Val"); fd = G.OUT / "figs" / a.stage; fd.mkdir(parents=True, exist_ok=True)
    for an in a.anat.split(","):
        # Generate: take samples sequentially by dataset layer, within each layer by sample index (no selection; retain placeholders for unrasterized or empty entries); true: take Val set of the dataset with fixed seed
        strata = G.strata(an, "val"); off = np.cumsum([0] + [c for _, c in strata]); used = defaultdict(int); slots = []
        rng = np.random.default_rng([G.SUBSET_SEED, G.AN_ORDER.index(an), 11]); vds = defaultdict(list)
        for u in va[an]:
            vds[G.ds_of(u)].append(u)
        for d in vds:
            vds[d] = rng.permutation(vds[d]).tolist()
        while len(slots) < min(a.k, len(va[an])):
            progressed = False
            for j, (ds, c) in enumerate(strata):
                if len(slots) >= a.k:
                    break
                if used[ds] < min(c, len(vds[ds])):
                    slots.append((ds, int(off[j] + used[ds]), vds[ds][used[ds]])); used[ds] += 1; progressed = True
            if not progressed:
                break
        if a.stage == "smoke":
            gen = [G.OUT / "smoke" / "pv1" / "masks" / f"smoke_{an}_t1_{i:04d}.npz" for i in range(a.k)]
        else:
            gen = [G.OUT / "gen_val" / "pv1" / "masks" / f"val_{an}_t{sel['tau']:g}_{i:04d}.npz" for _, i, _ in slots]
        real = [u for _, _, u in slots] if a.stage != "smoke" else sorted(rng.choice(va[an], min(a.k, len(va[an])), replace=False).tolist())
        fig, ax = plt.subplots(2, max(len(gen), len(real), 1), figsize=(2.6 * max(len(gen), len(real), 1), 5.6), squeeze=False)
        for j, p in enumerate(gen):
            if not p.exists():
                ax[0, j].set_title(p.stem.split("_")[-1] + "(Geometry uncontrolled, not rasterized)", fontsize=7); continue
            P, z = G.read_mask(p); sp = z["spacing"]; show(ax[0, j], P, sp, p.stem.split("_")[-1])
        for j, u in enumerate(real):
            P, sp = G.bank_mask(u); show(ax[1, j], P, sp, u.split("__")[0])
        for row in ax:
            for x in row:
                x.axis("off")
        ax[0, 0].set_title("generation " + ax[0, 0].get_title(), fontsize=8); ax[1, 0].set_title("real " + ax[1, 0].get_title(), fontsize=8)
        fig.suptitle(f"{an}: Upper row G0 generation ({a.stage}), Lower row Val true; maximum intensity projection along anteroposterior axis", fontsize=9)
        fig.tight_layout(); fig.savefig(fd / f"{an}.png", dpi=110); plt.close(fig)
        print(fd / f"{an}.png")


def figs_ladder(a, plt):
    """Error ladder case (post-diagnosis): before each anatomy of the first k ladder cases, row = true / R1 / G0 | true topology + geometry / G0 | true topology (same case)."""
    sel = json.loads((G.OUT / "tau_select.json").read_text()); bl = load_blocks(); fd = G.OUT / "figs" / "ladder"; fd.mkdir(parents=True, exist_ok=True)
    for an in a.anat.split(","):
        rows = bl["ladder"][an][:a.k]; k = len(rows)
        fig, ax = plt.subplots(4, max(k, 1), figsize=(2.6 * max(k, 1), 10.5), squeeze=False)
        for j, r in enumerate(rows):
            P, sp = G.bank_mask(r["uid"]); show(ax[0, j], P, sp, G.ds_of(r["uid"]))
            f1 = G.OUT / "r1" / "masks" / f"{r['uid']}.npz"
            if f1.exists():
                P, _ = G.read_mask(f1); show(ax[1, j], P, sp, "R1")
            for i_, c in ((2, "TG"), (3, "T")):
                f = G.OUT / "gen_cond" / c / "pv1" / "masks" / f"cond{c}_{an}_t{sel['tau']:g}_{j:04d}.npz"
                if f.exists():
                    P, z = G.read_mask(f); show(ax[i_, j], P, z["spacing"], f"G0|{'True topology + geometry' if c == 'TG' else 'real topology'}")
                else:
                    ax[i_, j].set_title(f"G0|{c}(Geometry uncontrolled, not rasterized)", fontsize=7)
        for row in ax:
            for x in row:
                x.axis("off")
        fig.suptitle(f"{an}: Error ladder (same Train case): true / R1 / sample shape code / sample geometry + shape code; maximum intensity projection along anteroposterior axis", fontsize=9)
        fig.tight_layout(); fig.savefig(fd / f"{an}.png", dpi=100); plt.close(fig); print(fd / f"{an}.png")


def show(ax, P, sp, title):
    if not P.any():
        ax.set_title(title + "(empty)", fontsize=7); return
    mip = P.max(1).astype(float)                                           # (z, x)
    ax.imshow(mip[::-1], cmap="gray_r", aspect=float(sp[0] / sp[2]), interpolation="nearest"); ax.set_title(title, fontsize=7)


# =================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("subsets")
    s = sub.add_parser("measure"); s.add_argument("what", nargs="+", help="train | val | subsets | blocks | r1 | gen:<directory>:<pv1>|zero>")
    s.add_argument("--workers", type=int, default=12); s.add_argument("--reverse", action="store_true")
    s.add_argument("--meas-dir", default=None, help="Optional: measurement root directory (default: outputs/repr/g0/meas); generated samples for G1 are written to outputs/repr/g1, not into the G0 directory")
    s = sub.add_parser("verify-cache"); s.add_argument("--n", type=int, default=2)
    sub.add_parser("r1subset"); sub.add_parser("blocks")
    s = sub.add_parser("betti"); s.add_argument("--workers", type=int, default=4)
    s = sub.add_parser("r1recon"); s.add_argument("--shards", type=int, default=1); s.add_argument("--shard", type=int, default=0)
    s.add_argument("--device", default="cuda:4"); s.add_argument("--workers", type=int, default=4)
    s = sub.add_parser("metrics"); s.add_argument("--stage", choices=["tau", "val", "ladder"], required=True)
    s.add_argument("--anat", default=",".join(G.AN_ORDER)); s.add_argument("--workers", type=int, default=12); s.add_argument("--boot", type=int, default=1000)
    s.add_argument("--tag", default="", help="output filename suffix (e.g., _withM: compute M after selecting τ, do not override metrics_tau.json used when selecting τ)")
    sub.add_parser("select-tau"); sub.add_parser("summary")
    s = sub.add_parser("repstats"); s.add_argument("--gen-dir", default=str(G.OUT / "gen_val")); s.add_argument("--prefix", default="")
    s = sub.add_parser("figs"); s.add_argument("--stage", choices=["smoke", "val", "ladder"], default="val"); s.add_argument("--anat", default=",".join(G.AN_ORDER))
    s.add_argument("--k", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "subsets":
        out = G.make_subsets(); (G.OUT / "subsets.json").write_text(json.dumps(out, indent=1))
        (G.OUT / "anchor_uids.txt").write_text("\n".join(u for an in G.AN_ORDER for u in out["anchor"][an]) + "\n"); return
    dict(measure=cmd_measure, r1recon=cmd_r1recon, metrics=cmd_metrics, summary=cmd_summary, figs=cmd_figs, repstats=cmd_repstats)[a.cmd](a) \
        if a.cmd in ("measure", "r1recon", "metrics", "summary", "figs", "repstats") else \
        dict(**{"verify-cache": cmd_verify_cache, "select-tau": cmd_select_tau, "r1subset": cmd_r1subset, "blocks": cmd_blocks,
                "betti": cmd_betti})[a.cmd](a)


if __name__ == "__main__":
    main()
