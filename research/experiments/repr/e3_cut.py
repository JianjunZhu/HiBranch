#!/usr/bin/env python3
"""Input construction for E3 subtree completion (reports/paper_design_cvpr2027.md §3 E3a; EXPERIMENT_LOG"E3"sections). New file, do not modify any frozen files.

Rule (pre-registration EXPERIMENT_LOG §E3 pre-registration; random numbers and cutpoints list frozen in outputs/e3/cut/<split>/plan.json):
  tree = os2s2 characterization(bitstream_id = bank B4.par; s_b = nr_common.s_b_of as float32).depth: root_branch = 0.
  Candidate cut points = internal branches (with child branches) and depth ≥ 2 and s_b < median of s_b in this tree.
  Cut = remove all descendants of the branch (the branch itself is retained as a stub, becoming a leaf). Number of removed leaves = number of leaves in the subtree of the branch, lc; missing ratio f = Σ lc / L.
  Three-tier target bands: t10 = [5 %, 15 %], t25 = [15 %, 35 %], t50 = [35 %, 65 %]. Each tier: rng = default_rng([E3_SEED, tier, case_index]);
    Target f* ~ U(lower_band, upper_band); for each candidate random permutation: add if no ancestral relationship with selected cut points and f ≤ upper_band; stop if f ≥ f*.
    Scan still f < lower margin → this case in this tier is infeasible (count report, no rule relaxation). A single tree often requires multiple cut points (distal airways/bronchi are very fine).
  Mask: The preprocessed mask L (cropped bounding box) assigns each foreground voxel to the anchor of the branch with the minimum distance d − r (decode_graph_meta(os2s2 representation)),
    For each voxel, compare with the 8 nearest branch anchors (junction anchors are excluded); voxels belonging to deleted branches are removed → missing mask Oraw; V_H = L ∧ deleted voxels.
    The incomplete mask is then subjected to the same preprocessing as the bank (keep_components → binary_fill_holes) to obtain O (actual input); the number of voxels removed by preprocessing is recorded separately.
  Incomplete case written to private bank (environment variable ARBOR_BANK = data/e3_bank, no shared bank): <uid>~e3t<tier>.npz (same fields as build_bank.one),
    cropping_box = cropping_box_of_original_case (no re-cropping) with .rep_os2s2.npz (same decomposition parameters as reencode_rep.one_os2s: anatomy from configs/surface_split*.json) by (d, κ),
    The rest according to build_bank's DEG / KAPPA; oversample 2).
  Stub identification in the newly decomposed tree: the endpoint (r12n curve D[b, 0], patient set = clip box mm) closest to the original stub centerline (cubic Bézier, 64 points) among the leaf branches of the new tree
    (Same leaf shall not be reused); recognition is successful only if distance ≤ 2·s_b (original stub) + 1 voxel; otherwise record stub_fail (the stub is lost: the stub disappears in the decomposition of the incomplete mask),
    If merged with parent branch or pruned by skeleton; no completion, count reported). Distal endpoints need not match (stubs may merge with parent segment to form a longer leaf).
    (10-29 Small batch revision: Original rule "endpoint to endpoint" failed due to misjudgment from endpoint retraction after fork region deletion; changed to apply before full library construction and before reading any completion results
Subcommands:
  plan  --split sel_ref|val → cut point list (using bitstream par and s_b, CPU) → outputs/e3/cut/<split>/plan.json
  build --split ... [--workers N] mask deletion + private bank write + stub recognition → outputs/e3/cut/<split>/cases/<cid>.npz, cases.jsonl
  check --uids ...                  verify private bank table representation matches shared bank bit-by-bit when not sliced (f = 0) (level 3)
Interpreter nnunet_v4 (CPU). sel_ref ⊂ Train; Val reads once after freezing; does not read Test.
"""
import argparse, json, os, sys, time
from pathlib import Path

E3_BANK = str(Path(__file__).resolve().parents[2] / 'data' / 'e3_bank')
os.environ["ARBOR_BANK"] = E3_BANK                                         # Must be before import nr_common / common
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np                                                                   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for _p in ("experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/repr", "experiments/data_prep"):
    sys.path.insert(0, str(ROOT / _p))
import nr_common as NC                                                               # noqa: E402
import build_bank as BB                                                              # noqa: E402

SHARED = Path(__file__).resolve().parents[2] / 'data' / 'mixed_bank_v1'
OUT = ROOT / "outputs/e3/cut"
E3_SEED = 20261029
TIERS = {"t10": (0.05, 0.15), "t25": (0.15, 0.35), "t50": (0.35, 0.65)}
TIER_ID = {"t10": 0, "t25": 1, "t50": 2}
BANK_B4 = {"sel_ref": ROOT / "outputs/gen4/bank_R12s_B4/Train", "val": ROOT / "outputs/gen4/bank_R12s_B4/Val"}
CHOICE = [ROOT / "configs/surface_split.json", ROOT / "configs/surface_split_airway.json"]
GROUP_OF = {"coronary": "coronary", "aorta": "aorta", "mesenteric": "mesenteric", "airway": "airway"}   # = reencode_rep.GROUP_OF


def uids_of(split):
    import g1_common as C1
    if split == "sel_ref":
        sp = C1.load_split()["sel_ref"]
    elif split == "val":
        import g0_common as G
        sp = G.by_anat("Val")
    else:
        raise SystemExit("Only allow sel_ref / val (do not read Test)")
    return [(an, u) for an in C1.AN_ORDER for u in sp[an]]


def tree_info(par):
    par = np.asarray(par, np.int64); n = len(par); dep = np.zeros(n, np.int64)
    for i in range(n):
        dep[i] = dep[par[i]] + 1 if par[i] >= 0 else 0
    nch = np.bincount(par[par >= 0], minlength=n); lc = (nch == 0).astype(np.int64)
    for i in range(n - 1, -1, -1):                                                   # bitstream index parent < child
        if par[i] >= 0:
            lc[par[i]] += lc[i]
    return dep, nch, lc


def descendants(par, roots):
    par = np.asarray(par, np.int64); n = len(par); mark = np.zeros(n, bool); rs = set(int(r) for r in roots)
    for i in range(n):                                                               # parent < child: once only
        p = par[i]
        if p >= 0 and (mark[p] or int(p) in rs):
            mark[i] = True
    return mark


def plan_one(par, sb, tier, idx):
    dep, nch, lc = tree_info(par); L = int((nch == 0).sum()); med = float(np.median(sb))
    cand = np.nonzero((nch > 0) & (dep >= 2) & (sb < med))[0]
    lo, hi = TIERS[tier]; rng = np.random.default_rng([E3_SEED, TIER_ID[tier], idx]); tgt = float(rng.uniform(lo, hi))
    perm = rng.permutation(cand); chosen = []; f = 0.0; anc_cache = {}

    def anc(i):
        if i not in anc_cache:
            s = set(); p = par[i]
            while p >= 0:
                s.add(int(p)); p = par[p]
            anc_cache[i] = s
        return anc_cache[i]
    for c in perm:
        c = int(c)
        if any(c in anc(x) or x in anc(c) for x in chosen):
            continue
        if f + lc[c] / L > hi + 1e-12:
            continue
        chosen.append(c); f += lc[c] / L
        if f >= tgt:
            break
    ok = f >= lo - 1e-12
    return dict(cuts=sorted(chosen), frac=f, target=tgt, L=L, n_cand=int(len(cand)), feasible=bool(ok), removed_leaves=int(sum(lc[c] for c in chosen)),
                sb_median=med)


def cmd_plan(a):
    rows = []; lst = uids_of(a.split)
    for idx, (an, u) in enumerate(lst):
        b = np.load(BANK_B4[a.split] / f"{u}.npz"); par = b["par"].astype(np.int64); sb = b["sb"].astype(np.float64)
        for tier in TIERS:
            r = plan_one(par, sb, tier, idx); r.update(uid=u, an=an, idx=idx, tier=tier, cid=f"{u}~e3{tier}", nb=int(len(par))); rows.append(r)
    o = OUT / a.split; o.mkdir(parents=True, exist_ok=True)
    meta = dict(rule=__doc__.split("Subcommands:")[0], seed=E3_SEED, tiers=TIERS, split=a.split, n_uid=len(lst), time=time.strftime("%F %T"),
                script_sha256=sha(__file__), rows=rows)
    (o / "plan.json").write_text(json.dumps(meta, indent=0, ensure_ascii=False))
    for tier in TIERS:
        rs = [r for r in rows if r["tier"] == tier]; ok = [r for r in rs if r["feasible"]]
        by = {}
        for r in rs:
            by.setdefault(r["an"], [0, 0]); by[r["an"]][0] += 1; by[r["an"]][1] += r["feasible"]
        print(tier, f"Feasible {len(ok)}/{len(rs)}", "Proportion of missing values %.3f" % np.mean([r["frac"] for r in ok]), "Median cutpoint %.0f" % np.median([len(r["cuts"]) for r in ok]),
              {k: f"{v[1]}/{v[0]}" for k, v in by.items()}, flush=True)


def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------
def os2s2_params(an):
    ch = {}
    for f in CHOICE:
        ch.update(json.loads(Path(f).read_text()))
    c = ch.get(GROUP_OF.get(an, ""), None)
    return (int(c["d"]), (None if c["kappa"] is None else float(c["kappa"]))) if c is not None else (BB.DEG[an], BB.KAPPA.get(an))


def build_from_mask(mk_raw, sp, uid, ds, an, base, n_pts=60000):
    """= build_bank.one lines 69–101 (mask already within original case crop; no re-crop) + reencode_rep.one_os2s decomposition (no assertion against baseline version).
    → (main npz dict, os2s2 sidecar dict, preprocessed mask)."""
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize
    from skimage.measure import marching_cubes
    from tree_reconstruct import keep_components
    from tree_graph import build_anchor_graph
    from graph_rep import encode_anchor_graph, extra_edge_bits
    from prep_treebank import anchor_features, build
    from gate_g1g2 import mesh_distance
    t0 = time.monotonic()
    mk = ndi.binary_fill_holes(keep_components(mk_raw))
    ein = ndi.distance_transform_edt(mk, sampling=sp); eout = ndi.distance_transform_edt(~mk, sampling=sp)
    skel = skeletonize(mk, method="lee").astype(bool)
    G = build_anchor_graph(skel, ein, sp, 1.0, 2.0); C, R = G["C"].astype(np.float64), G["R"].astype(np.float64)
    rep, _ = encode_anchor_graph(C, R / 2.0, G["E_all"], deg=BB.DEG[an], rdeg=1, basis="bern", split_len_r=BB.KAPPA.get(an))
    flat = [np.asarray(g, np.int64).reshape(-1, 2) for g in rep["junc"]]; offs = np.cumsum([0] + [len(f) for f in flat]).astype(np.int64)
    F, centroid, scale = anchor_features(C, R)
    out = dict(uid=uid, ds=ds, anatomy=an, case=str(base["case"]), subject=str(base["subject"]), split="Val",
               curve=rep["curve"].astype(np.float32), rprof=rep["rprof"].astype(np.float32), arity=rep["arity"], parent_idx=rep["parent_idx"], n_anchor=rep["n_anchor"],
               root_pos=rep["root_pos"], root_frame=rep["root_frame"], deg=np.int64(rep["deg"]), rdeg=np.int64(rep["rdeg"]), basis=rep["basis"],
               n_branch=np.int64(rep["n_branch"]), junc_flat=(np.concatenate(flat) if flat else np.zeros((0, 2), np.int64)), junc_off=offs,
               extra=rep["extra"], extra_bits=np.float64(extra_edge_bits(rep["n_branch"], len(rep["extra"]))),
               n_components=np.int64(rep["n_components"]), n_isolated=np.int64(rep["n_isolated"]), n_cuts=np.int64(rep["n_cuts"]),
               C=C.astype(np.float32), R=R.astype(np.float32), E_all=G["E_all"].astype(np.int32), F=F, centroid=centroid, scale=np.float32(scale),
               spacing=np.asarray(base["spacing"]), voxel_mm=np.float32(np.mean(sp)), n_foreground=np.int64(mk.sum()),
               crop_lo=np.asarray(base["crop_lo"]), crop_shape=np.asarray(mk.shape, np.int64), full_shape=np.asarray(base["full_shape"]),
               mask_bits=np.packbits(mk.ravel()))
    sdf = (eout - ein).astype(np.float32)
    P, y, idx, wgt, off, rad = build(sdf, sp, C, R, n_pts)
    verts, faces, _, _ = marching_cubes(mk.astype(np.uint8), level=0.5, spacing=tuple(sp))
    dist = mesh_distance(verts.astype(np.float64), faces.astype(np.int64), P.astype(np.float64))
    inside = ndi.map_coordinates(mk.astype(np.float32), (P / sp).T, order=0, mode="nearest") > 0.5
    out.update(P=P, y=y, y_mesh=np.where(inside, -dist, dist).astype(np.float32), idx=idx, wgt=wgt, off=off, rad=rad)
    d, kap = os2s2_params(an)
    r2, _ = encode_anchor_graph(C, R / 2.0, G["E_all"].astype(np.int64), deg=d, rdeg=1, basis="bern", split_len_r=kap, oversample=2)
    fl2 = [np.asarray(g, np.int64).reshape(-1, 2) for g in r2["junc"]]; of2 = np.cumsum([0] + [len(f) for f in fl2]).astype(np.int64)
    side = dict(curve=r2["curve"].astype(np.float32), rprof=r2["rprof"].astype(np.float32), arity=r2["arity"], parent_idx=r2["parent_idx"], n_anchor=r2["n_anchor"],
                n_branch=np.int64(r2["n_branch"]), deg=np.int64(r2["deg"]), rdeg=np.int64(r2["rdeg"]), basis=r2["basis"], root_pos=r2["root_pos"],
                root_frame=r2["root_frame"], junc_flat=(np.concatenate(fl2) if fl2 else np.zeros((0, 2), np.int64)), junc_off=of2, extra=r2["extra"],
                extra_bits=np.float64(extra_edge_bits(r2["n_branch"], len(r2["extra"]))), n_components=np.int64(r2["n_components"]),
                n_cuts=np.int64(r2["n_cuts"]), fit_oversample=np.int64(2), kappa=np.float64(np.nan if kap is None else kap))
    out["sec"] = np.float32(time.monotonic() - t0)
    return out, side, mk


def spacing64(uid, d):
    """Actual float64 spacing used in building the bank (foundation_check.orig_spacing; the bank only stores float32, a difference of ~1e-8 alters the anchor alignment judgment)."""
    import foundation_check as FC
    sp = np.asarray(FC.orig_spacing(uid), np.float64); assert np.allclose(sp, d["spacing"].astype(np.float64), rtol=1e-5), (sp, d["spacing"])
    return sp


def shared_rep(uid):
    """OS2S2 characterization of shared bank (without common.load_rep: this process's ARBOR_BANK points to private bank)."""
    from common import REP_KEYS
    d = np.load(SHARED / f"{uid}.npz"); r = {k: d[k] for k in REP_KEYS}; s = np.load(SHARED / f"{uid}.rep_os2s2.npz")
    if "order_fix" in s and bool(s["order_fix"]):
        raise ValueError(f"Expected native branch order for {uid}. Check the mixed_bank_v1 path.")
    for k in REP_KEYS:
        if k in s.files:
            r[k] = s[k]
    r["ds"] = str(d["ds"]); r["anatomy"] = str(d["anatomy"])
    return r, d


def branch_owner(L, sp, rep):
    """Each foreground voxel → branch index (anchor with minimum distance d − r to the tube surface; compare closest 8 anchors)."""
    from graph_rep import decode_graph_meta
    from scipy.spatial import cKDTree
    C, R, own, _ = decode_graph_meta(rep, K=2.0); m = own >= 0; C, r, own = C[m], R[m] / 2.0, own[m]
    vox = np.argwhere(L); X = vox * sp; k = min(8, len(C)); d, j = cKDTree(C).query(X, k=k)
    if k == 1:
        d, j = d[:, None], j[:, None]
    s = d - r[j]; best = j[np.arange(len(j)), np.argmin(s, 1)]
    return vox, own[best]


def r12_curve(rep, an):
    """Decoded curve of os2s2 after r12ns encoding (patient coordinate system = clip box mm): (n, 4, 3), D[:, 0] = endpoint."""
    import r12n_common as RN
    n = int(rep["n_branch"]); par = np.asarray(rep["parent_idx"])[:n].astype(np.int64); curve = np.asarray(rep["curve"], np.float64)[:n]
    sb = NC.s_b_of(rep).astype(np.float32).astype(np.float64); z, D, _ = RN.encode(curve, par, sb, an, "r12ns")
    Fr = np.asarray(rep["root_frame"], np.float64); o = np.asarray(rep["root_pos"], np.float64)
    return (D.reshape(n, 4, 3) @ Fr) + o, par, sb


def build_case(args):
    row, split, keep_tmp = args
    try:
        from common import load_mask
        u, an, cid = row["uid"], row["an"], row["cid"]
        rep, d = shared_rep(u); L = load_mask(d); sp = spacing64(u, d)
        n = int(rep["n_branch"]); par = np.asarray(rep["parent_idx"])[:n].astype(np.int64)
        b4 = np.load(BANK_B4[split] / f"{u}.npz"); assert np.array_equal(b4["par"].astype(np.int64), par), "Inconsistency between B4 code bank and os2s2 parent pointer"
        cuts = row["cuts"]; rem = descendants(par, cuts)
        vox, own = branch_owner(L, sp, rep); hid = rem[own]
        H = np.zeros_like(L); H[tuple(vox[hid].T)] = True; Oraw = L & ~H
        base = dict(case=d["case"], subject=d["subject"], spacing=d["spacing"], crop_lo=d["crop_lo"], full_shape=d["full_shape"])
        out, side, O = build_from_mask(Oraw, sp, cid, str(d["ds"]), an, base)
        Ebank = Path(os.environ["ARBOR_BANK"]); Ebank.mkdir(parents=True, exist_ok=True)
        for nm, obj in ((f"{cid}.npz", out), (f"{cid}.rep_os2s2.npz", side)):
            tmp = Ebank / (nm[:-4] + ".tmp.npz"); np.savez_compressed(tmp, **obj); os.replace(tmp, Ebank / nm)
        # Stub recognition
        D0, _, sb0 = r12_curve(rep, an)
        nrep = {k: side[k] for k in side}; nrep.update(rdeg=side["rdeg"], basis=side["basis"])
        D1, par1, sb1 = r12_curve(nrep, an); n1 = len(par1); leaf1 = np.bincount(par1[par1 >= 0], minlength=n1) == 0
        stubs = []; fails = []
        tt = np.linspace(0, 1, 64)[:, None]
        for c in cuts:
            B = D0[c]; Q = (1 - tt) ** 3 * B[0] + 3 * (1 - tt) ** 2 * tt * B[1] + 3 * (1 - tt) * tt ** 2 * B[2] + tt ** 3 * B[3]   # Original stub centerline (distal → proximal)
            dist = np.linalg.norm(D1[:, 0][:, None, :] - Q[None], axis=2).min(1); dist[~leaf1] = np.inf
            if stubs:
                dist[[x for x in stubs if x >= 0]] = np.inf
            j = int(np.argmin(dist))
            tol = 2.0 * float(sb0[c]) + float(np.mean(sp))
            if dist[j] <= tol and j not in stubs:
                stubs.append(j)
            else:
                stubs.append(-1); fails.append(dict(cut=int(c), dist=float(dist[j]), tol=tol))
        rec = dict(cid=cid, uid=u, an=an, tier=row["tier"], split=split, cuts=cuts, stubs=stubs, n_stub_fail=len(fails), stub_fails=fails, frac=row["frac"],
                   nb_orig=n, nb_obs=int(n1), vox_L=int(L.sum()), vox_H=int(H.sum()), vox_Oraw=int(Oraw.sum()), vox_O=int(O.sum()),
                   vox_pre_removed=int((Oraw & ~O).sum()), vox_pre_added=int((O & ~Oraw).sum()), sec=float(out["sec"]))
        o = OUT / split / "cases"; o.mkdir(parents=True, exist_ok=True); tmp = o / f"{cid}.tmp.npz"
        np.savez_compressed(tmp, H=np.packbits(H.ravel()), O=np.packbits(O.ravel()), shape=np.array(L.shape), spacing=sp, cuts=np.array(cuts, np.int64),
                            stubs=np.array(stubs, np.int64), uid=np.array(u), an=np.array(an), info=np.array(json.dumps(rec)))
        os.replace(tmp, o / f"{cid}.npz")
        return rec
    except Exception as e:                                                           # noqa: BLE001
        import traceback
        return dict(cid=row.get("cid"), uid=row.get("uid"), error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])


def cmd_build(a):
    from multiprocessing import Pool
    plan = json.loads((OUT / a.split / "plan.json").read_text()); rows = [r for r in plan["rows"] if r["feasible"]]
    if a.only:
        keep = set(a.only.split(",")); rows = [r for r in rows if r["uid"] in keep or r["cid"] in keep]
    if a.limit:
        seen = {}; rr = []
        for r in rows:
            k = (r["an"], r["tier"])
            if seen.get(k, 0) < a.limit:
                rr.append(r); seen[k] = seen.get(k, 0) + 1
        rows = rr
    o = OUT / a.split / "cases"; rows = [r for r in rows if not (o / f"{r['cid']}.npz").exists()]
    print(f"build {len(rows)} Example ({a.split})", flush=True)
    with Pool(a.workers) as pool, open(OUT / a.split / "cases.jsonl", "a", encoding="utf-8") as fh:
        for rec in pool.imap_unordered(build_case, [(r, a.split, False) for r in rows], chunksize=1):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
            print(rec.get("cid"), "ERR " + rec["error"] if "error" in rec else f"nb {rec['nb_orig']}→{rec['nb_obs']} stub_fail {rec['n_stub_fail']}/{len(rec['cuts'])} {rec['sec']:.0f}s", flush=True)


def cmd_check(a):
    """Untrimmed: The characterization of privately reconstructed tables is bit-wise identical to that of shared libraries (same crop box and preprocessing; L is the preprocessed mask)."""
    from common import load_mask
    for u in a.uids.split(","):
        rep, d = shared_rep(u); L = load_mask(d); sp = spacing64(u, d); an = str(d["anatomy"])
        base = dict(case=d["case"], subject=d["subject"], spacing=d["spacing"], crop_lo=d["crop_lo"], full_shape=d["full_shape"])
        out, side, mk = build_from_mask(L, sp, u + "~e3chk", str(d["ds"]), an, base)
        res = dict(mask=bool(np.array_equal(mk, L)))
        for k in ("C", "R", "E_all", "curve", "rprof", "parent_idx"):
            res["main_" + k] = bool(np.array_equal(np.asarray(out[k]), np.asarray(d[k])))
        s = np.load(SHARED / f"{u}.rep_os2s2.npz")
        for k in ("curve", "rprof", "parent_idx", "junc_flat", "root_pos", "root_frame"):
            if k in s.files:
                res["os2s2_" + k] = bool(np.array_equal(np.asarray(side[k]), np.asarray(s[k])))
        print(u, an, res, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "build", "check"]); ap.add_argument("--split", default="sel_ref", choices=["sel_ref", "val"])
    ap.add_argument("--workers", type=int, default=32); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--only", default="")
    ap.add_argument("--uids", default="")
    a = ap.parse_args()
    dict(plan=cmd_plan, build=cmd_build, check=cmd_check)[a.cmd](a)


if __name__ == "__main__":
    main()
