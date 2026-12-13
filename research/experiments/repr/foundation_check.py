#!/usr/bin/env python3
"""Generate foundation validation (PLAN_REPR_LEARNING milestone M2, 2026-10-01): per-case statistics, read-only, CPU-only, no write to library directory.

GENERATION_PLAN_v1 §2.1 lists three issues of "unmodified generation results in invalid numerical output": (truncation decomposition, pseudo-ring and filling holes, anisotropy).
This script evaluates per case on the current representation (data/mixed_bank_v1, os2s2 sidecar, graph_rep U1 decomposition).
Only run Train + Val (splits_v2), do not read Test.

per case:
  A. Skeleton and anchor map reconstruction: recompute Lee skeleton and physical EDT from preprocessed mask (mask_bits) in the bank, following the same build_bank call
     build_anchor_graph(skel, edt, sp, 1.0, 2.0) reconstructs anchor graph, verifies bit-by-bit alignment with bank C / R / E_all (same_graph).
     Val also checks if the current skeleton is bit-by-bit identical to the reference skeleton cached in evaluate.py (skel_eq_cache).
  B. Anchor retention rate (new and old decompositions on the same anchor map):
       old tree_codec.branch_tree (truncation defect of GENERATION_PLAN_v1 §2.1; protocol same as experiments/audit_2026-09-24/)
       crossair_retention.py: number of anchor points in branches retained / total number of anchor points in all branches (junction anchors are not counted)
         old_frac       denominator = total_branch_anchor
         old_frac_comp denominator = branch anchors of the connected block containing the root anchor (isolates the defect of "root lying in a fork group", removes the impact of multi-connected blocks)
       graph_rep.encode_anchor_graph(U1: complete-edge anchor graph, each connected block rooted at entry, cycles recorded with complement edges; os2s2's d / kappa)
         new_frac       = old_frac protocol
         new_frac_all = number of anchors entered into decomposition / total number of anchor nodes (including junction anchors and isolated anchors)
  C. Skeleton coverage: refer to skeleton voxels (physical coordinates) falling within a certain anchor support sphere (|p − c| the ratio of < K·r).
       cov_all2 all original anchors, K=2 (upper limit of anchor graph itself)
       cov_new2 current decomposition retained original anchors, K=2
       cov_old2 old decomposition preserved original anchors (+ adjacent junction anchors), K=2
       cov_rep2 os2s2 represents the anchors decoded by decode_graph_meta(alpha=1, K=2, synth_junc=True), K=2 (readout domain)
       cov_rep1 same as above, K=1 (lumen radius, more strict)
       _k        Val: Refer to skeleton replaced with kimimaro TEASAR (outputs/baselines/refcache, independent of encoder's Lee skeleton)
     Also report coverage of individual connected components (mask 26 connected components) to detect "complete component loss".
  Topology: mask β0 / β1 / β2 (same definition as in experiments/baselines/eval_masks.betti: β0 foreground 26-connected, β2 background 6-connected and not touching boundary)
     Cavity, β1 = β0 + β2 − χ, χ = skimage.euler_number(connectivity=3); skeleton β1; anchor map ring rank; number of represented complementary edges, number of connected components;
     Number of parent-child connections (excluding child head ~ parent tail); number of endpoint pairs needed to complete junc (same as geo_bitstream.links_needed).
  E. voxel spacing, clipping box, root pose, proportion of decoded anchors falling outside the clipping box, total anchor map length (mm).
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
sys.path.insert(0, str(ROOT / "experiments/mixed"))
from common import BANK, uids, load_rep, junc_of, load_mask          # noqa: E402

KIMI = ROOT / "outputs/baselines/refcache"
REP = "os2s2"
_ITEMS = None


def orig_spacing(uid):
    """float64 voxel spacing actually used during library building (library only stores float32; HiPaS et al. decimal spacing differs by ~1e-8 in float32),
    enables alternative judgment in build_anchor_graph regarding "arc length < next anchor position", leading to different anchor counts.
    Rules are the same as probe_datasets.load, but only read header information and not voxel data."""
    global _ITEMS
    if _ITEMS is None:
        from build_bank import items
        _ITEMS = {it["uid"]: it for it in items()}
    it = _ITEMS[uid]
    r = it["reader"]
    if r == "hipas":
        v = json.load(open(ROOT / "configs/experiments/data_probe_2026-09-24/hipas_spacing_xyz.json"))[it["case"]]
        return np.asarray([v[2], v[1], v[0]], float)
    if r == "sitk":
        import SimpleITK as sitk
        try:
            rd = sitk.ImageFileReader(); rd.SetFileName(it["path"]); rd.ReadImageInformation()
            return np.asarray(rd.GetSpacing()[::-1], float)
        except RuntimeError:
            import nibabel as nib
            return np.asarray(nib.load(it["path"]).header.get_zooms()[:3][::-1], float)
    if r == "ts8":
        import nibabel as nib
        from probe_datasets import TS8
        return np.asarray(nib.load(str(Path(it["path"]) / "segmentations" / f"{TS8[-1]}.nii.gz")).header.get_zooms()[:3][::-1], float)
    raise ValueError(r)


def coverage(P, C, R):
    """P (n,3) skeleton points (mm); anchor C (m,3), support radius R (m); return bool (n,): whether falls within any |p − c| < R's intra-capsular."""
    from scipy.spatial import cKDTree
    cov = np.zeros(len(P), bool)
    if len(P) == 0 or len(C) == 0:
        return cov
    lists = cKDTree(P).query_ball_point(np.asarray(C, np.float64), r=np.asarray(R, np.float64) * (1.0 - 1e-9), workers=1)
    hit = [np.asarray(l, np.int64) for l in lists if len(l)]
    if hit:
        cov[np.concatenate(hit)] = True
    return cov


def betti(m):
    """Defined the same as experiments/baselines/eval_masks.betti."""
    import cc3d
    from skimage.measure import euler_number
    m = np.asarray(m, bool)
    if not m.any():
        return 0, 0, 0
    b0 = int(cc3d.connected_components(m.astype(np.uint8), connectivity=26).max())
    bg = np.pad(~m, 1, constant_values=True)
    lab = cc3d.connected_components(bg.astype(np.uint8), connectivity=6)
    outer = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                      lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    b2 = int(len(set(np.unique(lab).tolist()) - set(outer.tolist()) - {0}))
    chi = int(euler_number(m, connectivity=3))
    return b0, b0 + b2 - chi, b2


def graph_cycle_rank(n, E):
    """cycle rank of an undirected graph (deduplicated, without self-loops) = edge count - number of nodes with edges + number of connected blocks containing nodes with edges; also return number of nodes with edges."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    E = np.asarray(E, np.int64).reshape(-1, 2)
    E = E[E[:, 0] != E[:, 1]]
    if len(E) == 0:
        return 0, 0, 0
    E = np.unique(np.sort(E, 1), axis=0)
    nodes = np.unique(E)
    A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n))
    nc, lab = connected_components(A, directed=False)
    c = len(np.unique(lab[nodes]))
    return int(len(E) - len(nodes) + c), int(len(nodes)), c


def links_needed_count(par, junc):
    """Same rule as geo_bitstream.links_needed: the number of endpoint pairs required for junction restoration outside of "child_head ~ parent_tail" parent-child relationships; and the count is not for "child_head ~ parent_tail" parent-child relationships."""
    p = {}

    def find(x):
        p.setdefault(x, x)
        while p[x] != x:
            p[x] = p[p[x]]; x = p[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        p[ra] = rb
        return True

    where = {2 * b + e: gi for gi, g in enumerate(junc) for b, e in g}
    not_head_tail = 0
    for c in range(len(par)):
        if par[c] >= 0:
            if where.get(2 * c) is None or where.get(2 * c) != where.get(2 * int(par[c]) + 1):
                not_head_tail += 1
            union(2 * c, 2 * int(par[c]) + 1)
    links = 0
    for g in junc:
        ks = sorted(2 * b + e for b, e in g)
        for k in ks[1:]:
            if union(ks[0], k):
                links += 1
    return links, not_head_tail


def q(x, nd=4):
    return None if x is None else round(float(x), nd)


def one(uid):
    import scipy.ndimage as ndi
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from skimage.morphology import skeletonize
    from tree_graph import build_anchor_graph
    from tree_codec import branch_tree
    from graph_rep import encode_anchor_graph, decode_graph_meta, _adjacency

    t0 = time.monotonic(); tm = {}
    d = np.load(BANK / f"{uid}.npz")
    out = dict(uid=uid, ds=str(d["ds"]), anatomy=str(d["anatomy"]), split=str(d["split"]))
    sp = orig_spacing(uid); mk = load_mask(d)
    out["spacing_f32_match"] = bool(np.array_equal(sp.astype(np.float32), d["spacing"]))
    C32, R32, E_all = d["C"], d["R"], d["E_all"].astype(np.int64)
    C = C32.astype(np.float64); R = R32.astype(np.float64); N = len(C)
    out.update(spacing=[q(s, 5) for s in sp], crop_shape=[int(x) for x in d["crop_shape"]],
               extent_mm=[q(a * b, 2) for a, b in zip(d["crop_shape"], sp)], n_fg=int(mk.sum()),
               aniso=q(sp.max() / sp.min()), n_anchor=N, n_isolated_bank=int(d["n_isolated"]),
               n_branch_v1=int(d["n_branch"]))

    # ---- A. Skeleton, EDT, anchor map reconstruction ----
    skel = skeletonize(mk, method="lee").astype(bool); tm["skel"] = time.monotonic() - t0
    if out["split"] == "Val" and (BANK / f"{uid}.refskel.npz").is_file():
        sc = np.unpackbits(np.load(BANK / f"{uid}.refskel.npz")["bits"])[: mk.size].reshape(mk.shape).astype(bool)
        out["skel_eq_cache"] = bool(np.array_equal(sc, skel))
    ein = ndi.distance_transform_edt(mk, sampling=sp)
    G = build_anchor_graph(skel, ein, sp, 1.0, 2.0); tm["graph"] = time.monotonic() - t0
    same = (G["C"].shape == C32.shape and np.array_equal(G["C"], C32) and np.array_equal(G["R"], R32)
            and np.array_equal(np.asarray(G["E_all"], np.int64).reshape(-1, 2), E_all))
    out["same_graph"] = bool(same)
    S_idx = np.argwhere(skel); P = S_idx * sp
    out["n_skel"] = int(len(P))

    # ---- B. Retention rate of anchors in new and old decompositions (same anchor map)----
    br = G["branch"].astype(np.int64); is_br = br >= 0
    n_br_anc = int(is_br.sum())
    Gd = {k: G[k] for k in ("branch", "parent", "order_in_branch", "root")}
    members_o, parent_of, children, order, root_b = branch_tree(G["C"].astype(np.float64), G["R"].astype(np.float64), Gd)
    kept_o = np.zeros(len(G["C"]), bool)
    for b in order:
        kept_o[members_o[b]] = True
    # anchor graph connected block (all edges), block containing root anchor
    Eg = np.asarray(G["E_all"], np.int64).reshape(-1, 2)
    Ng = len(G["C"])
    A = coo_matrix((np.ones(len(Eg)), (Eg[:, 0], Eg[:, 1])), shape=(Ng, Ng)) if len(Eg) else coo_matrix((Ng, Ng))
    ncomp_g, lab_g = connected_components(A, directed=False)
    root_comp = lab_g[int(G["root"])]
    in_root = lab_g == root_comp
    out.update(old_nb_all=len(members_o), old_nb_kept=len(order), old_n_forest_roots=int(sum(1 for b in members_o if parent_of.get(b, -1) < 0)),
               old_root_is_junc=bool(G["is_junction"][int(G["root"])]),
               old_frac=q(kept_o[is_br].sum() / max(n_br_anc, 1)),
               old_frac_comp=q(kept_o[is_br & in_root].sum() / max(int((is_br & in_root).sum()), 1)),
               n_branch_anchor=n_br_anc, n_anchor_graph_comp=int(len(np.unique(lab_g[np.unique(Eg)]))) if len(Eg) else 0)
    # anchors preserved from previous decomposition + adjacent junction anchors (which will be synthesized into a junction by decode_root)
    keep_old = kept_o.copy()
    if len(Eg):
        jn = G["is_junction"].astype(bool)
        a, b = Eg[:, 0], Eg[:, 1]
        keep_old[a[jn[a] & kept_o[b]]] = True; keep_old[b[jn[b] & kept_o[a]]] = True

    r = load_rep(uid, REP)
    sc = np.load(BANK / f"{uid}.rep_{REP}.npz")
    kap = float(sc["kappa"]) if "kappa" in sc.files else float("nan")
    kap = None if not np.isfinite(kap) else kap
    rep_chk, dec = encode_anchor_graph(C, R / 2.0, E_all, deg=int(r["deg"]), rdeg=1, basis="bern", split_len_r=kap, oversample=2)
    out["rep_reproduced"] = bool(rep_chk["n_branch"] == r["n_branch"] and np.array_equal(rep_chk["parent_idx"], r["parent_idx"])
                                 and np.array_equal(np.asarray(rep_chk["extra"]).reshape(-1, 4), np.asarray(r["extra"]).reshape(-1, 4))
                                 and np.allclose(rep_chk["curve"], r["curve"], atol=1e-3))
    kept_n = np.zeros(N, bool)
    for p_ in dec["members"]:
        kept_n[p_] = True
    adj, _ = _adjacency(N, E_all)
    on_edge = np.array([len(a_) > 0 for a_ in adj], bool)
    out.update(n_isolated=int((~on_edge).sum()), new_frac=q(kept_n[is_br].sum() / max(n_br_anc, 1)) if same else None,
               new_frac_all=q(kept_n.sum() / max(N, 1)), new_missing_on_edge=int((on_edge & ~kept_n).sum()),
               deg=int(r["deg"]), kappa=kap, n_branch=int(r["n_branch"]), n_components_rep=int(r["n_components"]))
    tm["decomp"] = time.monotonic() - t0

    # -- Bone coverage ratio --
    rr = dict(r); rr["junc"] = junc_of(r)
    Cd, Rd, own, _ = decode_graph_meta(rr, alpha=1.0, K=2.0, synth_junc=True)
    cov = {}
    cov["all2"] = coverage(P, C, R)
    cov["new2"] = coverage(P, C[kept_n], R[kept_n])
    if same:
        cov["old2"] = coverage(P, C[keep_old], R[keep_old])
    cov["rep2"] = coverage(P, Cd, Rd)
    cov["rep1"] = coverage(P, Cd, Rd / 2.0)
    cov["all1"] = coverage(P, C, R / 2.0)
    for k, v in cov.items():
        out[f"cov_{k}"] = q(v.mean()) if len(v) else None
    # Coverage representation per connected component (mask 26-connected)
    import cc3d
    lab = cc3d.connected_components(mk.astype(np.uint8), connectivity=26)
    nlab = int(lab.max())
    sk_lab = lab[tuple(S_idx.T)] if len(S_idx) else np.zeros(0, np.int64)
    tot = np.bincount(sk_lab, minlength=nlab + 1)[1:]
    hit = np.bincount(sk_lab[cov["rep2"]], minlength=nlab + 1)[1:] if len(S_idx) else np.zeros(nlab, np.int64)
    vox = np.bincount(lab.ravel(), minlength=nlab + 1)[1:]
    fr = np.where(tot > 0, hit / np.maximum(tot, 1), np.nan)
    out.update(n_mask_comp=nlab, n_comp_noskel=int((tot == 0).sum()),
               comp_cov_min=q(np.nanmin(fr)) if np.isfinite(fr).any() else None,
               n_comp_cov_lt50=int(np.nansum(fr < 0.5)), vox_frac_comp_cov_lt50=q(vox[fr < 0.5].sum() / max(vox.sum(), 1)))
    # Val: reference skeleton from kimimaro
    kf = KIMI / f"{uid}.kimi.npz"
    if kf.is_file():
        ks = np.unpackbits(np.load(kf)["bits"])[: mk.size].reshape(mk.shape).astype(bool)
        Pk = np.argwhere(ks) * sp
        out.update(n_skel_k=int(len(Pk)), cov_rep2_k=q(coverage(Pk, Cd, Rd).mean()), cov_rep1_k=q(coverage(Pk, Cd, Rd / 2.0).mean()),
                   cov_all2_k=q(coverage(Pk, C, R).mean()), cov_new2_k=q(coverage(Pk, C[kept_n], R[kept_n]).mean()))
    tm["cov"] = time.monotonic() - t0

    # ---- D. Topology ----
    b0, b1, b2 = betti(mk)
    s0, s1, s2 = betti(skel)
    cr, n_on, c_on = graph_cycle_rank(N, E_all)
    extra = np.asarray(r["extra"]).reshape(-1, 4)
    par = np.asarray(r["parent_idx"], np.int64)
    links, nht = links_needed_count(par, rr["junc"])
    out.update(b0=b0, b1=b1, b2=b2, b1_skel=s1, b0_skel=s0, anchor_cycle_rank=cr, n_extra=int(len(extra)),
               frac_branch_in_extra=q(len(np.unique(extra[:, [0, 2]])) / max(int(r["n_branch"]), 1)) if len(extra) else 0.0,
               n_links_needed=int(links), n_parent_not_head_tail=int(nht),
               extra_bytes=q(float(r["extra_bits"]) / 8.0, 2))
    tm["topo"] = time.monotonic() - t0

    # -- E. Root pose, clip volume, length --
    box_hi = (np.asarray(d["crop_shape"], np.float64) - 1.0) * sp
    outside = ((Cd < -1e-6) | (Cd > box_hi + 1e-6)).any(1)
    if len(E_all):
        Eu = np.unique(np.sort(E_all[E_all[:, 0] != E_all[:, 1]], 1), axis=0)
        L = float(np.linalg.norm(C[Eu[:, 0]] - C[Eu[:, 1]], axis=1).sum())
    else:
        L = 0.0
    out.update(root_pos=[q(x, 3) for x in np.asarray(r["root_pos"], np.float64)],
               root_dir=[q(x, 4) for x in np.asarray(r["root_frame"], np.float64)[0]],
               dec_outside_box=q(outside.mean()) if len(Cd) else None, n_dec_anchor=int(len(Cd)),
               graph_len_mm=q(L, 1), r_med_mm=q(np.median(R) / 2.0))
    out["sec"] = {k: round(v, 1) for k, v in tm.items()} | {"total": round(time.monotonic() - t0, 1)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", type=int, default=1); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="", help="comma-separated uid (small batch)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ids = [u for s in ("Train", "Val") for _, u in uids(s)]              # Do not read Test
    if a.only:
        keep = set(a.only.split(",")); ids = [u for u in ids if u in keep]
    ids = [u for i, u in enumerate(ids) if i % a.shards == a.shard]
    f = a.out / f"fc_s{a.shard:02d}.jsonl"
    done = set()
    if f.exists():
        for l in open(f):
            try:
                done.add(json.loads(l)["uid"])
            except Exception:
                pass
    with open(f, "a") as fh:
        for n, u in enumerate(ids, 1):
            if u in done:
                continue
            try:
                res = one(u)
            except Exception:
                res = dict(uid=u, error=traceback.format_exc()[-1500:])
            fh.write(json.dumps(res, ensure_ascii=False) + "\n"); fh.flush()
            print(f"[{n}/{len(ids)}] {u} {'ERR' if 'error' in res else res['sec']['total']}", flush=True)


if __name__ == "__main__":
    main()
