#!/usr/bin/env python3
"""G11 Section 1: Generate defect audit (user 10-30 on G9-1a gallery feedback; EXPERIMENT_LOG §82.42.161 onward). Read-only saved products, CPU, no sampling, no read Test.

Two layers, same defect amount:
  code: code level (decoding anchor C / R / owner / t + parent pointer par + token). generate = sample directory's diag/<sid>.npz (written by g4_sample.decode_case, patient coordinates in mm),
         axis order zyx, donor mesh); real = R12s_B4 code bank token + current case pose, via same build_rr → anchors (= L0, same as g10_val._real_job).
         Calculate local quantities (in root coordinate system Fr): angle between root branch chord and e_x (true value by definition ≈ 0; see Diagnostic Report §4(c)).
  mask: mask layer (gen_eval's kimimaro skeleton → skeleton_tree, root = thickest terminal branch), real = mask in bank; applicable to any method (including VesselTok).
Convert coordinates to LPS (scripts/fig_orient.zyx_to_lps: use case orientation for real cases, donor orientation for generation = gallery orientation chain): X = patient left, Y = patient posterior, Z = cephalad.

Defect amount (per tree; for multiple anatomies, take the largest root tree as the 'main tree', and report relative positioning of the other two trees):
  root_L       branch arc length (mm); root_rel = root_L / main tree outer boundary along S; root_str = chord / arc (straightness); root_tilt = chord angle with S axis (degrees, 0–90)
  root_dev (code) angle between root string and e_x (degrees)
  bal_nb / bal_nt / bal_len / bal_vol : ratio of branch numbers / terminal numbers / total length / volume (Σ π r² L) of the two largest subtrees (sorted by subtree total length) min / max (1 = perfectly balanced)
  lr_len       with root branch tip (main bifurcation) X as midline, main tree total length ratio falling left/right is min/max
  lr_side      whether the centroids of the two subtrees are on opposite sides of the midline (1 / 0)
  carina       angle at start of the two subtrees (degrees)
  ls_n         number of straight segments: arc length > LS_L (mm, by anatomy) and chord/arc > LS_S of branches (excluding terminal branches—only count internal segments connected at both ends); ls_any = ls_n > 0
  ls_n_all     same as above but including terminal branches
  n_loop       (mask) number of loop components; b0 number of connected components
  cc_dx / cc_dz (coronary) difference in centroid components (large tree − small tree) in X/Z directions (mm); cc_ang = angle between this vector and +X (patient left)
Subcommands:
  code --set NAME=SPEC ...   SPEC = gen:<directory> (read diag + samples jsonl of donor)| real:<Train|Val>[:sel_ref]
  mask --set NAME=SPEC ...   SPEC = gen:<directory> (u_sample/masks)| real:<Train|Val>[:sel_ref]
  outputs/gen11/audit/<layer>_<NAME>.pkl ({sid: dict}).
  table: read all pkl, group by anatomy to compute incidence / median / KS (against specified reference) → outputs/gen11/audit/table_<tag>.{md,json}
Interpreter nnunet_v4 (code) / baselines (mask, requires kimimaro, cc3d).
"""
import argparse, json, os, pickle, sys, time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr")); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "outputs/gen11/audit"
CODE_BANK = ROOT / "outputs/gen4/bank_R12s_B4"
POSE_FILE = ROOT / "outputs/gen5/pose_model/pose_model.pkl"
AN4 = ("airway", "pulmonary", "coronary", "liver")
LS_L = dict(airway=40.0, pulmonary=60.0, coronary=40.0, liver=60.0, cerebral=40.0, aorta=80.0, mesenteric=60.0)
LS_S = 0.99
TRUNK_F = 0.1


# ------------------------------------------------------------------------------------------------
# Shared: defect quantity calculated by branch polyline + parent pointer
# ------------------------------------------------------------------------------------------------
def _ang(u, v):
    u = np.asarray(u, float); v = np.asarray(v, float); nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(u @ v / (nu * nv), -1, 1))))


def tree_metrics(P, r, par, an, roots=None):
    """P: branch polyline (LPS mm, start at proximal); r: average branch radius (mm); par: parent pointer (-1 = root) → dict."""
    n = len(P); par = np.asarray(par, np.int64)
    L = np.array([float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0 for p in P])
    ch = np.array([float(np.linalg.norm(p[-1] - p[0])) if len(p) > 1 else 0.0 for p in P])
    kids = [[] for _ in range(n)]
    for i in range(n):
        if par[i] >= 0:
            kids[par[i]].append(i)
    order = []; st = [i for i in range(n) if par[i] < 0]
    while st:
        b = st.pop(); order.append(b); st.extend(kids[b])
    rootof = np.full(n, -1)
    for b in order:
        rootof[b] = b if par[b] < 0 else rootof[par[b]]
    vol = np.pi * np.asarray(r) ** 2 * L
    # subtree accumulation
    sub_nb = np.ones(n); sub_nt = np.array([1.0 if not kids[i] else 0.0 for i in range(n)]); sub_len = L.copy(); sub_vol = vol.copy()
    cen = np.array([p.mean(0) * max(l, 1e-9) for p, l in zip(P, L)]); sub_cw = cen.copy(); sub_w = np.maximum(L, 1e-9).copy()
    for b in reversed(order):
        if par[b] >= 0:
            q = par[b]; sub_nb[q] += sub_nb[b]; sub_nt[q] += sub_nt[b]; sub_len[q] += sub_len[b]; sub_vol[q] += sub_vol[b]; sub_cw[q] += sub_cw[b]; sub_w[q] += sub_w[b]
    rts = [i for i in range(n) if par[i] < 0] if roots is None else list(roots)
    rts = sorted(rts, key=lambda i: -sub_len[i]); R0 = rts[0]
    out = dict(n_branch=n, n_root=len(rts))
    # Trunk: from root downward, if any subtrees < TRUNK_F × largest subtree (small branches attached to trunk), merge the initial segment of the largest subtree into trunk
    trunk = [R0]
    while True:
        ks_ = sorted(kids[trunk[-1]], key=lambda i: -sub_len[i])
        if len(ks_) >= 1 and (len(ks_) == 1 or sub_len[ks_[1]] < TRUNK_F * sub_len[ks_[0]]) and len(trunk) < 6:
            trunk.append(ks_[0])
        else:
            break
    pr = np.concatenate([P[i] for i in trunk]); out["trunk_n"] = len(trunk); out["root_L"] = float(L[trunk].sum())
    out["root_str"] = float(np.linalg.norm(pr[-1] - pr[0]) / out["root_L"]) if out["root_L"] > 0 else np.nan
    out["root0_L"] = L[R0]; out["root0_str"] = ch[R0] / L[R0] if L[R0] > 0 else np.nan
    out["trunk_v"] = (pr[-1] - pr[0]).astype(np.float32); a = _ang(pr[-1] - pr[0], [0, 0, 1]); out["root_tilt"] = min(a, 180 - a) if np.isfinite(a) else np.nan
    a0 = _ang(P[R0][-1] - P[R0][0], [0, 0, 1]); out["root0_tilt"] = min(a0, 180 - a0) if np.isfinite(a0) else np.nan
    mine = np.flatnonzero(rootof == R0); allp = np.concatenate([P[i] for i in mine])
    out["ext_S"] = float(np.ptp(allp[:, 2])); out["root_rel"] = out["root_L"] / max(out["ext_S"], 1e-6)
    out["tree_len"] = float(L[mine].sum()); out["ext"] = np.ptp(allp, axis=0)
    TE = trunk[-1]; ks = sorted(kids[TE], key=lambda i: -sub_len[i])
    if len(ks) >= 2:
        A, B = ks[0], ks[1]
        for key, arr in (("nb", sub_nb), ("nt", sub_nt), ("len", sub_len), ("vol", sub_vol)):
            out["bal_" + key] = float(min(arr[A], arr[B]) / max(arr[A], arr[B], 1e-9))
        x0 = pr[-1][0]; cA = sub_cw[A] / sub_w[A]; cB = sub_cw[B] / sub_w[B]
        out["lr_side"] = float(np.sign(cA[0] - x0) != np.sign(cB[0] - x0))
        dA = P[A][min(len(P[A]) - 1, max(1, len(P[A]) // 3))] - P[A][0]; dB = P[B][min(len(P[B]) - 1, max(1, len(P[B]) // 3))] - P[B][0]
        out["split_v"] = (cA - cB).astype(np.float32); out["carina"] = _ang(dA, dB); v = cA - cB; a_ = _ang(v, [1, 0, 0]); out["split_ang"] = min(a_, 180 - a_)
        out["split_dz"] = float(abs(v[2]) / max(np.linalg.norm(v), 1e-9))
        lw = np.array([P[i].mean(0)[0] for i in mine]); lft = float(L[mine][lw > x0].sum()); rgt = float(L[mine][lw <= x0].sum())
        out["lr_len"] = min(lft, rgt) / max(lft, rgt, 1e-9)
        out["third"] = float(sub_len[ks[2]] / sub_len[R0]) if len(ks) >= 3 else 0.0
        out["trunk_side"] = float(sum(sub_len[c] for i in trunk[:-1] for c in kids[i] if c not in trunk) / sub_len[R0])
    else:
        for k in ("bal_nb", "bal_nt", "bal_len", "bal_vol", "lr_side", "carina", "lr_len", "third", "trunk_side", "split_ang", "split_dz"):
            out[k] = np.nan
    s = np.where(L > 0, ch / np.maximum(L, 1e-9), 0)
    internal = np.array([len(kids[i]) > 0 for i in range(n)])
    hit = (L > LS_L[an]) & (s > LS_S); hit[trunk] = False
    out["ls_n"] = int((hit & internal).sum()); out["ls_n_all"] = int(hit.sum()); out["ls_any"] = float(out["ls_n"] > 0)
    out["ls_maxL"] = float(L[hit].max()) if hit.any() else 0.0
    out["br_L"] = L.astype(np.float32); out["br_s"] = s.astype(np.float32); out["br_int"] = internal
    rid = [i for i in range(n) if par[i] < 0] if roots is None else list(roots)       # By identity (bitstream order: first root = anchor root, coronary typically left)
    if len(rid) >= 2:
        v = sub_cw[rid[0]] / sub_w[rid[0]] - sub_cw[rid[1]] / sub_w[rid[1]]; out.update(ccid_x=float(v[0]), ccid_y=float(v[1]), ccid_z=float(v[2]))
    if len(rts) >= 2:
        R1 = rts[1]; c0 = sub_cw[R0] / sub_w[R0]; c1 = sub_cw[R1] / sub_w[R1]; v = c0 - c1
        out.update(cc_dx=float(v[0]), cc_dy=float(v[1]), cc_dz=float(v[2]), cc_ang=_ang(v, [1, 0, 0]), cc_frac=float(sub_len[R0] / sub_len[rts].sum()))
    return out


# ------------------------------------------------------------------------------------------------
# code layer
# ------------------------------------------------------------------------------------------------
def anchors_to_branches(C, R, own, t, n, K):
    P, r = [], []
    for b in range(n):
        q = own == b
        if q.sum() == 0:
            P.append(np.zeros((1, 3))); r.append(0.0); continue
        o = np.argsort(t[q]); P.append(C[q][o]); r.append(float(np.median(R[q][o])) / K)
    return P, np.asarray(r)


def local_root_dev(tok, par, an):
    import g4_common as G4, r12n_common as RN
    z, sb, _ = G4.split_tok(tok, par); D = RN.decode(z, par, sb, an, G4.VARIANT).reshape(len(par), 4, 3)
    out = []
    for i in np.flatnonzero(np.asarray(par) < 0):
        out.append(_ang(D[i, 0] - D[i, 3], [1, 0, 0]))
    return out


FIX = ""
_PM = None


def rot_min(a, b):
    """The smallest rotation matrix that rotates vector a to vector b (with column vector convention R @ a = b)."""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = float(a @ b)
    if c < -0.999999:
        ax = np.cross(a, [0, 1, 0]) if abs(a[1]) < 0.9 else np.cross(a, [0, 0, 1]); ax /= np.linalg.norm(ax)
        return 2 * np.outer(ax, ax) - np.eye(3)
    Vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + Vx + Vx @ Vx / (1 + c)


def gen_fixed(an, rec, par, tok, K, fix):
    """Counterfactual: reconstruct the pose of this sample (same seed), align locally in the curve after fix, then re-encode the anchor points. fix = rootalign: minimal rotation around root origin that aligns the root chord with e_x."""
    global _PM
    if "--gpu" not in sys.argv:
        sys.argv += ["--gpu", "cpu"]
    import g5_sample as S5, g4_common as G4, g5_pose_model as PMm
    if _PM is None:
        _PM = PMm.PoseModel.load(POSE_FILE)
    ai = S5.C1.AN_ORDER.index(an); pose = _PM.sample(an, rec["stratum"], S5.rng_of(rec["seed"], ai, S5.TAG_P))
    base = S5.rep_with_pose(G4.load_rep(rec["donor"], "os2s2"), pose)
    z, sb, _ = G4.split_tok(tok, par); rr = G4.build_rr(par, z, sb, an, base, False)
    if fix == "rootalign":
        Dc = np.asarray(rr["curve"], np.float64).reshape(len(par), 4, 3); r0 = int(np.flatnonzero(np.asarray(par) < 0)[0])
        Rm = rot_min(Dc[r0, 0] - Dc[r0, 3], np.array([1.0, 0, 0])); Dc = Dc @ Rm.T; rr["curve"] = Dc.reshape(len(par), 12)
    if fix in ("rootonly", "g11b"):                                                  # Only rotate the root branch (around its origin, aligning the chord with e_x), then translate the entire subtree to the new root endpoint
        Dc = np.asarray(rr["curve"], np.float64).reshape(len(par), 4, 3); par_ = np.asarray(par)
        for r0 in np.flatnonzero(par_ < 0)[:1]:
            Rm = rot_min(Dc[r0, 0] - Dc[r0, 3], np.array([1.0, 0, 0])); old_end = Dc[r0, 0].copy()
            Dc[r0] = (Dc[r0] - Dc[r0, 3]) @ Rm.T + Dc[r0, 3]; delta = Dc[r0, 0] - old_end
            sub = np.zeros(len(par_), bool); sub[r0] = True
            for i in range(len(par_)):                                               # Bitstream order: parent before child
                if par_[i] >= 0 and sub[par_[i]]:
                    sub[i] = True
            sub[r0] = False; Dc[sub] += delta
        rr["curve"] = Dc.reshape(len(par), 12)
    if fix == "g11b":                                                                # G11b: Sample period layout prior after root chord constraint
        import g11b_layout as LB, fig_orient as FO
        rr["curve"] = LB.apply(rr["curve"], rr, par, an, K, FO.zyx_to_lps(rec["donor"]))
    C, R, own, t = G4.anchors(rr, K)
    return C, R, np.asarray(own), np.asarray(t), rr


def code_one(args):
    kind, an, sid, src, ruid, rec = args
    try:
        import fig_orient as FO
        if kind == "gen":
            d = np.load(src, allow_pickle=True); C, R, own, t, par, K = d["C"], d["R"], d["owner"], d["t"], d["par"], float(d["K"]); tok = d["tok_sample"]
            if FIX:
                C, R, own, t, rr = gen_fixed(an, rec, par, tok.astype(np.float64), K, FIX)
                Dc = np.asarray(rr["curve"]).reshape(len(par), 4, 3); r0 = int(np.flatnonzero(np.asarray(par) < 0)[0])
        else:
            import g4_common as G4, g10_val as GV
            b = np.load(src); par = b["par"].astype(np.int64); tok = np.concatenate([b["z"], b["logsb"][:, None], b["u"]], 1).astype(np.float64)
            K = 3.0; rep = G4.load_rep(sid, "os2s2"); C, R, own, t = GV.geom(par, tok, an, rep, K)
        M = FO.zyx_to_lps(ruid); Cl = np.asarray(C, float) @ M.T
        P, r = anchors_to_branches(Cl, np.asarray(R), np.asarray(own), np.asarray(t), len(par), K)
        m = tree_metrics(P, r, par, an)
        dev = local_root_dev(tok, par, an) if not (kind == "gen" and FIX) else [_ang(Dc[r0, 0] - Dc[r0, 3], [1, 0, 0])]
        m["root_dev"] = float(dev[0]) if dev else np.nan; m["root_dev_max"] = float(np.nanmax(dev)) if dev else np.nan
        m.update(an=an, sid=sid, ruid=ruid, ds=ruid.split("__")[0])
        return sid, m
    except Exception as e:                                                           # noqa: BLE001
        import traceback
        return sid, dict(error=repr(e)[:200], tb=traceback.format_exc()[-400:], an=an)


def real_uids(split, sub):
    import g0_common as G
    if sub == "sel_ref":
        import g1_common as C1
        return {an: list(C1.load_split()["sel_ref"][an]) for an in AN4}
    if sub.startswith("pool"):                                                      # Train exclude sel_ref fixed random subset (each anatomy n cases, seed 20261030)
        import g1_common as C1
        n = int(sub[4:]); sel = C1.load_split()["sel_ref"]; out = {}
        for k, an in enumerate(AN4):
            us = [u for u in G.by_anat(split)[an] if u not in set(sel[an])]
            rng = np.random.default_rng(20261030 + k); out[an] = [us[i] for i in sorted(rng.choice(len(us), min(n, len(us)), replace=False))]
        return out
    return {an: G.by_anat(split)[an] for an in AN4}


def gen_records(d):
    out = {}
    for f in sorted(Path(d).glob("samples_s*.jsonl")):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l); out[r["sid"]] = r
    return out


def jobs_of(spec, layer):
    kind, rest = spec.split(":", 1)
    if kind == "gen":
        d = ROOT / rest; recs = gen_records(d); J = []
        for sid, r in recs.items():
            an = r.get("an") or sid.split("_")[1]
            if an not in AN4:
                continue
            ruid = r.get("uid") or r.get("donor") or r.get("render_uid")
            if layer == "code":
                f = d / "diag" / f"{sid}.npz"
                if not f.exists():
                    continue
            else:
                f = d / "u_sample" / "masks" / f"{sid}.npz"
                if not f.exists():
                    continue
            J.append(("gen", an, sid, str(f), ruid, dict(seed=r.get("seed"), stratum=r.get("stratum"), donor=r.get("donor"), uid=r.get("uid"))))
        return J
    split, *sub = rest.split(":"); sub = sub[0] if sub else ""
    U = real_uids(split, sub); J = []
    for an, us in U.items():
        for u in us:
            if layer == "code":
                f = CODE_BANK / split / f"{u}.npz"
                if not f.is_file():
                    raise FileNotFoundError(f"Missing reference code {f}")
                J.append(("real", an, u, str(f), u, None))
            else:
                J.append(("real", an, u, "bank", u, None))
    return J


# ------------------------------------------------------------------------------------------------
# mask layer
# ------------------------------------------------------------------------------------------------
SKEL_DIR = None
SKEL_CACHE = OUT / "skel_cache"


def _cache_path(kind, sid, src):
    """Arm skeleton cache uses the real path of the mask file (after symbol link resolution) as key: merged arm shares the same cache with the original directory."""
    import hashlib
    key = f"real__{sid}" if kind == "real" else hashlib.sha1(os.path.realpath(src).encode()).hexdigest()[:20] + "__" + sid
    return SKEL_CACHE / f"{key}.pkl"


def mask_one(args):
    kind, an, sid, src, ruid, _ = args
    cf = _cache_path(kind, sid, src) if SKEL_DIR is not None else None
    if cf is not None and cf.exists():
        c = pickle.load(open(cf, "rb"))
        m = tree_metrics(c["P"], c["r"], c["par"], an); m.update(c["extra"]); return sid, m
    try:
        import cc3d
        from scipy import ndimage as ndi
        import gen_eval as GE, g0_common as G, fig_orient as FO
        if kind == "real":
            Pm, sp = G.bank_mask(sid); lo = np.zeros(3)
        else:
            Pm, z = G.read_mask(src); sp = z["spacing"].astype(np.float64); lo = np.asarray(z["lo"], float) if "lo" in z.files else np.zeros(3)
        if not Pm.any():
            return sid, dict(error="empty mask", an=an, empty=True)
        F = ndi.binary_fill_holes(Pm); lab = cc3d.connected_components(F.astype(np.uint8), connectivity=26); cnt = np.bincount(lab.ravel()); cnt[0] = 0
        b0 = int((cnt > 0).sum()); big = np.argsort(-cnt)
        V, E, rad = GE.kimi(F, sp)
        if len(V) < 2:
            return sid, dict(error="Skeleton empty", an=an)
        vi = np.clip(np.round(V / sp).astype(np.int64), 0, np.array(F.shape) - 1); lv = lab[vi[:, 0], vi[:, 1], vi[:, 2]]
        M = FO.zyx_to_lps(ruid); res = {}
        comps = [c for c in big[:2] if cnt[c] > 0]
        trees = []
        for c in comps:
            keep = lv == c
            if keep.sum() < 2:
                continue
            new = np.full(len(V), -1, np.int64); new[keep] = np.arange(int(keep.sum()))
            Ec = E[keep[E[:, 0]] & keep[E[:, 1]]]; Ec = new[Ec]
            T = GE.skeleton_tree(V[keep], Ec, rad[keep], sp)
            if T is None:
                continue
            trees.append((c, T))
        if not trees:
            return sid, dict(error="Skeleton tree empty", an=an)
        # main tree (largest component)
        c0, T = trees[0]; br = T["br"]; idx = {d["b"]: k for k, d in enumerate(br)}
        # parent pointer: reconstructed by BFS order (skeleton_tree.br in BFS order, gen field = generation) — find parent via endpoint adjacency
        P = [(np.asarray(d["P"]) @ M.T) for d in br]; r = np.array([d["rbar"] for d in br])
        par = _parents(br)
        nb_main = len(br)
        if an == "coronary" and len(trees) >= 2:
            c1, T1 = trees[1]; br1 = T1["br"]; P1 = [(np.asarray(d["P"]) @ M.T) for d in br1]; par1 = _parents(br1)
            P = P + P1; r = np.r_[r, [d["rbar"] for d in br1]]; par = np.r_[par, np.where(par1 >= 0, par1 + nb_main, -1)]
        extra = dict(an=an, sid=sid, ruid=ruid, ds=ruid.split("__")[0], b0=b0, n_loop=int(T["n_loop"]) + (int(trees[1][1]["n_loop"]) if an == "coronary" and len(trees) >= 2 else 0),
                     n_burr=int(T["n_burr"]), largest_frac=float(cnt[big[0]] / cnt.sum()), n_vox=int(cnt.sum()))
        if cf is not None:
            cf.parent.mkdir(parents=True, exist_ok=True); tmp = cf.with_suffix(".tmp")
            pickle.dump(dict(P=[x.astype(np.float32) for x in P], r=np.asarray(r, np.float32), par=np.asarray(par), extra=extra), open(tmp, "wb")); tmp.replace(cf)
        m = tree_metrics(P, r, par, an); m.update(extra)
        return sid, m
    except Exception as e:                                                           # noqa: BLE001
        import traceback
        return sid, dict(error=repr(e)[:200], tb=traceback.format_exc()[-400:], an=an)


def _parents(br):
    """skeleton_tree's br (BFS order, polyline from proximal to distal) → parent pointer: start of child branch = endpoint of an already appeared branch."""
    par = np.full(len(br), -1, np.int64); ends = {}
    for k, d in enumerate(br):
        s0 = tuple(np.round(d["P"][0], 3))
        if k > 0:
            par[k] = ends.get(s0, -1)
            if par[k] < 0:                                                           # Smooth modified endpoint: rollback to last appeared endpoint
                best, bd = -1, np.inf
                for j in range(k):
                    dd = np.linalg.norm(br[j]["P"][-1] - d["P"][0])
                    if dd < bd:
                        best, bd = j, dd
                par[k] = best
        ends[tuple(np.round(d["P"][-1], 3))] = k
    return par


# ------------------------------------------------------------------------------------------------
def cmd_run(a, layer):
    global FIX, SKEL_DIR; FIX = a.fix
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    fn = code_one if layer == "code" else mask_one
    for s in a.set:
        name, spec = s.split("=", 1); f = OUT / f"{layer}{('_' + FIX) if FIX else ''}_{name}.pkl"
        SKEL_DIR = (OUT / "skel" / name) if layer == "mask" else None
        old = pickle.load(open(f, "rb")) if f.exists() else {}
        J = [j for j in jobs_of(spec, layer) if a.recompute or j[2] not in old or "error" in old[j[2]]]
        if a.anat:
            J = [j for j in J if j[1] in a.anat.split(",")]
        if a.limit:
            J = J[:a.limit]
        t0 = time.monotonic(); print(f"[{layer}] {name} {spec}: {len(J)} cases (existing {len(old)})", flush=True)
        res = dict(old)
        with Pool(a.workers, maxtasksperchild=20) as pool:
            for k, (sid, m) in enumerate(pool.imap_unordered(fn, J, chunksize=1)):
                res[sid] = m
                if (k + 1) % 100 == 0:
                    pickle.dump(res, open(f, "wb")); print(f"  {k + 1}/{len(J)} {time.monotonic() - t0:.0f}s", flush=True)
        pickle.dump(res, open(f, "wb"))
        bad = sum("error" in v for v in res.values()); print(f"[{layer}] {name} done {len(res)}, failure {bad}, {time.monotonic() - t0:.0f}s", flush=True)


SCAL = ("root_L", "root_rel", "root_str", "root_tilt", "root_dev", "bal_nb", "bal_nt", "bal_len", "bal_vol", "lr_len", "lr_side", "carina",
        "ls_n", "ls_any", "n_loop", "b0", "cc_dx", "cc_dz", "cc_ang", "cc_frac", "third")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["code", "mask", "table"]); ap.add_argument("--layer", default="code"); ap.add_argument("--ref", default="realtrain")
    ap.add_argument("--ref-excl", default="realsel"); ap.add_argument("--pairs", default=""); ap.add_argument("--tag", default="x"); ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--fix", default="", help="code layer counterfactual: rootalign"); ap.add_argument("--recompute", action="store_true"); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--anat", default=""); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); global FIX; FIX = a.fix
    if a.cmd == "table":
        a.anat = a.anat or ",".join(AN4); return cmd_table(a)
    cmd_run(a, a.cmd)



# ------------------------------------------------------------------------------------------------
# table: defect occurrence rate + KS (threshold taken from quantile of reference true set; pre-defined: one-sided 1% / 99%)
# ------------------------------------------------------------------------------------------------
RULES = {
    "airway": [("Topological asymmetry", "bal_nt", "lo"), ("Length asymmetry", "bal_len", "lo"), ("Abnormal left-right orientation", "split_knn", "hi"), ("Abnormal trunk orientation", "trunk_knn", "hi"),
               ("Short trunk", "root_rel", "lo"), ("Curved trunk", "root_str", "lo"), ("Excessive scale", "ext_max", "hi")],
    "pulmonary": [("Topological asymmetry", "bal_nt", "lo"), ("Length asymmetry", "bal_len", "lo"), ("Abnormal left-right orientation", "split_knn", "hi"), ("Abnormal trunk orientation", "trunk_knn", "hi"),
                  ("Imbalance in total left and right lengths", "lr_len", "lo"), ("Excessive scale", "ext_max", "hi")],
    "coronary": [("Abnormal relative orientation of the two trees", "cc_knn", "hi"), ("Abnormal relative orientation by tree identity", "ccid_knn", "hi"), ("Trees too far apart", "ccid_dist", "hi"), ("Trees too close", "ccid_dist_neg", "hi"),
                 ("Oversized main tree", "ext_max", "hi"), ("Abnormal main tree orientation", "trunk_knn", "hi"), ("Long straight bridge", "bridge", "hi"), ("Topological asymmetry", "bal_nt", "lo")],
    "liver": [("Topological asymmetry", "bal_nt", "lo"), ("Length asymmetry", "bal_len", "lo"), ("Abnormal left-right orientation", "split_knn", "hi"), ("Abnormal trunk orientation", "trunk_knn", "hi"),
              ("Excessive scale", "ext_max", "hi")],
}
KNN = 5
# The mask layer uses rules unrelated to root identification and less affected by skeleton noise (the "root" of the true mask skeleton = the thickest terminal branch, often not the main trunk; straight segments are fragmented by contact points)
MASK_RULES = {
    "airway": [("Topological asymmetry", "bal_nt", "lo"), ("Length asymmetry", "bal_len", "lo"), ("Abnormal left-right orientation", "split_knn", "hi"), ("Imbalance in total left and right lengths", "lr_len", "lo"),
               ("Excessive scale", "ext_max", "hi")],
    "pulmonary": [("Topological asymmetry", "bal_nt", "lo"), ("Length asymmetry", "bal_len", "lo"), ("Abnormal left-right orientation", "split_knn", "hi"), ("Imbalance in total left and right lengths", "lr_len", "lo"),
                  ("Excessive scale", "ext_max", "hi")],
    "coronary": [("Abnormal relative orientation of the two trees", "cc_knn", "hi"), ("Trees too far apart", "cc_dist", "hi"), ("Trees too close", "cc_dist_neg", "hi"), ("Oversized main tree", "ext_max", "hi"),
                 ("Topological asymmetry", "bal_nt", "lo"), ("Main tree across midline", "lr_len", "hi")],
    "liver": [("Topological asymmetry", "bal_nt", "lo"), ("Length asymmetry", "bal_len", "lo"), ("Abnormal left-right orientation", "split_knn", "hi"), ("Excessive scale", "ext_max", "hi")],
}
Q_LO, Q_HI = 0.01, 0.99
KS_KEYS = ("bal_nt", "bal_len", "split_knn", "trunk_knn", "split_dz", "lr_len", "root_rel", "root_tilt", "root_str", "carina", "cc_knn", "ccid_knn", "ccid_dist", "cc_dist", "ext_max", "cc_dz", "bridge", "n_loop", "b0")


def _unit(v):
    v = np.asarray(v, float); return v / max(np.linalg.norm(v), 1e-9)


def _knn_ang(v, ref, signed=True, self_idx=None):
    """angle between v and reference direction set ref (N, 3) (unit vectors) at KNNth nearest (degrees); takes smaller of ±v when signed = False."""
    c = ref @ _unit(v)
    if not signed:
        c = np.abs(c)
    a = np.degrees(np.arccos(np.clip(c, -1, 1)))
    if self_idx is not None:
        a = np.delete(a, self_idx)
    return float(np.partition(a, KNN - 1)[KNN - 1]) if len(a) >= KNN else np.nan


def _vec(m, key, k):
    if key == "cc":
        return np.array([m["cc_dx"], m["cc_dy"], m["cc_dz"]]) if "cc_dx" in m else None
    if key == "ccid":
        return np.array([m["ccid_x"], m["ccid_y"], m["ccid_z"]]) if "ccid_x" in m else None
    return m.get(k)


def _refvecs(R):
    out = {}
    for key, k in (("split", "split_v"), ("trunk", "trunk_v"), ("cc", None), ("ccid", None)):
        V, ids = [], []
        for m in R:
            v = _vec(m, key, k)
            if v is not None and np.all(np.isfinite(v)) and np.linalg.norm(v) > 1e-6:
                V.append(_unit(v)); ids.append(m["sid"])
        out[key] = (np.array(V).reshape(-1, 3), {u: i for i, u in enumerate(ids)})
    return out


def _derive(ms, an, refv, br_thr):
    for m in ms:
        for key, k, sg in (("split", "split_v", False), ("trunk", "trunk_v", True), ("cc", None, True), ("ccid", None, True)):
            v = _vec(m, key, k)
            V, ix = refv[key]
            if v is not None and len(V) > KNN and np.linalg.norm(v) > 1e-6:
                m[key + "_knn"] = _knn_ang(v, V, sg, ix.get(m["sid"]))
        if "ccid_x" in m:
            dd = float(np.linalg.norm([m["ccid_x"], m["ccid_y"], m["ccid_z"]])); m["ccid_dist"] = dd; m["ccid_dist_neg"] = -dd
        if "cc_dx" in m:
            dd = float(np.linalg.norm([m["cc_dx"], m["cc_dy"], m["cc_dz"]])); m["cc_dist"] = dd; m["cc_dist_neg"] = -dd
        if "ext" in m:
            m["ext_max"] = float(np.max(m["ext"]))
        if "br_L" in m:
            m["bridge"] = int(((m["br_L"] > br_thr) & (m["br_s"] > LS_S) & m["br_int"]).sum())
    return ms


def load_set(layer, name, an):
    f = OUT / f"{layer}_{name}.pkl"
    return [dict(m) for m in pickle.load(open(f, "rb")).values() if "error" not in m and m.get("an") == an]


def cmd_table(a):
    from scipy.stats import ks_2samp
    RULES_ = MASK_RULES if a.layer == "mask" else RULES
    pairs = [x.split("=") for x in a.pairs.split(",")]                              # name = control_true_set_name
    rep = {}; lines = [f"# G11 Defect Audit ({a.layer} layer; threshold = reference true set`{a.ref}the {int(Q_LO * 100)} % / {int(Q_HI * 100)} % quantile (one-sided)", ""]
    for an in a.anat.split(","):
        R = load_set(a.layer, a.ref, an)
        if a.ref_excl:
            ex = {m["sid"] for m in load_set(a.layer, a.ref_excl, an)}; R = [m for m in R if m["sid"] not in ex]
        ref_dir = _refvecs(R)
        bl = np.concatenate([m["br_L"][(m["br_s"] > LS_S) & m["br_int"]] for m in R if "br_L" in m]) if any("br_L" in m for m in R) else np.zeros(1)
        br_thr = float(np.quantile(bl, Q_HI)) if len(bl) else np.inf
        _derive(R, an, ref_dir, br_thr)
        thr = {}
        for zh, k, side in RULES_[an]:
            v = np.array([m.get(k, np.nan) for m in R], float); v = v[np.isfinite(v)]
            if k in ("root_rel", "root_L"):
                v = v[v > 0]                                                          # Exclude degenerate roots of zero length when computing the threshold
            thr[k] = float(np.quantile(v, Q_LO if side == "lo" else Q_HI)) if len(v) else np.nan
            if k == "bridge":
                thr[k] = 0.0
        rep[an] = dict(n_ref=len(R), thr=thr, bridge_L=br_thr, sets={})
        hdr = "| set| n | " + " | ".join(f"{zh} ({k} {'<' if s == 'lo' else '>'} {thr[k]:.3g})" for zh, k, s in RULES_[an]) + " | Any |"
        lines += [f"## {an}(reference n = {len(R)}; Straight bridge segment = internal branch, chord / arc > {LS_S}, arc length > {br_thr:.1f} mm)", "", hdr, "|" + "---|" * (len(RULES_[an]) + 3)]
        ks_lines = []
        for name, refn in pairs:
            S = _derive(load_set(a.layer, name, an), an, ref_dir, br_thr)
            if not S:
                continue
            Rr = _derive(load_set(a.layer, refn, an), an, ref_dir, br_thr)
            row = {}; hits = np.zeros(len(S), bool)
            for zh, k, side in RULES_[an]:
                v = np.array([m.get(k, np.nan) for m in S], float); ok = np.isfinite(v)
                h = (v < thr[k]) if side == "lo" else (v > thr[k]); h &= ok; hits |= h; row[k] = float(h.mean())
            row["any"] = float(hits.mean())
            ks = {}
            for k in KS_KEYS:
                x = np.array([m.get(k, np.nan) for m in S], float); y = np.array([m.get(k, np.nan) for m in Rr], float)
                x, y = x[np.isfinite(x)], y[np.isfinite(y)]
                if len(x) > 3 and len(y) > 3:
                    ks[k] = float(ks_2samp(x, y).statistic)
            rep[an]["sets"][name] = dict(n=len(S), ref=refn, rate=row, ks=ks, flagged=[m["sid"] for m, h in zip(S, hits) if h])
            lines.append(f"| {name} | {len(S)} | " + " | ".join(f"{100 * row[k]:.1f}" for _, k, _ in RULES_[an]) + f" | **{100 * row['any']:.1f}** |")
            ks_lines.append(f"| {name}(vs. {refn}) | " + " | ".join(f"{ks.get(k, np.nan):.2f}" for k in KS_KEYS) + " |")
        lines += ["", "KS (for same-stage real): ", "", "| set| " + " | ".join(KS_KEYS) + " |", "|" + "---|" * (len(KS_KEYS) + 1)] + ks_lines + [""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"table_{a.tag}.md").write_text("\n".join(lines), encoding="utf-8"); json.dump(rep, open(OUT / f"table_{a.tag}.json", "w"), ensure_ascii=False, indent=1, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main()


def migrate(names):
    """Move old cached data (skel/<set>/<sid>.pkl) to path-based caching."""
    import shutil
    for nm_spec in names:
        nm, spec = nm_spec.split("=", 1)
        for j in jobs_of(spec, "mask"):
            old = OUT / "skel" / nm / f"{j[2]}.pkl"; new = _cache_path(j[0], j[2], j[3])
            if old.exists() and not new.exists():
                new.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(old, new)
