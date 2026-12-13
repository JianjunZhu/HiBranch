#!/usr/bin/env python3
"""Code level assessment for G5 design draft v1 (experiments/repr/g5_DESIGN.md) §4: L2 Geometry layer (given topology) + Pose/Multi-root layout layer. B0 stage (§6).
No rendering, no skeletalization (without kimimaro): only use codes (z, s_b), local control points from r12n_common.decode, and decode anchors (C, R, owner, t) from decode_graph_meta.
ReadOnly Train (sel_ref, G1 training set; code bank outputs/gen4/bank_R12s_B3/Train); do not read Val / Test.

real_geometry = code_bank R12n-s_bitstream → g4_common.build_rr(example_quantized_root_pose + bitstream_padding, real=True) → anchors, identical to g4_sample's real_branch.
generate geometry = generate directory diag/<sid>.npz (par, C, R, owner, t, sb, K, tok_*) ; local control points decoded from tok's geometry dimension + diag's sb (bit-wise identical to g4_sample);
  Patient pose: if root_frame / root_pos exists in diag, use it (G5 generate pose); otherwise, conditionally execute (condT_*) = quantified pose from twin case, otherwise = quantified pose from donor recorded in jsonl.
  Per case verification: anchor = local curve(t) @ Fr + o, max error written into pose_err_mm (> 0.01 mm considered erroneous).

Reference partitioning (real-cache write-through, then shared by all executions):
  real2 = stratified sampling from G1 training set by (anatomy, dataset) case count according to sel_ref — (seed 20261022 + crc32) — "real-to-real" noise baseline control set;
  ref = G1 training set − real2: per (anatomy, dataset) train mean axis / mean root→centroid direction / mean root-to-root offset direction, branch-wise train IQR, all determined solely by ref;
  The evaluated sets (sel_ref, real2, any generated directory) are not in ref.

Definition (§4; identical function on both sides):
  Energy fraction (only for conditional runs, paired by case): vector = all branch distal endpoints P0 (each sample's own root local coordinates, mm) ÷ √n_b;
    ES_i = (1/M)Σ‖X_m − y‖ − 1/(2M(M−1)) Σ_{m≠m'}‖X_m − X_m'‖. For M = 1 set the unidentifiable spread term to zero. ES = ‖X − y‖ is then biased upward.
    Reported scale = true P0 RMS about centroid, and ES / scale.
  L2-1NNA: anchor centerline (piecewise cubic B-spline per branch, excluding synthetic junction anchors) sampled at 2048 arc-length points (seed = first 8 characters of SHA256 of sample id, same as gen_eval.sample_cloud),
    Chamfer(gen_eval.cd_pair protocol); "decentering" and "rigid alignment" (decentering + PCA axis rotation, sign determined by third-order moments of first two axes, third axis by cross product; no scaling = P1b without scale normalization);
    Conditional runtime masking of twin samples (exclude i from being a neighbor candidate of true i), no masking under unconditional runtime; gen_eval.one_nna / one_nna_boot (samples with failure are counted as correctly classified by intent).
  Pose: For each case, anchor PCA principal axis e1 (oriented from root origin → centroid side, labeled accordingly) and root origin → centroid direction d (same as g5_pose_check.feats); the reference average axis for (anatomy, dataset)
    (The principal eigenvector of Σ e1 e1ᵀ (without sign) has an angle of 0–90°; d has an angle of 0–180° relative to the ref average direction; comparison with true sel_ref on both sides: W1, |Δp50|, |Δp90|.
    lower bound: "true code + donor pose from same dataset": sel_ref.local_geometry × donor Fr (donor pool = g0_common.train_by_ds() excluding current case, 5 per case, rng([crc32(uid), 7])),
    as g5_donor_swap_check).
  Multi-root layout (tree with n_root ≥ 2): offset of the r-th root start point (P3) relative to the 0-th root start point: magnitude (mm), angle with the 0-th chord, angle between the r-th chord and the 0-th chord
    (Above is the local coordinate (pose-independent), angle between patient coordinate offset direction and ref average offset direction; true-to-expected weight W1 (tree equally weighted). Conditional runtime also reports per-case offset errors
    (Median (intra-case) of (‖Δ_gen − Δ_twin‖), local coordinates).
  Interpenetration (branch level): branch pairs with tree distance ≥ 3 (excluding same branch, parent-child, siblings [same non-negative parent], grandparent-grandchild; branch pairs from different roots are counted), both anchors within inner segment t ∈ [0.15, 0.85],
    Center distance < 0.5·(r_i + r_j), r = R / K; per tree "number of branches involved / n_b"; comparison with real bilateral data (mean, median, p90, proportion of trees with >0, W1);
    Conditional run paired difference (Wilcoxon) with "true radius" version (generated anchor + twin branch true radius).
  Sibling on same side: exactly 2 child branches, and node is not root; branch angle (P0 − P3) around parent branch, referenced to grandparent branch (skip if reference projection length < 0.1);
    Angle difference < 60° indicates same side (same scratchpad sibling_coupling.py); merge ratio.
  Per-branch W1: length (cubic Bézier 200-point arc length, mm), tortuosity (length / chord length), parent-child angle (parent distal tangent P0−P1 to child proximal tangent P2−P3, degrees), log s_b;
    Tree equally weighted merged distribution: W1 ÷ ref tree equally weighted IQR; additionally report 4 mean values.
  Main bifurcation proportion (main bifurcation of g5_topo_asym): topology branch count ratio, leaf count ratio; geometry centerline length ratio, outer boundary volume ratio (g5_topo_asym.geo_share); W1, |Δp50|, |Δp90|.
  Real reference: conditional run = twin of completed samples; unconditional run = sel_ref stratified by the number of examples in the generated dataset sample (subsample by seed when insufficient; complete run = all sel_ref).

Subcommands
  real-cache decode G1 training set + sel_ref true geometry, compute per-case features → outputs/gen5/eval_l2/cache/real_feats.pkl, ref_split.json.
  eval --gen-dir DIR (repeatable: multiple directories = repeated samples from the same case) --name NAME → outputs/gen5/eval_l2/NAME.json / NAME.md.
  real2 vs sel_ref (real vs real noise floor) → real2_vs_selref.json / .md.
  compare --a NAME --b NAME: per-case paired comparison of two conditions (energy score, interleaving).
  summary: consolidate all JSON files under directory → summary.md.
Interpreter nnunet_v4, using CPU only.
"""
import argparse, hashlib, json, os, pickle, re, sys, time, zlib

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
import g4_common as G4                                                               # noqa: E402
import g1_common as C1                                                               # noqa: E402
import g0_common as G                                                                # noqa: E402
import g5_topo_asym as TA                                                            # noqa: E402
import gen_eval as GE                                                                # noqa: E402
from curve_basis import design as cb_design, BERN                                   # noqa: E402

RN = G4.RN
BANK_TR = ROOT / "outputs/gen4/bank_R12s_B3/Train"
OUT = ROOT / "outputs/gen5/eval_l2"
CACHE = OUT / "cache" / "real_feats.pkl"
SPLIT_FILE = OUT / "ref_split.json"
K_DEF = 3.0                                                                          # = shape_150000.pt's K (diag with equal values, per case assertion)
NPTS, ND = 2048, 200
INNER, XFRAC = (0.15, 0.85), 0.5
SAME_DEG, REF_MIN = 60.0, 0.1
NDON, REAL2_SEED, BOOT = 5, 20261022, 1000
MAIN_AN = ("airway", "pulmonary", "coronary", "liver")
TD = np.linspace(0.0, 1.0, ND); WB = cb_design(TD, 3, BERN)                          # Column j ↔ control point P_j (P0 distal t = 1, P3 proximal t = 0)
SID_RE = re.compile(r"^(?P<kind>[A-Za-z0-9]+)_(?P<an>" + "|".join(C1.AN_ORDER) + r")_(?:t[0-9.]+_)?(?P<i>\d{4})(?:_m(?P<m>\d+))?$")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def crc(s):
    return zlib.crc32(str(s).encode())


def unit(V):
    V = np.asarray(V, np.float64); return V / np.maximum(np.linalg.norm(V, axis=-1, keepdims=True), 1e-12)


def rb_of(sb):
    """branch_radius = decoded: const_rprof → exp(clip(log s_b, -6, 6))."""
    return np.exp(np.clip(np.log(np.asarray(sb, np.float64)), -6.0, 6.0))


# ------------------------------------------------------------------------------------------------
# Per-case features (real and generated same function)
# ------------------------------------------------------------------------------------------------
def pose_feats(par, C, own):
    """= g5_pose_check.feats."""
    m = own >= 0; P = C[m]; c = P.mean(0); X = P - c; w, U = np.linalg.eigh(np.cov(X.T)); e1 = U[:, -1]
    roots = np.where(np.asarray(par) < 0)[0]; r0 = C[own == roots[0]]
    d = c - r0[0] if len(r0) else X[0]
    if np.dot(e1, d) < 0:
        e1 = -e1
    return e1, d / (np.linalg.norm(d) + 1e-9)


def anchor_cloud(C, own, tt, seed, n=NPTS):
    m = own >= 0; o, P, t = own[m], C[m], tt[m]; idx = np.lexsort((t, o)); o, P = o[idx], P[idx]
    same = o[1:] == o[:-1]; A, B = P[:-1][same], P[1:][same]; w = np.linalg.norm(B - A, axis=1); k = w > 0; A, B, w = A[k], B[k], w[k]
    rng = np.random.default_rng(seed)
    if not len(w):
        return P[rng.integers(len(P), size=n)].astype(np.float64)
    cw = np.cumsum(w); u = rng.random(n) * cw[-1]; j = np.minimum(np.searchsorted(cw, u, side="right"), len(w) - 1); f = (u - (cw[j] - w[j])) / w[j]
    return A[j] + f[:, None] * (B[j] - A[j])


def rigid_pca(X):
    X = X - X.mean(0); w, U = np.linalg.eigh(np.cov(X.T)); U = U[:, np.argsort(-w)]
    for i in range(2):
        if np.mean((X @ U[:, i]) ** 3) < 0:
            U[:, i] = -U[:, i]
    U[:, 2] = np.cross(U[:, 0], U[:, 1]); return X @ U


def crossing(par, C, own, tt, r_anchor):
    """→ (involved_branch_count / n_b, involved_branch_count, violated_branch_pairs)."""
    from scipy.spatial import cKDTree
    par = np.asarray(par, np.int64); n = len(par)
    m = (own >= 0) & np.isfinite(tt) & (tt >= INNER[0]) & (tt <= INNER[1])
    if m.sum() < 2:
        return 0.0, 0, 0
    P = C[m]; o = own[m]; r = np.asarray(r_anchor, np.float64)[m]
    pr = cKDTree(P).query_pairs(float(XFRAC * 2 * r.max()), output_type="ndarray")
    if not len(pr):
        return 0.0, 0, 0
    i, j = pr[:, 0], pr[:, 1]; bi, bj = o[i], o[j]
    close = np.linalg.norm(P[i] - P[j], axis=1) < XFRAC * (r[i] + r[j])
    gp = np.where(par >= 0, par[np.maximum(par, 0)], -1)
    adj = (bi == bj) | (par[bi] == bj) | (par[bj] == bi) | ((par[bi] == par[bj]) & (par[bi] >= 0)) | (gp[bi] == bj) | (gp[bj] == bi)
    s = close & ~adj
    inv = np.unique(np.r_[bi[s], bj[s]]); npair = len(np.unique(np.minimum(bi[s], bj[s]) * n + np.maximum(bi[s], bj[s])))
    return len(inv) / n, int(len(inv)), int(npair)


def sibling(par, D):
    par = np.asarray(par, np.int64); n = len(par)
    ch = D[:, 0] - D[:, 3]; ch = ch / (np.linalg.norm(ch, axis=1, keepdims=True) + 1e-12)
    kids = [[] for _ in range(n)]
    for i, p in enumerate(par):
        if p >= 0:
            kids[p].append(i)
    dphi = []
    for v in range(n):
        if len(kids[v]) != 2 or par[v] < 0:
            continue
        pv = ch[v]; g = ch[par[v]]; r = g - (g @ pv) * pv
        if np.linalg.norm(r) < REF_MIN:
            continue
        r = r / np.linalg.norm(r); s = np.cross(pv, r); az = []
        for c in kids[v]:
            cp = ch[c] - (ch[c] @ pv) * pv; az.append(np.degrees(np.arctan2(cp @ s, cp @ r)))
        dphi.append(abs((az[0] - az[1] + 180.0) % 360.0 - 180.0))
    dphi = np.asarray(dphi, np.float64)
    return dict(n_elig=int(len(dphi)), n_same=int((dphi < SAME_DEG).sum()), dphi=dphi.astype(np.float32))


def _first_nz(*cands):
    out = cands[0].copy(); bad = np.linalg.norm(out, axis=1) < 1e-9
    for c in cands[1:]:
        out[bad] = c[bad]; bad = np.linalg.norm(out, axis=1) < 1e-9
    return out, bad


def branch_q(par, D, sb):
    par = np.asarray(par, np.int64)
    P = np.einsum("tk,nkc->ntc", WB, D); L = np.linalg.norm(np.diff(P, axis=1), axis=-1).sum(1)
    chord = np.linalg.norm(D[:, 0] - D[:, 3], axis=1); tort = np.where(chord > 1e-6, L / np.maximum(chord, 1e-12), np.nan)
    tp, bp = _first_nz(D[:, 2] - D[:, 3], D[:, 1] - D[:, 3], D[:, 0] - D[:, 3])
    td, bd = _first_nz(D[:, 0] - D[:, 1], D[:, 0] - D[:, 2], D[:, 0] - D[:, 3])
    nr = np.where(par >= 0)[0]; pp = par[nr]
    ang = np.degrees(np.arccos(np.clip((unit(td[pp]) * unit(tp[nr])).sum(1), -1, 1))); ang[bd[pp] | bp[nr]] = np.nan
    return dict(length=L.astype(np.float32), tort=tort.astype(np.float32), ang_par=ang.astype(np.float32), logsb=np.log(np.asarray(sb, np.float64)).astype(np.float32))


def main_split(par, C, own, tt):
    par = np.asarray(par, np.int64); roots, ch, dep, size, order = TA.tree(par); v, big = TA.main_split(roots, ch, size, order)
    if v is None:
        return dict(topo_branch=np.nan, topo_leaf=np.nan, geo_len=np.nan, geo_vol=np.nan, depth=-1)
    lv = np.zeros(len(par))
    for i in reversed(order):
        lv[i] = 1.0 if not ch[i] else sum(lv[c] for c in ch[i])
    s0, s1 = size[big[0]], size[big[1]]; l0, l1 = lv[big[0]], lv[big[1]]
    gl, gv = TA.geo_share(par, C, own, tt)
    return dict(topo_branch=float(max(s0, s1) / (s0 + s1)), topo_leaf=float(max(l0, l1) / (l0 + l1)), geo_len=float(gl), geo_vol=float(gv), depth=int(dep[v]))


def feats(sid, an, ds, par, D, sb, C, R, own, tt, K, Fr, o, full=True):
    par = np.asarray(par, np.int64); own = np.asarray(own, np.int64); C = np.asarray(C, np.float64); R = np.asarray(R, np.float64)
    tt = np.asarray(tt, np.float64); Fr = np.asarray(Fr, np.float64); o = np.asarray(o, np.float64); n = len(par); roots = np.where(par < 0)[0]
    f = dict(sid=sid, an=an, ds=ds, n_b=n, n_root=int(len(roots)), n_anchor=int((own >= 0).sum()), Fr=Fr, o=o)
    e1, d = pose_feats(par, C, own); f.update(e1=e1, d=d, e1_loc=e1 @ Fr.T, d_loc=d @ Fr.T)
    f["P3l"] = D[roots, 3].copy(); f["chl"] = (D[roots, 0] - D[roots, 3]).copy(); f["br"] = branch_q(par, D, sb)
    m = own >= 0; rk = R[m] / K; f["r_check"] = float(np.max(np.abs(rk / rb_of(sb)[own[m]] - 1.0))) if m.any() else 0.0
    if full:
        f["P0"] = D[:, 0].copy()
        cl = anchor_cloud(C, own, tt, G.sid_seed(sid)); cc = cl - cl.mean(0)
        f["cloud_c"] = cc.astype(np.float32); f["cloud_r"] = rigid_pca(cc).astype(np.float32)
        f["cross"] = crossing(par, C, own, tt, R / K); f["sib"] = sibling(par, D); f["split"] = main_split(par, C, own, tt)
    return f


# ------------------------------------------------------------------------------------------------
# True cache
# ------------------------------------------------------------------------------------------------
def real_job(args):
    uid, full = args
    t = G4.GB.load_tree(BANK_TR / f"{uid}.npz"); par = t["par"].astype(np.int64); an = t["anatomy"]; sb = t["sb"].astype(np.float64)
    rep = G4.load_rep(uid, "os2s2"); rr = G4.build_rr(par, t["z"], sb, an, rep, True); C, R, own, tt = G4.anchors(rr, K_DEF)
    D = np.asarray(rr["curve"], np.float64).reshape(-1, 4, 3)
    f = feats(uid, an, t["ds"], par, D, sb, C, R, own, tt, K_DEF, rr["root_frame"], rr["root_pos"], full)
    f["sb"] = sb; f["uid"] = uid
    return f


def make_split():
    sp = C1.load_split(); real2 = {}
    for an in C1.AN_ORDER:
        sel = sp["sel_ref"][an]; tr = list(sp["train"][an]); cnt = {}
        for u in sel:
            cnt[G.ds_of(u)] = cnt.get(G.ds_of(u), 0) + 1
        pick = []
        for ds, k in cnt.items():
            pool = [u for u in tr if G.ds_of(u) == ds]; assert len(pool) >= 2 * k, (an, ds, len(pool), k)
            rng = np.random.default_rng([REAL2_SEED, crc(an), crc(ds)]); pick += [pool[i] for i in sorted(rng.choice(len(pool), k, replace=False))]
        real2[an] = [u for u in tr if u in set(pick)]
    ref = {an: [u for u in sp["train"][an] if u not in set(real2[an])] for an in C1.AN_ORDER}
    return dict(rule="real2 = G1 training set stratified sampling by (anatomy, dataset) case count according to sel_ref (rng([20261022, crc32(anatomy), crc32(dataset)]), without replacement, preserving original order); ref = G1 training set − real2",
                real2=real2, ref=ref, sel_ref={an: list(sp["sel_ref"][an]) for an in C1.AN_ORDER},
                n={k: {an: len(v[an]) for an in C1.AN_ORDER} for k, v in (("real2", real2), ("ref", ref))})


def ref_stats(F, split):
    """ref collection → average axis / average root → centroid direction / average offset direction, per anatomy sequentially branching quantity of tree with equal weight IQR."""
    axes, iqr = {}, {}
    for an in C1.AN_ORDER:
        rs = [F[u] for u in split["ref"][an]]
        for ds in sorted({f["ds"] for f in rs}):
            S = [f for f in rs if f["ds"] == ds]; E = np.array([f["e1"] for f in S]); w, U = np.linalg.eigh(E.T @ E)
            offs = [unit((f["P3l"][1:] - f["P3l"][0]) @ f["Fr"]) for f in S if f["n_root"] >= 2]
            axes[f"{an}|{ds}"] = dict(n=len(S), axis=U[:, -1], r2c=unit(np.mean([f["d"] for f in S], 0)),
                                     off=unit(np.mean(np.concatenate(offs), 0)) if offs else None, n_multi=len(offs))
        iqr[an] = {}
        for k in ("length", "tort", "ang_par", "logsb"):
            x, w = pooled([f["br"][k] for f in rs]); q1, q3 = GE.wquant(x, w, 0.25), GE.wquant(x, w, 0.75)
            iqr[an][k] = float(q3 - q1) if q3 > q1 else float(np.std(x) + 1e-9)
    return axes, iqr


def floor_rows(F, split):
    """"real_code + same_dataset_donor_pose: sel_ref per_case 5 donor Fr (same g5_donor_swap_check) → {uid: [(e1_world, d_world)...]}."""
    by_ds = G.train_by_ds(); frames = {}; out = {}
    def fr(u):
        if u not in frames:
            frames[u] = G4.quant_pose(G4.load_rep(u, "os2s2"))[1]
        return frames[u]
    for an in C1.AN_ORDER:
        for uid in split["sel_ref"][an]:
            f = F[uid]; rng = np.random.default_rng([crc(uid), 7]); dl = [u for u in by_ds[f["ds"]] if u != uid]; rows = []
            for _ in range(NDON):
                Fd = fr(dl[int(rng.integers(len(dl)))]); es, dw = f["e1_loc"] @ Fd, f["d_loc"] @ Fd
                if np.dot(es, dw) < 0:
                    es = -es
                rows.append((es, dw / (np.linalg.norm(dw) + 1e-9)))
            out[uid] = rows
    return out


def cmd_real_cache(a):
    t0 = time.time(); split = make_split(); OUT.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(split, indent=1, ensure_ascii=False), encoding="utf-8")
    full = {u for k in ("real2", "sel_ref") for an in C1.AN_ORDER for u in split[k][an]}
    jobs = [(u, u in full) for k in ("sel_ref", "real2", "ref") for an in C1.AN_ORDER for u in split[k][an]]
    with Pool(a.workers) as pool:
        res = pool.map(real_job, jobs, chunksize=4)
    F = {f["uid"]: f for f in res}
    rc = max(f["r_check"] for f in res); assert rc < 1e-5, f"R / K is inconsistent with s_b: {rc}"
    axes, iqr = ref_stats(F, split); fl = floor_rows(F, split)
    meta = dict(script_sha256=sha(__file__), split_sha256=sha(SPLIT_FILE), n=len(F), wall_s=round(time.time() - t0, 1), time=time.strftime("%Y-%m-%d %H:%M:%S"),
                r_check_max=rc)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as fh:
        pickle.dump(dict(meta=meta, split=split, F=F, axes=axes, iqr=iqr, floor=fl), fh, protocol=5)
    print(f"[real-cache] {len(F)} cases, {meta['wall_s']} s → {CACHE}", flush=True)


def load_cache():
    with open(CACHE, "rb") as fh:
        c = pickle.load(fh)
    if c["meta"]["script_sha256"] != sha(__file__):
        raise SystemExit("Real cache was calculated by the old script (SHA256 mismatch): rerun real-cache")
    return c


# ------------------------------------------------------------------------------------------------
# generation directory
# ------------------------------------------------------------------------------------------------
def load_rows(gen_dir):
    rows = {}
    for f in sorted(Path(gen_dir).glob("samples_s*.jsonl")):
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                                                              # Being written half-line
            rows[r["sid"]] = r
    return rows


def gen_job(args):
    path, sid, an, ds, cond, twin, donor = args
    try:
        d = np.load(path); par = d["par"].astype(np.int64); K = float(d["K"]); assert K == K_DEF, K
        tk = d[sorted(k for k in d.files if k.startswith("tok_"))[0]]
        z = np.asarray(tk[:, :G4.ZD], np.float32).copy(); z[np.ix_(par >= 0, list(G4.ZROOT))] = 0.0; sb = d["sb"].astype(np.float64)
        D = RN.decode(z, par, sb, an, G4.VARIANT).reshape(-1, 4, 3)
        if "root_frame" in d.files:
            Fr, o = np.asarray(d["root_frame"], np.float64), np.asarray(d["root_pos"], np.float64)
        else:
            o, Fr = G4.quant_pose(G4.load_rep(twin if cond else donor, "os2s2"))
        C, R, own, tt = d["C"].astype(np.float64), d["R"].astype(np.float64), d["owner"].astype(np.int64), d["t"].astype(np.float64)
        m = own >= 0; Wt = cb_design(tt[m], 3, BERN); Pw = np.einsum("ak,akc->ac", Wt, D[own[m]]) @ Fr + o
        err = float(np.abs(Pw - C[m]).max()) if m.any() else 0.0
        if err > 0.01:
            return dict(sid=sid, an=an, error=f"Anchor and local curve @ Fr + o do not match ({err:.3g} (mm): pose assignment error")
        f = feats(sid, an, ds, par, D, sb, C, R, own, tt, K, Fr, o, True); f["pose_err_mm"] = err
        if cond:
            tw = G4.GB.load_tree(BANK_TR / f"{twin}.npz"); assert np.array_equal(tw["par"].astype(np.int64), par), sid
            f["cross_rf"] = crossing(par, C, own, tt, rb_of(tw["sb"].astype(np.float64))[np.maximum(own, 0)])
        return f
    except Exception as e:                                                            # noqa: BLE001
        return dict(sid=sid, an=an, error=f"{type(e).__name__}: {e}")


def collect(gen_dirs, sel, workers):
    """→ (cases {an: {i: dict(twin, ds, samples [feats], fail)}}, cond, info). Multiple directories = repeated samples."""
    jobs, cases, info, kinds = [], {}, dict(n_rows=0, n_fail_rows=0, n_skip_recon=0, n_no_diag=0, n_partial_pending=0), set()
    for di, gd in enumerate(gen_dirs):
        gd = Path(gd); rows = load_rows(gd); info["n_rows"] += len(rows)
        for sid, r in rows.items():
            mt = SID_RE.match(sid)
            if not mt:
                continue
            an, i = mt["an"], int(mt["i"]); cond = mt["kind"] in ("condT", "condG"); kinds.add(cond)
            twin = r.get("uid") if cond else None
            if cond:
                assert twin == sel[an][i], (sid, twin)
            ds = G.ds_of(twin) if cond else r.get("stratum")
            c = cases.setdefault(an, {}).setdefault(i, dict(twin=twin, ds=ds, samples=[], fail=0))
            assert c["twin"] == twin and c["ds"] == ds, sid
            if "error" in r or "empty_reason" in r:
                c["fail"] += 1; info["n_fail_rows"] += 1; continue
            p = gd / "diag" / f"{sid}.npz"
            if not p.exists():
                c["fail"] += 1; info["n_no_diag"] += 1; continue
            info["n_skip_recon"] += int("skip_recon" in r)
            jobs.append((str(p), f"{sid}" if len(gen_dirs) == 1 else f"{sid}@{di}", an, ds, cond, twin, r.get("donor")))
    assert len(kinds) == 1, "Conditional and unconditional states mixed in a run"
    with Pool(workers) as pool:
        res = pool.map(gen_job, jobs, chunksize=2)
    for (p, sid, an, ds, cond, twin, donor), f in zip(jobs, res):
        i = int(SID_RE.match(sid.split("@")[0])["i"])
        if "error" in f:
            cases[an][i]["fail"] += 1; info.setdefault("errors", []).append(f"{sid}: {f['error']}")
        else:
            cases[an][i]["samples"].append(f)
    info["pose_err_mm_max"] = max([f["pose_err_mm"] for v in cases.values() for c in v.values() for f in c["samples"]] or [0.0])
    return cases, kinds.pop(), info


# ------------------------------------------------------------------------------------------------
# comparison
# ------------------------------------------------------------------------------------------------
def pooled(arrs):
    xs, ws = [], []
    for v in arrs:
        v = np.asarray(v, np.float64); v = v[np.isfinite(v)]
        if len(v):
            xs.append(v); ws.append(np.full(len(v), 1.0 / len(v)))
    return (np.concatenate(xs), np.concatenate(ws)) if xs else (np.zeros(0), np.zeros(0))


def w1(a, b, wa=None, wb=None):
    from scipy.stats import wasserstein_distance
    return float(wasserstein_distance(a, b, wa, wb)) if len(a) and len(b) else None


def r_(x, d=3):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def cmp(a, b, d=2):
    """Bilateral (assessed a, true b) one-dimensional distribution: p10/50/90, W1, |Δp50|, |Δp90|."""
    a = np.asarray([x for x in a if np.isfinite(x)], np.float64); b = np.asarray([x for x in b if np.isfinite(x)], np.float64)
    if not len(a) or not len(b):
        return dict(n=int(len(a)), n_real=int(len(b)))
    q = lambda x: [r_(np.percentile(x, p), d) for p in (10, 50, 90)]
    return dict(n=int(len(a)), n_real=int(len(b)), q=q(a), q_real=q(b), W1=r_(w1(a, b), d), d_p50=r_(abs(np.median(a) - np.median(b)), d),
                d_p90=r_(abs(np.percentile(a, 90) - np.percentile(b, 90)), d))


def ang_axis(e1, ax):
    return float(np.degrees(np.arccos(np.clip(abs(float(e1 @ ax)), 0, 1))))


def ang_dir(v, ref):
    return float(np.degrees(np.arccos(np.clip(float(unit(v) @ unit(ref)), -1, 1))))


def matched_real(an, cnt, sel_by_ds):
    out, note = [], []
    for ds, k in sorted(cnt.items()):
        pool = sel_by_ds.get((an, ds), [])
        if k >= len(pool):
            out += pool
            if k > len(pool):
                note.append(f"{ds}: generate {k} > sel_ref {len(pool)}")
        else:
            rng = np.random.default_rng([REAL2_SEED, crc(an), crc(ds), 1]); out += [pool[i] for i in sorted(rng.choice(len(pool), k, replace=False))]
    return out, note


def energy(Xs, y):
    M = len(Xs); n = len(y); e = [float(np.sqrt(((X - y) ** 2).sum() / n)) for X in Xs]
    if M >= 2:
        s = [float(np.sqrt(((Xs[i] - Xs[j]) ** 2).sum() / n)) for i in range(M) for j in range(M) if i != j]
        return float(np.mean(e)) - 0.5 * float(np.mean(s)), float(np.mean(e)), float(np.mean(s))
    return float(e[0]), float(e[0]), np.nan


def nna(gcl, gvalid, rcl, twin, workers, seed):
    n_g = len(gcl); cl = [c if c is not None else np.zeros((1, 3)) for c in gcl] + list(rcl); n = len(cl)
    idx = [i for i in range(n) if i >= n_g or gvalid[i]]; D = np.full((n, n), np.inf)
    if len(idx) >= 2:
        D[np.ix_(idx, idx)] = GE.dist_matrix([np.asarray(c, np.float64) for c in cl], idx, idx, workers)
    if twin:
        for i in range(n_g):
            D[i, n_g + i] = D[n_g + i, i] = np.inf
    lab = np.r_[np.zeros(n_g, int), np.ones(len(rcl), int)]; valid = np.r_[np.asarray(gvalid, bool), np.ones(len(rcl), bool)]
    acc, ga, ra = GE.one_nna(D, lab, valid, np.random.default_rng(seed)); ci = GE.one_nna_boot(D, lab, valid, BOOT, seed)
    return dict(acc=r_(acc, 1), gen_side=r_(ga, 1), ref_side=r_(ra, 1), ci95=[r_(ci[0], 1), r_(ci[1], 1)], n_gen=n_g, n_ref=len(rcl))


def mr_rows(f, axes):
    """Multi-root tree → each r ≥ 1: (offset mm, offset angle w.r.t. chord 0, chord r angle w.r.t. chord 0, patient offset direction angle w.r.t. ref average offset direction)."""
    if f["n_root"] < 2:
        return None
    off = f["P3l"][1:] - f["P3l"][0]; c0 = f["chl"][0]; ref = axes.get(f"{f['an']}|{f['ds']}", {}).get("off")
    rows = [(float(np.linalg.norm(v)), ang_dir(v, c0), ang_dir(c, c0), ang_dir(v @ f["Fr"], ref) if ref is not None else np.nan) for v, c in zip(off, f["chl"][1:])]
    return np.array(rows)


def evaluate(cases, cond, cache, workers, label):
    F, axes, iqr, floor, split = cache["F"], cache["axes"], cache["iqr"], cache["floor"], cache["split"]
    sel = split["sel_ref"]; sel_by_ds = {}
    for an in C1.AN_ORDER:
        for u in sel[an]:
            sel_by_ds.setdefault((an, G.ds_of(u)), []).append(u)
    out, per_case = {}, {}
    for an in C1.AN_ORDER:
        if an not in cases or not cases[an]:
            continue
        cs = [cases[an][i] for i in sorted(cases[an])]; M = max([len(c["samples"]) for c in cs] or [0]); B = {}
        if cond:
            R = [F[c["twin"]] for c in cs]; note = []
        else:
            cnt = {}
            for c in cs:
                cnt[c["ds"]] = cnt.get(c["ds"], 0) + len(c["samples"]) + c["fail"]
            ru, note = matched_real(an, cnt, sel_by_ds); R = [F[u] for u in ru]
        Gs = [f for c in cs for f in c["samples"]]
        B["n"] = dict(cases=len(cs), samples=len(Gs), fail=int(sum(c["fail"] for c in cs)), M_max=M, M_min=min(len(c["samples"]) + c["fail"] for c in cs),
                      real=len(R), real_note=note)
        # 1. Energy fraction
        if cond:
            es = []
            for c, r in zip(cs, R):
                if not c["samples"]:
                    continue
                y = r["P0"]; v, e1_, sp_ = energy([f["P0"] for f in c["samples"]], y); sc = float(np.sqrt(((y - y.mean(0)) ** 2).sum(1).mean()))
                es.append((v, v / sc, sc)); per_case.setdefault(c["twin"], {}).update(an=an, ES=r_(v, 4), ES_rel=r_(v / sc, 5), scale=r_(sc, 3), M=len(c["samples"]),
                                                                                         ES_term1=r_(e1_, 4), ES_spread=r_(sp_, 4))
            E = np.array(es)
            B["ES"] = dict(n=len(E), mean=r_(E[:, 0].mean()), median=r_(np.median(E[:, 0])), p90=r_(np.percentile(E[:, 0], 90)),
                           rel_mean=r_(E[:, 1].mean(), 4), rel_median=r_(np.median(E[:, 1]), 4), scale_median=r_(np.median(E[:, 2]), 2),
                           ci95_mean=[r_(x) for x in np.percentile([np.random.default_rng([7, b]).choice(E[:, 0], len(E)).mean() for b in range(2000)], [2.5, 97.5])],
                           spread_term="M = 1: dispersion term cannot be estimated, set to 0 (ES = E‖X − y‖, upward bias)" if M == 1 else f"M = {M}: Unbiased dispersion term") if len(E) else dict(n=0)
        # 2. L2-1NNA
        B["L2_1NNA"] = {}
        for mode in ("cloud_c", "cloud_r"):
            res = []
            for m in range(max(M, 1)):
                if cond:
                    gcl = [c["samples"][m][mode] if m < len(c["samples"]) else None for c in cs]; rcl = [r[mode] for r in R]
                else:
                    gcl = [f[mode] for f in Gs] + [None] * B["n"]["fail"]; rcl = [r[mode] for r in R]
                res.append(nna(gcl, [g is not None for g in gcl], rcl, cond, workers, crc(an + mode) + m))
                if not cond:
                    break
            B["L2_1NNA"]["centred" if mode == "cloud_c" else "rigid"] = res[0] if len(res) == 1 else dict(per_rep=res, acc_mean=r_(np.mean([x["acc"] for x in res]), 1))
        B["L2_1NNA"]["twin_masked"] = bool(cond)
        # 3. Attitude
        def angs(fs):
            ax, rc = [], []
            for f in fs:
                ref = axes[f"{an}|{f['ds']}"]; ax.append(ang_axis(f["e1"], ref["axis"])); rc.append(ang_dir(f["d"], ref["r2c"]))
            return np.array(ax), np.array(rc)
        def fangs(us):
            ax, rc = [], []
            for u in us:
                ref = axes[f"{an}|{F[u]['ds']}"]
                for e, dd in floor[u]:
                    ax.append(ang_axis(e, ref["axis"])); rc.append(ang_dir(dd, ref["r2c"]))
            return np.array(ax), np.array(rc)
        ga, gr = angs(Gs); ra, rr = angs(R); fa, fr = fangs([r["uid"] for r in R])
        P = dict(pooled=dict(axis=cmp(ga, ra, 1), r2c=cmp(gr, rr, 1), floor_axis=cmp(fa, ra, 1), floor_r2c=cmp(fr, rr, 1)), by_ds={})
        for ds in sorted({f["ds"] for f in R}):
            g_ = [f for f in Gs if f["ds"] == ds]; r2 = [f for f in R if f["ds"] == ds]
            if not g_:
                continue
            a1, a2 = angs(g_); b1, b2 = angs(r2); c1, c2 = fangs([f["uid"] for f in r2])
            P["by_ds"][ds] = dict(axis=cmp(a1, b1, 1), r2c=cmp(a2, b2, 1), floor_axis=cmp(c1, b1, 1), floor_r2c=cmp(c2, b2, 1), n_ref_train=axes[f"{an}|{ds}"]["n"])
        B["pose"] = P
        # 4. Multi-root layout
        gm = [x for x in (mr_rows(f, axes) for f in Gs) if x is not None]; rm = [x for x in (mr_rows(f, axes) for f in R) if x is not None]
        MR = dict(multi_frac=r_(np.mean([f["n_root"] >= 2 for f in Gs]) if Gs else np.nan), multi_frac_real=r_(np.mean([f["n_root"] >= 2 for f in R])),
                  n_multi=len(gm), n_multi_real=len(rm))
        if gm and rm:
            for j, k in enumerate(("off_mm", "off_vs_chord0_deg", "chord_vs_chord0_deg", "off_world_vs_ref_deg")):
                xa, wa = pooled([x[:, j] for x in gm]); xb, wb = pooled([x[:, j] for x in rm])
                MR[k] = dict(W1=r_(w1(xa, xb, wa, wb), 2), p50=r_(GE.wquant(xa, wa, 0.5), 2) if len(xa) else None, p50_real=r_(GE.wquant(xb, wb, 0.5), 2) if len(xb) else None)
            if cond:
                errs, mags = [], []
                for c, r in zip(cs, R):
                    if r["n_root"] < 2 or not c["samples"]:
                        continue
                    offr = r["P3l"][1:] - r["P3l"][0]
                    e = np.mean([np.median(np.linalg.norm((f["P3l"][1:] - f["P3l"][0]) - offr, axis=1)) for f in c["samples"]])
                    errs.append(e); mags.append(np.median(np.linalg.norm(offr, axis=1))); per_case.setdefault(c["twin"], {})["root_off_err_mm"] = r_(e, 2)
                MR["per_case_off_err_mm"] = dict(n=len(errs), p50=r_(np.median(errs), 1), p90=r_(np.percentile(errs, 90), 1), real_off_p50=r_(np.median(mags), 1))
        B["multiroot"] = MR
        # 5. Interpenetration
        gx = np.array([f["cross"][0] for f in Gs]); rx = np.array([f["cross"][0] for f in R])
        X = dict(gen=dict(mean=r_(gx.mean(), 4), median=r_(np.median(gx), 4), p90=r_(np.percentile(gx, 90), 4), frac_any=r_(np.mean(gx > 0))),
                 real=dict(mean=r_(rx.mean(), 4), median=r_(np.median(rx), 4), p90=r_(np.percentile(rx, 90), 4), frac_any=r_(np.mean(rx > 0))),
                 W1=r_(w1(gx, rx), 4), ratio_mean=r_(gx.mean() / rx.mean(), 2) if rx.mean() > 0 else None)
        if cond:
            from scipy.stats import wilcoxon
            pc = [(np.mean([f["cross"][0] for f in c["samples"]]), np.mean([f["cross_rf"][0] for f in c["samples"]]), r["cross"][0]) for c, r in zip(cs, R) if c["samples"]]
            pc = np.array(pc)
            for c, r in zip(cs, R):
                if c["samples"]:
                    per_case.setdefault(c["twin"], {}).update(cross=r_(np.mean([f["cross"][0] for f in c["samples"]]), 4),
                                                              cross_rf=r_(np.mean([f["cross_rf"][0] for f in c["samples"]]), 4), cross_real=r_(r["cross"][0], 4))
            def wx(x):
                return r_(wilcoxon(x).pvalue, 4) if np.any(x != 0) else None
            X["paired"] = dict(mean_diff=r_((pc[:, 0] - pc[:, 2]).mean(), 4), median_diff=r_(np.median(pc[:, 0] - pc[:, 2]), 4), wilcoxon_p=wx(pc[:, 0] - pc[:, 2]))
            X["true_radius"] = dict(mean=r_(pc[:, 1].mean(), 4), median=r_(np.median(pc[:, 1]), 4), frac_any=r_(np.mean(pc[:, 1] > 0)), W1=r_(w1(pc[:, 1], pc[:, 2]), 4),
                                    mean_diff=r_((pc[:, 1] - pc[:, 2]).mean(), 4), wilcoxon_p=wx(pc[:, 1] - pc[:, 2]))
        B["crossing"] = X
        # 6. siblings same side
        ge, gs_ = sum(f["sib"]["n_elig"] for f in Gs), sum(f["sib"]["n_same"] for f in Gs); re_, rs_ = sum(f["sib"]["n_elig"] for f in R), sum(f["sib"]["n_same"] for f in R)
        fg = gs_ / ge if ge else np.nan; fr_ = rs_ / re_ if re_ else np.nan
        dg, _ = pooled([f["sib"]["dphi"] for f in Gs]); dr, _ = pooled([f["sib"]["dphi"] for f in R])
        B["sibling"] = dict(frac=r_(fg, 4), frac_real=r_(fr_, 4), abs_diff=r_(abs(fg - fr_), 4), n_elig=ge, n_elig_real=re_,
                            dphi_median=r_(np.median(dg), 1) if len(dg) else None, dphi_median_real=r_(np.median(dr), 1) if len(dr) else None)
        # 7. Branch-wise W1 / IQR
        BW = {}
        for k in ("length", "tort", "ang_par", "logsb"):
            xa, wa = pooled([f["br"][k] for f in Gs]); xb, wb = pooled([f["br"][k] for f in R])
            BW[k] = r_(w1(xa, xb, wa, wb) / iqr[an][k], 4) if len(xa) and len(xb) else None
        BW["mean4"] = r_(np.mean([BW[k] for k in ("length", "tort", "ang_par", "logsb")]), 4) if all(BW[k] is not None for k in ("length", "tort", "ang_par", "logsb")) else None
        BW["iqr_ref"] = {k: r_(v, 4) for k, v in iqr[an].items()}
        B["branch_W1"] = BW
        # 8. Main bifurcation ratio
        B["main_split"] = {k: cmp([f["split"][k] for f in Gs], [f["split"][k] for f in R], 3) for k in ("topo_branch", "topo_leaf", "geo_len", "geo_vol")}
        out[an] = B
        print(f"  [{label}] {an}: samples {len(Gs)}, failure {B['n']['fail']}, real {len(R)}", flush=True)
    return out, per_case


def write(name, kind, out, per_case, meta):
    OUT.mkdir(parents=True, exist_ok=True)
    js = dict(meta=meta, kind=kind, by_anat=out, per_case=per_case)
    (OUT / f"{name}.json").write_text(json.dumps(js, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    (OUT / f"{name}.md").write_text("\n".join(md_table(name, js)) + "\n", encoding="utf-8")
    print(f"→ {OUT / (name + '.json')}", flush=True)


def fmt(x, d=2):
    return "—" if x is None else (f"{x:.{d}f}" if isinstance(x, (float, int)) else str(x))


def md_table(name, js):
    L = [f"# {name} ({js['kind']}; Code level L2 / Attitude assessment, g5_eval_l2.py; descriptive, Train)", "",
         f"- Generate directory: {', '.join(js['meta'].get('gen_dirs', ['—']))}; time {js['meta'].get('time')}; sha256 evaluation script {js['meta'].get('script_sha256', '')[:12]}…", "",
         "| anatomy| sample / failure / true| ES mean (median) mm| ES / Scale| 1NNA decenter / rigid| Main axis W1° this | lower limit| Root → Center of gravity W1° This | Lower limit| main axis p50° true / primary| "
         "Interleave mean this / true (W1) | Interlaced · True Radius | siblings same side true / true | branch-wise W1/IQR mean | main bifurcation volume ratio p50 real / true | Lateral offset W1 mm (p50 true/own)| Per-case offset error p50 mm |",
         "|" + "---|" * 15]
    for an, B in js["by_anat"].items():
        es = B.get("ES", {}); nn = B["L2_1NNA"]; p = B["pose"]["pooled"]; x = B["crossing"]; s = B["sibling"]; mr = B["multiroot"]
        acc = lambda v: fmt(v.get("acc", v.get("acc_mean")), 1)
        tr = x.get("true_radius", {}); ms = B["main_split"]["geo_vol"]; off = mr.get("off_mm", {}); pce = mr.get("per_case_off_err_mm", {})
        L.append(f"| {an} | {B['n']['samples']} / {B['n']['fail']} / {B['n']['real']} | {fmt(es.get('mean'))} ({fmt(es.get('median'))}) | {fmt(es.get('rel_mean'), 3)} | "
                 f"{acc(nn['centred'])} / {acc(nn['rigid'])} | {fmt(p['axis'].get('W1'), 1)} | {fmt(p['floor_axis'].get('W1'), 1)} | {fmt(p['r2c'].get('W1'), 1)} | {fmt(p['floor_r2c'].get('W1'), 1)} | "
                 f"{fmt((p['axis'].get('q') or [None, None])[1], 1)} / {fmt((p['axis'].get('q_real') or [None, None])[1], 1)} | "
                 f"{fmt(x['gen']['mean'], 4)} / {fmt(x['real']['mean'], 4)} ({fmt(x['W1'], 4)}) | {fmt(tr.get('mean'), 4)} | {fmt(s['frac'], 3)} / {fmt(s['frac_real'], 3)} | "
                 f"{fmt(B['branch_W1'].get('mean4'), 3)} | {fmt((ms.get('q') or [None, None])[1], 3)} / {fmt((ms.get('q_real') or [None, None])[1], 3)} | "
                 f"{fmt(off.get('W1'), 1)} ({fmt(off.get('p50'), 1)} / {fmt(off.get('p50_real'), 1)}) | {fmt(pce.get('p50'), 1)} |")
    L += ["", "Protocol: ES = endpoint(s) of all branches (local root coordinate) ÷ √n_b energy fraction, M = 1 sets dispersion term to 0 (upper bias); 1NNA ideal 50, conditional runtime twin shielding; "
          "W1 bilateral (smaller is more realistic), ’lower bound’ = real code + donor pose from same dataset; interlacing = proportion of branches involved per tree (tree distance ≥ 3, internal segment, d < 0.5(r_i + r_j)). Full definition see script comments."]
    return L


def cmd_eval(a):
    t0 = time.time(); cache = load_cache(); sel = cache["split"]["sel_ref"]
    cases, cond, info = collect(a.gen_dir, sel, a.workers)
    out, per_case = evaluate(cases, cond, cache, a.workers, a.name)
    meta = dict(section="G5 Design Draft v1 §4 / §6 B0: Code Level L2 and Posture Assessment (descriptive, Train sel_ref, evidence grade 4)", script_sha256=sha(__file__), cache_meta=cache["meta"],
                gen_dirs=[str(Path(g).resolve().relative_to(ROOT)) if str(Path(g).resolve()).startswith(str(ROOT)) else str(g) for g in a.gen_dir],
                info=info, wall_s=round(time.time() - t0, 1), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    write(a.name, "Condition (true topology)" if cond else "unconditional", out, per_case, meta)


def cmd_real2(a):
    t0 = time.time(); cache = load_cache(); F = cache["F"]; cases = {}
    for an in C1.AN_ORDER:
        for i, u in enumerate(cache["split"]["real2"][an]):
            cases.setdefault(an, {})[i] = dict(twin=None, ds=F[u]["ds"], samples=[F[u]], fail=0)
    out, per_case = evaluate(cases, False, cache, a.workers, "real2")
    meta = dict(section="real2 (G1 training set stratified subset) vs sel_ref", script_sha256=sha(__file__), cache_meta=cache["meta"], gen_dirs=["real2 (cache)"],
                wall_s=round(time.time() - t0, 1), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    write("real2_vs_selref", "Real-to-real (unconditional protocol)", out, per_case, meta)


def cmd_compare(a):
    from scipy.stats import wilcoxon
    A = json.loads((OUT / f"{a.a}.json").read_text()); B_ = json.loads((OUT / f"{a.b}.json").read_text()); res = {}
    for key in ("ES", "cross", "cross_rf"):
        for an in C1.AN_ORDER:
            u = [k for k in A["per_case"] if A["per_case"][k].get("an") == an and k in B_["per_case"] and A["per_case"][k].get(key) is not None
                 and B_["per_case"][k].get(key) is not None]
            if not u:
                continue
            d = np.array([A["per_case"][k][key] - B_["per_case"][k][key] for k in u])
            res.setdefault(key, {})[an] = dict(n=len(u), mean_diff=r_(d.mean(), 4), median_diff=r_(np.median(d), 4), frac_a_lower=r_(np.mean(d < 0)),
                                              wilcoxon_p=r_(wilcoxon(d).pvalue, 4) if np.any(d != 0) else None)
    p = OUT / f"compare_{a.a}__vs__{a.b}.json"; p.write_text(json.dumps(dict(a=a.a, b=a.b, diff="a − b, pair by twin uid", by=res), indent=1, ensure_ascii=False))
    print(json.dumps(res, ensure_ascii=False))


def cmd_summary(a):
    L = ["# G5 B0 code level L2 / Attitude assessment summary (descriptive, Train sel_ref, evidence grade 4)", ""]
    for p in sorted(OUT.glob("*.json")):
        if p.name.startswith(("compare_", "ref_split")):
            continue
        js = json.loads(p.read_text()); L += md_table(p.stem, js)[2:] + [""]
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8"); print(f"→ {OUT / 'summary.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("real-cache"); s.add_argument("--workers", type=int, default=24)
    s = sub.add_parser("eval"); s.add_argument("--gen-dir", action="append", required=True); s.add_argument("--name", required=True); s.add_argument("--workers", type=int, default=24)
    s = sub.add_parser("real2"); s.add_argument("--workers", type=int, default=24)
    s = sub.add_parser("compare"); s.add_argument("--a", required=True); s.add_argument("--b", required=True)
    sub.add_parser("summary")
    a = ap.parse_args()
    dict(**{"real-cache": cmd_real_cache, "eval": cmd_eval, "real2": cmd_real2, "compare": cmd_compare, "summary": cmd_summary})[a.cmd](a)


if __name__ == "__main__":
    main()
