#!/usr/bin/env python3
"""G4 Stage 2 (EXPERIMENT_LOG §82.42.66) shared component: depends only on numpy/scipy (without importing torch), for use by g4_diff / g4_sample / g4_eval.

content
  1. TokCodec: per branch token x = [z(12), log s_b, u(k)] ↔ standardized continuous values for diffusion; quantization grid Δ (one grid width per dimension, in original value units) and grid bounds in standardized space.
     Tail suppression (tail = asinh): z-transform each dimension via asinh, then standardize (§82.42.63 Step 0: z heavy-tailed); standardize log s_b and u only. asinh is monotonic, so the grid in the original value space is
     [q − Δ/2, q + Δ/2] maps to the normalized space as an interval; L_0 is integrated directly over this interval—the bit rate is always the length of the discrete code of the original value quantized by Δ, independent of tail compression.
  Code bank tree → diffusion input (generation order, position 0 = super-root), batch padding; element-wise mask: branch at position > 0 × (z dimensions 9–11 valid only for root branch).
  3. Geometry decoding: token → (z, s_b, u) → r12n_common.decode control points → rr (input to decode_graph_meta) → anchors (C, R, owner, t) and geometry quantities required by the expansion network.
     Real case: root pose = quantized pose of the case (geo_bitstream.pose_from(pose_sym(·))), junc = junc_decode(par, links_needed(par, junc_of(rep))), identical to reconstructed bitstream;
     Generate case: same as G0 / G1.x (gen_g0.sample_one) — root pose, voxel spacing, deg / rdeg / basis from "donor" (same dataset, random one train case), junc = junc_decode(par, ∅) (no edge generation).
     grid = support_bounding_box(anchor ± R) expanded by 8 voxels (gen_g0.GRID_MARGIN, same as G1.x's grid_info); anchor coordinates = cropped box mm (voxel index × spacing).
  4. Geometric quantities of surface rationality (g4_eval used; definition see surface_feats description).
"""
import json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/mixed/surf_enc", "experiments/repr", "experiments/data_prep"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))
import nr_common as NC                                                               # noqa: E402 (must be before common: ARBOR_BANK)
import r12n_common as RN                                                             # noqa: E402
from common import BANK, load_rep, junc_of, load_mask, anchor_features_canon         # noqa: E402
import g1_common as C1                                                               # noqa: E402
import g4_bank as GB                                                                 # noqa: E402

OUT = ROOT / "outputs/gen4"
ZD, ZROOT, VARIANT = GB.ZD, GB.ZROOT, GB.VARIANT
GRID_MARGIN = 8                                                                      # = gen_g0.GRID_MARGIN
SHAPE0 = ROOT / "outputs/mixed/norad/readout/shape_150000.pt"                         # K (support multiplier) is taken from it (reconstruction run same)
SB_CKPTS = ROOT / "outputs/mixed/surf_bfinal/train"                                   # <arm>/final.pt, <arm>/shape_joint.pt (§82.42.65 FREEZE_B)
TOPO_CKPT = ROOT / "outputs/repr/g1/g12/topo_n_es/best.pt"                            # G1.2 Frozen topological segment (FREEZE_G12.json: N early stopping version, step 2800)
TOPO_TAU = 0.5                                                                       # G1.2 Arm freeze τ (two segments shared)
G12_SYM = ROOT / "outputs/repr/g1/g12/arm_noro"                                       # G1.2 Arm topology already saved to disk (g13_sample homologous)


# ------------------------------------------------------------------------------------------------
# 1. token encoding and decoding
# ------------------------------------------------------------------------------------------------
class TokCodec:
    """x_raw (..., D) ↔ normalized value. stats: stats.json written by g4_bank; tail: none / asinh; delta: grid width per dimension (in original units, None = delta_scale × training data original std)."""

    def __init__(self, stats, tail="asinh", delta=None, delta_scale=0.01):
        assert tail in ("none", "asinh"); self.tail = tail; self.k = int(stats["k"]); self.D = ZD + 1 + self.k
        sv = stats["asinh" if tail == "asinh" else "raw"]
        self.mean = np.asarray(sv["mean"], np.float64); self.std = np.asarray(sv["std"], np.float64)
        self.raw_std = np.asarray(stats["raw"]["std"], np.float64)
        self.delta = np.asarray(delta, np.float64) if delta is not None else delta_scale * self.raw_std
        assert self.mean.shape == self.std.shape == self.delta.shape == (self.D,)
        self.geo_dims = np.arange(ZD + 1); self.surf_dims = np.arange(ZD + 1, self.D)

    def to_dict(self):
        return dict(tail=self.tail, k=self.k, D=self.D, mean=self.mean.tolist(), std=self.std.tolist(), raw_std=self.raw_std.tolist(), delta=self.delta.tolist())

    @classmethod
    def from_dict(cls, d):
        o = cls.__new__(cls); o.tail = d["tail"]; o.k = int(d["k"]); o.D = int(d["D"])
        o.mean, o.std, o.raw_std, o.delta = (np.asarray(d[x], np.float64) for x in ("mean", "std", "raw_std", "delta"))
        o.geo_dims = np.arange(ZD + 1); o.surf_dims = np.arange(ZD + 1, o.D)
        return o

    def T(self, x):
        y = np.array(x, np.float64, copy=True)
        if self.tail == "asinh":
            y[..., :ZD] = np.arcsinh(y[..., :ZD])
        return y

    def Tinv(self, y):
        x = np.array(y, np.float64, copy=True)
        if self.tail == "asinh":
            x[..., :ZD] = np.sinh(x[..., :ZD])
        return x

    def fwd(self, x_raw):
        return (self.T(x_raw) - self.mean) / self.std

    def inv(self, x_std):
        return self.Tinv(np.asarray(x_std, np.float64) * self.std + self.mean)

    def quant(self, x_raw):
        return np.round(np.asarray(x_raw, np.float64) / self.delta) * self.delta

    def cell(self, x_raw):
        """original_value → (center_standardized_value, bottom_edge, top_edge) (all in standardized space, float64)."""
        q = self.quant(x_raw); h = 0.5 * self.delta
        return self.fwd(q), self.fwd(q - h), self.fwd(q + h)


def elem_mask(n, droot, D):
    """(n + 1, D) bool: position 0 all False; z dimensions 9–11 True only for root branch."""
    m = np.ones((n + 1, D), bool); m[0] = False; nr = ~np.asarray(droot, bool); nr[0] = True
    m[np.ix_(nr, list(ZROOT))] = False
    return m


# ------------------------------------------------------------------------------------------------
# Code bank tree → Diffusion input
# ------------------------------------------------------------------------------------------------
def prep_tree(t, ds_names):
    """g4_bank.load_tree result → diffusion tree dict (generated order array). Dataset not in list: ds_idx = 0 ("no dataset")."""
    an = t["anatomy"]; ds = t["ds"]
    return dict(uid=t["uid"], an=an, ds=ds, an_idx=C1.AN_ORDER.index(an), ds_idx=(ds_names.index(ds) + 1) if ds in ds_names else 0, n=t["n"],
                nchild=t["nchild"].astype(np.int16), gpar=t["gpar"].astype(np.int32), depth=t["depth"].astype(np.int16), sib=t["sib"].astype(np.int16),
                rootid=t["rootid"].astype(np.int16), addr=t["addr"].astype(np.float32), tok=t["tok"].astype(np.float32), droot=t["droot"].astype(bool))


def topo_tree(nchild, an, ds, ds_names, D, uid="s"):
    """Number of sequential child branches (position 0 = root count) → token-all-zero tree dict (sampling use) + bitstream index parent pointer."""
    import g12_common as C2
    nchild = np.asarray(nchild, np.int64); par, sidx = C1.gen_to_stream(nchild); g = C1.stream_to_gen(par); assert np.array_equal(g["nchild"], nchild)
    n = len(par); droot = np.zeros(n + 1, bool); droot[1:] = g["gpar"][1:] == 0
    t = dict(uid=uid, an=an, ds=ds, an_idx=C1.AN_ORDER.index(an), ds_idx=(ds_names.index(ds) + 1) if ds in ds_names else 0, n=n,
             nchild=g["nchild"].astype(np.int16), gpar=g["gpar"].astype(np.int32), depth=g["depth"].astype(np.int16), sib=g["sib"].astype(np.int16),
             rootid=g["rootid"].astype(np.int16), addr=C2.addr_gen(par).astype(np.float32), tok=np.zeros((n + 1, D), np.float32), droot=droot)
    return t, par, g["order"]


def collate(trees, codec, ds_drop=None, quant=False):
    """→ numpy array dict, padded to (B, T). x0: normalized continuous values (0 outside mask); em: element-wise mask. quant: additionally provides xq (grid centers), lo / hi (grid bounds), float64."""
    B = len(trees); T = max(t["n"] for t in trees) + 1; D = codec.D
    out = dict(nchild=np.zeros((B, T), np.int64), gpar=np.zeros((B, T), np.int64), depth=np.zeros((B, T), np.int64), sib=np.zeros((B, T), np.int64),
               rootid=np.zeros((B, T), np.int64), valid=np.zeros((B, T), bool), addr=np.zeros((B, T, 6), np.float32), x0=np.zeros((B, T, D), np.float32),
               em=np.zeros((B, T, D), bool), an=np.array([t["an_idx"] for t in trees], np.int64), ds=np.array([t["ds_idx"] for t in trees], np.int64))
    if ds_drop is not None:
        out["ds"] = np.where(ds_drop, 0, out["ds"])
    if quant:
        out["xq"] = np.zeros((B, T, D)); out["lo"] = np.zeros((B, T, D)); out["hi"] = np.zeros((B, T, D))
    for b, t in enumerate(trees):
        n = t["n"] + 1
        for key in ("nchild", "gpar", "depth", "sib", "rootid", "addr"):
            out[key][b, :n] = t[key]
        out["valid"][b, :n] = True; m = elem_mask(t["n"], t["droot"], D); out["em"][b, :n] = m
        out["x0"][b, :n] = (codec.fwd(t["tok"]) * m).astype(np.float32)
        if quant:
            c, lo, hi = codec.cell(t["tok"]); out["xq"][b, :n] = c * m; out["lo"][b, :n] = lo * m; out["hi"][b, :n] = hi * m
    return out


# ------------------------------------------------------------------------------------------------
# 3. Geometry decoding
# ------------------------------------------------------------------------------------------------
def gen_to_stream_tok(tok_gen, order):
    """Generate sequential token (n + 1, D) (row 0 = superroot) → bitstream index (n, D)."""
    n = len(order); out = np.zeros((n, tok_gen.shape[1]), np.float64); out[order] = tok_gen[1:]
    return out


def split_tok(tok, par):
    """bitstream token (n, D) → z (n, 12) float32 (non-root branch columns 9–11 set to 0), s_b (n,) float64 (converted from float32, same as reconstruction), u (n, k) float32."""
    z = np.asarray(tok[:, :ZD], np.float32).copy()
    z[np.ix_(np.asarray(par) >= 0, list(ZROOT))] = 0.0
    sb = np.exp(np.asarray(tok[:, ZD], np.float64)).astype(np.float32).astype(np.float64)
    return z, sb, np.asarray(tok[:, ZD + 1:], np.float32)


def quant_pose(rep):
    from geo_bitstream import pose_sym, pose_from
    return pose_from(pose_sym(rep["root_pos"], rep["root_frame"]))


def build_rr(par, z, sb, anatomy, base_rep, real):
    """r12ns decode → decode_graph_meta input rr. real: base_rep is donor (junc with real edge supplementation, same bitstream); otherwise base_rep is source (junc without edge supplementation)."""
    from geo_bitstream import links_needed, junc_decode
    par = np.asarray(par, np.int64); n = len(par)
    curve = RN.decode(z, par, sb, anatomy, VARIANT); rp = NC.const_rprof(sb, base_rep["rdeg"], base_rep.get("basis"))
    pos, Fr = quant_pose(base_rep)
    junc = junc_decode(par, links_needed(par, junc_of(base_rep))) if real else junc_decode(par, np.zeros((0, 2), np.int64))
    return dict(curve=curve, rprof=rp, deg=3, rdeg=int(base_rep["rdeg"]), basis=str(base_rep.get("basis")), root_pos=pos, root_frame=Fr,
                parent_idx=par, junc=junc, n_branch=n)


def bern(t, deg=3):
    """= shape_readout.bern(block, copy=True, avoid_import_torch=True)."""
    t = np.nan_to_num(t, nan=0.0)[:, None]; k = np.arange(deg + 1)[None, :]
    return (np.array([math.comb(deg, j) for j in range(deg + 1)])[None, :] * t ** k * (1 - t) ** (deg - k)).astype(np.float32)


def cap_basis(t, own, n_branch, deg_c=3):
    """= encode_shape.cap_basis(§82.36 identifiable cap, --deg-cap; copy)."""
    nanc = np.bincount(own[own >= 0], minlength=n_branch); db = np.minimum(deg_c, nanc - 1).astype(np.int64)
    Bm = np.zeros((len(own), deg_c + 1), np.float32)
    for d in range(deg_c + 1):
        sel = (own >= 0) & (db[np.maximum(own, 0)] == d)
        if sel.any():
            Bm[sel, :d + 1] = bern(t[sel], d)
    return Bm, db


def anchors(rr, K):
    """→ (C (N, 3) clip box mm, R = K·r, owner, t)."""
    from graph_rep import decode_graph_meta
    return decode_graph_meta(rr, alpha=1.0, K=K, synth_junc=True)


def expand_inputs(rr, C, R, own, t, sp, K):
    """Expand network (sb_model.Expand) requires a dict (numpy) with the same format as se_common.enc_inputs; observation tensor (ring / axial / ctr, used only by the encoding end Trunk) fill with 0."""
    import se_common as SC
    n = int(rr["n_branch"]); own = np.asarray(own, np.int64); jn = own < 0; jid = np.full(len(own), -1, np.int64); jid[jn] = np.arange(int(jn.sum()))
    Bm, db = cap_basis(np.asarray(t), own, n, 3); N = len(C)
    return dict(ring=np.zeros((N, SC.N_RHO, SC.N_TH), np.float16), axial=np.zeros((N, 2, SC.N_RHO), np.float16), ctr=np.zeros(N, np.float16),
                nn=SC.knn(C), F=anchor_features_canon(C, R).astype(np.float32), C=np.asarray(C, np.float32), R=np.asarray(R, np.float32),
                owner=own.astype(np.int32), jid=jid.astype(np.int32), B=Bm, deg_b=db.astype(np.int8), t=np.nan_to_num(np.asarray(t, np.float32), nan=0.0),
                vox=np.float32(np.mean(sp)), sp=np.asarray(sp, np.float32), n_branch=np.int32(n), n_junc=np.int32(int(jn.sum())))


def grid_of(uid):
    d = np.load(BANK / f"{uid}.npz")
    return tuple(int(x) for x in d["crop_shape"]), d["spacing"].astype(np.float64)


def grid_box(C, R, sp):
    """support bounding box expanded by GRID_MARGIN voxels → (lo (3,) voxel index, shape). Same as g1_sample.grid_info."""
    lo_mm, hi_mm = (C - R[:, None]).min(0), (C + R[:, None]).max(0)
    lo = np.floor(lo_mm / sp).astype(np.int64) - GRID_MARGIN; hi = np.ceil(hi_mm / sp).astype(np.int64) + 1 + GRID_MARGIN
    return lo, tuple(int(x) for x in (hi - lo))


def to_crop(P, lo, shape):
    """Mask of native grid (origin = lo voxel) → mask of cropping coordinate frame (discard outside)."""
    g = np.argwhere(P) + np.asarray(lo); g = g[np.all((g >= 0) & (g < np.asarray(shape)), axis=1)]
    out = np.zeros(shape, bool); out[tuple(g.T)] = True
    return out


def dice_vs_bank(P, lo, uid):
    """Dice score of original mask in bank (cropped box coordinates; self-grid parts outside cropped box counted in denominator). Only an in-process diagnostic metric; formal reconstruction metrics via eval_masks.py --no-inner-kc."""
    L = load_mask(np.load(BANK / f"{uid}.npz")); Pc = to_crop(P, lo, L.shape)
    return 2.0 * int((Pc & L).sum()) / max(1, int(P.sum()) + int(L.sum()))


# ------------------------------------------------------------------------------------------------
# 4. Geometric quantities of surface rationality
# ------------------------------------------------------------------------------------------------
SURF_T = (0.15, 0.85)                                                                 # Use only the anchor points within the branch segment (excluding fork locations)
SURF_SIGMA = 1.0                                                                     # Gaussian smoothing (volumetric) before table extraction: remove voxel staircases
SURF_MAX_EDGES = 20000                                                               # Upper limit of grid edges drawn per case


def surface_feats(P, sp, lo, C, R, own, t, sb, K, seed):
    """a mask (self-grid, origin = lo voxel, spacing sp) + its decoding anchor → element-wise surface plausibility (independent of original case):
      rho : at each anchor point (t ∈ SURF_T) within a branch, the measured tube radius divided by the branch's s_b. Measured radius = trilinear interpolation of EDT (mm) within the mask at the anchor point
              (Distance from EDT to center of nearest background voxel is approximately half a voxel less than the true radius; same method and same deviation for real and generated; anchor value is 0 if anchor lies outside mask.
      cv : coefficient of variation of radius (std/mean) for each branch (inner segment anchor points ≥ 3) along the centerline (lumen diameter fluctuation).
      hole: proportion of radius measured as 0 at proximal anchor (lumen discontinuity/absence), one value per case.
      rough: surface normal variation (dimensionless). mask → Gaussian smoothing (σ = SURF_SIGMA voxels) → marching cubes (0.5 isosurface, mm) → each grid edge
              ρ_e = ∠(n_i, n_j) / |v_i − v_j| × r_loc, r_loc = R / K of the anchor point closest to the edge midpoint. Ideal cylinder: circumferential edge ρ = 1, axial edge 0;
              Surface undulations and steps increase ρ. Each case has at most SURF_MAX_EDGES edges (randomly sampled by seed).
    → dict (each float32 array + hole, n_anchor_inner, n_edge)."""
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    sp = np.asarray(sp, np.float64); C = np.asarray(C, np.float64); R = np.asarray(R, np.float64); own = np.asarray(own); t = np.asarray(t)
    edt = ndi.distance_transform_edt(P, sampling=sp).astype(np.float32)
    Cg = C - np.asarray(lo) * sp                                                     # own mesh in mm
    sel = (own >= 0) & np.isfinite(t) & (t >= SURF_T[0]) & (t <= SURF_T[1])
    rm = ndi.map_coordinates(edt, (Cg[sel] / sp).T, order=1, mode="constant", cval=0.0) if sel.any() else np.zeros(0, np.float32)
    ob = own[sel]; rho = rm / np.asarray(sb, np.float64)[ob]
    cv = []
    for b in np.unique(ob):
        v = rm[ob == b]
        if len(v) >= 3 and v.mean() > 0:
            cv.append(v.std() / v.mean())
    out = dict(rho=rho.astype(np.float32), cv=np.asarray(cv, np.float32), hole=float(np.mean(rm <= 0)) if len(rm) else float("nan"), n_anchor_inner=int(sel.sum()))
    rough = np.zeros(0, np.float32)
    if P.any():
        from skimage.measure import marching_cubes
        f = ndi.gaussian_filter(np.pad(P, 2).astype(np.float32), SURF_SIGMA)
        try:
            V, Fc, Nv, _ = marching_cubes(f, 0.5, spacing=tuple(sp))
        except (ValueError, RuntimeError):
            V = np.zeros((0, 3))
        if len(V):
            V = V - 2 * sp                                                           # remove pad
            E = np.unique(np.sort(np.concatenate([Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]]), 1), axis=0)
            rng = np.random.default_rng(seed)
            if len(E) > SURF_MAX_EDGES:
                E = E[np.sort(rng.choice(len(E), SURF_MAX_EDGES, replace=False))]
            nrm = Nv / np.maximum(np.linalg.norm(Nv, axis=1, keepdims=True), 1e-12)
            ang = np.arccos(np.clip((nrm[E[:, 0]] * nrm[E[:, 1]]).sum(1), -1, 1)); ln = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
            _, j = cKDTree(Cg).query(0.5 * (V[E[:, 0]] + V[E[:, 1]])); rl = R[j] / K
            ok = ln > 1e-9; rough = (ang[ok] / ln[ok] * rl[ok]).astype(np.float32)
    out["rough"] = rough; out["n_edge"] = int(len(rough))
    return out


def w1_pooled(samples_a, samples_b):
    """Two groups of case sample arrays → one-dimensional Wasserstein distance between merged distributions; equal total weight per case (intra-case equally distributed)."""
    from scipy.stats import wasserstein_distance
    def pool(S):
        S = [np.asarray(s, np.float64) for s in S if len(s)]
        if not S:
            return None, None
        return np.concatenate(S), np.concatenate([np.full(len(s), 1.0 / len(s)) for s in S])
    a, wa = pool(samples_a); b, wb = pool(samples_b)
    return None if a is None or b is None else float(wasserstein_distance(a, b, wa, wb))


def jload(p):
    return json.loads(Path(p).read_text())
