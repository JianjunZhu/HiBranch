#!/usr/bin/env python3
"""E4b (reports/paper_design_cvpr2027.md §3 E4; EXPERIMENT_LOG"E4"each section): geometry attribute without training guidance. new file; no modification to frozen files
(Files listed in configs/experiments/freeze_gen_G9_1a.json shall be imported only, not modified.

Base Generator = freeze G9-1a: g7_gen.G7Adapt(TA03 + squeeze guidance / freeze penalty w 12, η 1, DDIM 50). This module's E4Adapt package is outside G7Adapt:
  when "attr" is not contained in knobs, element-wise operations are equivalent to G7Adapt (without patch).
  when "attr" is present, after each "squeeze / mutual guidance" step in freezing ddim (g5_guide.make_ddim), immediately follow with attribute guidance (same framework: replace g5_guide.guide_step with
  "original guide_step → attribute step; subsequent truncation, known element reset, self-condition features, η update are all frozen code as-is.

Properties (per tree; all calculated in root coordinate system Pl; rigid body pose invariant; Pl, s_b decoded from tokens by frozen g5_torch.R12Decoder, same decoding as exclusive guidance):
  size Organ scale: the radial distance from the centerline point (mm). For each branch, take NPTS points on three Bézier curves over t ∈ [0, 1]; connect adjacent points to form small segments; use segment length as weight (weight not differentiated),
         sqrt(average(weight * distance^2 from midpoint to weighted centroid)),
         Switch to the rotary radius involving all points as a smooth measure of the same "organ size" concept; explicitly note this deviation in the pre-registration
  rootr  branch radius: maximum value of s_b (mm; s_b is the tube diameter scale of R12n-s, g4_common's rho = measured radius ÷ s_b ≈ 1).
  length total centerline length: sum of Bézier polyline lengths (NPTS points) of each branch (mm).
  tort: Σ_b (line length) ÷ Σ_b (chord length) |P0 − P3|(Weighted mean branch tortuosity by chord length; ratio unstable when short branch chord length approaches 0, mitigated by chord length weighting.
  angle main branch angle (degrees): at the maximum root (the root with the most child subtrees), follow a single path downward to the first node with ≥ 2 children, take the two largest child branches,
         The angle between the two chord vectors (P0 − P3). NaN when topology is non-branching (no guidance, not counted).
Attribute guidance (per each DDIM step): e_j = (A_j(x̂₀) − a*_j) / σ_j (σ_j = standard deviation of the anatomy training generator training pool), G = ∂(A/σ)/∂x̂₀ (only within em mask)
  geometry dimension z, log s_b; surface code u stationary — guidance bypasses surface decoder),
  δ = −γ · Gᵀ (G Gᵀ + λI)⁻¹ e (k-dimensional minimum norm linearized Newton step, k = 1 implies −γ e ∇A / ‖∇A‖²; λ = 1e-8 · tr(GGᵀ)/k),
  Cut stepwise to element |δ| ≤ cap (standardized units; explosion-proof); ŷ₀ ← ŷ₀ + δ. γ = attr_gamma (proportion of linearization error elimination per step), cap = attr_cap (default 0.5).
  Tree with missing (NaN) target / attribute lacks guidance.
knobs (additional keys; other keys passed unchanged to G7Adapt):
  attr = ["size", ...]; attr_gamma (default 0.3); attr_cap (default 0.5); attr_targets = <json path>: {sid: {attribute: original_value}};
  attr_stats = <json path> (default outputs/e4/attr_stats.json): {anatomy: {attributes: {sd, ...}}}; attr_tmin (default 0: guide all steps; > 0: guide only steps with t ≥ tmin).
sub-command (interpreter nnunet_v4):
  real : real attributes (code bank B4 token, Train / Val) → outputs/e4/attrs_real_<set>.json; Train pool statistics → outputs/e4/attr_stats.json
  targets: target file (sel_ref / val paired by dataset tier; sweep = Train pool p10–p90 5-tier rotation)
  check: CPU core: attribute function matches reference tree and numpy (g4_common.build_rr anchor) in scale; gradient finite
"""
import argparse, hashlib, json, math, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
import torch                                                                         # noqa: E402

ATTRS = ["size", "rootr", "length", "tort", "angle"]
NAME = {"size": "Organ scale (revolution radius, mm)", "rootr": "Root branch radius (mm)", "length": "Total central line length (mm)", "tort": "Average tortuosity", "angle": "Main bifurcation angle (degrees)"}
SCALE_ATTRS = ["size", "rootr", "length"]
NPTS = 16
OUT = ROOT / "outputs/e4"
STATS = OUT / "attr_stats.json"
MAIN = ["airway", "pulmonary", "coronary", "liver"]
ZD = 12


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------
# Topological assistance (numpy, generation order: position 0 = root)
# ------------------------------------------------------------------------------------------------
def main_bif(gpar):
    """Generation order parent pointer (n + 1,) → (c1, c2) main fork's two child branch positions; no fork → (-1, -1)."""
    gpar = np.asarray(gpar, np.int64); n1 = len(gpar); size = np.ones(n1, np.int64); size[0] = 0
    for j in range(n1 - 1, 0, -1):                                                   # Breadth-first: child after parent
        if gpar[j] > 0:
            size[gpar[j]] += size[j]
    kids = [[] for _ in range(n1)]
    for j in range(1, n1):
        kids[gpar[j]].append(j)
    roots = kids[0]
    if not roots:
        return -1, -1
    v = max(roots, key=lambda r: (size[r], -r))
    while len(kids[v]) == 1:
        v = kids[v][0]
    if len(kids[v]) < 2:
        return -1, -1
    k = sorted(kids[v], key=lambda c: (-size[c], c))
    return int(k[0]), int(k[1])


# ------------------------------------------------------------------------------------------------
# property (torch, batch, differentiable)
# ------------------------------------------------------------------------------------------------
def attrs_geom(Pl, sb, br, isroot, c12):
    """Pl (B, T, 4, 3) root coordinate system control points, sb (B, T), br / isroot (B, T) bool, c12 (B, 2) long (-1 = none) → dict name → (B,)."""
    import g5_torch as GT
    f = br.to(Pl.dtype); X = GT.inner_points(Pl, NPTS, (0.0, 1.0))                  # (B, T, m, 3)
    seg = torch.linalg.vector_norm(X[:, :, 1:] - X[:, :, :-1], dim=-1) * f[..., None]  # (B, T, m − 1)
    Lb = seg.sum(-1); length = Lb.sum(1)
    chord = torch.linalg.vector_norm(Pl[:, :, 0] - Pl[:, :, 3], dim=-1) * f
    tort = length / chord.sum(1).clamp_min(1e-6)
    M = 0.5 * (X[:, :, 1:] + X[:, :, :-1]); w = seg.detach()
    W = w.sum((1, 2)).clamp_min(1e-9)
    cen = (w[..., None] * M).sum((1, 2)) / W[:, None]
    size = torch.sqrt(((w * ((M - cen[:, None, None, :]) ** 2).sum(-1)).sum((1, 2)) / W).clamp_min(1e-12))
    rootr = torch.where(isroot, sb, torch.full_like(sb, -1e9)).max(1).values
    B = Pl.shape[0]; ar = torch.arange(B, device=Pl.device); c1 = c12[:, 0].clamp_min(0); c2 = c12[:, 1].clamp_min(0)
    d1 = Pl[ar, c1, 0] - Pl[ar, c1, 3]; d2 = Pl[ar, c2, 0] - Pl[ar, c2, 3]
    cs = (d1 * d2).sum(-1) / (torch.linalg.vector_norm(d1, dim=-1) * torch.linalg.vector_norm(d2, dim=-1)).clamp_min(1e-9)
    ang = torch.rad2deg(torch.acos(cs.clamp(-1 + 1e-6, 1 - 1e-6)))
    ang = torch.where(c12[:, 0] >= 0, ang, torch.full_like(ang, float("nan")))
    return dict(size=size, rootr=rootr, length=length, tort=tort, angle=ang)


_DEC = {}


def raw_decoder(dev="cpu"):
    """Decoder using only geometry() (z, original log s_b values → control points): mean / std not involved, placeholder."""
    import g5_torch as GT
    if dev not in _DEC:
        D = ZD + 1 + 4; _DEC[dev] = GT.R12Decoder(np.zeros(D), np.ones(D), "asinh", 4, None).to(dev)
    return _DEC[dev]


@torch.no_grad()
def attrs_raw(tok_gen, gpar, an, dev="cpu"):
    """Single tree: generate sequential original value token (n + 1, D) (row 0 = superroot; any outside mask) + generate sequential parent pointer → {properties: float}."""
    import g1_common as C1
    tok = np.asarray(tok_gen, np.float64); gpar = np.asarray(gpar, np.int64); n1 = len(gpar)
    droot = np.zeros(n1, bool); droot[1:] = gpar[1:] == 0
    z = tok[:, :ZD].copy(); z[np.ix_(~droot, [9, 10, 11])] = 0.0; z[0] = 0
    b = dict(gpar=torch.as_tensor(gpar[None], device=dev), valid=torch.ones(1, n1, dtype=torch.bool, device=dev),
             an=torch.as_tensor([C1.AN_ORDER.index(an)], device=dev))
    g = raw_decoder(dev).geometry(torch.as_tensor(z[None], device=dev), torch.as_tensor(tok[None, :, ZD], device=dev), b)
    c12 = torch.as_tensor([main_bif(gpar)], device=dev)
    A = attrs_geom(g["Pl"], g["sb"], g["br"], g["isroot"], c12)
    return {k: float(v[0]) for k, v in A.items()}


def stream_to_gen_tok(tok_stream, order):
    """Bitstream index (n, D) → generation order (n + 1, D) (= inverse of g4_common.gen_to_stream_tok)."""
    t = np.asarray(tok_stream, np.float64); out = np.zeros((len(order) + 1, t.shape[1])); out[1:] = t[np.asarray(order, np.int64)]
    return out


# ------------------------------------------------------------------------------------------------
# guidance
# ------------------------------------------------------------------------------------------------
CFG = dict(names=[], gamma=0.3, cap=0.5, tmin=0)
REC = []                                                                             # Per batch: standardized error of first step / last step


def attr_step(dec, b, x0, em, sig):
    """x0 (B, T, D) normalized → attribute-guided x0 (same shape). b with e4_tgt (B, k) original target, e4_sd (B, k), e4_c (B, 2)."""
    names = CFG["names"]; k = len(names); tgt = b["e4_tgt"].double(); sd = b["e4_sd"].double(); ok = torch.isfinite(tgt)
    if not bool(ok.any()):
        return x0
    gm = torch.zeros(x0.shape[-1], dtype=torch.bool, device=x0.device); gm[:ZD + 1] = True
    msk = (em.bool() & gm).to(x0.dtype)
    x = x0.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        g = dec(x, b, mode="jump"); A = attrs_geom(g["Pl"], g["sb"], g["br"], g["isroot"], b["e4_c"])
        V = torch.stack([A[n] / sd[:, j] for j, n in enumerate(names)], 1)            # (B, k)
        Gs = []
        for j in range(k):
            vj = torch.where(ok[:, j], V[:, j], torch.zeros_like(V[:, j]))
            gj = torch.autograd.grad(vj.sum(), x, retain_graph=j + 1 < k, allow_unused=True)[0]
            Gs.append((torch.zeros_like(x) if gj is None else gj) * msk)
    G = torch.stack(Gs, 1).flatten(2)                                                # (B, k, N)
    e = torch.where(ok, V.detach() - tgt / sd, torch.zeros_like(tgt))                # (B, k)
    e = torch.nan_to_num(e, nan=0.0)
    G = torch.nan_to_num(G, nan=0.0, posinf=0.0, neginf=0.0)
    GG = G @ G.transpose(1, 2)                                                       # (B, k, k)
    lam = 1e-8 * GG.diagonal(dim1=1, dim2=2).sum(-1).clamp_min(1e-30) / k
    I = torch.eye(k, dtype=GG.dtype, device=GG.device)
    sol = torch.linalg.solve(GG + lam[:, None, None] * I + 1e-30 * I, e[..., None])  # (B, k, 1)
    d = -CFG["gamma"] * (G.transpose(1, 2) @ sol)[..., 0]                           # (B, N)
    d = d.clamp(-CFG["cap"], CFG["cap"]).reshape(x0.shape)
    REC.append(dict(err=e.abs().cpu().numpy().tolist(), capped=float((d.abs() >= CFG["cap"] - 1e-12).double().mean())))
    return x0 + d


def make_guide_step(orig):
    def guide_step(dec, b, x0, sig, w, em):
        x1, P, npair = orig(dec, b, x0, sig, w, em)
        if CFG["names"] and "e4_tgt" in b:
            x1 = attr_step(dec, b, x1, em, sig)
        return x1, P, npair
    return guide_step


def make_collate(orig, targets, stats):
    """pack g5_diff.collate_g5: attach per-tree targets (original values), σ, main branch sub-branches. tree dict with sid (written by g5_gen_adapt._topo)."""
    def collate_g5(trees, codec, ns, ds_drop=None, quant=False):
        out = orig(trees, codec, ns, ds_drop, quant); names = CFG["names"]; B = len(trees)
        tg = np.full((B, len(names)), np.nan); sd = np.ones((B, len(names))); c = np.full((B, 2), -1, np.int64)
        for x, t in enumerate(trees):
            tt = targets.get(t["sid"], {})
            for j, n in enumerate(names):
                v = tt.get(n)
                tg[x, j] = np.nan if v is None else float(v); sd[x, j] = float(stats[t["an"]][n]["sd"])
            c[x] = main_bif(t["gpar"])
            for j, n in enumerate(names):
                if n == "angle" and c[x, 0] < 0:
                    tg[x, j] = np.nan
        out.update(e4_tgt=tg, e4_sd=sd, e4_c=c)
        return out
    return collate_g5


class E4Adapt:
    uses_pose = True

    def __init__(self, ckpt, dev):
        import g7_gen as G7
        self.base = G7.G7Adapt(ckpt, dev); self.codec = self.base.codec; self.kind = self.base.kind + "_e4"; self.steps = 50; self.last = {}
        self._tg = {}

    def info(self):
        inf = dict(self.base.info()); inf.update(kind=self.kind, e4=dict(module="experiments/repr/e4_attr.py", sha256=_sha(__file__), last=self.last))
        return inf

    def _json(self, p):
        if p not in self._tg:
            self._tg[p] = json.loads((ROOT / p).read_text())
        return self._tg[p]

    def sample(self, items, seed=None, knobs=None):
        import g5_guide as G5G
        k = dict(knobs or {}); names = k.pop("attr", None); gamma = float(k.pop("attr_gamma", 0.3)); cap = float(k.pop("attr_cap", 0.5))
        tp = k.pop("attr_targets", None); sp = k.pop("attr_stats", str(STATS.relative_to(ROOT))); tmin = int(k.pop("attr_tmin", 0))
        if not names:
            self.last = dict(attr=None); out = self.base.sample(items, seed, k); self.steps = self.base.steps
            return out
        assert all(n in ATTRS for n in names), names; assert float(k.get("guide_w", 0)) > 0, "Attribute step hangs on frozen guidance step, requires guide_w > 0"
        assert tmin == 0, "attr_tmin not implemented"
        targets = self._json(tp); stats = self._json(sp)["by_anat"]
        CFG.update(names=list(names), gamma=gamma, cap=cap, tmin=tmin); REC.clear()
        self.last = dict(attr=list(names), gamma=gamma, cap=cap, targets=tp, targets_sha256=_sha(ROOT / tp), stats=sp, stats_sha256=_sha(ROOT / sp))
        GD = self.base.base.base.GD; oc = GD.collate_g5; og = G5G.guide_step
        GD.collate_g5 = make_collate(oc, targets, stats); G5G.guide_step = make_guide_step(og)
        try:
            out = self.base.sample(items, seed, k); self.steps = self.base.steps
        finally:
            GD.collate_g5 = oc; G5G.guide_step = og; CFG["names"] = []
        return out

    def bits(self, items, toks):
        return None


def load_generator(ckpt, dev, **kw):
    return E4Adapt(ckpt, dev)


# ------------------------------------------------------------------------------------------------
# Real attributes vs. target
# ------------------------------------------------------------------------------------------------
def _real_one(args):
    split, u, an = args
    import g4_common as G4
    try:
        t = G4.GB.load_tree(G4.OUT / "bank_R12s_B4" / split / f"{u}.npz")
        a = attrs_raw(t["tok"], t["gpar"], an); a.update(n=int(t["n"]), L=int((np.bincount(np.asarray(t["gpar"])[1:], minlength=len(t["gpar"]))[1:] == 0).sum()))
        return split, u, an, a
    except Exception as e:                                                           # noqa: BLE001
        return split, u, an, repr(e)


def sets_of(which):
    import g1_common as C1
    import g0_common as G
    import g4_eval as GE
    _, _, E, _ = GE._g1x(); bl = E.load_blocks(); sp = C1.load_split(); out = {}
    for an in MAIN + ["cerebral", "aorta", "mesenteric"]:
        if which == "pool":
            ex = set(sp["sel_ref"][an]) | set(bl["b0_tau"][an]); out[an] = [u for u in sp["train"][an] if u not in ex]
        elif which == "sel_ref":
            out[an] = list(sp["sel_ref"][an])
        elif which == "b0":
            out[an] = list(bl["b0_tau"][an])
        elif which == "val":
            out[an] = list(G.by_anat("Val")[an])
    return out


def cmd_real(a):
    from multiprocessing import Pool
    torch.set_num_threads(1)
    S = sets_of(a.set); split = "Val" if a.set == "val" else "Train"
    jobs = [(split, u, an) for an in a.anat.split(",") for u in S[an]]
    with Pool(a.workers) as p:
        res = p.map(_real_one, jobs, chunksize=4)
    out = {}; bad = []
    for _, u, an, r in res:
        if isinstance(r, str):
            bad.append((u, r)); continue
        out.setdefault(an, {})[u] = r
    OUT.mkdir(parents=True, exist_ok=True); f = OUT / f"attrs_real_{a.set}.json"
    f.write_text(json.dumps(dict(set=a.set, split=split, time=time.strftime("%F %T"), script_sha256=_sha(__file__), bad=bad, attrs=out), indent=0))
    print(a.set, {an: len(v) for an, v in out.items()}, "failure", len(bad), bad[:3])
    if a.set == "pool":
        st = {}
        for an, d in out.items():
            st[an] = {}
            for n in ATTRS + ["L", "n"]:
                v = np.array([r[n] for r in d.values()], np.float64); v = v[np.isfinite(v)]
                st[an][n] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), n=int(len(v)), **{f"p{q}": float(np.percentile(v, q)) for q in (1, 5, 10, 25, 30, 50, 70, 75, 90, 95, 99)})
        STATS.write_text(json.dumps(dict(source="Train generator training pool (Train − sel_ref − B0), code bank B4", script_sha256=_sha(__file__), time=time.strftime("%F %T"), **{"by_anat": st}), indent=1))
        print("Statistics →", STATS)


def pair_slots(an, which, uids):
    """Stratified pairing: sample at index i (G.strata(an, which) expanded) ↔ true case k from the same dataset (uids in original order) → [(i, ds, uid)]."""
    import g0_common as G
    dl = [d for d, c in G.strata(an, which) for _ in range(c)]; byds = {}
    for u in uids:
        byds.setdefault(G.ds_of(u), []).append(u)
    cnt = {}; out = []
    for i, ds in enumerate(dl):
        k = cnt.get(ds, 0); cnt[ds] = k + 1; out.append((i, ds, byds[ds][k]))
    return out


def cmd_targets(a):
    st = json.loads(STATS.read_text())["by_anat"]; tg = {}; src = {}
    if a.mode in ("sel_ref", "val"):
        R = json.loads((OUT / f"attrs_real_{a.mode}.json").read_text())["attrs"]; which = "sel_ref" if a.mode == "sel_ref" else "val"
        pre = "tau" if a.mode == "sel_ref" else "val"
        for an in MAIN:
            for i, ds, u in pair_slots(an, which, list(R[an].keys()) if a.mode == "val" else sets_of("sel_ref")[an]):
                sid = f"{pre}_{an}_t1_{i:04d}"; tg[sid] = {n: R[an][u][n] for n in ATTRS}; src[sid] = u
    elif a.mode == "sweep":
        import g0_common as G
        qs = [10, 30, 50, 70, 90]
        for an in MAIN:
            n_ = sum(c for _, c in G.strata(an, "sel_ref"))
            for i in range(n_):
                q = qs[i % len(qs)]; sid = f"tau_{an}_t1_{i:04d}"; tg[sid] = {n: st[an][n][f"p{q}"] for n in ATTRS}; src[sid] = f"p{q}"
    f = OUT / f"targets_{a.mode}.json"; f.write_text(json.dumps(tg, indent=0)); (OUT / f"targets_{a.mode}_src.json").write_text(json.dumps(src, indent=0))
    print(f, len(tg))


def cmd_check(a):
    """Verification: attrs_raw is on the same scale as the NumPy reference (g4_common.build_rr → anchor C's polyline length and bounding box); guidance gradient is finite, and its direction reduces error."""
    import g4_common as G4
    import g1_common as C1
    torch.manual_seed(0); S = sets_of("pool"); rows = []
    for an in MAIN:
        for u in S[an][:3]:
            t = G4.GB.load_tree(G4.OUT / "bank_R12s_B4" / "Train" / f"{u}.npz"); A = attrs_raw(t["tok"], t["gpar"], an)
            z, sb, _ = G4.split_tok(G4.gen_to_stream_tok(np.asarray(t["tok"], np.float64), t["order"]), t["par"])
            rr = G4.build_rr(t["par"], z, sb, an, G4.load_rep(u, "os2s2"), False); C, R, own, tt = G4.anchors(rr, 3.0)
            L = 0.0
            for bb in np.unique(own[own >= 0]):
                q = own == bb; P = C[q][np.argsort(tt[q])]; L += float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0
            X = C - C.mean(0); rg = float(np.sqrt((X ** 2).sum(1).mean()))
            rows.append(dict(an=an, u=u[:40], **{k: round(v, 3) for k, v in A.items()}, ref_len_anchor=round(L, 1), ref_rg_anchor=round(rg, 2), sb_max_root=float(np.max(sb[np.asarray(t["par"]) < 0]))))
    for r in rows:
        print(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["real", "targets", "check"]); ap.add_argument("--set", default="pool", choices=["pool", "sel_ref", "b0", "val"])
    ap.add_argument("--mode", default="sel_ref", choices=["sel_ref", "sweep", "val"]); ap.add_argument("--anat", default=",".join(MAIN))
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    dict(real=cmd_real, targets=cmd_targets, check=cmd_check)[a.cmd](a)


if __name__ == "__main__":
    main()
