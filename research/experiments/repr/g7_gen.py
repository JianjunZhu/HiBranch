#!/usr/bin/env python3
"""G7 (EXPERIMENT_LOG §82.42.90 Diagnosis → §82.42.91 Pre-registration): Only modify two corrections at the sampling end, enclosed outside the frozen g5_guide.GuideAdapt (no modification to any frozen files);
knobs default equivalent to frozen version of g5_guide. Usage: g5_sample.py / g7_ladder.py ... --gen g7_gen --ckpt <D's best.pt> --knobs '{...}'.

knobs (additional keys; other eta / guide_w / steps / geo_exact passed unchanged to g5_guide):
  guide = "frozen" (default, = g5_guide penalty)| "geo" (G1: geographic protocol exclusive penalty term, see penalty_geo)
  g_m (default 1.0), g_kappa (default 4.0), g_npts (default 12): geometric penalty parameters
  geo_anat = [anatomy...] (apply geo penalty only to these anatomies; others use frozen penalty; default = all anatomies)
  calib = <json path> (G2: sample-wise affine calibration per dimension; default: no calibration)

G1 penalty_geo (per tree): P = Σ_{point pairs (p ∈ i, q ∈ j), i ≠ j, g(p, q) > κ·(r_i + r_j)} relu(m·(r_i + r_j) − d(p, q))²
  Point: three Bézier points at equal intervals t ∈ [0, 1] on each branch, g_npts points in total (full length, including endpoints; frozen version takes only 8 points at t ∈ [0.15, 0.85]); r = s_b; m = 1 (tube wall collision; frozen version m = 0.5);
  g(p, q) = geodesic distance along tree centerline (not differentiated): D_p = arc length from root to p along tree, E_l = arc length from far end of nearest common ancestor l,
  g = D_p + D_q − 2·min(D_p, D_q, E_l) (degenerates to |D_q − D_p|); different roots (no common ancestor) g = ∞.
  Arc length is approximated by the polyline length at the sampling point of the branch. Forks' natural adjacency (g small) is excluded by κ, and is no longer excluded based on tree distance (diagnostic §82.42.90: lung interpenetration 100% has tree distance ≥ 3,
  But 76% of contact points occur at branch ends, mostly with 0.5 ≤ d / (r_i + r_j) < 1 on tube walls (penalty terms are not visible). Gradients are backpropagated via d and r; guidance step is identical to frozen step
   (x̂₀ ← x̂₀ − w·∇P / ‖∇P‖·σ_t).

G2 Calibration: x (normalized token, G4 generation order) → geometry 13D y = x·std + mean (= [asinh(z) 12D, log s_b]) → by (anatomy, bin, dimension)
  y' = μ_real + (y − μ_gen)·σ_real / σ_gen → back to standardization; surface code u remains unchanged; non-root branch z remains zero in dimensions 9–11 (outside mask).
  Bucket: root_branch = "root"; non-root: rd = depth / maxdepth (depth: root = 0); min(int(rd·5), 4). Parameters json estimated by g7_calib.py (Train, excluding sel_ref and B0).
Interpreter nnunet_v4. Read-only Train (Val / Test handled by g5_sample).
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import torch                                                                         # noqa: E402
import g5_guide as G5G                                                               # noqa: E402
import g4_common as G4                                                               # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NBUCK = 5
GEO = dict(m=1.0, kappa=4.0, npts=12)


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------
# G1: Geodesic protocol exclusive penalty term
# ------------------------------------------------------------------------------------------------
def _anc_table(gp, T, K):
    """gp(T, k) generates parent pointer in generation order (super-root 0 points to itself) → (T, K) k-th ancestor (k = 0 is self)."""
    A = [torch.arange(T, device=gp.device)]
    for _ in range(K - 1):
        A.append(gp[A[-1]])
    return torch.stack(A, 1)


def penalty_geo(dec, b, x0, mfac=None, npts=None):
    """Interface same as g5_guide.penalty: x0 (B, T, D) normalized → (P (B,), differentiable, n_pairs)."""
    import g5_torch as GT
    m_, kap, npt = GEO["m"], GEO["kappa"], int(GEO["npts"])
    g = dec(x0, b, mode="jump"); X = GT.inner_points(g["Pl"], npt, (0.0, 1.0)); sb = g["sb"]; br = g["br"]; gp_all = b["gpar"]
    # Direction: let each branch point go from proximal (P3) to distal (P0)
    if torch.linalg.vector_norm(X[..., 0, :] - g["Pl"][..., 3, :], dim=-1).sum() > torch.linalg.vector_norm(X[..., -1, :] - g["Pl"][..., 3, :], dim=-1).sum():
        X = X.flip(-2)
    B = x0.shape[0]; out = []; npair = []
    depth_all = GT.gen_depth(gp_all, br)
    for i in range(B):
        n = int(br[i].sum())
        if n < 2:
            out.append(x0.new_zeros(())); npair.append(0); continue
        T = n + 1; dev = x0.device
        Xi = X[i, 1:T].reshape(-1, 3); ri = sb[i, 1:T].repeat_interleave(npt); bi = torch.arange(n, device=dev).repeat_interleave(npt)
        with torch.no_grad():
            gp = gp_all[i, :T]; dep = depth_all[i, :T]
            Xd = X[i, :T].detach(); seg = torch.linalg.vector_norm(Xd[:, 1:] - Xd[:, :-1], dim=-1)          # (T, npt − 1)
            s_loc = torch.cat([torch.zeros(T, 1, dtype=seg.dtype, device=dev), seg.cumsum(1)], 1)             # (T, npt) branch arc length (proximal start)
            A = s_loc[:, -1].clone(); A[0] = 0.0
            K = int(dep.max()) + 1; AT = _anc_table(gp, T, K)                                               # (T, K)
            E = torch.where(AT > 0, A[AT], torch.zeros_like(A[AT])).sum(1)                                   # E = sum of arc lengths from self and ancestors (excluding the outgroup) = distal tree position along the tree
            cum = E - A
            Dpt = (cum[1:, None] + s_loc[1:]).reshape(-1)                                                   # The position along the tree for each point
            Xf = Xi.detach(); rd = ri.detach(); N = len(Xf); col = torch.arange(N, device=dev); ps, qs = [], []
            for s0 in range(0, N, 1024):
                e0 = min(N, s0 + 1024)
                Dm = GT._pdist(Xf[s0:e0], Xf)
                c = (Dm < m_ * (rd[s0:e0, None] + rd[None, :])) & (bi[s0:e0, None] != bi[None, :]) & (col[None, :] > col[s0:e0, None])
                pp, qq = torch.nonzero(c, as_tuple=True); ps.append(pp + s0); qs.append(qq); del Dm, c
            p = torch.cat(ps); q = torch.cat(qs)
            if len(p):
                ba, bb_ = bi[p] + 1, bi[q] + 1                                                              # Generation position
                da, db = dep[ba], dep[bb_]
                up_a = torch.clamp(da - db, min=0); up_b = torch.clamp(db - da, min=0)
                a2 = AT[ba, up_a]; b2 = AT[bb_, up_b]                                                       # mentioned at the same depth
                Aa = AT[a2]; Ab = AT[b2]                                                                    # (P, K)
                eq = (Aa == Ab) & (Aa > 0)
                has = eq.any(1); first = torch.argmax(eq.int(), 1); lca = Aa.gather(1, first[:, None])[:, 0]
                El = torch.where(has, E[lca], torch.zeros_like(E[lca]))
                Dp, Dq = Dpt[p], Dpt[q]
                gdist = Dp + Dq - 2 * torch.minimum(torch.minimum(Dp, Dq), El)
                gdist = torch.where(has, gdist, torch.full_like(gdist, float("inf")))
                keep = gdist > kap * (rd[p] + rd[q]); p, q = p[keep], q[keep]
        if len(p) == 0:
            out.append(Xi.sum() * 0.0); npair.append(0); continue
        d = torch.linalg.vector_norm(Xi[p] - Xi[q], dim=-1); h = torch.relu(m_ * (ri[p] + ri[q]) - d)
        out.append((h ** 2).sum()); npair.append(int(len(p)))
    return torch.stack(out), np.asarray(npair)


# ------------------------------------------------------------------------------------------------
# G2: Affine calibration per dimension
# ------------------------------------------------------------------------------------------------
def buckets_stream(par):
    """bitstream index par → each branch bucket name ("root" or "d0".."d4")."""
    par = np.asarray(par, np.int64); n = len(par); dep = np.zeros(n, np.int64)
    for i in range(n):
        dep[i] = dep[par[i]] + 1 if par[i] >= 0 else 0
    md = max(int(dep.max()), 1); bk = np.minimum((dep / md * NBUCK).astype(int), NBUCK - 1)
    return np.where(par < 0, "root", np.char.add("d", bk.astype(str)))


def apply_calib(x, it, codec, cal):
    """x (n + 1, D) normalized (generated in order) → calibrated x."""
    x = np.array(x, np.float64, copy=True); ZD = G4.ZD; mean = np.asarray(codec.mean, np.float64)[:ZD + 1]; std = np.asarray(codec.std, np.float64)[:ZD + 1]
    bk = buckets_stream(it["par"]); order = np.asarray(it["order"], np.int64)                     # Generate row k + 1 ↔ bitstream branch order[k]
    rows = np.arange(1, len(order) + 1); bks = bk[order]; C = cal["params"][it["an"]]
    for name in np.unique(bks):
        if name not in C:
            continue
        r = rows[bks == name]; pr = C[name]; mu_r, sd_r, mu_g, sd_g = (np.asarray(pr[k], np.float64) for k in ("mu_real", "sd_real", "mu_gen", "sd_gen"))
        dims = np.arange(ZD + 1) if name == "root" else np.r_[np.arange(9), ZD]
        y = x[np.ix_(r, dims)] * std[dims] + mean[dims]
        ratio = np.where(sd_g[dims] > 1e-9, sd_r[dims] / np.maximum(sd_g[dims], 1e-9), 1.0)
        y = mu_r[dims] + (y - mu_g[dims]) * ratio
        x[np.ix_(r, dims)] = (y - mean[dims]) / std[dims]
    return x


class G7Adapt:
    uses_pose = True

    def __init__(self, ckpt, dev):
        self.base = G5G.GuideAdapt(ckpt, dev); self.codec = self.base.codec; self.kind = self.base.kind + "_g7"; self.steps = 50
        self.last = {}; self._cal = {}

    def info(self):
        inf = dict(self.base.info()); inf.update(kind=self.kind, g7=dict(module="experiments/repr/g7_gen.py", sha256=_sha(__file__), last=self.last))
        return inf

    def _calib(self, path):
        if path not in self._cal:
            self._cal[path] = json.loads((ROOT / path).read_text())
        return self._cal[path]

    def sample(self, items, seed=None, knobs=None):
        k = dict(knobs or {}); mode = k.pop("guide", "frozen"); cal = k.pop("calib", None); ga = k.pop("geo_anat", None)
        if mode == "geo" and ga is not None:                                         # Apply geo penalty only to specified anatomy; all other anatomy = freeze penalty (must be same anatomy within batch)
            ans = {it["an"] for it in items}; assert len(ans) == 1, f"geo_anat requires intra-batch same anatomy: {ans}"
            mode = "geo" if ans.pop() in ga else "frozen"
        geo = dict(m=float(k.pop("g_m", 1.0)), kappa=float(k.pop("g_kappa", 4.0)), npts=int(k.pop("g_npts", 12)))
        self.last = dict(guide=mode, calib=cal, geo=geo if mode == "geo" else None, calib_sha256=_sha(ROOT / cal) if cal else None)
        orig = G5G.penalty
        if mode == "geo":
            GEO.update(geo); G5G.penalty = penalty_geo
        else:
            assert mode == "frozen", mode
        try:
            out = self.base.sample(items, seed, k); self.steps = self.base.steps
        finally:
            G5G.penalty = orig
        if cal:
            C = self._calib(cal); out = [apply_calib(x, it, self.codec, C) for x, it in zip(out, items)]
        return out

    def bits(self, items, toks):
        return None


def load_generator(ckpt, dev, **kw):
    return G7Adapt(ckpt, dev)
