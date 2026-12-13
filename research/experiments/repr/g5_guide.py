#!/usr/bin/env python3
"""§82.42.78 B (= §82.42.76 Step 2): Sampling guidance exclusivity for frame D (no retraining). New file; no modification to g5_diff / g5_gen_adapt / g5_sample sampling logic.

Penalty (per tree): P = Σ_{branch pairs (i,j) with tree distance ≥ 3} Σ_{internal segment point pairs} relu(m·(r_i + r_j) − d)², m = 0.5;
  inner_points = 8 equally spaced points of cubic Bézier curves on each branch at t ∈ [0.15, 0.85] (g5_torch.inner_points, same as g5_torch.crowding);
  d = Euclidean distance between two points (mm, R12Decoder root coordinate system; distance is independent of rigid body pose); r = length of this branch s_b (mm);
  "tree_dist >= 3 = exclude same branch, parent-child, siblings (same non-root parent), grandparent (g5_torch._excluded(grand=True)); different-root branches are included, same as g5_eval_l2.crossing exclusion set;
  Each unordered pair is counted only once. d and r are decoded from ŵ₀ by g5_torch.R12Decoder (float64), gradients are backpropagated through z and log s_b.
guidance (DDIM at each step, truncation of ŵ₀ with known elements replacement before self-conditioned features and ε):
  x̂₀ ← x̂₀ − w · ∇P / (‖∇P‖ + ε) · σ_t, ‖·‖ is the 2-norm of all elements in the tree, σ_t = sc.sn[t], ε = 1e-12; then clip to ±clip, and reassign known elements.
  Trees unchanged when P = 0. No penalty term computed when w = 0; element-wise operation equivalent to g5_diff.ddim (batch check of element-wise equality).
  The knob is only w (knobs["guide_w"]). Samples after guidance no longer correspond to the model's likelihood; bits report only the upper bound of the unguided case.
interface: g5_sample.py ... --gen g5_guide --ckpt <D's best.pt> --knobs '{"eta": 0, "guide_w": 1}' (rest same as g5_gen_adapt's D).
  The penalty score per batch (first/last step P value divided by "number of overlapping point pairs") is appended to the JSONL file specified by environment variable G5_GUIDE_REC (no write if not set).
Rule for selecting w (fixed prior to reading, 2026-10-23 11:5x; §82.42.76 Step 2 "lung + liver crossover ratio most closely approximates 1, and geometry layer primary key is not worse than w = 0 by more than 5%"):
  Crossing ratio = g5_eval_l2 eval JSON entry for anatomy crossing's "generated mean / true mean" (same quantity in §82.42.75 reading table);
  Proximity = (|ln insertion ratio_lung| + |ln insertion ratio_liver|) / 2; candidate = L2 primary key ≤ 1.05 × L2 primary key (w = 0) with w; select the one with minimum proximity; in ties, select smaller w.
Interpreter nnunet_v4. Read-only Train (condT / full chain s = 100); Val only granted by g5_sample gate after FREEZE_G5_FINAL.
"""
import hashlib, json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import torch                                                                         # noqa: E402
import g5_gen_adapt as GA                                                            # noqa: E402

MFAC, NPTS, EPS = 0.5, 8, 1e-12


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def penalty(dec, b, x0, mfac=MFAC, npts=NPTS):
    """x0 (B, T, D) -> (P (B,) differentiable, n_pairs (B,) number_of_overlapping_pairs)."""
    import g5_torch as GT
    g = dec(x0, b, mode="jump"); X = GT.inner_points(g["Pl"], npts); sb = g["sb"]; br = g["br"]; gp = b["gpar"]
    B = x0.shape[0]; out = []; npair = []
    for i in range(B):
        n = int(br[i].sum())
        if n < 2:
            out.append(x0.new_zeros(())); npair.append(0); continue
        T = n + 1
        Xi = X[i, 1:T].reshape(-1, 3); ri = sb[i, 1:T].repeat_interleave(npts); bi = torch.arange(n, device=x0.device).repeat_interleave(npts)
        allowed = ~GT._excluded(gp[i:i + 1, :T], T, True)[0, 1:, 1:]                  # (branch level: n, n): tree distance ≥ 3
        with torch.no_grad():                                                       # Candidate point pairs: chunk by row (control GPU memory when tree > 10^4 points)
            Xd = Xi.detach(); rd = ri.detach(); N = len(Xd); col = torch.arange(N, device=x0.device); ps, qs = [], []
            for s0 in range(0, N, 1024):                                            # distance = squared sum of direct differences (GT._pdist: GPU broadcasting / CPU cdist direct algorithm, same value)
                e0 = min(N, s0 + 1024)
                Dm = GT._pdist(Xd[s0:e0], Xd)
                c = (Dm < mfac * (rd[s0:e0, None] + rd[None, :])) & allowed[bi[s0:e0]][:, bi] & (col[None, :] > col[s0:e0, None])
                pp, qq = torch.nonzero(c, as_tuple=True); ps.append(pp + s0); qs.append(qq); del Dm, c
            p = torch.cat(ps); q = torch.cat(qs)
        if len(p) == 0:
            out.append((Xi.sum() * 0.0)); npair.append(0); continue
        d = torch.linalg.vector_norm(Xi[p] - Xi[q], dim=-1); h = torch.relu(mfac * (ri[p] + ri[q]) - d)
        out.append((h ** 2).sum()); npair.append(int(len(p)))
    return torch.stack(out), np.asarray(npair)


def guide_step(dec, b, x0, sig, w, em):
    """One guidance: → (new x̂₀ (untruncated, unknown), P (B,), guidance before, n_pairs)."""
    x = x0.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        P, npair = penalty(dec, b, x)
        gr = torch.autograd.grad(P.sum(), x)[0] * em
    nrm = torch.linalg.vector_norm(gr.flatten(1), dim=1)[:, None, None]
    return x0 - w * gr / (nrm + EPS) * sig, P.detach(), npair


STATS = []


def make_ddim(GD, w):
    """Return function with same signature as g5_diff.ddim: insert guidance steps when w > 0; directly call original function when w = 0."""
    orig = GD.ddim
    if w == 0:
        return orig
    DF, ZD, amp, sc_feats = GD.DF, GD.ZD, GD.amp, GD.sc_feats

    def ddim(model, dec, sc, b, xT, steps, eta=0.0, zs=None, cv=None, known=None, kmask=None, keps=None, geo_exact=False):
        # = g5_diff.ddim step by step, additionally add a "guidance" section (★)
        dev = xT.device; m = b["em"].double(); x = xT.double() * m; B = x.shape[0]; ts = DF.ddim_steps(steps, sc.T); cl = model.clip
        with amp(dev):
            model.set_topo(b)
        D = x.shape[-1]
        gd = torch.zeros(D, dtype=torch.bool, device=dev); gd[:ZD + 1] = True
        gk = None
        if known is not None:
            known = known.double() * m; kmask = kmask & b["em"]; keps = (keps if keps is not None else torch.zeros_like(known)).double()
        if geo_exact:
            assert known is not None and model.geo_tok is not None, "geo_exact requires known and a model trained with --geo-drop"
            gmask = gd.expand_as(known) & b["em"]; kmask = kmask & ~gmask; gk = torch.ones(B, dtype=torch.bool, device=dev)
        feats = torch.zeros(B, x.shape[1], D + 14, device=dev) if model.sc_in is not None else None
        p_first = p_last = None; n_first = n_last = None
        for i, t in enumerate(ts):
            tp = ts[i + 1] if i + 1 < len(ts) else 0; tt = torch.full((B,), t, dtype=torch.long, device=dev)
            if known is not None:
                x = torch.where(kmask, sc.sa[t] * known + sc.sn[t] * keps, x)
            if geo_exact:
                x = torch.where(gmask, known, x)
            with amp(dev):
                vh = model(b, x.float(), tt, sc=feats, cv=cv, geo_known=gk, topo_ready=True)
            a, s = sc.sa[t], sc.sn[t]; x0 = torch.minimum(torch.maximum(a * x - s * vh.double(), -cl), cl)
            if known is not None:
                x0 = torch.where(kmask, known, x0)
            if geo_exact:
                x0 = torch.where(gmask, known, x0)
            # ★ guidance
            x0, P, npair = guide_step(dec, b, x0 * m, s, w, m)
            x0 = torch.minimum(torch.maximum(x0, -cl), cl) * m
            if known is not None:
                x0 = torch.where(kmask, known, x0)
            if geo_exact:
                x0 = torch.where(gmask, known, x0)
            if i == 0:
                p_first, n_first = P.cpu().numpy(), npair
            p_last, n_last = P.cpu().numpy(), npair
            # ★ Guidance ended
            if model.sc_in is not None:
                feats = sc_feats(dec, b, x0 * m)
            eps = (x - a * x0) / s; abp = sc.ab[tp]; abt = sc.ab[t]
            if eta > 0 and tp > 0:
                sig = eta * torch.sqrt((1 - abp) / (1 - abt)) * torch.sqrt(1 - abt / abp)
                x = (torch.sqrt(abp) * x0 + torch.sqrt((1 - abp - sig ** 2).clamp_min(0)) * eps + sig * zs[i].double()) * m
            else:
                x = (sc.sa[tp] * x0 + sc.sn[tp] * eps) * m
        if known is not None:
            x = torch.where(kmask, known, x)
        if geo_exact:
            x = torch.where(gmask, known, x)
        with torch.no_grad():
            Pf, nf = penalty(dec, b, x)
        STATS.append(dict(P_first=p_first.tolist(), n_first=n_first.tolist(), P_last=p_last.tolist(), n_last=n_last.tolist(), P_final=Pf.cpu().numpy().tolist(), n_final=nf.tolist()))
        return x
    return ddim


class GuideAdapt:
    uses_pose = True

    def __init__(self, ckpt, dev):
        self.base = GA.load_generator(ckpt, dev); assert isinstance(self.base, GA.DAdapt), "Exclusive guidance is implemented only in frame D"
        self.codec = self.base.codec; self.kind = self.base.kind + "_guide"; self.steps = 50; self.last_w = None

    def info(self):
        inf = dict(self.base.info()); inf.update(kind=self.kind, guide=dict(module="experiments/repr/g5_guide.py", sha256=_sha(__file__), m=MFAC, npts=NPTS,
                                                                           rule="x̂₀ ← x̂₀ − w·∇P/(‖∇P‖+ε)·σ_t (§82.42.76 Step 2)", w_last=self.last_w))
        return inf

    def sample(self, items, seed=None, knobs=None):
        k = dict(knobs or {}); w = float(k.pop("guide_w", 0.0)); self.last_w = w
        GD = self.base.GD; orig = GD.ddim; GD.ddim = make_ddim(GD, w); STATS.clear()
        try:
            out = self.base.sample(items, seed, k); self.steps = self.base.steps
        finally:
            GD.ddim = orig
        p = os.environ.get("G5_GUIDE_REC")
        if p and STATS:
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(dict(w=w, sids=[it["sid"] for it in items], m=[it.get("m") for it in items], batches=list(STATS)), ensure_ascii=False) + "\n")
        return out

    def bits(self, items, toks):
        return None


def load_generator(ckpt, dev, **kw):
    return GuideAdapt(ckpt, dev)
