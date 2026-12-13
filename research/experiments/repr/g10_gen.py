#!/usr/bin/env python3
"""G10 (EXPERIMENT_LOG §82.42.122): per-branch "shape lower bound" guidance. Enclosed within g9_gen.G9Adapt (does not modify any frozen files; when knobs lack shape_iters, per-branch evaluation is equivalent to g9_gen / g7_gen).

According to (§82.42.121 Diagnosis): small PCA axes 2/3 of coronary generation tree (regardless of prior or true topology): KS ≈ 0.6 between log w3 and L0 at code level, w2/w1 ≈ 0.5,
  1-NNA classified generated coronary sample maximum component s2 as significantly smaller (one-arm MWU p 0.001–0.009) — tree biased flat / narrow.
Procedure (single-side lower bound, per root): After denoising step with guidance (frozen penalty or push penalty, g5_guide.guide_step), if σ_t ≤ shape_sig:
  X_r = set of 12 equally spaced points on the Bézier curve of the r-th root subtree, t ∈ [0, 1] (in root coordinate system), s_{r,k} = PCA standard deviation (k = 1..3, descending),
  lower bound l_k(n_r) = a_k + b_k·log n_r + q_k (Train excludes sel_ref and B0; real tree calibrated root-by-root: OLS of log s_k against log number of branches in subtrees + residual q quantile; g10_shape_cal.py),
  P_f = Σ_r Σ_{k ∈ dims} relu(l_k(n_r) − log s_{r,k})² (only lift flat subtrees, do not compress any tree; subtrees with n_r < 3 are ignored).
  Perform shape_iters normalized gradient steps from guided x̂₀, with step size line search w_f·σ_t·{1, ½, ¼, ⅛} (non-decreasing, stay if no improvement), same scale upper bound as g9_gen.
knobs: g9_gen all keys + "shape_iters" (default 0 = off), "shape_cal" (json), "shape_q" (quantile to use, e.g. "q25"), "shape_dims" (default [1, 2], i.e. axes 2 and 3),
  "shape_sig" (default 0.2), "shape_w" (default = guide_w), "shape_anat" (default ["coronary"]). Interpreter nnunet_v4.
"""
import hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import torch                                                                         # noqa: E402
import g5_guide as G5G                                                               # noqa: E402
import g7_gen as G7                                                                  # noqa: E402
import g9_gen as G9                                                                  # noqa: E402

EPS = 1e-12
MAXR = 4


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def root_logsd(dec, b, x):
    """→ ls (B, MAXR, 3) descending log sd, nr (B, MAXR) number of branch nodes in root subtree (0 if no root)."""
    import g5_torch as GT
    g = dec(x, b, mode="jump"); P = GT.inner_points(g["Pl"], 12, (0.0, 1.0)); br = g["br"]; rid = b["rootid"].to(P.device)
    B, T = br.shape; out, ns = [], []
    X = P.reshape(B, -1, 3)
    for r in range(MAXR):
        m = (br & (rid == r)).to(P.dtype); w = m[:, :, None].expand(-1, -1, P.shape[2]).reshape(B, -1); nw = w.sum(1).clamp_min(1)[:, None]
        mu = (X * w[..., None]).sum(1) / nw; Xc = (X - mu[:, None]) * w[..., None].sqrt()
        C = Xc.transpose(1, 2) @ Xc / nw[..., None]; ev = torch.linalg.eigvalsh(C + 1e-6 * torch.eye(3, dtype=C.dtype, device=C.device)).flip(-1)
        out.append(0.5 * torch.log(ev)); ns.append(m.sum(1))
    return torch.stack(out, 1), torch.stack(ns, 1)


def make_guide_step(orig, iters, cal, q, dims, sig_max, wf):
    a, bb, qq = (torch.tensor(cal[k], dtype=torch.float64) for k in ("a", "b", q))

    def pen(dec, b, x):
        ls, n = root_logsd(dec, b, x); l = a.to(ls) + bb.to(ls) * torch.log(n.clamp_min(1))[..., None] + qq.to(ls)
        h = torch.relu(l - ls)[..., dims] ** 2 * (n >= 3)[..., None].to(ls)
        return h.sum((1, 2))

    def guide_step(dec, b, x0, sig, w, em):
        x1, P, npair = orig(dec, b, x0, sig, w, em)
        if float(torch.as_tensor(sig).max()) > sig_max:
            return x1, P, npair
        step = w if wf is None else wf
        for _ in range(iters):
            x = x1.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                Ps = pen(dec, b, x)
                if not bool((Ps > 0).any()):
                    break
                gr = torch.autograd.grad(Ps.sum(), x)[0] * em
            nrm = torch.linalg.vector_norm(gr.flatten(1), dim=1)[:, None, None]; d = gr / (nrm + EPS)
            best = x1; bestP = Ps.detach()
            with torch.no_grad():
                for f in (1.0, 0.5, 0.25, 0.125):
                    xc = x1 - f * step * d * sig; pc = pen(dec, b, xc)
                    better = pc < bestP
                    best = torch.where(better[:, None, None], xc, best); bestP = torch.where(better, pc, bestP)
            x1 = best
        return x1, P, npair
    return guide_step


class G10Adapt(G9.G9Adapt):
    def __init__(self, ckpt, dev):
        super().__init__(ckpt, dev); self.kind = self.base.kind + "_g10"

    def info(self):
        inf = super().info(); inf.update(kind=self.kind, g10=dict(module="experiments/repr/g10_gen.py", sha256=_sha(__file__), shape=getattr(self, "_sh", None)))
        return inf

    def sample(self, items, seed=None, knobs=None):
        k = dict(knobs or {}); it_ = int(k.pop("shape_iters", 0)); calf = k.pop("shape_cal", None); q = k.pop("shape_q", "q25"); dims = list(k.pop("shape_dims", [1, 2]))
        smax = float(k.pop("shape_sig", 0.2)); wf = k.pop("shape_w", None); sa = k.pop("shape_anat", ["coronary"]); self._sh = (it_, calf, q, dims, smax, wf, sa)
        an = {it["an"] for it in items}; on = it_ > 0 and len(an) == 1 and next(iter(an)) in sa
        orig = G5G.guide_step
        if on:
            cal = json.loads((G7.ROOT / calf).read_text())["params"][next(iter(an))]
            G5G.guide_step = make_guide_step(orig, it_, cal, q, dims, smax, None if wf is None else float(wf))
        try:
            return super().sample(items, seed, k)
        finally:
            G5G.guide_step = orig


def load_generator(ckpt, dev, **kw):
    return G10Adapt(ckpt, dev)
