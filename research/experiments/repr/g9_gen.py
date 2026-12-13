#!/usr/bin/env python3
"""G9 (EXPERIMENT_LOG §82.42.116): squeeze guidance + whole tree scale preservation. Wrapped outside g7_gen.G7Adapt (no modification to frozen files; when knobs lack size_iters, sequential evaluation equals g7_gen).

Problem (§82.42.115): Push guidance (especially m ≥ 3) expands the tree — the outer boundary/PCA scale increases, P1a becomes invisible.
Procedure (v1, single-side scale upper limit): after each denoising step's squeeze guidance (g5_guide.guide_step), add a "scale pull-back" segment:
  X = 12 equally spaced points on each Bézier curve branch at t ∈ [0, 1] (in root coordinate system; PCA scale is independent of rigid pose), s_k = square root of weighted covariance eigenvalues (k = 1..3, descending order),
  upper bound u_k(n) = a_k + b_k·log n + q90_k (train excluding sel_ref and B0: anchor PCA log sd vs log branch count OLS + 90th percentile residual; --size-cap json),
  P_s = Σ_k relu(log s_k − u_k)² —— penalize only trees exceeding the true 90th percentile band, without amplifying undersized trees.
  Start from x̂₀ guided by interpolation, take iters normalized gradient steps: x ← x − η·∇P_s/‖∇P_s‖, with η sequentially trying w·σ_t·{1, 1/2, 1/4, 1/8}, select the one that minimizes P_s (or stay if not decreasing).
  Only applies to geo_anat anatomy; freeze penalty term for anatomy unchanged; gradient step of penalty term itself unchanged.
(v0 sketch "guide previous x̂₀ as anchor" collapses liver tree smaller than no-guidance during small-batch validation — early denoising step's x̂₀ itself is biased toward contraction — abandoned, no readings uploaded
knobs: g7_gen all keys + "size_iters": int (default 0 = off) + "size_cap": json path + "size_sig": float (applied only at denoising steps where σ_t ≤ this value; default per step) interpreter nnunet_v4.
"""
import hashlib, sys
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import torch                                                                         # noqa: E402
import g5_guide as G5G                                                               # noqa: E402
import g7_gen as G7                                                                  # noqa: E402

EPS = 1e-12


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _logsd(dec, b, x):
    import g5_torch as GT
    g = dec(x, b, mode="jump"); P = GT.inner_points(g["Pl"], 12, (0.0, 1.0)); br = g["br"].to(P.dtype)   # P (B, T, 12, 3), br (B, T)
    w = br[:, :, None].expand(-1, -1, P.shape[2]).reshape(P.shape[0], -1)
    X = P.reshape(P.shape[0], -1, 3); nw = w.sum(1).clamp_min(1)[:, None]
    mu = (X * w[..., None]).sum(1) / nw; Xc = (X - mu[:, None]) * w[..., None].sqrt()
    C = Xc.transpose(1, 2) @ Xc / nw[..., None]; ev = torch.linalg.eigvalsh(C + 1e-6 * torch.eye(3, dtype=C.dtype, device=C.device)).flip(-1)
    return 0.5 * torch.log(ev), br.sum(1)                                            # (B, 3) descending, (B,) branch count


def make_guide_step(orig, iters, cap, sig_max=None):
    a, bb, q = (torch.tensor(cap[k], dtype=torch.float64) for k in ("a", "b", "q90"))

    def pen(dec, b, x):
        ls, n = _logsd(dec, b, x); u = (a.to(ls) + bb.to(ls) * torch.log(n.clamp_min(1))[:, None] + q.to(ls))
        return (torch.relu(ls - u) ** 2).sum(1)

    def guide_step(dec, b, x0, sig, w, em):
        x1, P, npair = orig(dec, b, x0, sig, w, em)
        if sig_max is not None and float(torch.as_tensor(sig).max()) > sig_max:      # Apply only to the posterior section (σ_t ≤ sig_max): the anterior section x̂₀ is inherently blurred and no scaling judgment is performed
            return x1, P, npair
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
                    xc = x1 - f * w * d * sig; pc = pen(dec, b, xc)
                    better = pc < bestP
                    best = torch.where(better[:, None, None], xc, best); bestP = torch.where(better, pc, bestP)
            x1 = best
        return x1, P, npair
    return guide_step


class G9Adapt(G7.G7Adapt):
    def __init__(self, ckpt, dev):
        super().__init__(ckpt, dev); self.kind = self.base.kind + "_g9"

    def info(self):
        inf = super().info(); inf.update(kind=self.kind, g9=dict(module="experiments/repr/g9_gen.py", sha256=_sha(__file__), size=getattr(self, "_sk", None)))
        return inf

    def sample(self, items, seed=None, knobs=None):
        import json
        k = dict(knobs or {}); sk = int(k.pop("size_iters", 0)); capf = k.pop("size_cap", None); smax = k.pop("size_sig", None); self._sk = (sk, capf, smax)
        ga = k.get("geo_anat"); an = {it["an"] for it in items}
        on = sk > 0 and k.get("guide") == "geo" and len(an) == 1 and (ga is None or next(iter(an)) in ga)
        orig = G5G.guide_step
        if on:
            cap = json.loads((G7.ROOT / capf).read_text())["params"][next(iter(an))]
            G5G.guide_step = make_guide_step(orig, sk, cap, smax)
        try:
            return super().sample(items, seed, k)
        finally:
            G5G.guide_step = orig


def load_generator(ckpt, dev, **kw):
    return G9Adapt(ckpt, dev)
