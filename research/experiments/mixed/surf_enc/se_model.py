#!/usr/bin/env python3
"""Surface layer encoder (§82.42.41): network, per-case loss with code length term. Shared between training (se_train.py) and coding (se_encode.py).

Encoder: one token per position (decoded geometry anchor) → L-layer spatial neighbors (k = 8) message passing → two output heads:
  Branch head: k-th control point of branch b = MLP([weighted aggregation of tokens by branch true basis function B[:, k], branch average token, one-hot of k, one-hot of d_b]),
          Control points where k > d_b are always 0 (consistent with encode_shape.cap_basis format: excess control points are not included in the bitstream);
  Fork head: stitch one D-dimensional code = MLP(token).
output (Zs (n_branch, 4, D), Zj (max(n_junc, 1), D)), in the same format as shape_readout.Tree.new_codes / fit_codes_multi.
Final layer zero initialization: initial output Z = 0 (i.e., starting point of per-case fitting).
"""
import math, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/mixed")); sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
sys.path.insert(0, str(ROOT / "experiments/mixed/surf_enc"))
import se_common as SC  # noqa: E402

NKC, D = 4, 8          # Stage upper limit 3 → 4 control points; latent code 8D
Q = 0.1                # Quantization step size for shape code of ③


def mlp(i, h, o, n=2):
    L = []; d = i
    for _ in range(n - 1):
        L += [nn.Linear(d, h), nn.GELU()]; d = h
    return nn.Sequential(*L, nn.Linear(d, o))


class MP(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.msg = mlp(H + 7, H, H); self.upd = mlp(3 * H, H, H); self.n1 = nn.LayerNorm(H); self.n2 = nn.LayerNorm(H)

    def forward(self, h, nn_idx, e):
        hn = self.n1(h); m = self.msg(torch.cat([hn[nn_idx], e], -1))                 # (n, k, H)
        return h + self.upd(torch.cat([hn, m.mean(1), m.amax(1)], -1)), None


class Encoder(nn.Module):
    def __init__(self, H=192, layers=4):
        super().__init__()
        self.H = H
        self.ring = nn.Sequential(nn.Conv1d(SC.N_RHO, 64, 3, padding=1, padding_mode="circular"), nn.GELU(),
                                  nn.Conv1d(64, 64, 3, padding=1, padding_mode="circular"), nn.GELU())
        self.ring_out = nn.Linear(64 * SC.N_TH, H)
        self.scal = mlp(7 + 1 + 1 + 1 + 3 + 1 + 6 + 2 * SC.N_RHO, H, H)
        self.mp = nn.ModuleList([MP(H) for _ in range(layers)]); self.norm = nn.LayerNorm(H)
        self.head_b = mlp(2 * H + NKC + NKC, H, D, 3); self.head_j = mlp(H, H, D, 3)
        for hd in (self.head_b, self.head_j):
            nn.init.zeros_(hd[-1].weight); nn.init.zeros_(hd[-1].bias)

    def forward(self, x):
        """x: a tree (or a batch of trees with aligned indices) represented as a tensor dict (see to_dev). → Zs (nb, 4, D), Zj (max(nj, 1), D)."""
        n = x["F"].shape[0]; own = x["owner"]; onb = own >= 0; oc = own.clamp(min=0)
        db = x["deg_b"].long()                                                         # (nb,) , -1 = no anchor
        dcls = torch.where(onb, db[oc].clamp(min=0), torch.full_like(oc, 4)) + torch.where(onb, 1, 1)   # branch anchor 1..4, suture 5
        r = x["R"] / x["K"]
        s = torch.cat([x["F"], x["t"][:, None], (~onb).float()[:, None], torch.log(r / x["vox"])[:, None],
                       (x["sp"] / x["vox"])[None].expand(n, 3), x["ctr"][:, None], nn.functional.one_hot(dcls, 6).float(),
                       x["axial"].reshape(n, -1)], -1)
        h = self.scal(s) + self.ring_out(self.ring(x["ring"]).reshape(n, -1))
        j = x["nn"].long(); rel = (x["C"][j] - x["C"][:, None]) / x["R"][:, None, None]
        same = (onb[:, None] & onb[j] & (own[:, None] == own[j])).float()
        e = torch.cat([rel, rel.norm(dim=-1, keepdim=True), torch.log(x["R"][j] / x["R"][:, None])[..., None], same[..., None],
                       ((x["t"][j] - x["t"][:, None]) * same)[..., None]], -1)
        for l in self.mp:
            h, _ = l(h, j, e)
        h = self.norm(h)
        nb = int(x["n_branch"]); nj = max(int(x["n_junc"]), 1)
        w = x["B"] * onb[:, None]                                                      # (n, 4): true basis function (columns where k > d_b are 0)
        num = torch.zeros(nb, NKC, self.H, device=h.device).index_add_(0, oc, w[:, :, None] * h[:, None, :])
        den = torch.zeros(nb, NKC, device=h.device).index_add_(0, oc, w)
        pooled = num / den.clamp(min=1e-6)[..., None]
        cnt = torch.zeros(nb, device=h.device).index_add_(0, oc, onb.float())
        mean = torch.zeros(nb, self.H, device=h.device).index_add_(0, oc, h * onb[:, None]) / cnt.clamp(min=1)[:, None]
        ko = torch.eye(NKC, device=h.device)[None].expand(nb, NKC, NKC)
        do = nn.functional.one_hot(db.clamp(min=0), NKC).float()[:, None].expand(nb, NKC, NKC)
        Zs = self.head_b(torch.cat([pooled, mean[:, None].expand(nb, NKC, self.H), ko, do], -1))
        act = (torch.arange(NKC, device=h.device)[None] <= db[:, None])               # (nb, 4)
        Zs = Zs * act[..., None]
        Zj = torch.zeros(nj, D, device=h.device)
        if int(x["n_junc"]):
            Zj = Zj.index_add(0, x["jid"].long()[~onb], self.head_j(h[~onb]))
        return Zs, Zj


ENC_KEYS = ("ring", "axial", "ctr", "nn", "F", "C", "R", "owner", "jid", "B", "deg_b", "t", "vox", "sp", "n_branch", "n_junc")


def to_dev(inp, K, dev):
    """numpy dict of se_common.enc_inputs → tensor dict on device."""
    x = {}
    for k in ENC_KEYS:
        v = torch.as_tensor(np.asarray(inp[k]))
        x[k] = (v.float() if v.dtype in (torch.float16, torch.float64, torch.float32) else v.long() if k not in ("n_branch", "n_junc") else v).to(dev)
    x["K"] = float(K)
    return x


def patches(P, idx, C, R):
    """Point P (m, 3) and coverage anchor index idx (m, 8) → (idx, wgt, off, rad), same format as tree_graph.query_patches."""
    m = idx >= 0; ic = idx.clamp(min=0); Rr = R[ic]
    off = (P[:, None, :] - C[ic]) / Rr[..., None]; t2 = (off * off).sum(-1)
    w = torch.where(m & (t2 < 1.0), (1.0 - t2) ** 2, torch.zeros_like(t2)); w = torch.where(w > 1e-12, w, torch.zeros_like(w))
    return idx, w, off * m[..., None], Rr * m


def blend_sel(z, dec, idx, wgt, off, rad):
    """shape_readout.blend_sel original formula."""
    m = idx >= 0
    zi = torch.index_select(z, 0, idx.clamp(min=0).reshape(-1)).reshape(*idx.shape, z.shape[1])
    phi = dec(zi, off) * rad; w = wgt * m
    return (w * phi).sum(-1) / w.sum(-1).clamp(min=1e-12)


def latent(gen, x, Zs, Zj):
    """shape_readout.Tree.latent original formula."""
    own = x["owner"]; onb = own >= 0
    res_br = torch.einsum("nk,nkd->nd", x["B"], Zs[own.clamp(min=0)])
    return gen(None, x["F"]) + torch.where(onb[:, None], res_br, Zj[x["jid"].clamp(min=0)])


def fit_loss(z, dec, x, s, A):
    """Per-case fitting ③ main stage same loss (shape_readout.Tree.loss_from same formula; dense_w = 1, sign_w / sign_m / center_w take training values from readout checkpoint):
    thin shell |Φ − y| + Surface inner-outer hinge + Global off-surface symbol hinge (margin 2 voxels) + Centerline within tube hinge + Surface voxel inner-outer hinge.
    s: the current sampled point (b_P, b_idx, b_y, f_P, f_idx, f_sgn, s_P, s_idx, s_sgn, c_idx). Return (total loss, components)."""
    C, R, vox = x["C"], x["R"], x["vox"]; sign_w, sign_m, center_w = A.get("sign_w", 0.0), A.get("sign_m", 0.25), A["center_w"]
    nb, nf, ns = len(s["b_y"]), len(s["f_sgn"]), len(s["s_sgn"])
    P = torch.cat([s["b_P"], s["f_P"], C, s["s_P"]]); I = torch.cat([s["b_idx"], s["f_idx"], s["c_idx"], s["s_idx"]])
    phi = blend_sel(z, dec, *patches(P, I, C, R))
    pb = phi[:nb]; yb = s["b_y"]; parts = {}
    parts["shell"] = (pb - yb).abs().mean() / vox
    parts["shell_sign"] = sign_w * torch.relu(torch.minimum(yb.abs(), torch.full_like(yb, sign_m * vox)) - torch.sign(yb) * pb).mean() / vox
    parts["far"] = torch.relu(2.0 * vox - s["f_sgn"] * phi[nb:nb + nf]).mean() / vox if nf else phi.sum() * 0
    phic = phi[nb + nf:nb + nf + len(C)]
    parts["center"] = center_w * torch.relu(phic + 0.5 * (R / x["K"])).mean() / vox
    parts["dense"] = torch.relu(sign_m * vox - s["s_sgn"] * phi[nb + nf + len(C):]).mean() / vox if ns else phi.sum() * 0
    return sum(parts.values()), parts


class Rate:
    """Bit length (same as stage ③ SGA: branch code uses ctx_rate.CtxRate.bits + ctxd_v1.pt, fork code uses discrete Laplace of P_v1; coefficient 0.03 / kB).
    CtxRate.bits is directly called (including zero-padding at control points with encode_sizes); static context is retrieved from training cache (se_cache uses CtxRate.tree_ctx to compute) or computed on the fly."""

    def __init__(self, dev, ctx_path=ROOT / "outputs/mixed/deg/ctxd_v1.pt", prior_path=ROOT / "outputs/mixed/v2/prior_v1.json"):
        import encode_sizes  # noqa: F401 (patch to pad zeros for CtxRate.bits)
        import ctx_rate as CR
        import ctx_entropy as CE
        import entropy_model as EM
        from ctx_entropy_deg import ELEV
        ck = torch.load(ctx_path, map_location="cpu", weights_only=False); assert ck.get("deg")
        o = object.__new__(CR.CtxRate)
        o.net = CE.Net(ck["d_in"], ck["H"]); o.net.load_state_dict(ck["state"]); o.net = o.net.to(dev).eval()
        for p in o.net.parameters():
            p.requires_grad_(False)
        o.deg = True; o.dev = dev
        E = np.zeros((CR.NK, CR.NK, CR.NK))
        for d in range(CR.NK):
            E[d][:, :d + 1] = ELEV[d]
        o.E = torch.as_tensor(E, dtype=torch.float32, device=dev)
        o.M = torch.as_tensor(np.tril(np.ones((CR.D, CR.D)), -1), dtype=torch.float32, device=dev)
        self.o, self.NK, self.EM, self.dev = o, CR.NK, EM, dev; self.prior = EM.load(prior_path); self.ANS = CE.ANS

    def ctx_from_cache(self, d, deg_b):
        dev = self.dev; db = torch.as_tensor(np.asarray(deg_b), dtype=torch.int64, device=dev)
        T = lambda v, dt=torch.float32: torch.as_tensor(np.asarray(v), dtype=dt, device=dev)
        return dict(an=int(d["ctx_an"]), topo=T(d["ctx_topo"]), geo=T(d["ctx_geo"]), par=T(d["ctx_par"], torch.int64), hp=T(d["ctx_hp"], torch.bool),
                    nb=len(db), deg=db, act=torch.arange(self.NK, device=dev)[None, :] <= db[:, None])

    def bits(self, ctx, anatomy, ys, yj, nj):
        """ys (nb, 4, D), yj (·, D): code / q (relaxation or noise). → bit (differentiable)."""
        rb = self.o.bits(ctx, ys)
        if nj:
            sc = torch.as_tensor(np.asarray(self.prior.get(anatomy, self.prior["_all"]), np.float32), device=self.dev)[self.NK * D:self.NK * D + D]
            rb = rb + self.EM.bits_torch(yj[:nj], sc.expand_as(yj[:nj]))
        return rb


def load_readout(path, dev):
    import encode_shape as ES
    return ES.load_shape(path, dev)                        # (gen, dec, ck), parameters frozen, eval
