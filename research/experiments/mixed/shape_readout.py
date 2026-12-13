#!/usr/bin/env python3
"""Shape code readout (EXPERIMENT_LOG §82.7): Implicit readout with segment-wise shape codes on decoded anchors, trained via auto-decoder mode.

latent code z_i = Gen(anchor feature_i) + shape residual_i:
  anchors on branches: shape residual = sum_k B_k(t_i) Z[owner_i, k] (a cubic latent code curve per branch, 4 control points × D dimensions)
  Suturing (branching) anchor, each with one free D-dimensional residual
Training: Gen and decoder share globally; each Train tree's shape code is optimized as its own parameters (DeepSDF-style auto-decoder) with L2 prior.
Loss = Thin shell |Phi - y_mesh| / voxel + surface_symbol_hinge + centerline_hinge_in_tube (Phi(c_i) <= -r_i/2) + lam_code · mean(code^2).
All data resides permanently on GPU (the bottleneck of reading v1 is gradually copying values, §81.9.1).
Select checkpoint agent: freeze network every eval_every steps on 21 Val trees (1 per dataset), fit shape codes for 300 steps, report shell |error|;
Final choice: encoding + voxel assessment (encode_shape.py, §82.7 Pre-registration).
"""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/mixed"))
from common import BANK, uids, anchor_features_canon, dataset_weights       # noqa: E402
from generalize_b1 import Gen                                                 # noqa: E402
from learned_local import Decoder                                             # noqa: E402
from train_b1 import blend                                                    # noqa: E402

def blend_sel(z, dec, idx, wgt, off, rad):
    """Same math as train_b1.blend, replace z[idx] (2D index) with one-dimensional index_select (§82.22.2 speedup).

    Reverse traversal of 2D advanced indexing with sorted cumulative kernel function: patch gaps clamped to anchor 0, generating numerous repeated indices, processed serially by single warp,
    Measured backward pass time is approximately 22 ms, accounting for 81% of the fitted GPU time. The backward pass of index_select is index_add_, with similar data showing about 7x speedup.
    Cost: index_add_ uses atomic add; floating-point summation order is not fixed (on the same order of magnitude as minor differences between successive runs). Used only at the encoding side; training still uses blend."""
    m = idx >= 0
    zi = torch.index_select(z, 0, idx.clamp(min=0).reshape(-1)).reshape(*idx.shape, z.shape[1])
    phi = dec(zi, off) * rad
    w = wgt * m
    return (w * phi).sum(-1) / w.sum(-1).clamp(min=1e-12)


def film_shape(dec):
    """Decoder hidden layer (layer count, width): FiLM coefficient shape (§82.25)."""
    lin = [m for m in dec.net if isinstance(m, torch.nn.Linear)]
    return len(lin) - 1, lin[0].out_features


def dec_film(dec, x, g, b):
    """Decoder forward, linear output h modified to h·(1+g_l)+b_l (output layer not modulated). g, b shaped as (..., num_layers, width),
    The leading dim is broadcast to the shape of x except the last dimension. When g = b = 0, it is identical to dec.net(x)."""
    h = x; li = 0; nh = g.shape[-2]
    for m in dec.net:
        h = m(h)
        if isinstance(m, torch.nn.Linear):
            if li < nh:
                h = h * (1.0 + g[..., li, :]) + b[..., li, :]
            li += 1
    return h.squeeze(-1)


def blend_film(z, dec, idx, wgt, off, rad, g, b):
    """blend_sel add point-wise FiLM: g, b as (num_points, num_layers, width) or broadcastable shapes (§82.25)."""
    m = idx >= 0
    zi = torch.index_select(z, 0, idx.clamp(min=0).reshape(-1)).reshape(*idx.shape, z.shape[1])
    phi = dec_film(dec, torch.cat([zi, off], dim=-1), g[:, None], b[:, None]) * rad
    w = wgt * m
    return (w * phi).sum(-1) / w.sum(-1).clamp(min=1e-12)


def dec_film_blocks(dec, x, g, b, bounds):
    """dec_film tree-blocked version (§82.26.1 speedup): x's 0th dimension partitioned by bounds=[(start, end), ...] among trees, i-th block uses g[i], b[i]
    Modulation (g, b shaped as (tree_num, layer_num, width)). Mathematically identical to dec_film(x, g[tid], b[tid]); reverse is block-wise summation,
    without the summation over tens of thousands of repeated indices via g[tid]."""
    h = x; li = 0; nh = g.shape[-2]
    for m in dec.net:
        h = m(h)
        if isinstance(m, torch.nn.Linear):
            if li < nh:
                h = torch.cat([h[s0:s1] * (1.0 + g[i, li]) + b[i, li] for i, (s0, s1) in enumerate(bounds)])
            li += 1
    return h.squeeze(-1)


def blend_film_blocks(z, dec, idx, wgt, off, rad, g, b, bounds):
    """block version of blend_film by tree: g, b are (number_of_trees, number_of_levels, width), bounds are point intervals for each tree."""
    m = idx >= 0
    zi = torch.index_select(z, 0, idx.clamp(min=0).reshape(-1)).reshape(*idx.shape, z.shape[1])
    phi = dec_film_blocks(dec, torch.cat([zi, off], dim=-1), g, b, bounds) * rad
    w = wgt * m
    return (w * phi).sum(-1) / w.sum(-1).clamp(min=1e-12)


def bern(t, deg=3):
    """Degree-deg Bernstein basis (n, deg+1). Treat NaN values of t as zero for junction anchors, which use independent residuals instead of curves."""
    from math import comb
    t = np.nan_to_num(t, nan=0.0)[:, None]; k = np.arange(deg + 1)[None, :]
    return (np.array([comb(deg, j) for j in range(deg + 1)])[None, :] * t ** k * (1 - t) ** (deg - k)).astype(np.float32)


bern3 = bern                                               # Old name, default 3rd order


def _load(args):
    uid, tag, keep_b, keep_f = args[:4]; deg_c = args[4] if len(args) > 4 else 3
    s = np.load(BANK / f"{uid}.{tag}.npz")
    C, R = s["C"].astype(np.float64), s["R"].astype(np.float64)
    own = s["owner"].astype(np.int64); jn = own < 0
    jid = np.full(len(own), -1, np.int64); jid[jn] = np.arange(int(jn.sum()))
    nb, nf = min(keep_b, len(s["b_y"])), min(keep_f, len(s["f_y"]))
    return dict(uid=uid, ds=uid.split("__")[0], vox=float(s["vox"]), F=anchor_features_canon(C, R),
                owner=own, jid=jid, B=bern(s["t"], deg_c), n_branch=int(s["n_branch"]), n_junc=int(jn.sum()),
                r=(R / float(s["K"])).astype(np.float32),
                b=[s["b_idx"][:nb], s["b_wgt"][:nb], s["b_off"][:nb], s["b_rad"][:nb], s["b_y"][:nb]],
                f=[s["f_idx"][:nf], s["f_wgt"][:nf], s["f_off"][:nf], s["f_rad"][:nf], s["f_y"][:nf]],
                c=[s["c_idx"], s["c_wgt"], s["c_off"], s["c_rad"]])


class Tree:
    """A tree resident on GPU's entire tensor + compute latent code."""

    def __init__(self, t, dev, D):
        T = lambda v, dt=torch.float32: torch.as_tensor(v, dtype=dt, device=dev)
        self.uid, self.ds, self.vox = t["uid"], t["ds"], t["vox"]
        self.F = T(t["F"]); self.B = T(t["B"]); self.r = T(t["r"])
        own = t["owner"]; self.on_br = T(own >= 0, torch.bool); self.own = T(np.maximum(own, 0), torch.int64)
        self.jid = T(np.maximum(t["jid"], 0), torch.int64); self.n_branch, self.n_junc = t["n_branch"], t["n_junc"]
        self.b = [T(t["b"][0], torch.int32), T(t["b"][1]), T(t["b"][2]), T(t["b"][3]), T(t["b"][4])]
        self.f = [T(t["f"][0], torch.int32), T(t["f"][1]), T(t["f"][2]), T(t["f"][3]), T(t["f"][4])]
        self.c = [T(t["c"][0], torch.int32), T(t["c"][1]), T(t["c"][2]), T(t["c"][3])]
        self.sign_sets = []                                # Encoding end's "only inner and outer labels" supervised set (§82.16), training not used

    def add_sign_set(self, idx, wgt, off, rad, sgn, batch, dev):
        """Append a group of points with only inner/outer labels (voxel centers; sgn = +1 on outer / −1 on inner), at each step sample batch of them for symbol hinges."""
        T = lambda v, dt=torch.float32: torch.as_tensor(v, dtype=dt, device=dev)
        if len(sgn):
            self.sign_sets.append(([T(idx, torch.int32), T(wgt), T(off), T(rad), T(sgn)], batch))

    def new_codes(self, D, dev):
        return (torch.zeros(self.n_branch, self.B.shape[1], D, device=dev), torch.zeros(max(self.n_junc, 1), D, device=dev))

    def latent(self, gen, Zs, Zj):
        res_br = torch.einsum("nk,nkd->nd", self.B, Zs[self.own])
        res = torch.where(self.on_br[:, None], res_br, Zj[self.jid])
        return gen(None, self.F) + res

    def loss(self, z, dec, pts, far_pts, center_w, g, sign_w=0.0, sign_m=0.25, dense_w=0.0):
        dev = z.device
        b = torch.randint(0, len(self.b[4]), (pts,), device=dev, generator=g)
        pb = blend(z, dec, self.b[0][b].long(), self.b[1][b], self.b[2][b], self.b[3][b]); yb = self.b[4][b]
        L = (pb - yb).abs().mean() / self.vox
        if sign_w > 0:                                     # Surface voxel center inner-outer determination (§82.8), ground truth always satisfies
            L = L + sign_w * torch.relu(torch.minimum(yb.abs(), torch.full_like(yb, sign_m * self.vox)) - torch.sign(yb) * pb).mean() / self.vox
        if len(self.f[4]):
            c = torch.randint(0, len(self.f[4]), (far_pts,), device=dev, generator=g)
            pr = blend(z, dec, self.f[0][c].long(), self.f[1][c], self.f[2][c], self.f[3][c])
            L = L + torch.relu(2.0 * self.vox - torch.sign(self.f[4][c]) * pr).mean() / self.vox
        if center_w > 0:
            phic = blend(z, dec, self.c[0].long(), self.c[1], self.c[2], self.c[3])
            L = L + center_w * torch.relu(phic + 0.5 * self.r).mean() / self.vox
        if dense_w > 0:                                    # The voxel center to marching-cubes face is at least 0.289 voxels, margin sign_m ≤ 0.25; ground truth always satisfies
            for (s, n) in self.sign_sets:
                c = torch.randint(0, len(s[4]), (n,), device=dev, generator=g)
                ps = blend(z, dec, s[0][c].long(), s[1][c], s[2][c], s[3][c])
                L = L + dense_w * torch.relu(sign_m * self.vox - s[4][c] * ps).mean() / self.vox
        return L

    def build_pool(self):
        """Fuse shell, offset from surface, center, inner and outer sets into a pool (§82.16 Speed-up): loss_fused once per step gather + once per blend."""
        sets = [self.b[:4], self.f[:4], self.c[:4]] + [s[:4] for s, _ in self.sign_sets]
        self._po = np.cumsum([0] + [len(x[0]) for x in sets]).tolist()
        self._pool = [torch.cat([x[j] for x in sets]) for j in range(4)]

    def sample(self, pts, far_pts, center_w, g, dense_w=0.0):
        """sampling part of loss_fused: pool indices (random number call order same as loss) + local indices of each segment."""
        dev = self._pool[0].device; o = self._po; nf = len(self.f[4]); jf = None
        ib = torch.randint(0, len(self.b[4]), (pts,), device=dev, generator=g); sel = [ib]
        if nf:
            jf = torch.randint(0, nf, (far_pts,), device=dev, generator=g); sel.append(jf + o[1])
        if center_w > 0:
            sel.append(torch.arange(o[2], o[3], device=dev))
        js = []
        if dense_w > 0:
            for k, (s, n) in enumerate(self.sign_sets):
                js.append(torch.randint(0, len(s[4]), (n,), device=dev, generator=g)); sel.append(js[-1] + o[3 + k])
        return torch.cat(sel), (ib, jf, js)

    def loss_fused(self, z, dec, pts, far_pts, center_w, g, sign_w=0.0, sign_m=0.25, dense_w=0.0):
        """Same math, same random number call order (same sampled points sequentially), merge all terms' blend once; must call build_pool() first."""
        sel, meta = self.sample(pts, far_pts, center_w, g, dense_w); P = self._pool
        phi = blend_sel(z, dec, P[0][sel].long(), P[1][sel], P[2][sel], P[3][sel])
        return self.loss_from(phi, meta, pts, far_pts, center_w, sign_w, sign_m, dense_w)

    def loss_from(self, phi, meta, pts, far_pts, center_w, sign_w=0.0, sign_m=0.25, dense_w=0.0):
        """phi has been computed in the order of sample() → loss (same formula as loss)."""
        ib, jf, js = meta; o = self._po; nf = len(self.f[4])
        pb = phi[:pts]; yb = self.b[4][ib]; i = pts
        L = (pb - yb).abs().mean() / self.vox
        if sign_w > 0:
            L = L + sign_w * torch.relu(torch.minimum(yb.abs(), torch.full_like(yb, sign_m * self.vox)) - torch.sign(yb) * pb).mean() / self.vox
        if nf:
            pr = phi[i:i + far_pts]; i += far_pts
            L = L + torch.relu(2.0 * self.vox - torch.sign(self.f[4][jf]) * pr).mean() / self.vox
        if center_w > 0:
            phic = phi[i:i + o[3] - o[2]]; i += o[3] - o[2]
            L = L + center_w * torch.relu(phic + 0.5 * self.r).mean() / self.vox
        if dense_w > 0:
            for (s, n), j in zip(self.sign_sets, js):
                ps = phi[i:i + n]; i += n
                L = L + dense_w * torch.relu(sign_m * self.vox - s[4][j] * ps).mean() / self.vox
        return L

    @torch.no_grad()
    def band_err(self, z, dec):
        e = []
        for i in range(0, len(self.b[4]), 65536):
            s = slice(i, i + 65536)
            e.append((blend(z, dec, self.b[0][s].long(), self.b[1][s], self.b[2][s], self.b[3][s]) - self.b[4][s]).abs())
        return float(torch.cat(e).mean()) / self.vox


def sga_round(y, tau, g):
    """Random Gumbel annealing rounding (SGA; Yang, Bamler & Mandt, NeurIPS 2020): relaxed one-hot sampling between floor / ceil,
    logits = −atanh(distance_to_end) / τ; as τ → 0, it approaches nearest integer; gradient passed back with relaxed weight."""
    yf = torch.floor(y); r = y - yf; eps = 1e-5
    lg = torch.stack([-torch.atanh(r.clamp(-1 + eps, 1 - eps)), -torch.atanh((1 - r).clamp(-1 + eps, 1 - eps))], -1) / tau
    u = torch.rand(lg.shape, device=y.device, generator=g).clamp(1e-10, 1 - 1e-10)
    return yf + torch.softmax((lg - torch.log(-torch.log(u))) / tau, -1)[..., 1]


def fit_codes_multi(trees, gen, dec, steps, lr, pts, far_pts, center_w, lam, dev, seed=0, sign_w=0.0, sign_m=0.25,
                    sched="const", dense_w=0.0, init=None, qref=None, film=None, rate=None, amp=None):
    """Fit multiple trees together (§82.16 Speed-up). Each tree's code, loss, sampling (separate random number generators, same seed) are independent,
    Blend all trees into a single forward pass; Adam updates element-wise, thus mathematically equivalent to fit_codes(fused=True).
    Return (Zs, Zj) for each tree. init: list of (Zs, Zj) for each tree. qref same as fit_codes.
    film=dict(lr_scale, lam, q) (§82.25): each tree carries FiLM coefficients (g, b), fitted together with the code (learning rate lr·lr_scale),
    L2 prior lam, qref stage quantized with step size q); at this point return and init are both (Zs, Zj, g, b).
    rate=dict(lam, s=[(jia+1, D) scale], j=[(D,) scale], f=[(2, shu_shu) scale or None], nj=[fen_cha_shu]) (§82.29): effective only at the qref stage,
    Each tree adds lam · bitrate / 8000 (bitrate is −log₂ P of relaxed symbol in entropy model; lam in 'per kB')."""
    D = gen.net[-1].out_features; nt = len(trees)
    bo = np.cumsum([0] + [t.n_branch for t in trees]).tolist(); jo = np.cumsum([0] + [max(t.n_junc, 1) for t in trees]).tolist()
    ao = np.cumsum([0] + [len(t.F) for t in trees]).tolist()
    if init is None:
        Zs = torch.zeros(bo[-1], trees[0].B.shape[1], D, device=dev); Zj = torch.zeros(jo[-1], D, device=dev)
    else:
        Zs = torch.cat([x[0].detach() for x in init]).clone(); Zj = torch.cat([x[1].detach() for x in init]).clone()
    Zs.requires_grad_(True); Zj.requires_grad_(True)
    if film is not None:
        nl, hw = film_shape(dec)
        if init is not None and len(init[0]) == 4:
            Gf = torch.stack([x[2].detach() for x in init]).clone(); Bf = torch.stack([x[3].detach() for x in init]).clone()
        else:
            Gf = torch.zeros(nt, nl, hw, device=dev); Bf = torch.zeros(nt, nl, hw, device=dev)
        Gf.requires_grad_(True); Bf.requires_grad_(True)
    with torch.no_grad():                                  # Gen and anchor features are frozen: base latent code is constant
        z0 = torch.cat([gen(None, t.F) for t in trees])
    Ball = torch.cat([t.B for t in trees]); onb = torch.cat([t.on_br for t in trees])
    own = torch.cat([t.own + bo[i] for i, t in enumerate(trees)]); jid = torch.cat([t.jid + jo[i] for i, t in enumerate(trees)])
    for t in trees:
        t.build_pool()
    po = np.cumsum([0] + [len(t._pool[0]) for t in trees]).tolist()
    pool = [torch.cat([torch.where(t._pool[0] >= 0, t._pool[0] + ao[i], t._pool[0]) for i, t in enumerate(trees)])] + \
           [torch.cat([t._pool[j] for t in trees]) for j in (1, 2, 3)]
    groups = [{"params": [Zs, Zj], "lr": lr}] + ([{"params": [Gf, Bf], "lr": lr * film["lr_scale"]}] if film is not None else [])
    opt = torch.optim.Adam(groups)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if sched == "cos" else None
    gs = [torch.Generator(device=dev).manual_seed(seed) for _ in trees]
    for it in range(steps):
        if film is not None:                               # Quantification of FiLM coefficient forward (same as coding, step film["q"])
            if qref is None:
                Gq, Bq = Gf, Bf
            elif qref["mode"] == "ste":
                qf = film["q"]; Gq = Gf + (torch.round(Gf / qf) * qf - Gf).detach(); Bq = Bf + (torch.round(Bf / qf) * qf - Bf).detach()
            else:
                qf = film["q"]; tau_f = qref["tau0"] * (qref["tau1"] / qref["tau0"]) ** (it / max(steps - 1, 1))
                Gq = torch.stack([qf * sga_round(Gf[i] / qf, tau_f, gs[i]) for i in range(nt)])
                Bq = torch.stack([qf * sga_round(Bf[i] / qf, tau_f, gs[i]) for i in range(nt)])
        if qref is None:
            Zs_, Zj_ = Zs, Zj
        elif qref["mode"] == "ste":
            q_ = qref["q"]; Zs_ = Zs + (torch.round(Zs / q_) * q_ - Zs).detach(); Zj_ = Zj + (torch.round(Zj / q_) * q_ - Zj).detach()
        else:                                              # SGA: Each tree uses its own generator, fitted sequentially identically
            q_ = qref["q"]; tau = qref["tau0"] * (qref["tau1"] / qref["tau0"]) ** (it / max(steps - 1, 1))
            Zs_ = torch.cat([q_ * sga_round(Zs[bo[i]:bo[i + 1]] / q_, tau, gs[i]) for i in range(nt)])
            Zj_ = torch.cat([q_ * sga_round(Zj[jo[i]:jo[i + 1]] / q_, tau, gs[i]) for i in range(nt)])
        z = z0 + torch.where(onb[:, None], torch.einsum("nk,nkd->nd", Ball, Zs_[own]), Zj_[jid])
        sel, metas = [], []
        for i, t in enumerate(trees):
            s_, m_ = t.sample(pts, far_pts, center_w, gs[i], dense_w); sel.append(s_ + po[i]); metas.append((len(s_), m_))
        sel = torch.cat(sel)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(amp == "bf16")):   # Decoder forward optional bf16, loss still uses fp32
            if film is None:
                phi = blend_sel(z, dec, pool[0][sel].long(), pool[1][sel], pool[2][sel], pool[3][sel])
            else:                                              # Points of each tree are sequentially arranged in sel: modulated by block cutting per tree (§82.26.1)
                cs = np.cumsum([0] + [n_ for n_, _ in metas]).tolist(); bounds = list(zip(cs[:-1], cs[1:]))
                phi = blend_film_blocks(z, dec, pool[0][sel].long(), pool[1][sel], pool[2][sel], pool[3][sel], Gq, Bq, bounds)
        phi = phi.float()
        L, k = 0.0, 0
        for i, (t, (n_, m_)) in enumerate(zip(trees, metas)):
            L = L + t.loss_from(phi[k:k + n_], m_, pts, far_pts, center_w, sign_w, sign_m, dense_w) + \
                lam * (Zs[bo[i]:bo[i + 1]].pow(2).mean() + Zj[jo[i]:jo[i + 1]].pow(2).mean())
            if film is not None:
                L = L + film["lam"] * (Gf[i].pow(2).mean() + Bf[i].pow(2).mean())
            if rate is not None and qref is not None:      # Rate term (§82.29): bits from relaxation symbol under entropy model
                from entropy_model import bits_torch
                q_ = qref["q"]
                if rate.get("ctxrate") is not None:                # Derivable rate of branch code using shape code context entropy model
                    rb = rate["ctxrate"].bits(rate["ctx"][i], Zs_[bo[i]:bo[i + 1]] / q_)
                else:
                    rb = bits_torch(Zs_[bo[i]:bo[i + 1]] / q_, rate["s"][i].expand_as(Zs_[bo[i]:bo[i + 1]]))
                if rate["nj"][i]:
                    yj = Zj_[jo[i]:jo[i] + rate["nj"][i]] / q_; rb = rb + bits_torch(yj, rate["j"][i].expand_as(yj))
                if film is not None and rate["f"][i] is not None:
                    yf = torch.stack([Gq[i], Bq[i]]) / film["q"]; rb = rb + bits_torch(yf, rate["f"][i][:, :, None].expand_as(yf))
                L = L + rate["lam"] * rb / 8000.0
            k += n_
        opt.zero_grad(set_to_none=True); L.backward(); opt.step()
        if sch is not None:
            sch.step()
    if film is not None:
        return [(Zs[bo[i]:bo[i + 1]].detach(), Zj[jo[i]:jo[i + 1]].detach(), Gf[i].detach(), Bf[i].detach()) for i in range(nt)]
    return [(Zs[bo[i]:bo[i + 1]].detach(), Zj[jo[i]:jo[i + 1]].detach()) for i in range(nt)]


def fit_codes(tree, gen, dec, steps, lr, pts, far_pts, center_w, lam, dev, seed=0, sign_w=0.0, sign_m=0.25,
              qat_q=0.0, qat_steps=0, sched="const", dense_w=0.0, init=None, qref=None, fused=False):
    """Freeze network, only optimize the shape code of this tree (encoding/verification proxy shared).

    When qat_q > 0, perform quantization-aware training with fitting over the last qat_steps steps (§82.14): forward uses round(Z/q)·q, backward uses straight-through estimation (STE),
    Keep the code at the position where "it still works after quantization"; default 0 behaves identically to the original behavior.
    §82.16: sched="cos" cosine annealing to 0; add symbol hinge from tree.sign_sets when dense_w > 0; init=(Zs, Zj) continue from existing code and fit.
    §82.17: qref=dict(mode="ste"|"sga", q, tau0, tau1)——forward quantized code fitting (STE straight-through, or SGA stepwise reducing τ from tau0 to tau1).
    """
    if init is None:
        Zs, Zj = tree.new_codes(gen.net[-1].out_features, dev)
    else:
        Zs, Zj = init[0].detach().clone(), init[1].detach().clone()
    Zs.requires_grad_(True); Zj.requires_grad_(True)
    opt = torch.optim.Adam([Zs, Zj], lr=lr); g = torch.Generator(device=dev).manual_seed(seed)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if sched == "cos" else None
    ste = lambda Z: Z + (torch.round(Z / qat_q) * qat_q - Z).detach()
    if fused:
        tree.build_pool()
    lossf = tree.loss_fused if fused else tree.loss
    for it in range(steps):
        if qref is not None:
            q_ = qref["q"]
            if qref["mode"] == "ste":
                z = tree.latent(gen, Zs + (torch.round(Zs / q_) * q_ - Zs).detach(), Zj + (torch.round(Zj / q_) * q_ - Zj).detach())
            else:
                tau = qref["tau0"] * (qref["tau1"] / qref["tau0"]) ** (it / max(steps - 1, 1))
                z = tree.latent(gen, q_ * sga_round(Zs / q_, tau, g), q_ * sga_round(Zj / q_, tau, g))
        elif qat_q > 0 and it >= steps - qat_steps:
            z = tree.latent(gen, ste(Zs), ste(Zj))
        else:
            z = tree.latent(gen, Zs, Zj)
        L = lossf(z, dec, pts, far_pts, center_w, g, sign_w, sign_m, dense_w) + lam * (Zs.pow(2).mean() + Zj.pow(2).mean())
        opt.zero_grad(set_to_none=True); L.backward(); opt.step()
        if sch is not None:
            sch.step()
    return Zs.detach(), Zj.detach()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--K", type=float, required=True)
    ap.add_argument("--steps", type=int, default=150000); ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--latent-dim", type=int, default=8); ap.add_argument("--dec-hidden", type=int, default=128)
    ap.add_argument("--dec-layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--lr-code", type=float, default=1e-2)
    ap.add_argument("--lam-code", type=float, default=1e-3); ap.add_argument("--center-w", type=float, default=1.0)
    ap.add_argument("--trees-per-step", type=int, default=4); ap.add_argument("--pts", type=int, default=8192)
    ap.add_argument("--far-pts", type=int, default=2048); ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--keep-band", type=int, default=30000); ap.add_argument("--keep-far", type=int, default=12000)
    ap.add_argument("--sign-w", type=float, default=0.0); ap.add_argument("--sign-m", type=float, default=0.25)
    ap.add_argument("--deg-code", type=int, default=3)
    ap.add_argument("--init", type=Path, default=None, help="Load checkpoint Gen/decoder then train (relearn shape codes from 0)")
    ap.add_argument("--code-noise", type=float, default=0.0,
                    help="Add noise U(-q/2, q/2) to the shape code during training (q = this value) to make the readout robust to quantization (§82.15)")
    ap.add_argument("--datasets", default=""); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--device", default="cuda:6")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device(a.device); a.out.mkdir(parents=True, exist_ok=True); tag = f"rb2_K{a.K:g}"
    dss = set(a.datasets.split(",")) if a.datasets else None
    tr_ids = uids("Train", dss); va_all = uids("Val", dss)
    if a.limit:
        tr_ids = [x for ds in sorted({d for d, _ in tr_ids}) for x in [y for y in tr_ids if y[0] == ds][:a.limit]]
    va_ids = [x for ds in sorted({d for d, _ in va_all}) for x in [y for y in va_all if y[0] == ds][:1]]
    t0 = time.monotonic()
    with Pool(32) as p:
        tr_raw = p.map(_load, [(u, tag, a.keep_band, a.keep_far, a.deg_code) for _, u in tr_ids], chunksize=4)
        va_raw = p.map(_load, [(u, tag, a.keep_band, a.keep_far, a.deg_code) for _, u in va_ids])
    D = a.latent_dim
    train = [Tree(t, dev, D) for t in tr_raw]; val = [Tree(t, dev, D) for t in va_raw]; del tr_raw, va_raw
    by = {}
    for i, t in enumerate(train):
        by.setdefault(t.ds, []).append(i)
    ks, pw = dataset_weights({k: len(v) for k, v in by.items()}, a.temp)
    print(f"Load Train {len(train)} / Val proxy {len(val)} trees, {time.monotonic()-t0:.0f}s; "
          f"GPU VRAM {torch.cuda.memory_allocated(dev)/2**30:.1f} GB", flush=True)
    gen = Gen(0, 7, D).to(dev); dec = Decoder(D, a.dec_hidden, a.dec_layers).to(dev)
    if a.init is not None:
        ck0 = torch.load(a.init, map_location=dev, weights_only=False)
        gen.load_state_dict(ck0["gen"]); dec.load_state_dict(ck0["dec"])
        print(f"from {a.init} (step {ck0['step']})resume training", flush=True)
    codes = [t.new_codes(D, dev) for t in train]
    code_params = []
    for Zs, Zj in codes:
        Zs.requires_grad_(True); Zj.requires_grad_(True); code_params += [Zs, Zj]
    opt = torch.optim.Adam(list(gen.parameters()) + list(dec.parameters()), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    opt_c = torch.optim.Adam(code_params, lr=a.lr_code)
    g = torch.Generator(device=dev).manual_seed(a.seed); hist = []; tl = time.monotonic()
    for st in range(1, a.steps + 1):
        loss = 0.0
        for _ in range(a.trees_per_step):
            ds = ks[int(np.random.choice(len(ks), p=pw))]; i = by[ds][np.random.randint(len(by[ds]))]
            Zs, Zj = codes[i]; t = train[i]
            if a.code_noise > 0:
                q = a.code_noise
                z = t.latent(gen, Zs + (torch.rand_like(Zs) - 0.5) * q, Zj + (torch.rand_like(Zj) - 0.5) * q)
            else:
                z = t.latent(gen, Zs, Zj)
            loss = loss + t.loss(z, dec, a.pts, a.far_pts, a.center_w, g, a.sign_w, a.sign_m) + a.lam_code * (Zs.pow(2).mean() + Zj.pow(2).mean())
        loss = loss / a.trees_per_step
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss step {st}")
        opt.zero_grad(set_to_none=True); opt_c.zero_grad(set_to_none=True); loss.backward()
        opt.step(); opt_c.step(); sch.step()
        if st % 1000 == 0:
            print(f"  step {st:6d} loss {float(loss):.4f}  {(time.monotonic()-tl):.0f} ms/step", flush=True); tl = time.monotonic()
        if st % a.eval_every == 0 or st == a.steps:
            gen.eval(); dec.eval()
            for p in list(gen.parameters()) + list(dec.parameters()):
                p.requires_grad_(False)
            res = {}
            for t in val:
                Zs, Zj = fit_codes(t, gen, dec, 300, a.lr_code, a.pts, a.far_pts, a.center_w, a.lam_code, dev, 0, a.sign_w, a.sign_m)
                res[t.ds] = t.band_err(t.latent(gen, Zs, Zj), dec)
            for p in list(gen.parameters()) + list(dec.parameters()):
                p.requires_grad_(True)
            gen.train(); dec.train()
            J = float(np.mean(list(res.values())))
            torch.save({"gen": gen.state_dict(), "dec": dec.state_dict(), "K": a.K, "latent_dim": D, "dec_hidden": a.dec_hidden,
                        "dec_layers": a.dec_layers, "deg_code": a.deg_code, "feature": "anchor_features_canon", "step": st,
                        "val_proxy": res, "J": J, "args": vars(a) | {"out": str(a.out)}}, a.out / f"shape_{st:06d}.pt")
            hist.append(dict(step=st, J=J, val=res)); (a.out / "history.json").write_text(json.dumps(hist, indent=1))
            print(f"  [Val Proxy] step {st} Fitting shape code for post-thin shell|error| {J:.4f} voxels| " +
                  " ".join(f"{k}:{v:.3f}" for k, v in sorted(res.items())), flush=True)
    print("Training complete", flush=True)


if __name__ == "__main__":
    main()
