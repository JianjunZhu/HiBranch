#!/usr/bin/env python3
"""Cosine schedule, denoiser base class and DDIM sampling grid."""
import argparse, copy, json, math, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g1_common as C1                                                               # noqa: E402
import g12_common as C2                                                              # noqa: E402

GPU = C1.pin_gpu() if "torch" not in sys.modules else os.environ.get("CUDA_VISIBLE_DEVICES")   # The node is bound when g13_sample.py is imported
import torch                                                                         # noqa: E402
import torch.nn as nn                                                                # noqa: E402
import g1_model as GM                                                                # noqa: E402
import g12_geo as GE                                                                 # noqa: E402

OUT = C1.OUT / "g13"
D = 1 + GM.P                                                                         # Dimension per branch: k + yq×24
TD = 1000                                                                            # diffusion steps
NFQ = 9                                                                              # Noisy Fourier frequency counts (2^0 ... 2^8)
LN2 = math.log(2)


# ------------------------------------------------------------------------------------------------
# Noise table
# ------------------------------------------------------------------------------------------------
class Sched:
    """Cosine noise table. subscript t = 0..T (t = 0 means no noise: α_0 = 1); all float64, placed on dev."""

    def __init__(self, dev, T=TD, s=0.008):
        x = np.arange(T + 1, dtype=np.float64) / T; f = np.cos((x + s) / (1 + s) * np.pi / 2) ** 2
        beta = np.concatenate([[0.0], np.clip(1 - f[1:] / f[:-1], 0, 0.999)]); ab = np.cumprod(1 - beta)
        abp = np.concatenate([[1.0], ab[:-1]])                                # ᾱ_{t−1}
        with np.errstate(divide="ignore", invalid="ignore"):
            wA = abp * beta / (2 * (1 - ab) * (1 - abp))                      # ½(SNR_{t−1} − SNR_t), t ≥ 2 is defined
            bt = beta * (1 - abp) / (1 - ab)                                  # Posterior variance β̃_t
            c1 = np.sqrt(abp) * beta / (1 - ab)
            wB = c1 ** 2 / (2 * beta); cB = 0.5 * (np.log(beta / bt) + bt / beta - 1)   # Variance taken at β_t: constant per dimension + SE coefficient
        for a in (wA, wB, cB):
            a[:2] = 0.0
        self.T = T; self.np = dict(beta=beta, ab=ab, wA=wA, wB=wB, cB=cB)
        t64 = lambda a: torch.as_tensor(a, dtype=torch.float64, device=dev)
        self.ab = t64(ab); self.sa = t64(np.sqrt(ab)); self.sn = t64(np.sqrt(1 - ab)); self.beta = t64(beta); self.wA = t64(wA); self.wB = t64(wB); self.cB = t64(cB)


# ------------------------------------------------------------------------------------------------
# Denoising network
# ------------------------------------------------------------------------------------------------
class Denoiser(GE.Geo):
    DROP = ("root_head", "e_k", "e_c", "c_in", "par_cq", "query", "norm_q", "q_par", "q_prev", "i_pos", "i_ctx", "i_k", "i_g", "i_wz", "i_bz", "inner", "norm_i",
            "h_k", "h_c", "h_y")

    def __init__(self, cfg, x_mean, x_std, te_d=256, te_layers=4, te_heads=4, nfq=NFQ, t_sin=64):
        super().__init__(cfg, te_d=te_d, te_layers=te_layers, te_heads=te_heads, readout=False)
        for n in self.DROP:                                                  # Component dedicated to autoregression
            delattr(self, n)
        d = cfg.d; self.nfq = nfq; self.t_sin = t_sin
        self.xcfg = dict(x_mean=[float(v) for v in x_mean], x_std=[float(v) for v in x_std], te_d=te_d, te_layers=te_layers, te_heads=te_heads, nfq=nfq, t_sin=t_sin)
        self.register_buffer("xm", torch.tensor(self.xcfg["x_mean"], dtype=torch.float32)); self.register_buffer("xs", torch.tensor(self.xcfg["x_std"], dtype=torch.float32))
        self.x_in = nn.Sequential(nn.Linear(D * (1 + 2 * nfq), d), nn.GELU(), nn.Linear(d, d))
        self.t_mlp = nn.Sequential(nn.Linear(2 * t_sin, d), nn.GELU(), nn.Linear(d, d)); self.t_blk = nn.ModuleList([nn.Linear(d, d) for _ in self.content])
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, D))
        with torch.no_grad():
            self.head[-1].weight.zero_(); self.head[-1].bias.zero_()

    def x0_of(self, b):
        """Integer in batch → standardized x_0 (B, T, 25) (float32; position 0 and padding are 0) and branch mask (B, T, 1)."""
        T = b["nchild"].shape[1]; m = (b["valid"] & (torch.arange(T, device=b["valid"].device)[None] > 0))[..., None]
        x = torch.cat([b["k"][..., None].float(), b["yq"].float()], -1)
        return (x - self.xm) / self.xs * m, m

    def to_int(self, x):
        """standardized x_0 → integer (k (B, T), yq (B, T, 24)), rounded and truncated to support."""
        v = torch.round(x.double() * self.xs.double() + self.xm.double()).long()
        return v[..., 0].clamp(-self.cfg.kmax, self.cfg.kmax), v[..., 1:].clamp(-GM.YQ_S, GM.YQ_S)

    def bounds(self):
        """Support bounds in standardized units (25,)."""
        hi = torch.cat([torch.full((1,), float(self.cfg.kmax), device=self.xm.device), torch.full((GM.P,), float(GM.YQ_S), device=self.xm.device)])
        return ((-hi - self.xm) / self.xs).double(), ((hi - self.xm) / self.xs).double()

    def forward(self, b, xt, t):
        """b: g12_common.collate's batch (k / yq not used); xt (B, T, 25) noisy standardized code; t (B,) integer 1..T → v̂ (B, T, 25) (fp32)."""
        c = self.cfg; nchild, gpar, valid = b["nchild"], b["gpar"], b["valid"]; B, T = nchild.shape; dev = nchild.device
        pos = torch.arange(T, device=dev)[None].expand(B, T)
        self.set_topology(nchild, b["an"], b["ds"], b.get("addr"))
        nsib = nchild.gather(1, gpar); pend = 1 + (nchild.cumsum(1) - nchild) - pos
        se = self.struct_emb(pos, gpar, b["depth"], b["sib"], nsib, b["rootid"], pend.clamp(min=0))
        br = (valid & (pos > 0))[..., None]
        with torch.autocast("cuda", enabled=False):
            f = GM.fourier(xt.float(), self.nfq).flatten(-2) * br
        ce = self.c_mix(self.x_in(f)) * br                                   # No content at superroot and padding location
        cpar = ce.gather(1, gpar[..., None].expand(B, T, c.d))
        te = self.t_mlp(GM.sincos(t, self.t_sin))
        x = ce + se + self.cond(b["an"], b["ds"])[:, None] + self.par_c(cpar) + te[:, None]
        mask = valid[:, None, None, :]                                       # Full attention: mask only padding positions
        for blk, tl in zip(self.content, self.t_blk):
            x = blk(x + tl(te)[:, None].to(x.dtype), mask=mask)
        with torch.autocast("cuda", enabled=False):
            return self.head(self.norm_c(x.float()))


# ------------------------------------------------------------------------------------------------
# forward step, variational upper bound, sampling
# ------------------------------------------------------------------------------------------------


def ddim_steps(S, T=TD):
    return [int(t) for t in np.unique(np.round(np.linspace(1, T, S)).astype(np.int64))[::-1]]


# ------------------------------------------------------------------------------------------------
# training
# ------------------------------------------------------------------------------------------------
