#!/usr/bin/env python3
"""Geometry-conditioned Transformer used by the branch content denoiser."""
import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g1_common as C1                                                               # noqa: E402
import g12_common as C2                                                              # noqa: E402

GPU = C1.pin_gpu() if "torch" not in sys.modules else os.environ.get("CUDA_VISIBLE_DEVICES")   # 被 g12_sample.py import 时卡已绑定
import torch                                                                         # noqa: E402
import torch.nn as nn                                                                # noqa: E402
import os as _os                                                # §82.42.43：缺省关掉 Transformer fast path（CUDA + eval + no_grad 下它与训练时的函数不同，§82.42.42.1）
if _os.environ.get("ARBOR_FASTPATH", "0") != "1":              # ARBOR_FASTPATH=1 复现旧行为（不在此处动开关）
    torch.backends.mha.set_fastpath_enabled(False)
import g1_model as GM                                                                # noqa: E402

D5 = C2.OUT / "d5_readnet.pt"


class Geo(GM.G1):
    def __init__(self, cfg, te_d=256, te_layers=4, te_heads=4, readout=False, n_ro_anat=7):
        super().__init__(cfg)
        c = cfg; d = c.d; self.xcfg = dict(te_d=te_d, te_layers=te_layers, te_heads=te_heads, readout=bool(readout))
        self.t_in = nn.Linear(10 + 8 * c.n_sin, te_d); self.t_depth = nn.Embedding(c.max_depth + 1, te_d); self.t_ar = nn.Embedding(GM.AR_N, te_d); self.t_cond = nn.Linear(d, te_d)
        self.t_enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(te_d, te_heads, 4 * te_d, c.drop, "gelu", batch_first=True, norm_first=True), te_layers,
                                           enable_nested_tensor=False)
        self.t_out = nn.Sequential(nn.LayerNorm(te_d), nn.Linear(te_d, d)); self.a_lin = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d))
        self.ro = None
        if readout:
            self.ro = C2.make_readnet(n_ro_anat, self.nk)
            for p in self.ro.parameters():
                p.requires_grad_(False)
            self.ro_lin = nn.Sequential(nn.Linear(C2.NRO, d), nn.GELU(), nn.Linear(d, d)); self.register_buffer("ro_noise", torch.zeros(n_ro_anat, C2.NRO))
        with torch.no_grad():                                                # 子分支数与根数不由本段生成：两个头置零（均匀分布、对数概率为常数），不进损失
            self.h_c.weight.zero_(); self.h_c.bias.zero_(); self.root_head[-1].weight.zero_(); self.root_head[-1].bias.zero_()
        self._se_x = self._f10 = self._an = self._cur = None

    @staticmethod
    def const_logp(nb):
        """采样路径的 logp 里来自置零的两个头的常数：根数 log(1/63) + 每个分支的子分支数 log(1/64)。"""
        return -(math.log(GM.AR_N - 1) + nb * math.log(GM.AR_N))

    def set_topology(self, nchild, an, ds, addr=None):
        """nchild (B, T)：生成顺序的子分支数（位置 0 = 根数，补齐处 0）。算出每个位置的拓扑编码与地址特征并存起来，供随后的 forward / sample 用。"""
        c = self.cfg; B, T = nchild.shape; dev = nchild.device; pos = torch.arange(T, device=dev)[None].expand(B, T)
        nb = nchild.sum(1); valid = pos <= nb[:, None]
        if addr is None:
            A = np.zeros((B, T, 6), np.float32); nc = nchild.cpu().numpy(); nbn = nb.cpu().numpy()
            for x in range(B):
                A[x, :nbn[x] + 1] = C2.addr_from_nchild(nc[x, :nbn[x] + 1])
            addr = torch.as_tensor(A, device=dev)
        gpar = torch.searchsorted((1 + nchild.cumsum(1)).contiguous(), pos.contiguous(), right=True).clamp(max=T - 1)
        f10 = C2.feats10(addr.float()) * valid[..., None]
        dep = torch.where(pos > 0, addr[..., 0].long() + 1, torch.zeros_like(pos)).clamp(max=c.max_depth)
        x = self.t_in(torch.cat([f10, GM.sincos(pos, c.n_sin), GM.sincos(gpar, c.n_sin), GM.sincos(addr[..., 3].long(), c.n_sin), GM.sincos(addr[..., 4].long(), c.n_sin)], -1)) \
            + self.t_depth(dep) + self.t_ar(nchild.clamp(max=GM.AR_N - 1)) + self.t_cond(self.cond(an, ds))[:, None]
        h = self.t_enc(x, src_key_padding_mask=~valid)
        self._se_x = (self.t_out(h) + self.a_lin(f10)) * valid[..., None]; self._f10 = f10; self._an = an

    def struct_emb(self, pos, ppos, depth, sib, nsib, rootid, pend):
        s = super().struct_emb(pos, ppos, depth, sib, nsib, rootid, pend); self._cur = pos
        x = self._se_x if pos.dim() == 2 else self._se_x[torch.arange(pos.shape[0], device=pos.device), pos]
        return s + x.to(s.dtype)

    def content_emb(self, kidx, g, zt, nchild):
        ce = super().content_emb(kidx, g, zt, nchild)
        if self.ro is None:
            return ce
        if kidx.dim() == 2:
            f10 = self._f10; an = self._an[:, None].expand_as(kidx)
        else:
            f10 = self._f10[torch.arange(kidx.shape[0], device=kidx.device), self._cur]; an = self._an
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            r = self.ro(kidx, g.float(), zt.float(), f10.float(), an)
            if self.training:
                r = r + torch.randn_like(r) * self.ro_noise[an]
        return ce + (self.ro_lin(r) * (kidx != self.nk)[..., None]).to(ce.dtype)

    def forward(self, b, return_ctx=False):
        self.set_topology(b["nchild"], b["an"], b["ds"], b.get("addr"))
        o = super().forward(b, return_ctx)
        if return_ctx:
            return o
        o["lp_c"] = torch.zeros_like(o["lp_c"]); o["lp_root"] = torch.zeros_like(o["lp_root"])
        return o
