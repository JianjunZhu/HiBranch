#!/usr/bin/env python3
"""阶数自适应的逐分支神经编码器：三种「学会用多少阶」的机制，同口径对照。

## 为什么要有这个脚本

EXPERIMENT_LOG 41.1 测得**逐分支动态阶**在三种解剖上全面优于任何固定阶，且更省比特；
EVIDENCE 63.1 又在 VesselTok 的任务上测得本方法唯一输掉的解剖是 COSTA（脑血管）——
而 COSTA 恰恰是阶数需求最高的那一类（deg 2 残差 0.20 个管半径，气道只有 0.11）。
但这两处的动态阶都来自**显式 RDO 的穷举搜索**，学习码的码宽恒为 16 维、
增益单元只调精度不调阶（EXPERIMENT_LOG 36）。本脚本把阶数放进**学习**的部分。

前置条件是换基：单项式基下 deg 8 的系数幅度是 Bernstein 的 1187 倍（实测，20 例 6028 分支），
量化会摧毁高阶项之间的抵消，于是编码器只会（正确地）拒绝用高阶。Bernstein 是单位分解，
误差逐点不放大，且控制点同量纲——见 `curve_basis.py`。

## 三种机制（预注册于 EXPERIMENT_LOG 41.4，此处实现）

码被切成 `G` 组，第 k 组负责「从 d(k-1) 阶到 d(k) 阶」的细节（`LADDER` 是阶数梯子）。

| 模式 | 谁决定用几组 | 结构 | 边信息 |
|---|---|---|---|
| `A` | 编码器的一个小头，端到端学（Gumbel 直通） | **前缀**（用 0..o 组） | 阶数符号，树上下文分类熵模型 |
| `B` | **解码端在测试时按率失真搜索**，不学 | **前缀** | 同上，但熵模型在码本冻结后单独拟合 |
| `C` | 编码器的一个小头 | **任意子集**（逐组开关） | G 个 Bernoulli，同样树上下文 |
| `fixed` | 不决定，全开（或 `--fixed-level` 固定一个前缀） | — | 无 |

`A` vs `B` 问的是「编码器预测」还是「解码端搜索」；`A` vs `C` 问的是「前缀（真·阶数）」
还是「自由子集（只是稀疏）」。`fixed` 是同基同阶下的对照。

**更正 41.4 的一处说法**：该表写 B「阶数无需额外边信息」。不成立——逐分支的截断点仍须让
解码端知道。只有当截断是**全局**的（整棵树同一个 k）才免边信息，而那就失去了逐分支自适应。
B 的真正区别是决策发生在**测试时**、不需要重训就能换 λ，不是免费。本脚本按实际做法计费。

## 纪律

`basis`、`deg`、`ladder`、`mode` 全部随 rep 或 checkpoint args 走，没有模块级开关——
EVIDENCE 56 记录了模块级可变状态在 import 边界静默退回默认值的八处实例。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import os as _os                                                # §82.42.43：缺省关掉 Transformer fast path（CUDA + eval + no_grad 下它与训练时的函数不同，§82.42.42.1）
if _os.environ.get("ARBOR_FASTPATH", "0") != "1":              # ARBOR_FASTPATH=1 复现旧行为（不在此处动开关）
    torch.backends.mha.set_fastpath_enabled(False)
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tree_codec_net2 import (FactorizedPrior, TreeContextPrior, addresses,   # noqa: E402
                             quantise)
from curve_basis import BERN, design                                          # noqa: E402

LADDER = (0, 1, 2, 3, 5, 8)          # 与 `vt_rdo.MODES` 的阶数梯子一致，便于与显式 RDO 对照
LN2 = math.log(2.0)


# =================================================================================================
# 数据
# =================================================================================================
def load_rep(f):
    """读 `prep_graph_bank.py --basis bern --ladder ...` 产出的 npz。"""
    d = np.load(f)
    r = {k: d[k] for k in d.files}
    r["deg"], r["rdeg"], r["n_branch"] = int(r["deg"]), int(r["rdeg"]), int(r["n_branch"])
    r["basis"] = str(r["basis"])
    # 阶梯只有逐级监督（`--aux-nest > 0`）、mode B 的前缀语义、`--target-level` 才用得到。
    # 固定阶臂（本文最终配置）完全不需要，故这里不强制要求——消融里要比较 deg 2 的库，
    # 而 deg 2 的库装不下 (0,1,2,3,5,8) 这套阶梯。是否真的需要由 main() 按模式断言。
    r["ladder"] = tuple(int(x) for x in r["ladder"]) if "curve_ladder" in r else None
    r["_file"] = f
    return r


def rows(r):
    """一棵树的逐分支特征矩阵 (n_branch, feat)：曲线块 + 对数半径块。"""
    return np.concatenate([r["curve"], r["rprof"]], 1)


def ladder_rows(r, k):
    """第 k 级的同形状特征：曲线取该级，**半径块不随阶梯变**（rdeg 恒为 1）。"""
    return np.concatenate([r["curve_ladder"][:, k, :], r["rprof"]], 1)


def precompute(r, mu, sd, deg, rdeg, n_level):
    """一次算好逐树的归一化特征、阶梯目标、地址与毫米权重，训练时只做拼接。

    每步重算这些会让 Python 侧成为瓶颈（每步 ~2700 行的 numpy 循环）。
    """
    n = r["n_branch"]
    r["_x"] = ((rows(r) - mu) / sd).astype(np.float32)
    r["_xl"] = (np.stack([(ladder_rows(r, k) - mu) / sd for k in range(n_level)]).astype(np.float32)
                if r.get("ladder") is not None else None)
    A = np.zeros((n, 7), np.float32)
    A[:, :6] = addresses(r["arity"], r["parent_idx"])[:n]
    A[:, 6] = np.asarray(r["parent_idx"][:n], np.float32)
    r["_A"] = A
    t = np.linspace(0.0, 1.0, 32)
    rbar = np.exp(np.clip(design(t, rdeg, BERN) @ r["rprof"][:n].T, -6, 6)).mean(0)
    cur = np.full(3 * (deg + 1), 1.0 / (deg + 1.0))
    rad = np.full(rdeg + 1, 1.0 / (rdeg + 1.0))
    r["_w"] = (np.concatenate([np.tile(cur, (n, 1)), rbar[:, None] * rad[None, :]], 1)
               * sd[None, :]).astype(np.float32)
    return r


def pack(reps, dev, levels=()):
    """(x, xl, A, mask, w)。`x` 恒为最高阶目标；`xl` 是 (B, len(levels), L, feat)，空则为 None。

    `x` 与 `xl` 分开：**评估永远对最高阶目标测**，否则固定低阶臂会被拿它自己的低阶拟合
    当真值，报出一个与其他臂不可比的漂亮数字。
    """
    B = len(reps); L = max(r["n_branch"] for r in reps); D = reps[0]["_x"].shape[1]
    x = torch.zeros(B, L, D); A = torch.zeros(B, L, 7); w = torch.zeros(B, L, D)
    mk = torch.zeros(B, L, dtype=torch.bool)
    xl = torch.zeros(B, len(levels), L, D) if levels else None
    for b, r in enumerate(reps):
        n = r["n_branch"]
        x[b, :n] = torch.from_numpy(r["_x"]); A[b, :n] = torch.from_numpy(r["_A"])
        w[b, :n] = torch.from_numpy(r["_w"]); mk[b, :n] = True
        for j, k in enumerate(levels):
            xl[b, j, :n] = torch.from_numpy(r["_xl"][k])
    return (x.to(dev), None if xl is None else xl.to(dev), A.to(dev), mk.to(dev), w.to(dev))


# =================================================================================================
# 边信息的熵模型
# =================================================================================================
class SymbolPrior(nn.Module):
    """p(符号 | 地址, 父分支的符号)。`kind="cat"` 是 G 选 1，`kind="bern"` 是 G 个独立开关。

    上下文与 `TreeContextPrior` 同构（父分支先于子分支出现在 DFS 序里，教师强制一次并行算完），
    所以阶数符号与码走同一套树上下文，不是拿一个更弱的模型给边信息打折。
    """

    def __init__(self, G, d_addr, kind, hidden=128):
        super().__init__()
        self.G, self.kind = G, kind
        self.net = nn.Sequential(nn.Linear(G + d_addr, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, G))
        self.root = nn.Parameter(torch.zeros(G))

    def logits(self, sym, A, addr):
        par = A[..., 6].long(); has = par >= 0
        idx = par.clamp(min=0)[..., None].expand(-1, -1, self.G)
        ctx = torch.gather(sym, 1, idx) * has[..., None]
        lg = self.net(torch.cat([ctx, addr], -1))
        return torch.where(has[..., None], lg, self.root.view(1, 1, -1).expand_as(lg))

    def bits(self, sym, A, addr, mask):
        lg = self.logits(sym, A, addr)
        if self.kind == "cat":
            b = -(sym * F.log_softmax(lg, -1)).sum(-1) / LN2
        else:
            b = (F.binary_cross_entropy_with_logits(lg, sym, reduction="none") / LN2).sum(-1)
        return (b * mask).sum()


# =================================================================================================
# 编解码器
# =================================================================================================
class OrderCodec(nn.Module):
    """逐分支码分成 G 组；`mode` 决定哪些组被传输。

    躯干与 `tree_codec_net2.Codec2` 的 per-branch 臂同构（集合编码器 -> 逐分支码 ->
    地址条件解码器），只有两处不同：特征宽度来自参数而非模块常量，以及多出来的门控与其熵模型。
    """

    def __init__(self, feat, d=256, layers=4, heads=8, drop=0.1, G=6, grp=4,
                 mode="fixed", entropy="tree-context", use_gain=True):
        super().__init__()
        self.feat, self.G, self.grp, self.P = feat, G, grp, G * grp
        self.mode, self.entropy, self.use_gain = mode, entropy, use_gain
        blk = lambda: nn.TransformerEncoderLayer(d, heads, 4 * d, drop, "gelu",
                                                 batch_first=True, norm_first=True)
        self.addr = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d))
        self.geo_in = nn.Linear(feat, d)
        self.enc = nn.TransformerEncoder(blk(), layers)
        self.to_pb = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, self.P))
        self.gain = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.to_ord = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, G))
        self.from_pb = nn.Linear(self.P, d)
        self.dec_self = nn.ModuleList([blk() for _ in range(layers)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, feat))
        self.prior = FactorizedPrior(self.P)
        self.ctx_prior = TreeContextPrior(self.P, d)
        self.sym_prior = SymbolPrior(G, d, "bern" if mode == "C" else "cat")
        # 前缀掩码 PRE[k] = 前 k+1 组为 1，(G, P)
        pre = torch.zeros(G, self.P)
        for k in range(G):
            pre[k, : (k + 1) * grp] = 1.0
        self.register_buffer("PRE", pre)

    # ---------------------------------------------------------------------------------------
    def embed_addr(self, A):
        d, s, ar, sz, i, n = [A[..., k] for k in range(6)]
        return self.addr(torch.stack(
            [d / 16.0, s / 4.0, ar / 4.0, torch.log1p(sz) / 6.0, i / n.clamp(min=1),
             torch.log1p(n) / 7.0, torch.sin(d), torch.cos(d),
             torch.sin(i / 32.0), torch.cos(i / 32.0)], -1))

    def encode(self, x, A, mask):
        """返回 (码, 逐分支对数增益, 阶数 logits)。量化**不在这里做**——门控要先定。"""
        h = self.enc(self.geo_in(x) + self.embed_addr(A), src_key_padding_mask=~mask)
        y = self.to_pb(h) * mask[..., None]
        # 增益单元本身就是一种**逐分支率分配**（Cui et al. CVPR 2021），与阶数门控是两条
        # 互相替代的路径。`use_gain=False` 的消融臂把它关掉，才能分清「自适应阶数有没有用」
        # 与「已经有一条更好训的连续分配通道所以门控多余」。
        g = self.gain(h).clamp(-4.0, 4.0) if self.use_gain else torch.zeros_like(y[..., :1])
        return y, g, self.to_ord(h)

    def quantise_with_gain(self, y, g, mask):
        return quantise(y * torch.exp(g), self.training) * mask[..., None]

    def decode(self, yq, g, dim_mask, A, mask):
        zc = (yq * dim_mask) * torch.exp(-g)          # 门控在**除回增益之前**：没传的组就是 0
        h = self.embed_addr(A) + self.from_pb(zc)
        for sa in self.dec_self:
            h = sa(h, src_key_padding_mask=~mask)
        return self.head(h)

    def code_bits(self, yq, A, mask, dim_mask):
        """**只用解码端拿得到的东西做上下文。**

        `TreeContextPrior` 用 `gather(y, parent)` 取父分支的码做上下文。若传入完整的 `yq`，
        上下文里就含有父分支**没有被传输**的那些维——解码端根本没有它们，于是这个码率
        是用解码端不存在的信息压出来的，系统性偏低。传 `yq * dim_mask` 之后，
        被传输的维数值不变（掩码处为 1），未传输的维在上下文里归零，与解码端一致。
        """
        ad = self.embed_addr(A)
        tx = yq * dim_mask
        if self.entropy == "tree-context":
            return self.ctx_prior.bits(tx, A, ad, mask, dim_mask)
        return self.prior.bits(tx, mask, dim_mask)

    # ---------------------------------------------------------------------------------------
    def gate(self, ord_logits, A, mask, tau=1.0, force=None):
        """返回 (逐维掩码 (B,L,P), 边信息比特, 符号张量)。

        训练用直通估计：前向是硬的（真的把组关掉），反向走软的梯度。
        """
        ad = self.embed_addr(A)
        if self.mode == "fixed":
            k = self.G - 1 if force is None else int(force)
            m = self.PRE[k].view(1, 1, -1).expand(*ord_logits.shape[:2], -1)
            z = torch.zeros((), device=ord_logits.device)
            return m, z, torch.zeros_like(ord_logits)
        if self.mode in ("A", "B"):
            if self.mode == "B":
                # 训练时每个分支随机抽一个前缀长度，逼出嵌套性质；测试时由 RD 搜索给 force
                if force is None:
                    idx = torch.randint(0, self.G, ord_logits.shape[:2], device=ord_logits.device)
                elif torch.is_tensor(force):
                    idx = force
                else:
                    idx = torch.full(ord_logits.shape[:2], int(force), device=ord_logits.device,
                                     dtype=torch.long)
                sym = F.one_hot(idx, self.G).to(ord_logits.dtype)
            elif force is not None:
                idx = (force if torch.is_tensor(force)
                       else torch.full(ord_logits.shape[:2], int(force),
                                       device=ord_logits.device, dtype=torch.long))
                sym = F.one_hot(idx, self.G).to(ord_logits.dtype)
            elif self.training:
                sym = F.gumbel_softmax(ord_logits, tau=tau, hard=True, dim=-1)
            else:
                sym = F.one_hot(ord_logits.argmax(-1), self.G).to(ord_logits.dtype)
            m = sym @ self.PRE                                   # 前缀掩码，梯度经 sym 回流
            return m, self.sym_prior.bits(sym, A, ad, mask), sym
        # mode C：逐组独立开关，任意子集
        if force is not None:
            sym = (force.to(ord_logits.dtype) if torch.is_tensor(force)
                   else self.PRE[int(force)].view(1, 1, -1).expand(*ord_logits.shape[:2], -1))
        else:
            pr = torch.sigmoid(ord_logits)
            hard = (pr > 0.5).to(pr.dtype)
            sym = hard + pr - pr.detach() if self.training else hard
        m = sym.repeat_interleave(self.grp, -1)
        return m, self.sym_prior.bits(sym.clamp(0, 1), A, ad, mask), sym


# =================================================================================================
# 训练
# =================================================================================================
def wl1(pred, tgt, w, mask):
    """毫米口径的逐维加权 smooth-l1。"""
    e = (pred - tgt) * w
    return (F.smooth_l1_loss(e, torch.zeros_like(e), beta=0.05, reduction="none")
            * mask[..., None]).sum() / mask.sum().clamp(min=1)




def _rd_force(model, rep, dev, G, lam):
    """训练期就能用的逐分支 RD 选阶：与训练后 `rd_choose` 同一判据，
    只是包成模块级函数，好让 `evaluate` 在选检查点时也能用（`--b-select rd`）。"""
    x, _, A, mk, w = pack([rep], dev)
    was = model.training; model.eval()
    with torch.no_grad():
        y, g, _ = model.encode(x, A, mk)
        yq = model.quantise_with_gain(y, g, mk)
        ad = model.embed_addr(A)
        Js = []
        for k in range(G):
            mkk = model.PRE[k].view(1, 1, -1).expand_as(yq)
            out = model.decode(yq, g, mkk, A, mk)
            e = (out - x) * w
            D = F.smooth_l1_loss(e, torch.zeros_like(e), beta=0.05, reduction="none").sum(-1)
            Js.append(D + lam * _per_branch_bits(model, yq * mkk, A, ad, mk, mkk))
        out = torch.stack(Js, 0).argmin(0)
    model.train(was)
    return out


def _per_branch_bits(model, yq, A, ad, mask, dim_mask):
    """逐分支比特 (B, L)：RD 搜索必须逐分支比较，整树求和会把所有分支绑在一起选同一个阶。"""
    if model.entropy == "tree-context":
        par = A[..., 6].long(); has = par >= 0
        idx = par.clamp(min=0)[..., None].expand(-1, -1, model.P)
        ctx = torch.gather(yq, 1, idx) * has[..., None]
        h = model.ctx_prior.net(torch.cat([ctx, ad], -1))
        mu_, ls = h.chunk(2, -1)
        r = model.ctx_prior.root.view(1, 1, -1).expand(*yq.shape[:2], -1)
        mu_ = torch.where(has[..., None], mu_, r[..., :model.P])
        ls = torch.where(has[..., None], ls, r[..., model.P:])
        sdv = F.softplus(ls) + 1e-3
        nrm = torch.distributions.Normal(mu_, sdv)
        pp = (nrm.cdf(yq + 0.5) - nrm.cdf(yq - 0.5)).clamp(min=1e-9)
    else:
        v = yq.permute(2, 0, 1).reshape(model.P, 1, -1)
        pp = (model.prior._cdf(v + 0.5) - model.prior._cdf(v - 0.5)).clamp(min=1e-9)
        pp = pp.reshape(model.P, *yq.shape[:2]).permute(1, 2, 0)
    return (-torch.log2(pp) * dim_mask).sum(-1) * mask
