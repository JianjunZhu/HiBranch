#!/usr/bin/env python3
"""G1（EXPERIMENT_LOG §82.42.30）的模型：按分支顺序的自回归 Transformer，生成每棵树的 (子分支数, 增益符号 k, 24 维几何码 yq)。

序列（见 g1_common）：位置 0 = 虚拟超根（只有一个字段：根数），位置 1..nb = 分支，按深度逐层、层内按父分支顺序再按兄弟序。
联合分布的分解：p(根数 | 条件) · ∏_i p(k_i, yq_i[0..23], 子分支数_i | 位置 < i 的全部内容, 条件)，分支内 26 个字段再逐个自回归。

外层（分支级，一个分支一个 token）
  内容流   token_j = 内容(k_j, yq_j, 子分支数_j) + 结构(j) + 父分支内容 + 条件；因果自注意力（full：看 ≤ j 的全部位置；
           ancestors：只看祖先链与自己）→ H_j。
  查询流   生成位置 i 之前，i 的结构量已由前面的子分支数确定：父分支指针、深度、兄弟序、兄弟总数、所属的根、已生成数与待生成数。
           q_i = 结构(i) + 父分支内容 + H_父 +（full）H_{i−1} + 条件，再对 H_{<i}（full）或 H_{祖先}（ancestors）做交叉注意力 → ctx_i。
           这样「该看谁」由 i 自己的结构量去查，而不是让上一个 token 去猜下一个分支是谁。
  结构量   深度、兄弟序、兄弟总数、根序号用查表嵌入；生成位置、父分支位置、两者之差、待生成数用正弦特征。
           码流的 6 个地址量里只有深度与兄弟序在生成时已知（子树大小、码流编号、总分支数都依赖尚未生成的部分），不能用。
           ancestors 模式下，依赖其他分支的量（生成位置、父位置、位置差、待生成数）一律不给，注意力只看祖先链。
内层（分支内，26 个字段：k、yq×24、子分支数；子分支数在最后）
  小的因果 Transformer：token_t = 字段位置嵌入 + ctx_i + 上一个字段的取值；输出 k 的分类分布（2·kmax+1 类）、
  yq 每一维的离散化 logistic 混合、子分支数的分类分布（64 类）。
  yq 的分布在 z = yq·e^{−g}（g = Δ·k，编解码器解码端的输入空间）里参数化：混合分布定义在 z̃ = (z − m)/s 上（m、s 是训练集逐维
  均值与标准差，固定的仿射变换，只为数值条件），整数 n 的概率 = 混合 CDF 在 [(n−½)e^{−g}, (n+½)e^{−g}) 上的增量；
  两端的整数（±4095）各吃掉一侧的尾部，所以在支撑内归一。
条件：解剖嵌入 + 数据集嵌入（0 号 = 不给数据集；训练时以 10% 概率换成 0 号）。
根数：由条件经一个小 MLP 给出 1..63 的分类分布（记在位置 0 的子分支数里）。
采样（Sampler）：与训练同一套权重的增量版（逐层缓存 K / V），多棵树对齐在同一生成位置上成批前进；温度 τ：分类取 p^(1/τ)，
  混合分量的尺度乘 τ（混合权重不动）；随机数由调用方逐树给定（与批的组成无关）。force 给定符号时不抽样、只累计对数概率，
  用来核对增量路径与教师强制路径的对数似然一致。
"""
import math
from dataclasses import dataclass, asdict, field

import torch
import torch.nn as nn
import torch.nn.functional as F

P = 24                      # 几何码维数
NF = P + 2                  # 每分支字段数
AR_N = 64                   # 子分支数支撑 0..63
YQ_S = 4095                 # 几何码支撑 ±4095
NU = 2 * P + 2              # 每分支用的均匀随机数个数：k 1 个、yq 每维 2 个（分量、分量内）、子分支数 1 个
Z_CLIP = 30.0               # 输入特征里 z̃ 的截断（只影响喂给网络的特征，不影响概率）
LS_MIN, LS_MAX = -9.0, 6.0  # 混合分量 log 尺度（z̃ 单位）的范围


@dataclass
class Cfg:
    d: int = 384; heads: int = 8; n_content: int = 8; n_query: int = 2
    d_in: int = 256; heads_in: int = 4; n_inner: int = 4
    drop: float = 0.1; n_mix: int = 10; n_fourier: int = 4; n_sin: int = 24
    context: str = "full"                                   # full | ancestors
    kmax: int = 129; delta: float = 1.0 / 32
    anats: list = field(default_factory=list); datasets: list = field(default_factory=list)   # 数据集下标 = 列表位置 + 1（0 = 不给）
    z_mean: list = field(default_factory=lambda: [0.0] * P); z_std: list = field(default_factory=lambda: [1.0] * P)
    max_depth: int = 256; max_root: int = 16

    def to_dict(self):
        return asdict(self)


def sincos(x, n, base=5000.0):
    """整数量 → 2n 维正弦特征（频率 1 … 1/base）。"""
    f = torch.exp(-math.log(base) * torch.arange(n, device=x.device, dtype=torch.float32) / max(n - 1, 1))
    a = x.float()[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1)


def fourier(x, nf):
    """实数量 → [x, sin(2^f x), cos(2^f x)]，f = 0..nf−1。"""
    x = x.float().clamp(-Z_CLIP, Z_CLIP); out = [x[..., None]]
    for f in range(nf):
        out += [torch.sin((2.0 ** f) * x)[..., None], torch.cos((2.0 ** f) * x)[..., None]]
    return torch.cat(out, -1)


class Attn(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads; self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d); self.o = nn.Linear(d, d)

    def split(self, x):
        return x.view(x.shape[0], x.shape[1], self.h, -1).transpose(1, 2)

    def forward(self, xq, xkv, mask=None, causal=False):
        y = F.scaled_dot_product_attention(self.split(self.q(xq)), self.split(self.k(xkv)), self.split(self.v(xkv)),
                                           attn_mask=mask, is_causal=causal and mask is None)
        return self.o(y.transpose(1, 2).reshape(xq.shape))


class Block(nn.Module):
    """pre-norm 块。cross = False：自注意力；cross = True：对记忆（内容流的 H）做交叉注意力。"""

    def __init__(self, d, heads, drop, cross=False):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.attn = Attn(d, heads); self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)); self.drop = nn.Dropout(drop)
        self.nk = nn.LayerNorm(d) if cross else None

    def forward(self, x, mem=None, mask=None, causal=False):
        h = self.n1(x)
        x = x + self.drop(self.attn(h, h if mem is None else self.nk(mem), mask, causal))
        return x + self.drop(self.ff(self.n2(x)))

    # ---- 增量版（采样）：x (B, d) 是当前位置的 token；K / V 预分配为 (B, heads, T, d/heads) ----
    def kv(self, tok):
        a = self.attn; h = self.n1(tok) if self.nk is None else self.nk(tok)
        return a.split(a.k(h)[:, None])[:, :, 0], a.split(a.v(h)[:, None])[:, :, 0]

    def step(self, x, K, V, n, mask=None):
        """对 K / V 的前 n 个位置做注意力（自注意力时调用方已把当前位置写进缓存）。mask：(B, n) 布尔，True = 可看。"""
        a = self.attn; q = a.split(a.q(self.n1(x))[:, None])
        y = F.scaled_dot_product_attention(q, K[:, :, :n], V[:, :, :n], attn_mask=None if mask is None else mask[:, None, None, :])
        x = x + a.o(y.transpose(1, 2).reshape(x.shape))
        return x + self.ff(self.n2(x))


def mix_logprob(par, n, step, m, s, n_mix):
    """离散化 logistic 混合的对数概率。par (..., 3·n_mix)：权重 logit、均值、log 尺度（z̃ 单位）；n：整数 yq (...,)；
    step = e^{−g} (...,)；m、s：z̃ = (z − m)/s 的逐维常数（可广播到 n）。支撑 ±YQ_S，两端各吃一侧尾部。"""
    par = par.float(); lw, mu, ls = par[..., :n_mix], par[..., n_mix:2 * n_mix], par[..., 2 * n_mix:].clamp(LS_MIN, LS_MAX)
    nf = n.float(); inv = torch.exp(-ls)
    a = (((nf + 0.5) * step - m) / s)[..., None]; b = (((nf - 0.5) * step - m) / s)[..., None]
    a = (a - mu) * inv; b = (b - mu) * inv; mid = 0.5 * (a + b)
    left = mid < 0                                           # 用靠近尾部一侧的 log σ，避免 1 − 1 相消
    A = torch.where(left, F.logsigmoid(a), F.logsigmoid(-b)); Bv = torch.where(left, F.logsigmoid(b), F.logsigmoid(-a))
    exact = A + torch.log(-torch.expm1(-(A - Bv).clamp(min=1e-7)))
    approx = -mid - 2.0 * F.softplus(-mid) + torch.log((a - b).clamp(min=1e-30))   # 分量内很窄的格子：密度 × 宽度（中点法）
    ld = torch.where((a - b) > 1e-2, exact, approx)
    ld = torch.where((n == -YQ_S)[..., None], F.logsigmoid(a), ld)
    ld = torch.where((n == YQ_S)[..., None], F.logsigmoid(-b), ld)
    return torch.logsumexp(F.log_softmax(lw, -1) + ld, -1)


def cat_sample(logits, u, tau):
    """分类分布按 p^(1/τ) 抽样（逆 CDF，u ∈ [0,1)）→ (下标, 该下标在 τ = 1 下的对数概率)。"""
    lp = F.log_softmax(logits.double(), -1); p = torch.softmax(lp / tau, -1)
    idx = (p.cumsum(-1) < u[:, None]).sum(-1).clamp(max=logits.shape[-1] - 1)
    return idx, lp.gather(-1, idx[:, None])[:, 0]


class G1(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = c = cfg; d, di = c.d, c.d_in; self.nk = 2 * c.kmax + 1; ff = 1 + 2 * c.n_fourier
        self.register_buffer("zm", torch.tensor(c.z_mean, dtype=torch.float32)); self.register_buffer("zs", torch.tensor(c.z_std, dtype=torch.float32))
        # 条件
        self.e_an = nn.Embedding(len(c.anats), d); self.e_ds = nn.Embedding(len(c.datasets) + 1, d)
        self.root_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, AR_N - 1))          # 根数 1..63
        # 内容
        self.e_k = nn.Embedding(self.nk + 1, d); self.e_c = nn.Embedding(AR_N, d)                    # k 的最后一个下标 = 超根（无 k）
        self.c_in = nn.Sequential(nn.Linear(P * ff + 1, d), nn.GELU(), nn.Linear(d, d))
        self.c_mix = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.par_c = nn.Linear(d, d); self.par_cq = nn.Linear(d, d)                                  # 父分支内容 → 内容流 / 查询流
        # 结构
        self.e_depth = nn.Embedding(c.max_depth, d); self.e_sib = nn.Embedding(AR_N, d); self.e_nsib = nn.Embedding(AR_N, d)
        self.e_root = nn.Embedding(c.max_root, d)
        self.s_pos = nn.Linear(2 * c.n_sin, d); self.s_ppos = nn.Linear(2 * c.n_sin, d); self.s_dpos = nn.Linear(2 * c.n_sin, d)
        self.s_pend = nn.Linear(2 * c.n_sin, d)
        # 外层
        self.content = nn.ModuleList([Block(d, c.heads, c.drop) for _ in range(c.n_content)]); self.norm_c = nn.LayerNorm(d)
        self.query = nn.ModuleList([Block(d, c.heads, c.drop, cross=True) for _ in range(c.n_query)]); self.norm_q = nn.LayerNorm(d)
        self.q_par = nn.Linear(d, d); self.q_prev = nn.Linear(d, d)
        # 内层
        self.i_pos = nn.Parameter(torch.zeros(NF, di)); nn.init.normal_(self.i_pos, std=0.02)
        self.i_ctx = nn.Linear(d, di); self.i_k = nn.Embedding(self.nk, di); self.i_g = nn.Linear(1, di)
        self.i_wz = nn.Parameter(torch.zeros(P, ff, di)); nn.init.normal_(self.i_wz, std=1.0 / math.sqrt(ff)); self.i_bz = nn.Parameter(torch.zeros(P, di))
        self.inner = nn.ModuleList([Block(di, c.heads_in, c.drop) for _ in range(c.n_inner)]); self.norm_i = nn.LayerNorm(di)
        self.h_k = nn.Linear(di, self.nk); self.h_c = nn.Linear(di, AR_N)
        self.h_y = nn.Sequential(nn.Linear(di, di), nn.GELU(), nn.Linear(di, 3 * c.n_mix))
        with torch.no_grad():                                                                        # 混合分量初始：均值铺开、尺度 1
            b = self.h_y[-1].bias; b.zero_(); b[c.n_mix:2 * c.n_mix] = torch.linspace(-1.5, 1.5, c.n_mix)
            self.h_y[-1].weight.mul_(0.1)

    # ------------------------------------------------------------------------------------------
    # 共用的嵌入
    # ------------------------------------------------------------------------------------------
    def gain(self, k):
        return self.cfg.delta * k.float()

    def znorm(self, yq, g):
        return (yq.float() * torch.exp(-g)[..., None] - self.zm) / self.zs

    def cond(self, an, ds):
        return self.e_an(an) + self.e_ds(ds)

    def content_emb(self, kidx, g, zt, nchild):
        """kidx：k + kmax（超根用 2·kmax + 1）；zt：z̃ (..., 24)；→ (..., d)。"""
        x = self.c_in(torch.cat([fourier(zt, self.cfg.n_fourier).flatten(-2), g[..., None]], -1))
        return self.c_mix(x + self.e_k(kidx) + self.e_c(nchild))

    def struct_emb(self, pos, ppos, depth, sib, nsib, rootid, pend):
        c = self.cfg
        s = self.e_depth(depth.clamp(max=c.max_depth - 1)) + self.e_sib(sib.clamp(max=AR_N - 1)) + self.e_nsib(nsib.clamp(max=AR_N - 1)) \
            + self.e_root(rootid.clamp(max=c.max_root - 1))
        if c.context == "full":                                  # 依赖其他分支的量：ancestors 模式不给
            s = s + self.s_pos(sincos(pos, c.n_sin)) + self.s_ppos(sincos(ppos, c.n_sin)) + self.s_dpos(sincos(pos - ppos, c.n_sin)) \
                + self.s_pend(sincos(pend, c.n_sin))
        return s

    def inner_tokens(self, ctx, kidx, g, zt):
        """教师强制：26 个 token（token_t 预测字段 t，带字段 t−1 的取值）。ctx (N, d) → (N, 26, d_in)。"""
        e = self.i_pos[None] + self.i_ctx(ctx)[:, None]
        v1 = self.i_k(kidx) + self.i_g(g[:, None])
        vz = torch.einsum("npf,pfe->npe", fourier(zt, self.cfg.n_fourier), self.i_wz) + self.i_bz
        return torch.cat([e[:, :1], e[:, 1:2] + v1[:, None], e[:, 2:] + vz], 1)

    # ------------------------------------------------------------------------------------------
    # 教师强制
    # ------------------------------------------------------------------------------------------
    def forward(self, b, return_ctx=False):
        """b：补齐到 (B, T) 的生成顺序数组（T = 最大分支数 + 1；位置 0 = 超根）
             k (B,T)、yq (B,T,24)、nchild、gpar、depth、sib、rootid、valid (B,T) 布尔、an (B,)、ds (B,)；ancestors 模式另需 anc (B,T,T)。
           可选 k_ctx (B,T)、yq_ctx (B,T,24)（G1.1，§82.42.30.6）：各分支**作为别的分支的上下文时**用的内容（外层的内容流与查询流吃它）；
             训练目标与当前分支内层各字段之间的条件仍取 k、yq（真实值）。不给时上下文 = k、yq，与原来的计算逐位相同。
        → dict：lp_root (B,)、lp_k (N,)、lp_y (N,24)、lp_c (N,)、tree (N,)（各分支所属的批内序号），N = 有效分支总数。
        return_ctx = True 时只做外层，返回 (ctx (B, T−1, d), cnd (B, 1, d))（onestep 用）。"""
        c = self.cfg; k, yq, nchild, gpar, valid = b["k"], b["yq"], b["nchild"], b["gpar"], b["valid"]
        B, T = nchild.shape; dev = nchild.device; full = c.context == "full"
        pos = torch.arange(T, device=dev)[None].expand(B, T)
        g = self.gain(k); zt = self.znorm(yq, g)
        kc = b.get("k_ctx")
        if kc is None:                                                       # 上下文内容 = 真实内容（原来的路径）
            kc, gc, ztc = k, g, zt
        else:
            gc = self.gain(kc); ztc = self.znorm(b["yq_ctx"], gc)
        kidx = (kc + c.kmax).clamp(0, self.nk - 1); kidx = torch.where(pos == 0, torch.full_like(kidx, self.nk), kidx)
        nsib = nchild.gather(1, gpar)
        pend = 1 + (nchild.cumsum(1) - nchild) - pos                         # 生成位置 i 时已分配而未生成的个数（含 i 自己）
        cnd = self.cond(b["an"], b["ds"])[:, None]
        ce = self.content_emb(kidx, gc, ztc * (pos > 0)[..., None], nchild)
        se = self.struct_emb(pos, gpar, b["depth"], b["sib"], nsib, b["rootid"], pend.clamp(min=0))
        gidx = gpar[..., None].expand(B, T, c.d); cpar = ce.gather(1, gidx)
        x = ce + se + cnd + self.par_c(cpar)
        cmask = None if full else (b["anc"] | torch.eye(T, dtype=torch.bool, device=dev))[:, None]
        for blk in self.content:
            x = blk(x, mask=cmask, causal=True)
        H = self.norm_c(x)
        # 查询流：位置 1..T−1
        q = se[:, 1:] + cnd + self.par_cq(cpar[:, 1:]) + self.q_par(H.gather(1, gidx)[:, 1:])
        if full:
            q = q + self.q_prev(H[:, :-1])
        qmask = None if full else b["anc"][:, 1:, :-1][:, None]
        mem = H[:, :-1]
        for blk in self.query:
            q = blk(q, mem=mem, mask=qmask, causal=True)
        ctx = self.norm_q(q)
        if return_ctx:
            return ctx, cnd
        # 内层：只算有效分支
        sel = valid[:, 1:]; tree = torch.arange(B, device=dev)[:, None].expand(B, T - 1)[sel]
        k1, g1, z1, y1, c1 = k[:, 1:][sel], g[:, 1:][sel], zt[:, 1:][sel], yq[:, 1:][sel], nchild[:, 1:][sel]
        h = self.inner_tokens(ctx[sel], k1 + c.kmax, g1, z1)
        for blk in self.inner:
            h = blk(h, causal=True)
        with torch.autocast("cuda", enabled=False):                          # 输出头与似然一律 fp32（混合分布的均值要比一个量化格更准）
            h = self.norm_i(h.float())
            lp_k = F.log_softmax(self.h_k(h[:, 0]), -1).gather(1, (k1 + c.kmax)[:, None])[:, 0]
            lp_y = mix_logprob(self.h_y(h[:, 1:P + 1]), y1, torch.exp(-g1)[:, None], self.zm, self.zs, c.n_mix)
            lp_c = F.log_softmax(self.h_c(h[:, P + 1]), -1).gather(1, c1[:, None])[:, 0]
            lp_root = F.log_softmax(self.root_head(cnd[:, 0].float()), -1).gather(1, (nchild[:, :1] - 1).clamp(min=0))[:, 0]
        return dict(lp_root=lp_root, lp_k=lp_k, lp_y=lp_y, lp_c=lp_c, tree=tree)


# ------------------------------------------------------------------------------------------------
# 增量采样
# ------------------------------------------------------------------------------------------------
@torch.no_grad()
def sample(model, an, ds, cap, U, tau=1.0, force=None):
    """成批采样整棵树（批内各树对齐在同一生成位置）。
    an、ds (B,)：解剖与数据集下标；cap (B,)：分支数上限（分支数 > cap 即判拒绝，由调用方整树重抽）；
    U (B, Tm + 1, NU)：均匀随机数（float64，行 = 生成位置；行 0 只用最后一列抽根数），Tm = floor(max cap)；
    force = dict(nchild (B, T)[, k, yq])：给了的字段不抽样、按给定符号前进；没给的字段照常抽样。三样都给 = 教师强制（核对 log p 用）；
      只给 nchild（含位置 0 的根数）= 给定拓扑、只采增益与几何码（阶梯臂）。对数概率一律按 τ = 1 的模型累计。
    → dict(nchild (B, Tm + 1)、k、yq、gpar、nb (B,)、status (B,)：0 完成 / 1 超上限、logp (B,) τ = 1 下的对数概率、steps)。"""
    c = model.cfg; dev = an.device; B = an.shape[0]; full = c.context == "full"; model.eval()
    Tm = U.shape[1] - 1; T = Tm + 1; d, di = c.d, c.d_in; ar = torch.arange(T, device=dev)[None]
    capi = torch.floor(cap.double()).long().clamp(max=Tm)
    nchild = torch.zeros(B, T, dtype=torch.long, device=dev); k = torch.zeros_like(nchild); yq = torch.zeros(B, T, P, dtype=torch.long, device=dev)
    gpar = torch.zeros_like(nchild); depth = torch.zeros_like(nchild); sib = torch.zeros_like(nchild); rootid = torch.zeros_like(nchild)
    logp = torch.zeros(B, dtype=torch.float64, device=dev); dead = torch.zeros(B, dtype=torch.bool, device=dev)
    cnd = model.cond(an, ds)
    Hc = torch.zeros(B, T, d, device=dev); Cc = torch.zeros(B, T, d, device=dev)
    hd = d // c.heads; hdi = di // c.heads_in
    KV = [(torch.zeros(B, c.heads, T, hd, device=dev), torch.zeros(B, c.heads, T, hd, device=dev)) for _ in model.content]
    KVq = [(torch.zeros(B, c.heads, T, hd, device=dev), torch.zeros(B, c.heads, T, hd, device=dev)) for _ in model.query]
    anc = torch.zeros(B, T, T, dtype=torch.bool, device=dev) if not full else None
    bi = torch.arange(B, device=dev)
    f_c = force is not None and "nchild" in force; f_k = force is not None and "k" in force; f_y = force is not None and "yq" in force

    def push_content(i, kidx, g, zt, nch, se, cpar=None):
        """位置 i 的内容 token 过内容流，写入 H 与各层缓存。cpar = None：父分支内容取自己（只有超根如此，与教师强制里 gpar[0] = 0 相同）。"""
        ce = model.content_emb(kidx, g, zt, nch); Cc[:, i] = ce
        x = ce + se + cnd + model.par_c(ce if cpar is None else cpar)
        m = None
        if not full:
            m = anc[:, i, :i + 1].clone(); m[:, i] = True
        for blk, (K, V) in zip(model.content, KV):
            kk, vv = blk.kv(x); K[:, :, i] = kk; V[:, :, i] = vv
            x = blk.step(x, K, V, i + 1, m)
        h = model.norm_c(x); Hc[:, i] = h
        for blk, (K, V) in zip(model.query, KVq):
            kk, vv = blk.kv(h); K[:, :, i] = kk; V[:, :, i] = vv

    # 位置 0：根数
    lr = model.root_head(cnd)
    if not f_c:
        r0, l0 = cat_sample(lr, U[:, 0, NU - 1], tau)
    else:
        r0 = force["nchild"][:, 0] - 1; l0 = F.log_softmax(lr.double(), -1).gather(1, r0[:, None])[:, 0]
    logp += l0; nroot = r0 + 1; nchild[:, 0] = nroot
    n_alloc = 1 + nroot; dead |= n_alloc - 1 > capi
    new = (ar >= 1) & (ar < n_alloc[:, None])
    sib = torch.where(new, ar - 1, sib); depth = torch.where(new, torch.ones_like(depth), depth); rootid = torch.where(new, ar - 1, rootid)
    zero = torch.zeros(B, dtype=torch.long, device=dev)
    # 超根的结构量与教师强制里位置 0 的取值相同：位置 / 父位置 / 深度 / 兄弟序 / 根序号 = 0，nsib = nchild[gpar[0]] = 根数，待生成数 = 1
    se0 = model.struct_emb(zero, zero, zero, zero, nroot, zero, torch.ones_like(zero))
    push_content(0, torch.full_like(zero, model.nk), torch.zeros(B, device=dev), torch.zeros(B, P, device=dev), nroot, se0)
    steps = 0
    for i in range(1, T):
        active = (i < n_alloc) & ~dead
        if not bool(active.any()):
            break
        steps += 1
        pi = gpar[:, i]; posi = torch.full_like(zero, i)
        if not full:
            anc[:, i] = anc[bi, pi]; anc[bi, i, pi] = True
        se = model.struct_emb(posi, pi, depth[:, i], sib[:, i], nchild[bi, pi], rootid[:, i], (n_alloc - i).clamp(min=0))
        cpar = Cc[bi, pi]
        q = se + cnd + model.par_cq(cpar) + model.q_par(Hc[bi, pi])
        if full:
            q = q + model.q_prev(Hc[:, i - 1])
        qm = None if full else anc[:, i, :i]
        for blk, (K, V) in zip(model.query, KVq):
            q = blk.step(q, K, V, i, qm)
        ctx = model.i_ctx(model.norm_q(q))
        # 内层 26 步
        IK = [(torch.zeros(B, c.heads_in, NF, hdi, device=dev), torch.zeros(B, c.heads_in, NF, hdi, device=dev)) for _ in model.inner]
        prev = torch.zeros(B, di, device=dev); ki = gi = step = None; zt = torch.zeros(B, P, device=dev); yi = torch.zeros(B, P, dtype=torch.long, device=dev)
        ci = None; lpi = torch.zeros(B, dtype=torch.float64, device=dev)
        for t in range(NF):
            x = model.i_pos[t][None] + ctx + prev
            for blk, (K, V) in zip(model.inner, IK):
                kk, vv = blk.kv(x); K[:, :, t] = kk; V[:, :, t] = vv
                x = blk.step(x, K, V, t + 1)
            h = model.norm_i(x)
            if t == 0:                                               # k
                lg = model.h_k(h)
                if not f_k:
                    idx, l = cat_sample(lg, U[:, i, 0], tau)
                else:
                    idx = force["k"][:, i] + c.kmax; l = F.log_softmax(lg.double(), -1).gather(1, idx[:, None])[:, 0]
                ki = idx - c.kmax; gi = model.gain(ki); step = torch.exp(-gi); lpi += l
                prev = model.i_k(idx) + model.i_g(gi[:, None])
            elif t <= P:                                             # yq 第 t−1 维
                dd = t - 1; par = model.h_y(h).double(); m_, s_ = model.zm[dd].double(), model.zs[dd].double()
                if not f_y:
                    w = torch.softmax(par[:, :c.n_mix], -1)
                    comp = (w.cumsum(-1) < U[:, i, 1 + 2 * dd][:, None]).sum(-1).clamp(max=c.n_mix - 1)
                    mu = par[:, c.n_mix:2 * c.n_mix].gather(1, comp[:, None])[:, 0]
                    sc = torch.exp(par[:, 2 * c.n_mix:].clamp(LS_MIN, LS_MAX).gather(1, comp[:, None])[:, 0]) * tau
                    u = U[:, i, 2 + 2 * dd].clamp(1e-12, 1 - 1e-12)
                    zz = (mu + sc * (torch.log(u) - torch.log1p(-u))) * s_ + m_
                    n = torch.round(zz / step.double()).clamp(-YQ_S, YQ_S).long()
                else:
                    n = force["yq"][:, i, dd]
                lpi += mix_logprob(par.float(), n, step, model.zm[dd], model.zs[dd], c.n_mix).double()
                yi[:, dd] = n; zt[:, dd] = (n.float() * step - model.zm[dd]) / model.zs[dd]
                prev = fourier(zt[:, dd], c.n_fourier) @ model.i_wz[dd] + model.i_bz[dd]
            else:                                                    # 子分支数
                lg = model.h_c(h)
                if not f_c:
                    ci, l = cat_sample(lg, U[:, i, NU - 1], tau)
                else:
                    ci = force["nchild"][:, i]; l = F.log_softmax(lg.double(), -1).gather(1, ci[:, None])[:, 0]
                lpi += l
        ci = torch.where(active, ci, torch.zeros_like(ci))
        logp += torch.where(active, lpi, torch.zeros_like(lpi))
        k[:, i] = torch.where(active, ki, zero); yq[:, i] = torch.where(active[:, None], yi, torch.zeros_like(yi)); nchild[:, i] = ci
        push_content(i, (ki + c.kmax).clamp(0, model.nk - 1), gi, zt, ci, se, cpar)
        old = n_alloc; n_alloc = n_alloc + ci; over = (n_alloc - 1 > capi) & active; dead |= over
        new = (ar >= old[:, None]) & (ar < n_alloc[:, None]) & ~dead[:, None]
        gpar = torch.where(new, posi[:, None], gpar); sib = torch.where(new, ar - old[:, None], sib)
        depth = torch.where(new, depth[:, i:i + 1] + 1, depth); rootid = torch.where(new, rootid[:, i:i + 1], rootid)
    done = ~dead & (n_alloc <= T)
    unfinished = ~dead & (n_alloc > T)                               # 不会发生：n_alloc − 1 ≤ capi ≤ Tm
    assert not bool(unfinished.any())
    return dict(nchild=nchild, k=k, yq=yq, gpar=gpar, nb=torch.where(done, n_alloc - 1, torch.zeros_like(n_alloc)),
                status=dead.long(), logp=logp, steps=steps)


@torch.no_grad()
def onestep(model, b, U, tau=1.0, take_real=False):
    """一步条件采样（§82.42.30.4 的 D2 (b)；G1.1 两遍法的第一遍）：对真实树做一次教师强制的外层前向，每个分支的上下文都来自 b 里的
    内容（真实值），只在分支内部按 k → yq[0..23] 自回归地采本分支，分支之间互不喂回；子分支数取真实值。
    b：G1.forward 的输入；U (B, T, NU)：每棵树每个位置一行均匀随机数（列的用法同 sample）；温度同 sample（分类 p^(1/τ)、混合分量尺度 × τ）。
    take_real = True 时 k、yq 也取真实值（核对用：累计的 log p 应与教师强制一致）。
    → (k (B, T), yq (B, T, 24), logp (B,))：位置 0 与补齐处为 0；logp = τ = 1 的模型下 [根数 + 各分支的 (k, yq, 子分支数)] 的对数概率之和。
    与 g1_diag.onestep（诊断阶段在 CPU 上核对过的实现）逐行相同，只是外层改为调用 forward(return_ctx=True)。"""
    c = model.cfg; k, yq, nchild, valid = b["k"], b["yq"], b["nchild"], b["valid"]
    B, T = nchild.shape; dev = nchild.device
    ctx, cnd = model(b, return_ctx=True)
    sel = valid[:, 1:]; tree = torch.arange(B, device=dev)[:, None].expand(B, T - 1)[sel]; N = int(sel.sum())
    ectx = model.i_ctx(ctx[sel].float()); UN = U[:, 1:][sel]; kr, yr, cr = k[:, 1:][sel], yq[:, 1:][sel], nchild[:, 1:][sel]
    di = c.d_in; hdi = di // c.heads_in
    IK = [(torch.zeros(N, c.heads_in, NF, hdi, device=dev), torch.zeros(N, c.heads_in, NF, hdi, device=dev)) for _ in model.inner]
    prev = torch.zeros(N, di, device=dev); zs = torch.zeros(N, P, device=dev); yi = torch.zeros(N, P, dtype=torch.long, device=dev)
    lpi = torch.zeros(N, dtype=torch.float64, device=dev); ki = gi = step = None
    for t in range(NF):
        xx = model.i_pos[t][None] + ectx + prev
        for blk, (K_, V_) in zip(model.inner, IK):
            kk, vv = blk.kv(xx); K_[:, :, t] = kk; V_[:, :, t] = vv
            xx = blk.step(xx, K_, V_, t + 1)
        h = model.norm_i(xx)
        if t == 0:
            lg = model.h_k(h)
            if take_real:
                idx = kr + c.kmax; l = F.log_softmax(lg.double(), -1).gather(1, idx[:, None])[:, 0]
            else:
                idx, l = cat_sample(lg, UN[:, 0], tau)
            ki = idx - c.kmax; gi = model.gain(ki); step = torch.exp(-gi); lpi += l
            prev = model.i_k(idx) + model.i_g(gi[:, None])
        elif t <= P:
            dd = t - 1; par = model.h_y(h).double(); m_, s_ = model.zm[dd].double(), model.zs[dd].double()
            if take_real:
                n = yr[:, dd]
            else:
                w = torch.softmax(par[:, :c.n_mix], -1)
                comp = (w.cumsum(-1) < UN[:, 1 + 2 * dd][:, None]).sum(-1).clamp(max=c.n_mix - 1)
                mu = par[:, c.n_mix:2 * c.n_mix].gather(1, comp[:, None])[:, 0]
                sc = torch.exp(par[:, 2 * c.n_mix:].clamp(LS_MIN, LS_MAX).gather(1, comp[:, None])[:, 0]) * tau
                u = UN[:, 2 + 2 * dd].clamp(1e-12, 1 - 1e-12)
                zz = (mu + sc * (torch.log(u) - torch.log1p(-u))) * s_ + m_
                n = torch.round(zz / step.double()).clamp(-YQ_S, YQ_S).long()
            lpi += mix_logprob(par.float(), n, step, model.zm[dd], model.zs[dd], c.n_mix).double()
            yi[:, dd] = n; zs[:, dd] = (n.float() * step - model.zm[dd]) / model.zs[dd]
            prev = fourier(zs[:, dd], c.n_fourier) @ model.i_wz[dd] + model.i_bz[dd]
        else:
            lpi += F.log_softmax(model.h_c(h).double(), -1).gather(1, cr[:, None])[:, 0]
    ko = torch.zeros_like(k); yo = torch.zeros_like(yq); ko[:, 1:][sel] = ki; yo[:, 1:][sel] = yi
    logp = F.log_softmax(model.root_head(cnd[:, 0].float()).double(), -1).gather(1, (nchild[:, :1] - 1).clamp(min=0))[:, 0]
    logp = logp.index_add(0, tree, lpi)
    return ko, yo, logp


def n_params(model):
    return sum(p.numel() for p in model.parameters())
