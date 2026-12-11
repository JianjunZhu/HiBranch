"""Topology-conditioned branch-content diffusion and DDIM from the HiBranch training implementation.

Inputs use breadth-first branch order, with a virtual root at position zero. Anatomy
and dataset indices follow the fitted checkpoint. Geometry normalization and pose
are explicit inputs; see examples/sample_content.py for a synthetic batch.
"""

import contextlib
from dataclasses import asdict, dataclass, field
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

P = 24
NF = P + 2
AR_N = 64
Z_CLIP = 30.0
MAX_ARITY = 6
TD = 1000
NFQ = 9
ZD = 12
N_POSE, N_SF, N_GT, N_GG = 13, 9, 4, 6
SURF_T = (0.15, 0.85)
SC_SCALE = 50.0
D_ADA = 64
SF_KEYS = (
    "leaves",
    "strahler",
    "bif_depth",
    "bif_height",
    "chain_idx",
    "chain_len",
    "sib_rank_leaf",
    "log_leaf_share",
    "n_sib_anat",
)


@dataclass
class Cfg:
    d: int = 384
    heads: int = 8
    n_content: int = 8
    n_query: int = 2
    d_in: int = 256
    heads_in: int = 4
    n_inner: int = 4
    drop: float = 0.1
    n_mix: int = 10
    n_fourier: int = 4
    n_sin: int = 24
    context: str = "full"
    kmax: int = 129
    delta: float = 1.0 / 32
    anats: list = field(default_factory=list)
    datasets: list = field(default_factory=list)
    z_mean: list = field(default_factory=lambda: [0.0] * P)
    z_std: list = field(default_factory=lambda: [1.0] * P)
    max_depth: int = 256
    max_root: int = 16

    def to_dict(self):
        return asdict(self)


def sincos(x, n, base=5000.0):
    """整数量 → 2n 维正弦特征（频率 1 … 1/base）。"""
    f = torch.exp(
        -math.log(base)
        * torch.arange(n, device=x.device, dtype=torch.float32)
        / max(n - 1, 1)
    )
    a = x.float()[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1)


def fourier(x, nf):
    """实数量 → [x, sin(2^f x), cos(2^f x)]，f = 0..nf−1。"""
    x = x.float().clamp(-Z_CLIP, Z_CLIP)
    out = [x[..., None]]
    for f in range(nf):
        out += [torch.sin(2.0**f * x)[..., None], torch.cos(2.0**f * x)[..., None]]
    return torch.cat(out, -1)


class Attn(nn.Module):

    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)

    def split(self, x):
        return x.view(x.shape[0], x.shape[1], self.h, -1).transpose(1, 2)

    def forward(self, xq, xkv, mask=None, causal=False):
        y = F.scaled_dot_product_attention(
            self.split(self.q(xq)),
            self.split(self.k(xkv)),
            self.split(self.v(xkv)),
            attn_mask=mask,
            is_causal=causal and mask is None,
        )
        return self.o(y.transpose(1, 2).reshape(xq.shape))


class Block(nn.Module):

    def __init__(self, d, heads, drop, cross=False):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = Attn(d, heads)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)
        self.nk = nn.LayerNorm(d) if cross else None

    def forward(self, x, mem=None, mask=None, causal=False):
        h = self.n1(x)
        x = x + self.drop(
            self.attn(h, h if mem is None else self.nk(mem), mask, causal)
        )
        return x + self.drop(self.ff(self.n2(x)))


class G1(nn.Module):

    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = c = cfg
        d, di = (c.d, c.d_in)
        self.nk = 2 * c.kmax + 1
        ff = 1 + 2 * c.n_fourier
        self.register_buffer("zm", torch.tensor(c.z_mean, dtype=torch.float32))
        self.register_buffer("zs", torch.tensor(c.z_std, dtype=torch.float32))
        self.e_an = nn.Embedding(len(c.anats), d)
        self.e_ds = nn.Embedding(len(c.datasets) + 1, d)
        self.root_head = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, AR_N - 1)
        )
        self.e_k = nn.Embedding(self.nk + 1, d)
        self.e_c = nn.Embedding(AR_N, d)
        self.c_in = nn.Sequential(nn.Linear(P * ff + 1, d), nn.GELU(), nn.Linear(d, d))
        self.c_mix = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.par_c = nn.Linear(d, d)
        self.par_cq = nn.Linear(d, d)
        self.e_depth = nn.Embedding(c.max_depth, d)
        self.e_sib = nn.Embedding(AR_N, d)
        self.e_nsib = nn.Embedding(AR_N, d)
        self.e_root = nn.Embedding(c.max_root, d)
        self.s_pos = nn.Linear(2 * c.n_sin, d)
        self.s_ppos = nn.Linear(2 * c.n_sin, d)
        self.s_dpos = nn.Linear(2 * c.n_sin, d)
        self.s_pend = nn.Linear(2 * c.n_sin, d)
        self.content = nn.ModuleList(
            [Block(d, c.heads, c.drop) for _ in range(c.n_content)]
        )
        self.norm_c = nn.LayerNorm(d)
        self.query = nn.ModuleList(
            [Block(d, c.heads, c.drop, cross=True) for _ in range(c.n_query)]
        )
        self.norm_q = nn.LayerNorm(d)
        self.q_par = nn.Linear(d, d)
        self.q_prev = nn.Linear(d, d)
        self.i_pos = nn.Parameter(torch.zeros(NF, di))
        nn.init.normal_(self.i_pos, std=0.02)
        self.i_ctx = nn.Linear(d, di)
        self.i_k = nn.Embedding(self.nk, di)
        self.i_g = nn.Linear(1, di)
        self.i_wz = nn.Parameter(torch.zeros(P, ff, di))
        nn.init.normal_(self.i_wz, std=1.0 / math.sqrt(ff))
        self.i_bz = nn.Parameter(torch.zeros(P, di))
        self.inner = nn.ModuleList(
            [Block(di, c.heads_in, c.drop) for _ in range(c.n_inner)]
        )
        self.norm_i = nn.LayerNorm(di)
        self.h_k = nn.Linear(di, self.nk)
        self.h_c = nn.Linear(di, AR_N)
        self.h_y = nn.Sequential(
            nn.Linear(di, di), nn.GELU(), nn.Linear(di, 3 * c.n_mix)
        )
        with torch.no_grad():
            b = self.h_y[-1].bias
            b.zero_()
            b[c.n_mix : 2 * c.n_mix] = torch.linspace(-1.5, 1.5, c.n_mix)
            self.h_y[-1].weight.mul_(0.1)

    def cond(self, an, ds):
        return self.e_an(an) + self.e_ds(ds)

    def struct_emb(self, pos, ppos, depth, sib, nsib, rootid, pend):
        c = self.cfg
        s = (
            self.e_depth(depth.clamp(max=c.max_depth - 1))
            + self.e_sib(sib.clamp(max=AR_N - 1))
            + self.e_nsib(nsib.clamp(max=AR_N - 1))
            + self.e_root(rootid.clamp(max=c.max_root - 1))
        )
        if c.context == "full":
            s = (
                s
                + self.s_pos(sincos(pos, c.n_sin))
                + self.s_ppos(sincos(ppos, c.n_sin))
                + self.s_dpos(sincos(pos - ppos, c.n_sin))
                + self.s_pend(sincos(pend, c.n_sin))
            )
        return s


def bfs_order(par):
    """→ 码流编号的数组，按生成顺序排列（根按编号升序；逐层；层内按父分支顺序、再按兄弟序）。"""
    par = np.asarray(par, np.int64)
    nb = len(par)
    kids = [[] for _ in range(nb)]
    order = []
    for c in range(nb):
        (kids[par[c]] if par[c] >= 0 else order).append(c)
    i = 0
    while i < len(order):
        order += kids[order[i]]
        i += 1
    assert len(order) == nb, "父指针里有环或悬空"
    return np.asarray(order, np.int64)


def stream_to_gen(par, k=None, yq=None):
    """码流编号的 (par, k, yq) → 生成顺序的数组（长度 nb + 1，位置 0 = 超根）。
    gpar：父分支的生成位置（根的父 = 0）；nchild：子分支数（位置 0 = 根数）；depth：超根 0、根 1、…；sib：兄弟序（根 = 第几个根）；
    rootid：所属的根是第几个根；order：生成位置 i ≥ 1 对应的码流编号 order[i − 1]。"""
    par = np.asarray(par, np.int64)
    nb = len(par)
    order = bfs_order(par)
    pos = np.empty(nb, np.int64)
    pos[order] = np.arange(1, nb + 1)
    ar = np.bincount(par[par >= 0], minlength=nb)
    gpar = np.zeros(nb + 1, np.int64)
    gpar[1:] = np.where(par[order] >= 0, pos[np.maximum(par[order], 0)], 0)
    nchild = np.zeros(nb + 1, np.int64)
    nchild[0] = int((par < 0).sum())
    nchild[1:] = ar[order]
    start = 1 + np.concatenate([[0], np.cumsum(nchild)[:-1]])
    sib = np.zeros(nb + 1, np.int64)
    sib[1:] = np.arange(1, nb + 1) - start[gpar[1:]]
    depth = np.zeros(nb + 1, np.int64)
    rootid = np.zeros(nb + 1, np.int64)
    for i in range(1, nb + 1):
        depth[i] = depth[gpar[i]] + 1
        rootid[i] = sib[i] if gpar[i] == 0 else rootid[gpar[i]]
    out = dict(
        gpar=gpar, nchild=nchild, depth=depth, sib=sib, rootid=rootid, order=order
    )
    if k is not None:
        kk = np.zeros(nb + 1, np.int64)
        kk[1:] = np.asarray(k, np.int64)[order]
        out["k"] = kk
    if yq is not None:
        yy = np.zeros((nb + 1, P), np.int64)
        yy[1:] = np.asarray(yq, np.int64)[order]
        out["yq"] = yy
    return out


def gen_to_stream(nchild):
    """生成顺序的子分支数（位置 0 = 根数）→ (码流编号的 par, sidx)；sidx[i] = 生成位置 i ≥ 1 的码流编号（sidx[0] = −1）。
    编号规则与 geo_bitstream.topo_decode 相同：栈空时新开一个根；弹出 b 时其子分支取连续编号、按升序入栈。"""
    nchild = np.asarray(nchild, np.int64)
    nb = len(nchild) - 1
    assert int(nchild.sum()) == nb, "子分支数之和必须等于分支数（广度优先队列恰好排空）"
    start = 1 + np.concatenate([[0], np.cumsum(nchild)[:-1]])
    sidx = np.full(nb + 1, -1, np.int64)
    par = np.full(nb, -1, np.int64)
    nxt = 0
    for r in range(int(start[0]), int(start[0] + nchild[0])):
        sidx[r] = nxt
        nxt += 1
        st = [r]
        while st:
            b = st.pop()
            ch = list(range(int(start[b]), int(start[b] + nchild[b])))
            for c in ch:
                sidx[c] = nxt
                par[nxt] = sidx[b]
                nxt += 1
            st.extend(ch)
    assert nxt == nb and (sidx[1:] >= 0).all()
    return (par, sidx)


def addresses(arity, parent_idx):
    """Purely topological features of each branch: depth, sibling rank, arity, subtree size, order.

    Everything here is a function of the topology, which this experiment gives to the decoder for
    free.  Nothing geometric may enter, or the code would be credited for information the address
    already leaked.
    """
    n = len(arity)
    kids = [[] for _ in range(n)]
    for i in range(n):
        if parent_idx[i] >= 0:
            kids[parent_idx[i]].append(i)
    depth = np.zeros(n, np.int64)
    sib = np.zeros(n, np.int64)
    for i in range(n):
        p = parent_idx[i]
        depth[i] = 0 if p < 0 else depth[p] + 1
        sib[i] = kids[p].index(i) if p >= 0 else 0
    size = np.ones(n, np.int64)
    for i in range(n - 1, -1, -1):
        if parent_idx[i] >= 0:
            size[parent_idx[i]] += size[i]
    return np.stack(
        [depth, sib, np.clip(arity, 0, MAX_ARITY), size, np.arange(n), np.full(n, n)], 1
    ).astype(np.float64)


def addr_matrix(par):
    nb = len(par)
    ar = np.bincount(par[par >= 0], minlength=nb)
    A = np.zeros((nb, 7), np.float32)
    A[:, :6] = addresses(ar, par)[:nb]
    A[:, 6] = par
    return A


def addr_gen(par):
    """码流编号的父指针 → 生成顺序的地址矩阵 (nb + 1, 6) float32。"""
    par = np.asarray(par, np.int64)
    nb = len(par)
    A = addr_matrix(par)[:, :6]
    order = bfs_order(par)
    out = np.zeros((nb + 1, 6), np.float32)
    out[1:] = A[order]
    out[0, 5] = nb
    return out


def addr_from_nchild(nchild):
    """生成顺序的子分支数（位置 0 = 根数）→ 地址矩阵（与 addr_gen 相同）。"""
    par, _ = gen_to_stream(np.asarray(nchild, np.int64))
    return addr_gen(par)


def feats10(A):
    """A (..., 6) torch → (..., 10)：与 MixedCodec.embed 相同的 10 个量。"""
    import torch

    d, s, ar, sz, i, n = [A[..., k] for k in range(6)]
    return torch.stack(
        [
            d / 16.0,
            s / 4.0,
            ar / 4.0,
            torch.log1p(sz) / 6.0,
            i / n.clamp(min=1),
            torch.log1p(n) / 7.0,
            torch.sin(d),
            torch.cos(d),
            torch.sin(i / 32.0),
            torch.cos(i / 32.0),
        ],
        -1,
    )


class Geo(G1):

    def __init__(
        self, cfg, te_d=256, te_layers=4, te_heads=4, readout=False, n_ro_anat=7
    ):
        super().__init__(cfg)
        c = cfg
        d = c.d
        self.xcfg = dict(
            te_d=te_d, te_layers=te_layers, te_heads=te_heads, readout=bool(readout)
        )
        self.t_in = nn.Linear(10 + 8 * c.n_sin, te_d)
        self.t_depth = nn.Embedding(c.max_depth + 1, te_d)
        self.t_ar = nn.Embedding(AR_N, te_d)
        self.t_cond = nn.Linear(d, te_d)
        self.t_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                te_d,
                te_heads,
                4 * te_d,
                c.drop,
                "gelu",
                batch_first=True,
                norm_first=True,
            ),
            te_layers,
            enable_nested_tensor=False,
        )
        self.t_out = nn.Sequential(nn.LayerNorm(te_d), nn.Linear(te_d, d))
        self.a_lin = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d))
        self.ro = None
        if readout:
            raise ValueError(
                "This release implements the diffusion backbone (readout=False)."
            )
        with torch.no_grad():
            self.h_c.weight.zero_()
            self.h_c.bias.zero_()
            self.root_head[-1].weight.zero_()
            self.root_head[-1].bias.zero_()
        self._se_x = self._f10 = self._an = self._cur = None

    def set_topology(self, nchild, an, ds, addr=None):
        """nchild (B, T)：生成顺序的子分支数（位置 0 = 根数，补齐处 0）。算出每个位置的拓扑编码与地址特征并存起来，供随后的 forward / sample 用。"""
        c = self.cfg
        B, T = nchild.shape
        dev = nchild.device
        pos = torch.arange(T, device=dev)[None].expand(B, T)
        nb = nchild.sum(1)
        valid = pos <= nb[:, None]
        if addr is None:
            A = np.zeros((B, T, 6), np.float32)
            nc = nchild.cpu().numpy()
            nbn = nb.cpu().numpy()
            for x in range(B):
                A[x, : nbn[x] + 1] = addr_from_nchild(nc[x, : nbn[x] + 1])
            addr = torch.as_tensor(A, device=dev)
        gpar = torch.searchsorted(
            (1 + nchild.cumsum(1)).contiguous(), pos.contiguous(), right=True
        ).clamp(max=T - 1)
        f10 = feats10(addr.float()) * valid[..., None]
        dep = torch.where(
            pos > 0, addr[..., 0].long() + 1, torch.zeros_like(pos)
        ).clamp(max=c.max_depth)
        x = (
            self.t_in(
                torch.cat(
                    [
                        f10,
                        sincos(pos, c.n_sin),
                        sincos(gpar, c.n_sin),
                        sincos(addr[..., 3].long(), c.n_sin),
                        sincos(addr[..., 4].long(), c.n_sin),
                    ],
                    -1,
                )
            )
            + self.t_depth(dep)
            + self.t_ar(nchild.clamp(max=AR_N - 1))
            + self.t_cond(self.cond(an, ds))[:, None]
        )
        h = self.t_enc(x, src_key_padding_mask=~valid)
        self._se_x = (self.t_out(h) + self.a_lin(f10)) * valid[..., None]
        self._f10 = f10
        self._an = an

    def struct_emb(self, pos, ppos, depth, sib, nsib, rootid, pend):
        s = super().struct_emb(pos, ppos, depth, sib, nsib, rootid, pend)
        self._cur = pos
        x = (
            self._se_x
            if pos.dim() == 2
            else self._se_x[torch.arange(pos.shape[0], device=pos.device), pos]
        )
        return s + x.to(s.dtype)


class Sched:
    """余弦噪声表。下标 t = 0..T（t = 0 即无噪：ᾱ_0 = 1）；全部 float64，放在 dev 上。"""

    def __init__(self, dev, T=TD, s=0.008):
        x = np.arange(T + 1, dtype=np.float64) / T
        f = np.cos((x + s) / (1 + s) * np.pi / 2) ** 2
        beta = np.concatenate([[0.0], np.clip(1 - f[1:] / f[:-1], 0, 0.999)])
        ab = np.cumprod(1 - beta)
        abp = np.concatenate([[1.0], ab[:-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            wA = abp * beta / (2 * (1 - ab) * (1 - abp))
            bt = beta * (1 - abp) / (1 - ab)
            c1 = np.sqrt(abp) * beta / (1 - ab)
            wB = c1**2 / (2 * beta)
            cB = 0.5 * (np.log(beta / bt) + bt / beta - 1)
        for a in (wA, wB, cB):
            a[:2] = 0.0
        self.T = T
        self.np = dict(beta=beta, ab=ab, wA=wA, wB=wB, cB=cB)
        t64 = lambda a: torch.as_tensor(a, dtype=torch.float64, device=dev)
        self.ab = t64(ab)
        self.sa = t64(np.sqrt(ab))
        self.sn = t64(np.sqrt(1 - ab))
        self.beta = t64(beta)
        self.wA = t64(wA)
        self.wB = t64(wB)
        self.cB = t64(cB)


def ddim_steps(S, T=TD):
    return [
        int(t) for t in np.unique(np.round(np.linspace(1, T, S)).astype(np.int64))[::-1]
    ]


def amp(dev):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if dev.type == "cuda"
        else contextlib.nullcontext()
    )


def fp32(dev):
    return (
        torch.autocast("cuda", enabled=False)
        if dev.type == "cuda"
        else contextlib.nullcontext()
    )


class Denoiser(Geo):
    DROP = (
        "root_head",
        "e_k",
        "e_c",
        "c_in",
        "par_cq",
        "query",
        "norm_q",
        "q_par",
        "q_prev",
        "i_pos",
        "i_ctx",
        "i_k",
        "i_g",
        "i_wz",
        "i_bz",
        "inner",
        "norm_i",
        "h_k",
        "h_c",
        "h_y",
    )

    def __init__(
        self, cfg, D, clip, te_d=256, te_layers=4, te_heads=4, nfq=NFQ, t_sin=64
    ):
        super().__init__(
            cfg, te_d=te_d, te_layers=te_layers, te_heads=te_heads, readout=False
        )
        for n in self.DROP:
            delattr(self, n)
        d = cfg.d
        self.D = D
        self.nfq = nfq
        self.t_sin = t_sin
        self.xcfg = dict(
            D=D,
            clip=[float(v) for v in clip],
            te_d=te_d,
            te_layers=te_layers,
            te_heads=te_heads,
            nfq=nfq,
            t_sin=t_sin,
        )
        self.register_buffer(
            "clip", torch.tensor(self.xcfg["clip"], dtype=torch.float64)
        )
        self.x_in = nn.Sequential(
            nn.Linear(D * (1 + 2 * nfq), d), nn.GELU(), nn.Linear(d, d)
        )
        self.t_mlp = nn.Sequential(nn.Linear(2 * t_sin, d), nn.GELU(), nn.Linear(d, d))
        self.t_blk = nn.ModuleList([nn.Linear(d, d) for _ in self.content])
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, D))
        with torch.no_grad():
            self.head[-1].weight.zero_()
            self.head[-1].bias.zero_()


def frame0(t):
    """= tree_codec._frame0（torch，可成批）。t (..., 3) 根弦方向（不必单位长）→ (Fr (..., 3, 3)，行 = [t̂, u, t̂ × u]；
    sw (...) bool：|t̂·e_z| > 0.9 时参考轴由 e_z 换成 e_x（切换标志，§1.2 的条件之一）)。切换处不连续，这是约定本身的性质。"""
    tn = t / torch.linalg.vector_norm(t, dim=-1, keepdim=True).clamp_min(1e-09)
    sw = tn[..., 2].abs() > 0.9
    ez = torch.zeros_like(tn)
    ez[..., 2] = 1.0
    ex = torch.zeros_like(tn)
    ex[..., 0] = 1.0
    u = torch.linalg.cross(tn, torch.where(sw[..., None], ex, ez), dim=-1)
    u = u / torch.linalg.vector_norm(u, dim=-1, keepdim=True).clamp_min(1e-09)
    return (torch.stack([tn, u, torch.linalg.cross(tn, u, dim=-1)], -2), sw)


def gen_depth(gpar, br):
    """(B, T) 生成顺序父指针 → 深度（超根 0、根 1；补齐处 0）。指针跳跃，与 g1_common.stream_to_gen 的 depth 相同。"""
    d = br.long()
    A = gpar
    for _ in range(max(1, math.ceil(math.log2(max(gpar.shape[1], 2))))):
        d = d + d.gather(1, A)
        A = A.gather(1, A)
    return d


class R12Decoder(nn.Module):

    def __init__(
        self, mean, std, tail="asinh", k=3, clip=None, rn_stats=None, anats=None
    ):
        super().__init__()
        assert tail in ("asinh", "none")
        self.tail = tail
        self.k = int(k)
        self.D = ZD + 1 + self.k
        if rn_stats is None or anats is None:
            raise ValueError("Provide geometry statistics and the checkpoint anatomy order")
        self.anats = list(anats)
        st = rn_stats
        self.register_buffer("mean", torch.as_tensor(np.asarray(mean, np.float64)))
        self.register_buffer("std", torch.as_tensor(np.asarray(std, np.float64)))
        self.register_buffer(
            "clip",
            None if clip is None else torch.as_tensor(np.asarray(clip, np.float64)),
        )
        self.register_buffer(
            "mu",
            torch.tensor(
                [[st[a]["root"]["mu"], st[a]["child"]["mu"]] for a in self.anats],
                dtype=torch.float64,
            ),
        )
        self.register_buffer(
            "sd",
            torch.tensor(
                [[st[a]["root"]["sd"], st[a]["child"]["sd"]] for a in self.anats],
                dtype=torch.float64,
            ),
        )
        assert (
            self.mean.shape == self.std.shape == (self.D,)
            and (clip is None or self.clip.shape == (self.D,))
            and (self.mu.shape == (len(self.anats), 2, ZD))
        )

    def raw(self, x, clamp=True, dtype=torch.float64):
        """标准化 x (…, D) → (z (…, 12), log s_b (…), u (…, k))，原值（= TokCodec.inv；clamp 时先截到 ±clip，同 g4_diff.ddim）。"""
        x = x.to(dtype)
        if clamp and self.clip is not None:
            c = self.clip.to(dtype)
            x = torch.maximum(torch.minimum(x, c), -c)
        y = x * self.std.to(dtype) + self.mean.to(dtype)
        z = torch.sinh(y[..., :ZD]) if self.tail == "asinh" else y[..., :ZD]
        return (z, y[..., ZD], y[..., ZD + 1 :])

    def geometry(
        self, z, logsb, b, Fr=None, o=None, t=None, mode="jump", f32=False, check=False
    ):
        """原值 z (B, T, 12)、log s_b (B, T) + 批 b（gpar、valid、an；depth 可选）→ dict：
          P (B, T, 4, 3)：控制点 [P0, P1, P2, P3]，给了 Fr 或 t 时为病人坐标（裁剪框 mm），否则为根坐标系；超根与补齐处 0。
          Pl：根坐标系的控制点；sb (B, T)；br：分支掩码；isroot；Fr (B, 3, 3) 或 None；sw：frame0 的切换标志（只在由 t 建系时给）。
        mode：jump（指针跳跃）| level（按代，逐位同 r12n_common.decode）。f32：z、s_b 过 float32（模拟 split_tok）。check：断言指针已全部跳到超根。
        """
        gpar, valid, an = (b["gpar"], b["valid"], b["an"])
        B, T = gpar.shape
        dev = gpar.device
        dtype = z.dtype
        pos = torch.arange(T, device=dev)[None].expand(B, T)
        br = valid & (pos > 0)
        isroot = br & (gpar == 0)
        if f32:
            z = z.to(torch.float32).to(dtype)
            s = torch.exp(logsb.to(torch.float64)).to(torch.float32).to(dtype)
        else:
            s = torch.exp(logsb)
        kind = (~isroot).long()
        ai = an[:, None].expand(B, T)
        mu = self.mu.to(dtype)[ai, kind]
        sd = self.sd.to(dtype)[ai, kind]
        seg = (s[..., None] * (z * sd + mu)).reshape(B, T, 4, 3)
        depth = b.get("depth")
        if mode == "jump":
            zero = torch.zeros_like(seg[:, :, 0])
            disp = (
                seg[:, :, 0]
                + seg[:, :, 1]
                + seg[:, :, 2]
                + torch.where(isroot[..., None], seg[:, :, 3], zero)
            )
            S = torch.where(br[..., None], disp, zero)
            A = gpar
            dmax = int(depth.max()) if depth is not None else T
            for _ in range(math.ceil(math.log2(max(dmax, 1)))):
                S = S + S.gather(1, A[..., None].expand(B, T, 3))
                A = A.gather(1, A)
            if check:
                assert bool(
                    (A == 0).all()
                ), "指针跳跃未收敛到超根（depth 与 gpar 不一致？）"
            P0 = S
            P3 = torch.where(
                isroot[..., None],
                seg[:, :, 3],
                P0.gather(1, gpar[..., None].expand(B, T, 3)),
            )
            P2 = P3 + seg[:, :, 2]
            P1 = P2 + seg[:, :, 1]
            P = torch.stack([P0, P1, P2, P3], 2) * br[..., None, None].to(dtype)
        elif mode == "level":
            depth = gen_depth(gpar, br) if depth is None else depth
            gf = (gpar + torch.arange(B, device=dev)[:, None] * T).reshape(-1)
            segf = seg.reshape(B * T, 4, 3)
            idx = torch.nonzero(br.reshape(-1)).squeeze(1)
            d = depth.reshape(-1)[idx]
            o_ = torch.argsort(d, stable=True)
            idx, d = (idx[o_], d[o_])
            cnt = torch.bincount(
                d, minlength=int(d.max()) + 1 if len(d) else 1
            ).tolist()
            rank = torch.zeros(B * T, dtype=torch.long, device=dev)
            parts_i, parts_v, prev, s0 = ([], [], None, 0)
            for lv in range(1, len(cnt)):
                ii = idx[s0 : s0 + cnt[lv]]
                s0 += cnt[lv]
                sg = segf[ii]
                P3 = sg[:, 3] if lv == 1 else prev[rank[gf[ii]]]
                P2 = P3 + sg[:, 2]
                P1 = P2 + sg[:, 1]
                P0 = P1 + sg[:, 0]
                rank[ii] = torch.arange(len(ii), device=dev)
                prev = P0
                parts_i.append(ii)
                parts_v.append(torch.stack([P0, P1, P2, P3], 1))
            P = torch.zeros(B * T, 4, 3, dtype=dtype, device=dev)
            if parts_i:
                P = P.index_put((torch.cat(parts_i),), torch.cat(parts_v))
            P = P.reshape(B, T, 4, 3)
        else:
            raise ValueError(mode)
        sw = None
        if Fr is None and t is not None:
            Fr, sw = frame0(t.to(dtype))
        Pl = P
        if Fr is not None:
            o = torch.zeros(B, 3, dtype=dtype, device=dev) if o is None else o.to(dtype)
            P = (
                torch.einsum("btkc,bcd->btkd", Pl, Fr.to(dtype)) + o[:, None, None, :]
            ) * br[..., None, None].to(dtype)
        return dict(P=P, Pl=Pl, sb=s * br.to(dtype), br=br, isroot=isroot, Fr=Fr, sw=sw)

    def forward(
        self,
        x,
        b,
        Fr=None,
        o=None,
        t=None,
        mode="jump",
        clamp=True,
        f32=False,
        dtype=torch.float64,
        check=False,
    ):
        """x (B, T, D) 标准化 token（G4 collate 布局）→ geometry() 的 dict，另加原值 z、logsb、u。"""
        z, logsb, u = self.raw(x, clamp, dtype)
        out = self.geometry(
            z, logsb, b, Fr=Fr, o=o, t=t, mode=mode, f32=f32, check=check
        )
        out.update(z=z, logsb=logsb, u=u)
        return out


def struct_feats(nchild, gpar, valid=None):
    """生成顺序（位置 0 = 超根）的拓扑 → 结构特征 dict（numpy；形状同输入，超根与补齐处 0）。
    nchild、gpar：(n + 1,) 单棵，或 (B, T) 补齐批（G4 collate 布局）；valid 缺省 = 位置 ≤ Σ nchild。
    新特征（与切段无关；单子链上的结点取链头的值，链序号 / 链长除外）：
      leaves 子树叶数；strahler（叶 1；子中最大阶出现 ≥ 2 次则 +1；单子结点取子的阶）；bif_depth 祖先中 ≥ 2 子的个数（根 0）；
      bif_height 向下到叶的路径上 ≥ 2 子结点（含自身）个数的最大值（叶 0）；chain_idx 在单子链中的序号（链头 0）；chain_len 链长；
      sib_rank_leaf 链头在父分叉的子中按叶数从大到小的名次（并列按生成位置；根在各根中排）；log_leaf_share log(链头叶数 / 父分叉叶数)
      （根：对全部叶）；n_sib_anat 父分叉的子数（根：根数）。chain_head 为链头的生成位置（辅助量，非特征）。
    旧特征（对照；受切段影响）：depth（超根 0、根 1）、depth_rel（÷ 该树最大深度）、size 子树分支数、height 到叶的最长结点数、sib 兄弟序、
      nsib 兄弟数、rootid、sib_rank_size 按子树大小的兄弟名次、log_size_share log(size / 父的 size)（根：÷ n）、nchild。
    """
    nchild = np.asarray(nchild, np.int64)
    gpar = np.asarray(gpar, np.int64)
    single = nchild.ndim == 1
    if single:
        nchild, gpar = (nchild[None], gpar[None])
        valid = None if valid is None else np.asarray(valid, bool)[None]
    B, T = nchild.shape
    pos = np.broadcast_to(np.arange(T), (B, T))
    valid = (
        pos <= nchild.sum(1, keepdims=True)
        if valid is None
        else np.asarray(valid, bool)
    )
    br = valid & (pos > 0)
    N = B * T
    brf = br.ravel()
    nc = nchild.ravel()
    pf = pos.ravel()
    gp = (gpar + np.arange(B)[:, None] * T).ravel()
    dep = brf.astype(np.int64)
    A = gp.copy()
    for _ in range(int(np.ceil(np.log2(max(T, 2))))):
        dep = dep + dep[A]
        A = A[A]
    bv = np.flatnonzero(brf)
    o = np.argsort(dep[bv], kind="stable")
    bv_s = bv[o]
    dmax = int(dep[bv].max()) if len(bv) else 0
    cuts = np.searchsorted(dep[bv_s], np.arange(1, dmax + 2))
    levels = [bv_s[cuts[i] : cuts[i + 1]] for i in range(dmax)]
    I = lambda: np.zeros(N, np.int64)
    L, S, Hb, Hn, size, mS, cS, mHb, mHn = (I(), I(), I(), I(), I(), I(), I(), I(), I())
    for v in reversed(levels):
        leaf = nc[v] == 0
        L[v] = np.where(leaf, 1, L[v])
        size[v] += 1
        S[v] = np.where(leaf, 1, mS[v] + (cS[v] >= 2))
        Hb[v] = np.where(leaf, 0, mHb[v] + (nc[v] >= 2))
        Hn[v] = np.where(leaf, 0, mHn[v] + 1)
        p = gp[v]
        np.add.at(L, p, L[v])
        np.add.at(size, p, size[v])
        np.maximum.at(mS, p, S[v])
        np.maximum.at(mHb, p, Hb[v])
        np.maximum.at(mHn, p, Hn[v])
        np.add.at(cS, p, (S[v] == mS[p]).astype(np.int64))
    bd, ci, head = (I(), I(), np.arange(N))
    for li, v in enumerate(levels):
        if li == 0:
            continue
        p = gp[v]
        bif = nc[p] >= 2
        bd[v] = bd[p] + bif
        head[v] = np.where(bif, v, head[p])
        ci[v] = np.where(bif, 0, ci[p] + 1)
    clen = I()
    np.maximum.at(clen, head[bv], ci[bv] + 1)

    def rank_by(key):
        """兄弟（同一 gp）间按 key 从大到小、再按生成位置的名次。"""
        oo = np.lexsort((pf[bv], -key[bv], gp[bv]))
        g = gp[bv][oo]
        st = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
        r = np.arange(len(oo)) - np.repeat(st, np.diff(np.r_[st, len(oo)]))
        out = I()
        out[bv[oo]] = r
        return out

    sib = rank_by(np.zeros(N, np.int64))
    rid = I()
    for li, v in enumerate(levels):
        rid[v] = sib[v] if li == 0 else rid[gp[v]]
    ph = gp[head]
    dmax_t = np.repeat(
        np.array([dep[b * T : (b + 1) * T].max() for b in range(B)], np.int64), T
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        f = dict(
            leaves=L[head],
            strahler=S,
            bif_depth=bd,
            bif_height=Hb,
            chain_idx=ci,
            chain_len=clen[head],
            sib_rank_leaf=rank_by(L)[head],
            log_leaf_share=np.log(L[head] / np.maximum(L[ph], 1)),
            n_sib_anat=nc[ph],
            chain_head=head - np.arange(N) // T * T,
            depth=dep,
            depth_rel=dep / np.maximum(dmax_t, 1),
            size=size,
            height=Hn,
            sib=sib,
            nsib=nc[gp],
            rootid=rid,
            sib_rank_size=rank_by(size),
            log_size_share=np.log(size / np.maximum(size[gp], 1)),
            nchild=nc.copy(),
        )
    out = {}
    for k_, v in f.items():
        v = np.where(brf, v, 0).reshape(B, T)
        out[k_] = v[0] if single else v
    return out


def inner_weights(m=8, t_range=SURF_T, dtype=torch.float64, device="cpu"):
    """(m, 4) Bernstein 3 阶在 t = linspace(t_range, m) 上的权重，列序 [P0, P1, P2, P3]（= curve_basis.design(t, 3, "bern")）。"""
    from .geometry import design, BERN

    return torch.as_tensor(
        design(np.linspace(t_range[0], t_range[1], m), 3, BERN),
        dtype=dtype,
        device=device,
    )


def inner_points(P, m=8, t_range=SURF_T):
    """P (B, T, 4, 3) 控制点 → (B, T, m, 3) 内段点。"""
    return torch.einsum(
        "mk,btkc->btmc", inner_weights(m, t_range, P.dtype, P.device), P
    )


def _excluded(gp, T, grand):
    """gp (Bc, T) 生成顺序父指针 → (Bc, T, T) bool：j 是 i 自身 / 父 / 子 / 兄弟（同一真实父；超根不算）[/ 祖父 / 孙]。"""
    Ii = torch.arange(T, device=gp.device)[None, :, None]
    Jj = torch.arange(T, device=gp.device)[None, None, :]
    pi = gp[:, :, None]
    pj = gp[:, None, :]
    ex = (Ii == Jj) | (Jj == pi) | (pj == Ii) | (pi == pj) & (pi > 0)
    if grand:
        gg = gp.gather(1, gp)
        ex = (
            ex
            | (Jj == gg[:, :, None]) & (gg[:, :, None] > 0)
            | (gg[:, None, :] == Ii) & (Ii > 0)
        )
    return ex


def _pdist(a, b_):
    """(…, n, 3) × (…, k, 3) → (…, n, k) 欧氏距离，直接求差的平方和（不用矩阵乘的近似式，与 numpy 暴力参照同精度）。
    CPU 用 cdist 的直接算法；GPU 用广播（cdist 的直接算法在 GPU 上慢约 60 倍，B1 实测 30 ms 对 0.5 ms）。"""
    if a.is_cuda:
        return torch.linalg.vector_norm(
            a[..., :, None, :] - b_[..., None, :, :], dim=-1
        )
    return torch.cdist(a, b_, compute_mode="donot_use_mm_for_euclid_dist")


@torch.no_grad()
def _nearest(X, br, gp, grand, max_cells, max_pairs, tol):
    """X (B, T, m, 3) 内段点 → (dmin (B, T)（无可比分支 = inf），nn (B, T) 最近分支的生成位置（无 = −1）)。"""
    B, T, m, _ = X.shape
    dev = X.device
    dt = X.dtype
    c = X.mean(2)
    r = torch.linalg.vector_norm(X - c[:, :, None], dim=-1).amax(2)
    mid = X[:, :, m // 2]
    dmin = torch.full((B, T), math.inf, dtype=dt, device=dev)
    nn_ = torch.full((B, T), -1, dtype=torch.long, device=dev)
    nval = (br.sum(1) + 1).tolist()
    b0 = 0
    cdist = _pdist
    while b0 < B:
        b1 = b0 + 1
        Tc = nval[b0]
        while b1 < B and (b1 + 1 - b0) * max(Tc, nval[b1]) ** 2 <= max_cells:
            Tc = max(Tc, nval[b1])
            b1 += 1
        sl = slice(b0, b1)
        Bc = b1 - b0
        brc = br[sl, :Tc]
        gpc = gp[sl, :Tc]
        allowed = ~_excluded(gpc, Tc, grand) & brc[:, :, None] & brc[:, None, :]
        UB = torch.where(
            allowed,
            cdist(mid[sl, :Tc], mid[sl, :Tc]),
            torch.full((), math.inf, dtype=dt, device=dev),
        ).amin(2)
        LB = cdist(c[sl, :Tc], c[sl, :Tc]) - r[sl, :Tc, None] - r[sl, None, :Tc]
        bb, ii, jj = torch.nonzero(
            allowed & (LB <= UB[:, :, None] + tol), as_tuple=True
        )
        del allowed, LB
        dp = torch.empty(len(bb), dtype=dt, device=dev)
        Xc = X[sl, :Tc]
        for s in range(0, len(bb), max_pairs):
            e = s + max_pairs
            dp[s:e] = (
                cdist(Xc[bb[s:e], ii[s:e]], Xc[bb[s:e], jj[s:e]]).flatten(1).amin(1)
            )
        key = bb * Tc + ii
        dm = torch.full((Bc * Tc,), math.inf, dtype=dt, device=dev).scatter_reduce(
            0, key, dp, "amin"
        )
        hit = dp == dm[key]
        jb = torch.full((Bc * Tc,), T, dtype=torch.long, device=dev).scatter_reduce(
            0, key[hit], jj[hit], "amin"
        )
        dmin[sl, :Tc] = dm.view(Bc, Tc)
        nn_[sl, :Tc] = torch.where(jb < T, jb, torch.full_like(jb, -1)).view(Bc, Tc)
        b0 = b1
    return (dmin, nn_)


def crowding(
    P,
    sb,
    gpar,
    valid,
    m=8,
    t_range=SURF_T,
    grand=False,
    grad=False,
    max_cells=16000000,
    max_pairs=200000,
    tol=1e-06,
):
    """每分支的拥挤度 ratio = 内段点到可比分支（非自身 / 父 / 子 / 兄弟 [/ 祖父 / 孙]）内段点的最近距离 ÷ 本分支 s_b。
    P (B, T, 4, 3) 控制点（任一刚体坐标系）；sb (B, T)；gpar、valid (B, T)。→ dict(ratio (B, T)，dmin (B, T) mm，nn (B, T) 最近分支的生成位置)；
    无可比分支的分支 ratio = dmin = inf、nn = −1；超根与补齐处同。grad=True：最近对搜索不求导，再对选中的对重算距离（对 P、sb 可微）。
    """
    B, T = gpar.shape
    pos = torch.arange(T, device=gpar.device)[None].expand(B, T)
    br = valid & (pos > 0)
    X = inner_points(P.detach(), m, t_range)
    dmin, nn_ = _nearest(X, br, gpar, grand, max_cells, max_pairs, tol)
    if grad:
        Xg = inner_points(P, m, t_range)
        ok = nn_ >= 0
        Xj = Xg.gather(1, nn_.clamp(min=0)[:, :, None, None].expand_as(Xg))
        dg = (
            torch.linalg.vector_norm(Xg[:, :, :, None] - Xj[:, :, None], dim=-1)
            .flatten(2)
            .amin(2)
        )
        dmin = torch.where(ok, dg, dmin)
    return dict(
        ratio=dmin / torch.where(br, sb, torch.ones_like(sb)), dmin=dmin, nn=nn_
    )


def crowd_feat(ratio, cap=32.0):
    """有界的网络输入：log1p(min(ratio, cap))（inf → log1p(cap)）。"""
    return torch.log1p(torch.clamp(ratio, max=cap))


def sf_raw(nchild, gpar):
    """生成顺序的拓扑 → (n + 1, 9) 原始结构特征（计数取 log1p）、子树大小 (n + 1,)、其余 struct_feats 量。"""
    f = struct_feats(nchild, gpar)
    X = np.stack(
        [np.log1p(f[k]) if k != "log_leaf_share" else f[k] for k in SF_KEYS], -1
    ).astype(np.float64)
    X[0] = 0.0
    return (X, f)


class GEnc(nn.Module):
    """A2 的轻编码器：拓扑编码器输出（_se_x）+ 干净码的傅里叶特征 → 2 层自注意力 → 学到的查询做注意力池化 → (μ, log σ²)。"""

    def __init__(self, d, D, nfq, d_e=192, d_g=16, layers=2, heads=4, drop=0.1):
        super().__init__()
        self.nfq = nfq
        self.in_s = nn.Linear(d, d_e)
        self.in_x = nn.Linear(D * (1 + 2 * nfq), d_e)
        self.blocks = nn.ModuleList([Block(d_e, heads, drop) for _ in range(layers)])
        self.q = nn.Parameter(torch.randn(1, 1, d_e) * 0.02)
        self.pool = Attn(d_e, heads)
        self.norm = nn.LayerNorm(d_e)
        self.head = nn.Linear(d_e, 2 * d_g)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()

    def forward(self, se_x, x0, em, valid, pos):
        emf = em.float()
        br = valid & (pos > 0)
        with fp32(x0.device):
            f = (fourier(x0.float() * emf, self.nfq) * emf[..., None]).flatten(-2)
        h = (self.in_s(se_x.float()) + self.in_x(f)) * br[..., None]
        mask = br[:, None, None, :]
        for blk in self.blocks:
            h = blk(h, mask=mask)
        p = self.pool(self.q.expand(h.shape[0], 1, -1), h, mask)[:, 0]
        with fp32(x0.device):
            mu, lv = self.head(self.norm(p.float())).chunk(2, -1)
        return (mu, lv.clamp(-10.0, 4.0))


class DenoiserD(Denoiser):
    """G4 Denoiser + G5 框架 D 的条件（见模块说明）。gcfg：pose_cond、struct_feats、self_cond、arm、d_g、geo_drop。"""

    def __init__(
        self, cfg, D, clip, gcfg, te_d=256, te_layers=4, te_heads=4, nfq=NFQ, t_sin=64
    ):
        super().__init__(
            cfg,
            D,
            clip,
            te_d=te_d,
            te_layers=te_layers,
            te_heads=te_heads,
            nfq=nfq,
            t_sin=t_sin,
        )
        g = self.gcfg = dict(gcfg)
        d = cfg.d
        nc = (
            (N_POSE if g["pose_cond"] else 0)
            + (N_GT + N_GG if g["arm"] == "A1" else 0)
            + (g["d_g"] + 1 if g["arm"] == "A2" else 0)
            + (1 if g["geo_drop"] > 0 else 0)
        )
        self.nc = nc
        self.c_net = self.c_tok = self.ada = self.sf_in = self.sc_in = self.geo_tok = (
            self.genc
        ) = None
        if nc:
            self.c_net = nn.Sequential(nn.Linear(nc, d), nn.GELU(), nn.Linear(d, d))
            self.c_tok = nn.Linear(d, d)
            self.ada_in = nn.Linear(d, D_ADA)
            self.ada = nn.ModuleList([nn.Linear(D_ADA, 4 * d) for _ in self.content])
            for lin in [self.c_tok, *self.ada]:
                with torch.no_grad():
                    lin.weight.zero_()
                    lin.bias.zero_()
        if g["struct_feats"]:
            self.sf_in = nn.Linear(N_SF, d)
            with torch.no_grad():
                self.sf_in.weight.zero_()
                self.sf_in.bias.zero_()
        if g["self_cond"]:
            self.sc_in = nn.Sequential(nn.Linear(D + 14, d), nn.GELU(), nn.Linear(d, d))
            with torch.no_grad():
                self.sc_in[-1].weight.zero_()
                self.sc_in[-1].bias.zero_()
        if g["geo_drop"] > 0:
            self.geo_tok = nn.Embedding(2, d)
            with torch.no_grad():
                self.geo_tok.weight.zero_()
        if g["arm"] == "A2":
            self.genc = GEnc(d, D, nfq, d_g=g["d_g"], drop=cfg.drop)

    def set_topo(self, b):
        self.set_topology(b["nchild"], b["an"], b["ds"], b.get("addr"))

    def encode_g(self, b, x0):
        """A2：→ (μ, log σ²) (B, d_g)；须先 set_topo(b)。"""
        B, T = b["nchild"].shape
        pos = torch.arange(T, device=x0.device)[None].expand(B, T)
        return self.genc(self._se_x, x0, b["em"], b["valid"], pos)

    def forward(self, b, xt, t, sc=None, cv=None, geo_known=None, topo_ready=False):
        """b：collate_g5 的批（张量）；xt (B, T, D)；t (B,)；sc (B, T, D + 14) 自条件特征或 None；cv (B, nc) 条件向量或 None；
        geo_known (B,) bool 或 None；topo_ready：本批已 set_topo（同一批多次前向时省掉拓扑编码器）。→ v̂ (B, T, D)（fp32，掩码外为 0）。
        所有新输入为 None / 0 时与 G4 Denoiser.forward 相同。"""
        c = self.cfg
        nchild, gpar, valid, em = (b["nchild"], b["gpar"], b["valid"], b["em"])
        B, T = nchild.shape
        dev = nchild.device
        pos = torch.arange(T, device=dev)[None].expand(B, T)
        if not topo_ready:
            self.set_topo(b)
        nsib = nchild.gather(1, gpar)
        pend = 1 + (nchild.cumsum(1) - nchild) - pos
        se = self.struct_emb(
            pos, gpar, b["depth"], b["sib"], nsib, b["rootid"], pend.clamp(min=0)
        )
        br = (valid & (pos > 0))[..., None]
        emf = em.float()
        if self.sf_in is not None:
            se = se + self.sf_in(b["sf"].float()) * br
        with fp32(dev):
            f = (fourier(xt.float() * emf, self.nfq) * emf[..., None]).flatten(-2)
        ce = self.c_mix(self.x_in(f)) * br
        if self.sc_in is not None and sc is not None:
            ce = ce + self.sc_in(sc.float()) * br
        cpar = ce.gather(1, gpar[..., None].expand(B, T, c.d))
        te = self.t_mlp(sincos(t, self.t_sin))
        x = (
            ce
            + se
            + self.cond(b["an"], b["ds"])[:, None]
            + self.par_c(cpar)
            + te[:, None]
        )
        mods = None
        if self.c_net is not None:
            assert cv is not None and cv.shape == (B, self.nc), (
                None if cv is None else cv.shape,
                self.nc,
            )
            ch = self.c_net(cv.float())
            x = x + self.c_tok(ch)[:, None] * (pos == 0)[..., None]
            sh = F.silu(self.ada_in(F.silu(ch)))
            mods = [a(sh) for a in self.ada]
        if self.geo_tok is not None:
            gk = (
                torch.zeros(B, dtype=torch.long, device=dev)
                if geo_known is None
                else geo_known.long()
            )
            x = x + self.geo_tok(gk)[:, None] * valid[..., None]
        mask = valid[:, None, None, :]
        for li, (blk, tl) in enumerate(zip(self.content, self.t_blk)):
            h = x + tl(te)[:, None].to(x.dtype)
            if mods is None:
                x = blk(h, mask=mask)
            else:
                s1, c1, s2, c2 = mods[li].chunk(4, -1)
                u = blk.n1(h) * (1 + c1[:, None]) + s1[:, None]
                h = h + blk.drop(blk.attn(u, u, mask))
                x = h + blk.drop(blk.ff(blk.n2(h) * (1 + c2[:, None]) + s2[:, None]))
        with fp32(dev):
            return self.head(self.norm_c(x.float())) * emf


def build_cv(model, b, g=None, gpres=None, geo_known=None):
    gc = model.gcfg
    B = b["nchild"].shape[0]
    dev = b["nchild"].device
    parts = []
    if gc["pose_cond"]:
        parts.append(b["pose"].float())
    if gc["arm"] == "A1":
        parts.append(b["ge"].float())
    if gc["arm"] == "A2":
        gp = torch.ones(B, device=dev) if gpres is None else gpres.float()
        parts += [g.float() * gp[:, None], gp[:, None]]
    if gc["geo_drop"] > 0:
        parts.append(
            (torch.zeros(B, device=dev) if geo_known is None else geo_known.float())[
                :, None
            ]
        )
    return torch.cat(parts, -1) if parts else None


@torch.no_grad()
def sc_feats(dec, b, xh):
    """x̂0（标准化）→ 自条件特征 (B, T, D + 14)：[x̂0 截到 clip（掩码外 0）, asinh(病人系 P / 50)（12）, 拥挤度特征（1）, 1]。"""
    em = b["em"]
    emf = em.float()
    B, T = em.shape[:2]
    with fp32(xh.device):
        g = dec(xh.float(), b, mode="jump", dtype=torch.float32)
        Pp = torch.einsum("btkc,bcd->btkd", g["Pl"], b["Fr"].float())
        cr = crowding(g["Pl"], g["sb"], b["gpar"], b["valid"])["ratio"]
        br = g["br"].float()[..., None]
        xc = (
            torch.maximum(
                torch.minimum(xh.float(), dec.clip.float()), -dec.clip.float()
            )
            * emf
        )
        f = (
            torch.cat(
                [
                    xc,
                    torch.asinh(Pp.reshape(B, T, 12) / SC_SCALE),
                    crowd_feat(cr)[..., None],
                    torch.ones(B, T, 1, device=xh.device),
                ],
                -1,
            )
            * br
        )
    return f


@torch.no_grad()
def ddim(
    model,
    dec,
    sc,
    b,
    xT,
    steps,
    eta=0.0,
    zs=None,
    cv=None,
    known=None,
    kmask=None,
    keps=None,
    geo_exact=False,
):
    """DDIM（η ∈ [0, 1]）。xT (B, T, D) 标准正态 → 标准化 x̂_0 (B, T, D) float64；每步 x̂_0 截到 ±clip。
    zs：η > 0 时每步的噪声 (S, B, T, D)。自条件：特征取上一步的 x̂_0（第一步为 0）。
    known / kmask：替换法（同 g4_diff.ddim；已知根 token 用它）。geo_exact：几何维（z、log s_b）每步直接置为 known 的干净值并打开「几何已知」标志
    （须以 --geo-drop > 0 训练；即 p(u | 几何) 的精确条件采样）。"""
    dev = xT.device
    m = b["em"].double()
    x = xT.double() * m
    B = x.shape[0]
    ts = ddim_steps(steps, sc.T)
    cl = model.clip
    with amp(dev):
        model.set_topo(b)
    D = x.shape[-1]
    gd = torch.zeros(D, dtype=torch.bool, device=dev)
    gd[: ZD + 1] = True
    gk = None
    if known is not None:
        known = known.double() * m
        kmask = kmask & b["em"]
        keps = (keps if keps is not None else torch.zeros_like(known)).double()
    if geo_exact:
        assert (
            known is not None and model.geo_tok is not None
        ), "geo_exact 需要 known 与以 --geo-drop 训练的模型"
        gmask = gd.expand_as(known) & b["em"]
        kmask = kmask & ~gmask
        gk = torch.ones(B, dtype=torch.bool, device=dev)
    feats = (
        torch.zeros(B, x.shape[1], D + 14, device=dev)
        if model.sc_in is not None
        else None
    )
    for i, t in enumerate(ts):
        tp = ts[i + 1] if i + 1 < len(ts) else 0
        tt = torch.full((B,), t, dtype=torch.long, device=dev)
        if known is not None:
            x = torch.where(kmask, sc.sa[t] * known + sc.sn[t] * keps, x)
        if geo_exact:
            x = torch.where(gmask, known, x)
        with amp(dev):
            vh = model(b, x.float(), tt, sc=feats, cv=cv, geo_known=gk, topo_ready=True)
        a, s = (sc.sa[t], sc.sn[t])
        x0 = torch.minimum(torch.maximum(a * x - s * vh.double(), -cl), cl)
        if known is not None:
            x0 = torch.where(kmask, known, x0)
        if geo_exact:
            x0 = torch.where(gmask, known, x0)
        if model.sc_in is not None:
            feats = sc_feats(dec, b, x0 * m)
        eps = (x - a * x0) / s
        abp = sc.ab[tp]
        abt = sc.ab[t]
        if eta > 0 and tp > 0:
            sig = eta * torch.sqrt((1 - abp) / (1 - abt)) * torch.sqrt(1 - abt / abp)
            x = (
                torch.sqrt(abp) * x0
                + torch.sqrt((1 - abp - sig**2).clamp_min(0)) * eps
                + sig * zs[i].double()
            ) * m
        else:
            x = (sc.sa[tp] * x0 + sc.sn[tp] * eps) * m
    if known is not None:
        x = torch.where(kmask, known, x)
    if geo_exact:
        x = torch.where(gmask, known, x)
    return x
