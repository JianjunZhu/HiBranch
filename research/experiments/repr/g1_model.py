#!/usr/bin/env python3
"""Model of G1 (EXPERIMENT_LOG §82.42.30): AR-Transformer ordered by branch sequence, generating per tree (number_of_subbranches, gain_symbol_k, 24-dimensional geometry code yq).

Sequence (see g1_common): position 0 = virtual superroot (one field: root count), positions 1..nb = branches, level-by-level by depth, within each level in parent branch order then sibling order.
Factorization of joint distribution: p(number of roots | condition) · ∏_i p(k_i, yq_i[0..23], branch_count_i) | Content of position <i> (condition), branch with 26 fields regressed sequentially.

Outer layer (branch level, one branch per token)
  content_flow token_j = content(k_j, yq_j, child_branch_count_j) + structure(j) + parent_branch_content + condition; causal self-attention (full: observe ≤ j positions);
           ancestors: consider only the ancestor chain of H_j.
  Query flow: Before generating position i, the structural properties of i are already determined by the preceding subtree count: parent branch pointer, depth, sibling order, total sibling count, root assignment, generated count, and pending generation count.
           q_i = structure(i) + parent_branch_content + H_parent + (full) H_{i-1} + condition, then cross-attention over H_{<i} (full) or H_ancestors (ancestors) → ctx_i.
           Which "branch to look at" is determined by i's structural metrics instead of letting the previous token guess the next branch.
  Structural quantity: depth, sibling order, total sibling count, root index embedded by lookup table; generation position, parent branch position, difference between them, pending generation count by sine feature.
           Among the 6 address values in the bitstream, only depth and sibling order are known at generation time (subtree size, bitstream index, total branch count depend on ungenerated parts), thus cannot be used.
           In ancestors mode, dependencies from other branches (generated position, parent position, positional difference, number to generate) are not provided; attention is solely focused on the ancestral chain.
inner (branch inner, 26 fields: k, yq×24, child branch count; child branch count at the end)
  Small Causal Transformer: token_t = positional_embedding + ctx_i + prev_field_value; output classification distribution (2·kmax+1 classes),
  yq discretization of logistic mixture, classification distribution of sub-branch count (64 classes).
  The distribution of yq is parameterized in z = yq·e^{−g} (g = Δ·k, input space of the decoder) as: the mixed distribution is defined on z̃ = (z − m)/s (m, s are per-dimensional statistics from the training set)
  Mean and standard deviation, fixed affine transformation, for numerical conditions), probability of integer n = increment of mixed CDF on [(n−½)e^{−g}, (n+½)e^{−g})];
  The integer values at both ends (±4095) consume the tail of each side, thus normalizing within the support.
Condition on anatomy and dataset embeddings. Index 0 omits the dataset and replaces the dataset index with probability 10% during training.
Number of roots: a small MLP provides a categorical distribution from 1 to 63 (recorded in the root branch count at position 0).
Sampler: Incremental version (layer-wise cached K/V) sharing the same weights as training, multiple trees aligned at the same generation position and batch-forwarded; temperature τ: classification uses p^(1/τ),
  Scale of mixed component by τ (mixed weight unchanged); random numbers are provided per tree by caller (independent of batch composition). Do not sample when symbol is given, only accumulate log probabilities,
  Check log-likelihood consistency between incremental paths and teacher-forced paths.
"""
import math
from dataclasses import dataclass, asdict, field

import torch
import torch.nn as nn
import torch.nn.functional as F

P = 24                      # Geometry code dimension
NF = P + 2                  # Number of fields per branch
AR_N = 64                   # Number of child branches support 0..63
YQ_S = 4095                 # Geometry support ±4095
NU = 2 * P + 2              # Number of uniformly random values per branch: k 1, yq 2 per dimension (component, component inner), sub-branch count: 1
Z_CLIP = 30.0               # truncation of z̃ in input features (affects only features fed to the network, not probabilities)
LS_MIN, LS_MAX = -9.0, 6.0  # range of mixed component log scale (z̃ units)


@dataclass
class Cfg:
    d: int = 384; heads: int = 8; n_content: int = 8; n_query: int = 2
    d_in: int = 256; heads_in: int = 4; n_inner: int = 4
    drop: float = 0.1; n_mix: int = 10; n_fourier: int = 4; n_sin: int = 24
    context: str = "full"                                   # full | ancestors
    kmax: int = 129; delta: float = 1.0 / 32
    anats: list = field(default_factory=list); datasets: list = field(default_factory=list)   # Dataset index = list position + 1 (0 = none)
    z_mean: list = field(default_factory=lambda: [0.0] * P); z_std: list = field(default_factory=lambda: [1.0] * P)
    max_depth: int = 256; max_root: int = 16

    def to_dict(self):
        return asdict(self)


def sincos(x, n, base=5000.0):
    """Integer → 2n-dimensional sine features (frequencies 1 ... 1/base)."""
    f = torch.exp(-math.log(base) * torch.arange(n, device=x.device, dtype=torch.float32) / max(n - 1, 1))
    a = x.float()[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1)


def fourier(x, nf):
    """Real values → [x, sin(2^f x), cos(2^f x)], f = 0..nf−1."""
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
    """pre-norm block. cross = False: self-attention; cross = True: cross-attention on memory (H of content stream)."""

    def __init__(self, d, heads, drop, cross=False):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.attn = Attn(d, heads); self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)); self.drop = nn.Dropout(drop)
        self.nk = nn.LayerNorm(d) if cross else None

    def forward(self, x, mem=None, mask=None, causal=False):
        h = self.n1(x)
        x = x + self.drop(self.attn(h, h if mem is None else self.nk(mem), mask, causal))
        return x + self.drop(self.ff(self.n2(x)))

    # Incremental version (sampling): x (B, d) is the token at current position; K / V are pre-allocated as (B, heads, T, d/heads)
    def kv(self, tok):
        a = self.attn; h = self.n1(tok) if self.nk is None else self.nk(tok)
        return a.split(a.k(h)[:, None])[:, :, 0], a.split(a.v(h)[:, None])[:, :, 0]

    def step(self, x, K, V, n, mask=None):
        """Apply attention to the first n positions of K/V (cache already contains current position for self-attention). mask: (B, n) boolean, True = visible."""
        a = self.attn; q = a.split(a.q(self.n1(x))[:, None])
        y = F.scaled_dot_product_attention(q, K[:, :, :n], V[:, :, :n], attn_mask=None if mask is None else mask[:, None, None, :])
        x = x + a.o(y.transpose(1, 2).reshape(x.shape))
        return x + self.ff(self.n2(x))


def mix_logprob(par, n, step, m, s, n_mix):
    """Discretized logistic mixed logit probability. par (..., 3·n_mix): weights logit, mean, log scale (z̃ units); n: integer yq (...,);
    step = e^{−g} (...,); m, s: z̃ = (z − m)/s per dimension (broadcastable to n). support ±YQ_S, each end eats one tail side."""
    par = par.float(); lw, mu, ls = par[..., :n_mix], par[..., n_mix:2 * n_mix], par[..., 2 * n_mix:].clamp(LS_MIN, LS_MAX)
    nf = n.float(); inv = torch.exp(-ls)
    a = (((nf + 0.5) * step - m) / s)[..., None]; b = (((nf - 0.5) * step - m) / s)[..., None]
    a = (a - mu) * inv; b = (b - mu) * inv; mid = 0.5 * (a + b)
    left = mid < 0                                           # Use log σ from the caudal side to avoid 1 − 1 cancellation
    A = torch.where(left, F.logsigmoid(a), F.logsigmoid(-b)); Bv = torch.where(left, F.logsigmoid(b), F.logsigmoid(-a))
    exact = A + torch.log(-torch.expm1(-(A - Bv).clamp(min=1e-7)))
    approx = -mid - 2.0 * F.softplus(-mid) + torch.log((a - b).clamp(min=1e-30))   # component with narrow cells: density × width (midpoint method)
    ld = torch.where((a - b) > 1e-2, exact, approx)
    ld = torch.where((n == -YQ_S)[..., None], F.logsigmoid(a), ld)
    ld = torch.where((n == YQ_S)[..., None], F.logsigmoid(-b), ld)
    return torch.logsumexp(F.log_softmax(lw, -1) + ld, -1)


def cat_sample(logits, u, tau):
    """Classification distribution sampled by p^(1/τ) (inverse CDF, u ∈ [0,1)) → (index, log-probability of this index at τ = 1)."""
    lp = F.log_softmax(logits.double(), -1); p = torch.softmax(lp / tau, -1)
    idx = (p.cumsum(-1) < u[:, None]).sum(-1).clamp(max=logits.shape[-1] - 1)
    return idx, lp.gather(-1, idx[:, None])[:, 0]


class G1(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = c = cfg; d, di = c.d, c.d_in; self.nk = 2 * c.kmax + 1; ff = 1 + 2 * c.n_fourier
        self.register_buffer("zm", torch.tensor(c.z_mean, dtype=torch.float32)); self.register_buffer("zs", torch.tensor(c.z_std, dtype=torch.float32))
        # condition
        self.e_an = nn.Embedding(len(c.anats), d); self.e_ds = nn.Embedding(len(c.datasets) + 1, d)
        self.root_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, AR_N - 1))          # number of roots: 1..63
        # content
        self.e_k = nn.Embedding(self.nk + 1, d); self.e_c = nn.Embedding(AR_N, d)                    # the last index of k = superroot (k-none)
        self.c_in = nn.Sequential(nn.Linear(P * ff + 1, d), nn.GELU(), nn.Linear(d, d))
        self.c_mix = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.par_c = nn.Linear(d, d); self.par_cq = nn.Linear(d, d)                                  # Parent branch content → Content flow / Query flow
        # structure
        self.e_depth = nn.Embedding(c.max_depth, d); self.e_sib = nn.Embedding(AR_N, d); self.e_nsib = nn.Embedding(AR_N, d)
        self.e_root = nn.Embedding(c.max_root, d)
        self.s_pos = nn.Linear(2 * c.n_sin, d); self.s_ppos = nn.Linear(2 * c.n_sin, d); self.s_dpos = nn.Linear(2 * c.n_sin, d)
        self.s_pend = nn.Linear(2 * c.n_sin, d)
        # outer layer
        self.content = nn.ModuleList([Block(d, c.heads, c.drop) for _ in range(c.n_content)]); self.norm_c = nn.LayerNorm(d)
        self.query = nn.ModuleList([Block(d, c.heads, c.drop, cross=True) for _ in range(c.n_query)]); self.norm_q = nn.LayerNorm(d)
        self.q_par = nn.Linear(d, d); self.q_prev = nn.Linear(d, d)
        # inner layer
        self.i_pos = nn.Parameter(torch.zeros(NF, di)); nn.init.normal_(self.i_pos, std=0.02)
        self.i_ctx = nn.Linear(d, di); self.i_k = nn.Embedding(self.nk, di); self.i_g = nn.Linear(1, di)
        self.i_wz = nn.Parameter(torch.zeros(P, ff, di)); nn.init.normal_(self.i_wz, std=1.0 / math.sqrt(ff)); self.i_bz = nn.Parameter(torch.zeros(P, di))
        self.inner = nn.ModuleList([Block(di, c.heads_in, c.drop) for _ in range(c.n_inner)]); self.norm_i = nn.LayerNorm(di)
        self.h_k = nn.Linear(di, self.nk); self.h_c = nn.Linear(di, AR_N)
        self.h_y = nn.Sequential(nn.Linear(di, di), nn.GELU(), nn.Linear(di, 3 * c.n_mix))
        with torch.no_grad():                                                                        # Mixed component initial: mean spread, scale 1
            b = self.h_y[-1].bias; b.zero_(); b[c.n_mix:2 * c.n_mix] = torch.linspace(-1.5, 1.5, c.n_mix)
            self.h_y[-1].weight.mul_(0.1)

    # ------------------------------------------------------------------------------------------
    # Shared embedding
    # ------------------------------------------------------------------------------------------
    def gain(self, k):
        return self.cfg.delta * k.float()

    def znorm(self, yq, g):
        return (yq.float() * torch.exp(-g)[..., None] - self.zm) / self.zs

    def cond(self, an, ds):
        return self.e_an(an) + self.e_ds(ds)

    def content_emb(self, kidx, g, zt, nchild):
        """kidx: k + kmax (super root use 2·kmax + 1); zt: z̃ (..., 24); → (..., d)."""
        x = self.c_in(torch.cat([fourier(zt, self.cfg.n_fourier).flatten(-2), g[..., None]], -1))
        return self.c_mix(x + self.e_k(kidx) + self.e_c(nchild))

    def struct_emb(self, pos, ppos, depth, sib, nsib, rootid, pend):
        c = self.cfg
        s = self.e_depth(depth.clamp(max=c.max_depth - 1)) + self.e_sib(sib.clamp(max=AR_N - 1)) + self.e_nsib(nsib.clamp(max=AR_N - 1)) \
            + self.e_root(rootid.clamp(max=c.max_root - 1))
        if c.context == "full":                                  # Dependence on other branches: ancestors mode not given
            s = s + self.s_pos(sincos(pos, c.n_sin)) + self.s_ppos(sincos(ppos, c.n_sin)) + self.s_dpos(sincos(pos - ppos, c.n_sin)) \
                + self.s_pend(sincos(pend, c.n_sin))
        return s

    def inner_tokens(self, ctx, kidx, g, zt):
        """Teacher forcing: 26 tokens (token_t prediction field t, with field t−1 value). ctx (N, d) → (N, 26, d_in)."""
        e = self.i_pos[None] + self.i_ctx(ctx)[:, None]
        v1 = self.i_k(kidx) + self.i_g(g[:, None])
        vz = torch.einsum("npf,pfe->npe", fourier(zt, self.cfg.n_fourier), self.i_wz) + self.i_bz
        return torch.cat([e[:, :1], e[:, 1:2] + v1[:, None], e[:, 2:] + vz], 1)

    # ------------------------------------------------------------------------------------------
    # Teacher forced
    # ------------------------------------------------------------------------------------------
    def forward(self, b, return_ctx=False):
        """b: generation order array padded to (B, T) (T = maximum branch count + 1; position 0 = root above)
             k (B,T), yq (B,T,24), nchild, gpar, depth, sib, rootid, valid (B,T) Boolean, an (B,), ds (B,); ancestors pattern also requires anc (B,T,T).
           optional k_ctx (B,T), yq_ctx (B,T,24) (G1.1, §82.42.30.6): content used when branches serve as context for other branches (outer content flow and query flow consume it);
             The training objective and the conditional relationship between current branch inner fields still use k, yq (true values). When not provided, context = k, yq, matching the original bit-wise computation exactly.
        → dict: lp_root (B,), lp_k (N,), lp_y (N,24), lp_c (N,), tree (N,) (branch indices within batch), N = total number of branches.
        when return_ctx = True, only perform outer layer and return (ctx (B, T−1, d), cnd (B, 1, d)) (for one-step use)."""
        c = self.cfg; k, yq, nchild, gpar, valid = b["k"], b["yq"], b["nchild"], b["gpar"], b["valid"]
        B, T = nchild.shape; dev = nchild.device; full = c.context == "full"
        pos = torch.arange(T, device=dev)[None].expand(B, T)
        g = self.gain(k); zt = self.znorm(yq, g)
        kc = b.get("k_ctx")
        if kc is None:                                                       # context content = actual content (original path)
            kc, gc, ztc = k, g, zt
        else:
            gc = self.gain(kc); ztc = self.znorm(b["yq_ctx"], gc)
        kidx = (kc + c.kmax).clamp(0, self.nk - 1); kidx = torch.where(pos == 0, torch.full_like(kidx, self.nk), kidx)
        nsib = nchild.gather(1, gpar)
        pend = 1 + (nchild.cumsum(1) - nchild) - pos                         # Number of already assigned but not yet generated items at generation position i (including i itself)
        cnd = self.cond(b["an"], b["ds"])[:, None]
        ce = self.content_emb(kidx, gc, ztc * (pos > 0)[..., None], nchild)
        se = self.struct_emb(pos, gpar, b["depth"], b["sib"], nsib, b["rootid"], pend.clamp(min=0))
        gidx = gpar[..., None].expand(B, T, c.d); cpar = ce.gather(1, gidx)
        x = ce + se + cnd + self.par_c(cpar)
        cmask = None if full else (b["anc"] | torch.eye(T, dtype=torch.bool, device=dev))[:, None]
        for blk in self.content:
            x = blk(x, mask=cmask, causal=True)
        H = self.norm_c(x)
        # Query stream: position 1..T−1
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
        # Inner layer: count only valid branches
        sel = valid[:, 1:]; tree = torch.arange(B, device=dev)[:, None].expand(B, T - 1)[sel]
        k1, g1, z1, y1, c1 = k[:, 1:][sel], g[:, 1:][sel], zt[:, 1:][sel], yq[:, 1:][sel], nchild[:, 1:][sel]
        h = self.inner_tokens(ctx[sel], k1 + c.kmax, g1, z1)
        for blk in self.inner:
            h = blk(h, causal=True)
        with torch.autocast("cuda", enabled=False):                          # Output head and likelihood uniformly use fp32 (the mean of mixed distributions is more accurate than a quantized grid)
            h = self.norm_i(h.float())
            lp_k = F.log_softmax(self.h_k(h[:, 0]), -1).gather(1, (k1 + c.kmax)[:, None])[:, 0]
            lp_y = mix_logprob(self.h_y(h[:, 1:P + 1]), y1, torch.exp(-g1)[:, None], self.zm, self.zs, c.n_mix)
            lp_c = F.log_softmax(self.h_c(h[:, P + 1]), -1).gather(1, c1[:, None])[:, 0]
            lp_root = F.log_softmax(self.root_head(cnd[:, 0].float()), -1).gather(1, (nchild[:, :1] - 1).clamp(min=0))[:, 0]
        return dict(lp_root=lp_root, lp_k=lp_k, lp_y=lp_y, lp_c=lp_c, tree=tree)


# ------------------------------------------------------------------------------------------------
# Incremental sampling
# ------------------------------------------------------------------------------------------------
@torch.no_grad()
def sample(model, an, ds, cap, U, tau=1.0, force=None):
    """Batch sampling of entire trees (trees aligned to the same generation position within each batch).
    an, ds (B,): anatomy and dataset indices; cap (B,): maximum branch count (reject if branch count > cap, handled by caller via tree re-sampling);
    U(B, Tm + 1, NU): uniform random number (float64, row = generation position; row 0 uses only the last column for root count), Tm = floor(max cap);
    force = dict(nchild (B, T)[, k, yq]): do not sample unspecified fields, proceed with given symbols; sample default for missing fields. All three specified = teacher forcing (for log p verification);
      nchild (including root at position 0) = given topology, only sampling gain and geometry code (ladder arm); log-probability accumulated under τ = 1 model.
    → dict(nchild (B, Tm + 1), k, yq, gpar, nb (B,), status (B,): 0 completed / 1 over limit, logp (B,) τ = 1 log probability, steps)."""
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
        """Token at position i flows through the content stream and is written to H and the cache at each layer. cpar = None: parent branch content takes its own value (only for root super-node, same as teacher forcing with gpar[0] = 0)."""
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

    # Position 0: root count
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
    # The structural quantity of the super-root is identical to the value at teacher-forced position 0: position / parent position / depth / sibling order / root index = 0, nsib = nchild[gpar[0]] = number of roots, remaining to be generated = 1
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
        # Inner layer 26 steps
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
            elif t <= P:                                             # yq dimension t-1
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
            else:                                                    # child count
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
    unfinished = ~dead & (n_alloc > T)                               # Will not occur: n_alloc − 1 ≤ capi ≤ Tm
    assert not bool(unfinished.any())
    return dict(nchild=nchild, k=k, yq=yq, gpar=gpar, nb=torch.where(done, n_alloc - 1, torch.zeros_like(n_alloc)),
                status=dead.long(), logp=logp, steps=steps)


@torch.no_grad()
def onestep(model, b, U, tau=1.0, take_real=False):
    """One-step conditional sampling (first pass of G1.1): run a teacher-forced outer pass on the real tree. Each branch receives context from the following fields in b
    Content (true value): sampling within branch via k → yq[0..23] autoregression; no cross-branch feedback; number of sub-branches takes true value.
    b: input of G1.forward; U(B, T, NU): uniformly random numbers, one row per tree and position (column usage same as sample); temperature same as sample (classification p^(1/τ), component mixing scale × τ).
    when take_real = True, k and yq also take real values (verification: accumulated log p should match teacher's enforced value).
    → (k (B, T), yq (B, T, 24), logp (B,)) : position 0 and padding position are 0; under the model where logp = τ = 1, the sum of log-probabilities is [number of roots + sum over branches of (k, yq, number of child branches)].
    Identical line by line to g1_diag.onestep (implementation verified on CPU during diagnosis), except the outer layer calls forward(return_ctx=True)."""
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
