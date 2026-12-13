#!/usr/bin/env python3
"""Arm B v2 -- how many numbers does a patient's airway tree actually cost?

v1 (`tree_codec_net.py`) put the code into an autoregressive decoder over parent-relative branch
frames and failed on both counts: swapping in another held-out tree's code left the error unchanged
(the code carried no instance identity), and even with the ground-truth topology handed to it the
free-running geometry drifted to ~1.9 voxels.  Two implementation defects were confounded with the
scientific question, so v2 removes both before concluding anything about compressibility:

  * geometry in the ROOT frame -- a branch's placement no longer depends on its parent's
    reconstruction, so error is O(1) in depth instead of integrated along it.  Verified to cost
    nothing at the representation level: round-trip Chamfer is identical to the parent-frame form.
  * NON-autoregressive decoding -- given the topology, every branch has a structural address, and
    all branch geometries are decoded in one parallel pass.  There is no exposure bias left.

What is then measured is the clean question: with the topology given for free (it is ~280 symbols,
about 53 bytes), how many numbers must a code carry for the GEOMETRY of a specific patient's tree?
The rate axis is K codes of D dims each, spanning "one global vector" (K=1, the DeepSDF setting
that fails) to a structured per-instance state.

Controls, all evaluated through the same FROZEN geometry decoder so differences are attributable
to the code alone:
  code    -- this tree's own code                      (the arm)
  meancode-- the mean TRAINING code: an in-distribution generic tree, the honest "no information"
             baseline (z := 0 is off-manifold for the decoder and understates it)
  nocode  -- z := 0, kept only as a reference point
  swap    -- another held-out tree's code              (does the code carry instance identity?)
  ceiling -- ground-truth representation, round-tripped (the representation's own floor)
  full    -- raw anchors, no representation            (arm C upper bound)
A code that beats `swap` is carrying real instance information; the size of that gap, as a
function of the rate, is the curve this script exists to produce.

`--per-branch-dim d` switches the per-instance state from a POOLED code (K*D numbers describing the
whole tree) to a per-branch one (n_branch*d numbers, one small code per part).  Run at a matched
total rate, the two answer the mechanism question directly: if the per-branch form succeeds where
the pooled form fails at the SAME number of numbers, the obstacle is not rate but addressability --
a pooled vector cannot be queried per part, which is precisely the setting in which DeepSDF-style
global codes are asked to represent a multi-instance tree.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import os as _os                                                # §82.42.43: Default disable Transformer fast path (under CUDA + eval + no_grad it differs from training functions, §82.42.42.1)
if _os.environ.get("ARBOR_FASTPATH", "0") != "1":              # ARBOR_FASTPATH=1 Replay previous behavior (do not toggle here)
    torch.backends.mha.set_fastpath_enabled(False)
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tree_codec import encode_root, decode_root   # noqa: E402

MAX_ARITY = 6
CHAIN = [False]      # set from --param; pack() needs it and is called from many places
QUANT = [False]      # set from --rate-lambda; the eval paths must quantise exactly as training did
DEG, RDEG = 2, 1
CURVE_D, RPROF_D = 3 * (DEG + 1), RDEG + 1
XSEC_D = 4               # c1, c2 as reals; set by --xsec
XSEC = [False]


def feat_d():
    """Payload width per branch: curve + log-radius, plus the cross-section when it is coded."""
    return CURVE_D + RPROF_D + (XSEC_D if XSEC[0] else 0)
FEAT_D = CURVE_D + RPROF_D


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
    depth = np.zeros(n, np.int64); sib = np.zeros(n, np.int64)
    for i in range(n):
        p = parent_idx[i]
        depth[i] = 0 if p < 0 else depth[p] + 1
        sib[i] = kids[p].index(i) if p >= 0 else 0
    size = np.ones(n, np.int64)
    for i in range(n - 1, -1, -1):
        if parent_idx[i] >= 0:
            size[parent_idx[i]] += size[i]
    return np.stack([depth, sib, np.clip(arity, 0, MAX_ARITY), size,
                     np.arange(n), np.full(n, n)], 1).astype(np.float64)


class FactorizedPrior(nn.Module):
    """Per-dimension learnable prior over the quantised code, giving a differentiable bit count.

    The rate axis this project has been reporting is a COUNT OF FLOAT32s, which is not a rate:
    EVIDENCE 36 measured that the learned code only reaches the target accuracy once that count
    equals the raw representation's own size (compression 1.00x), while explicit per-part coding
    with quantisation, entropy coding and RDO hits the ceiling at 6.0x.  A bottleneck with no rate
    term in the loss can only behave the way that curve does -- copy when wide enough, blur when
    not.  This supplies the missing term.

    The prior is the standard fully-factorised one (Balle et al., ICLR 2018): a monotone CDF per
    channel, so P(y) = F(y + 1/2) - F(y - 1/2) and the code length is -log2 P.  Training uses
    additive uniform noise as the differentiable stand-in for rounding; evaluation rounds.
    """

    def __init__(self, dim, hidden=(3, 3, 3)):
        super().__init__()
        self.dim = dim
        ch = (1,) + hidden + (1,)
        self.H, self.B, self.A = nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
        for i in range(len(ch) - 1):
            h = torch.full((dim, ch[i + 1], ch[i]), float(np.log(np.expm1(1 / ch[i + 1]))))
            self.H.append(nn.Parameter(h))
            self.B.append(nn.Parameter(torch.empty(dim, ch[i + 1], 1).uniform_(-0.5, 0.5)))
            if i < len(ch) - 2:
                self.A.append(nn.Parameter(torch.zeros(dim, ch[i + 1], 1)))

    def _cdf(self, x):                                   # x: (dim, 1, n)
        for i, (h, b) in enumerate(zip(self.H, self.B)):
            x = torch.matmul(F.softplus(h), x) + b
            if i < len(self.A):
                x = x + torch.tanh(self.A[i]) * torch.tanh(x)
        return torch.sigmoid(x)

    def bits(self, y, mask, dim_mask=None):
        """y: (B, L, dim) quantised (or noisy) code.  Returns total bits under the prior.

        `dim_mask` (B, L, dim) additionally switches individual dimensions off, so an
        order-adaptive arm pays only for the code groups it actually transmits.  Left None the
        behaviour is exactly the previous one.
        """
        v = y.permute(2, 0, 1).reshape(self.dim, 1, -1)
        p = (self._cdf(v + 0.5) - self._cdf(v - 0.5)).clamp(min=1e-9)
        b = -torch.log2(p).reshape(self.dim, *y.shape[:2]).permute(1, 2, 0)
        w = mask[..., None] if dim_mask is None else mask[..., None] * dim_mask
        return (b * w).sum()


class TreeContextPrior(nn.Module):
    """Conditional entropy model: a branch's code distribution is predicted from its PARENT's code.

    The factorised prior codes every branch independently, which throws away exactly the structure
    the explicit codec exploits: EVIDENCE 24's closed-loop scheme writes a child in the frame of its
    parent's RECONSTRUCTED geometry (DPCM), so the parent-child correlation is already removed
    before entropy coding.  This is the learned counterpart -- a mean-scale conditional model
    (Minnen et al., NeurIPS 2018) with the tree's causal order in place of raster order.

    Parents precede children in the DFS preorder, so at training time the parent's quantised code is
    simply gathered (teacher forcing) and every branch is scored in one parallel pass.  Decoding
    would proceed depth by depth; that is a serialisation cost, not a modelling one.
    """

    def __init__(self, dim, d_addr, hidden=128):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(nn.Linear(dim + d_addr, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 2 * dim))
        self.root = nn.Parameter(torch.zeros(2 * dim))      # (mu, log sigma) for the root branch

    def bits(self, y, A, addr, mask, dim_mask=None):
        par = A[..., 6].long()                              # (B, L), -1 at the root
        has = (par >= 0)
        idx = par.clamp(min=0)[..., None].expand(-1, -1, self.dim)
        ctx = torch.gather(y, 1, idx) * has[..., None]      # parent's quantised code, 0 at the root
        h = self.net(torch.cat([ctx, addr], -1))
        mu, ls = h.chunk(2, -1)
        r = self.root.view(1, 1, 2 * self.dim).expand(*y.shape[:2], -1)
        mu = torch.where(has[..., None], mu, r[..., :self.dim])
        ls = torch.where(has[..., None], ls, r[..., self.dim:])
        sd = F.softplus(ls) + 1e-3
        n = torch.distributions.Normal(mu, sd)
        p = (n.cdf(y + 0.5) - n.cdf(y - 0.5)).clamp(min=1e-9)
        w = mask[..., None] if dim_mask is None else mask[..., None] * dim_mask
        return (-torch.log2(p) * w).sum()


_FROM_ENCODE = object()        # Sentinel for decode(): requires gain from paired encode(), errors if missing


def quant_from_args(args):
    """Quantize during training? All evaluation paths must use the same derivation; no guessing allowed.

    EVIDENCE 53: `QUANT = [False]` is assigned only within the main() function of this script, not in other scripts upon import
    Silent gets False, so geometry is treated as unquantized, rate is calculated as quantized, and a rate-distortion point is reported.
    The solution is to prevent anyone from reading this value from module-level state and instead derive it from the checkpoint's own args.
    """
    return float(args.get("rate_lambda", 0) or 0) > 0 and int(args.get("per_branch_dim", 0) or 0) > 0


def gain_for(model, quant):
    """arguments of `decode(..., gain=)`: use the gain stored during pairing encode if quantized, otherwise explicitly state "no gain".

    It is written as a function rather than having each call site judge independently because of the (use_gain=True, quant=False) combination
    It is the bug interval of EVIDENCE 53—it must be explicitly written, not passed by default value.
    """
    return _FROM_ENCODE if (quant and model.use_gain) else None


def quantise(y, training):
    """Additive uniform noise while training (differentiable), rounding at evaluation."""
    if training:
        return y + torch.empty_like(y).uniform_(-0.5, 0.5)
    return torch.round(y)


class HyperHead(nn.Module):
    """z -> the weights of the per-branch MLP that maps an address embedding to its geometry.

    The pooled arm conditions by cross-attention: a branch retrieves a mixture of K code vectors.
    That form was measured to carry NO instance identity here (EVIDENCE 31.6: swapping another
    tree's code changed nothing).  The DGCI reproduction (EVIDENCE 35.3) measured the other form --
    a per-instance latent that GENERATES the network -- to carry strong identity (+61.92 DSC
    diagonal advantage).  This is that form, tested on its own rather than bundled with a template.

    The interesting property is rate: one 128-d latent is 0.5 kB, an order below what per-branch
    codes cost, so if a generated decoder can express a whole tree this is the cheapest arm there is.
    EVIDENCE 23 says a pooled vector cannot, but a pooled vector that becomes a FUNCTION is a
    different hypothesis and has not been tested.
    """

    def __init__(self, z_dim, d_in, d_out, hidden=128):
        super().__init__()
        self.d_in, self.d_out, self.h = d_in, d_out, hidden
        n = d_in * hidden + hidden + hidden * hidden + hidden + hidden * d_out + d_out
        self.gen = nn.Sequential(nn.Linear(z_dim, 512), nn.GELU(), nn.Linear(512, n))
        nn.init.zeros_(self.gen[-1].weight); nn.init.zeros_(self.gen[-1].bias)
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, z, feat):
        B = z.shape[0]; w = self.gen(z) * self.scale; i = 0
        W1 = w[:, i:i + self.d_in * self.h].view(B, self.d_in, self.h); i += self.d_in * self.h
        b1 = w[:, i:i + self.h].view(B, 1, self.h); i += self.h
        W2 = w[:, i:i + self.h * self.h].view(B, self.h, self.h); i += self.h * self.h
        b2 = w[:, i:i + self.h].view(B, 1, self.h); i += self.h
        W3 = w[:, i:i + self.h * self.d_out].view(B, self.h, self.d_out); i += self.h * self.d_out
        b3 = w[:, i:i + self.d_out].view(B, 1, self.d_out)
        x = F.gelu(torch.baddbmm(b1, feat, W1))
        x = F.gelu(torch.baddbmm(b2, x, W2))
        return torch.baddbmm(b3, x, W3)


class Codec2(nn.Module):
    """Set encoder -> K codes; parallel address-conditioned decoder -> per-branch geometry."""

    def __init__(self, n_code=1, code_dim=64, d=256, layers=4, heads=8, drop=0.1, per_branch=0):
        super().__init__()
        self.n_code, self.code_dim, self.per_branch = n_code, code_dim, per_branch
        self.use_gain = False        # set from --gain; kept off by default so earlier arms replay
        if per_branch:
            self.to_pb = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, per_branch))
            self.from_pb = nn.Linear(per_branch, d)
            # learned per-branch rate allocation ("gain unit", Cui et al. CVPR 2021).  Measured
            # motivation: with a rate term the codec spends 13-14 bits on EVERY branch regardless of
            # generation (bits_by_generation.py: gen 10 holds 20.9% of branches and takes 21.3% of
            # the bits), i.e. it has no allocation mechanism at all -- while the explicit RDO's mode
            # distribution migrates with rate (EVIDENCE 24.1) and buys 23-31% from exactly that.
            # A per-branch log-gain rescales the code before rounding, so the effective quantiser
            # step becomes per-branch and the model can spend precision where it pays.
            self.gain = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
            self.prior = FactorizedPrior(per_branch)        # used when --entropy factorized
            self.ctx_prior = TreeContextPrior(per_branch, d)  # used when --entropy tree-context
        self.addr = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d))
        self.geo_in = nn.Linear(feat_d(), d)
        blk = lambda: nn.TransformerEncoderLayer(d, heads, 4 * d, drop, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(blk(), layers)
        self.q = nn.Parameter(torch.randn(1, n_code, d) * 0.02)
        self.pool = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.to_code = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, code_dim))
        self.from_code = nn.Linear(code_dim, d)
        self.dec_self = nn.ModuleList([blk() for _ in range(layers)])
        self.dec_cross = nn.ModuleList(
            [nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True) for _ in range(layers)])
        self.dec_norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, feat_d()))
        # address-only prior: what the topology alone predicts, with no code at all.  Training it
        # explicitly leaves the code stream with only the RESIDUAL to carry, which is both better
        # conditioned (root-frame coordinates span >100 mm, the residual does not) and directly
        # measurable -- `base` IS the no-information baseline, produced by the same decoder.
        self.hyper = HyperHead(n_code * code_dim, d, feat_d())   # used when --hyper
        self.use_hyper = False
        self.base_self = nn.ModuleList([blk() for _ in range(layers)])
        self.head_base = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, feat_d()))

    def code_bits(self, y, A, mask, kind):
        if kind == "tree-context":
            return self.ctx_prior.bits(y, A, self.embed_addr(A), mask)
        return self.prior.bits(y, mask)

    def base(self, A, mask):
        h = self.embed_addr(A)
        for sa in self.base_self:
            h = sa(h, src_key_padding_mask=~mask)
        return self.head_base(h)

    def embed_addr(self, A, drop=0.0):
        """A[..., :6] raw address -> (B, L, 10) scaled.  Column 6 carries the parent index, used by
        the tree-context entropy model and deliberately NOT fed to the address embedding."""
        d, s, ar, sz, i, n = [A[..., k] for k in range(6)]
        e = torch.stack([d / 16.0, s / 4.0, ar / 4.0, torch.log1p(sz) / 6.0, i / n.clamp(min=1),
                         torch.log1p(n) / 7.0, torch.sin(d), torch.cos(d),
                         torch.sin(i / 32.0), torch.cos(i / 32.0)], -1)
        h = self.addr(e)
        if drop > 0.0 and self.training:
            keep = (torch.rand(h.shape[:-1], device=h.device) >= drop).to(h.dtype)
            h = h * keep[..., None]
        return h

    def encode(self, x, A, mask, quant):
        # `quant` intentionally has no default value: evidence 53 forgot to pass it, it won't throw an error, but will measure the geometry metric at one
        # More precise than its rate paid at the bottleneck. No default value. Missing transmission causes TypeError.
        self._g = None          # Clear residual from previous call to prevent decode from obtaining mismatched gains
        h = self.enc(self.geo_in(x) + self.embed_addr(A), src_key_padding_mask=~mask)
        if self.per_branch:
            y = self.to_pb(h) * mask[..., None]                  # (B, L, per_branch)
            if not quant:
                return y
            # quantisation is what turns a float bottleneck into a rate.  Without it the "rate"
            # is a count of float32s, which EVIDENCE 36 showed is not a rate at all.
            if self.use_gain:
                g = self.gain(h).clamp(-4.0, 4.0)                # (B, L, 1) log-gain
                self._g = g                                      # decode divides it back out
                y = y * torch.exp(g)
            return quantise(y, self.training) * mask[..., None]
        q = self.q.expand(h.shape[0], -1, -1)
        z, _ = self.pool(q, h, h, key_padding_mask=~mask)
        return self.to_code(z)                                   # (B, K, code_dim)

    def decode(self, z, A, mask, addr_drop=0.0, gain=_FROM_ENCODE):
        """`gain` has three values, none of which is silent:

        - `_FROM_ENCODE` (default): uses the gain saved just now by paired `encode(..., quant=True)`;
          if use_gain is true and gain is missing or shape does not match, assert fails.
          EXPERIMENT_LOG 30.5: `gen_full_tree` decodes directly after sampling from `ctx_prior`,
          _g is None, the old guard silently skips except for back gain, decoder receives code about 4.14 times larger.
        - `None`: explicitly declares "this batch has never been multiplied by gain" — used for paths with `quant=False`.
        Tensor: explicitly given gain, shape (B, L, 1) — used in generation path (median gain from corpus).
        """
        if self.per_branch:
            # one small code per part, delivered to its own address -- no pooling, no retrieval
            L = A.shape[1]
            zc = z[:, :L] if z.shape[1] >= L else F.pad(z, (0, 0, 0, L - z.shape[1]))
            if self.use_gain:
                g = getattr(self, "_g", None) if gain is _FROM_ENCODE else gain
                if gain is _FROM_ENCODE:
                    assert g is not None and g.shape[1] == L, (
                        "use_gain’s codec: decode requires pairing with encode(..., quant=True) to store the gain."
                        "If this codebook has not been multiplied by gain, explicitly pass gain=None; for generation path, pass gain=<tensor>.")
                if g is not None:
                    zc = zc * torch.exp(-g)                      # undo the gain before decoding
            h = self.embed_addr(A, addr_drop) + self.from_pb(zc)
            for sa in self.dec_self:
                h = sa(h, src_key_padding_mask=~mask)
            return self.head(h)
        if self.use_hyper:
            # the code generates the decoder; the address is its only input, plus a shared trunk so
            # the topology is still visible to the branch (the hypernetwork alone is per-branch and
            # cannot see siblings)
            a = self.embed_addr(A, addr_drop)
            t = a
            for sa in self.dec_self:
                t = sa(t, src_key_padding_mask=~mask)
            return self.hyper(z.reshape(z.shape[0], -1), a) + self.head(t)
        mem = self.from_code(z)
        h = self.embed_addr(A, addr_drop)
        for sa, ca, nm in zip(self.dec_self, self.dec_cross, self.dec_norm):
            h = sa(h, src_key_padding_mask=~mask)
            a, _ = ca(nm(h), mem, mem)
            h = h + a
        return self.head(h)


def ancestor_matrix(parent_idx, L):
    """M[i, j] = 1 iff j is i or an ancestor of i.  Branches are in DFS preorder, so parent < child.

    With M, the chain parameterisation is one matmul rather than a recursion: writing each branch's
    curve as P(t) = a2 t^2 + a1 t + a0 and letting d be the branch's offset from its PARENT'S END
    point, s := a2 + a1 + d satisfies end_i = end_parent(i) + s_i, hence end = M @ s and
    a0 = end - a2 - a1.  Exact, differentiable, and parallel over branches -- no autoregression.
    """
    n = len(parent_idx)
    M = np.zeros((L, L), np.float32)
    for i in range(min(n, L)):
        M[i, i] = 1.0
        p = parent_idx[i]
        if 0 <= p < i:
            M[i, :] += M[p, :]
    return M


def to_chain(curve, parent_idx):
    """Absolute curve (n, 9) -> chain form: the constant term becomes an offset from the parent end.

    The absolute branch position has a per-axis sd of 21-55 mm because it spans the whole lung, while
    the offset from the parent's end has a median magnitude of 2.24 mm and a 95th percentile of 5 mm
    (measured on 3298 parent-child edges): the tree is connected, so a child's start is essentially
    its parent's end, and predicting the absolute position spends the code's capacity re-deriving
    something the topology already fixes.  It is not exactly zero because anchors are absorbed at
    junctions, so the offset is kept as a small free quantity rather than forced to zero.
    """
    c = curve.reshape(-1, DEG + 1, 3).copy()          # rows [a2, a1, a0]
    end = c.sum(1)                                    # a2 + a1 + a0 = P(1)
    out = c.copy()
    for i, p in enumerate(parent_idx):
        out[i, DEG] = c[i, DEG] - (end[p] if p >= 0 else 0.0)
    return out.reshape(-1, CURVE_D)


def chain_to_abs(x, M):
    """Inverse of `to_chain`, batched and differentiable.  x: (B, L, FEAT_D) in chain form."""
    c = x[..., :CURVE_D].reshape(*x.shape[:2], DEG + 1, 3)
    s = c.sum(-2)                                     # a2 + a1 + d
    end = torch.einsum("blk,bkc->blc", M, s)          # M @ s
    a0 = end - c[..., :DEG, :].sum(-2)                # end - a2 - a1
    c = torch.cat([c[..., :DEG, :], a0[..., None, :]], -2)
    return torch.cat([c.reshape(*x.shape[:2], CURVE_D), x[..., CURVE_D:]], -1)


def leverage(reps, sd, dev, max_len=2048):
    """Per-coefficient weight converting a residual into MILLIMETRES OF SURFACE DISPLACEMENT.

    The training loss is taken on (f - mu) / sd, i.e. per-dimension normalised units.  Measured on
    the N=691 checkpoint (EVIDENCE 30.3) that makes a millimetre of error cost 15.3x more on the
    curvature term than on the branch-position term and about 100x more on the radius, while the
    branch position accounts for 94% of the geometric gap and the radius for 9%: the loss weighting
    is very nearly the inverse of the geometric leverage.  The weights here are derived, not tuned.

    A curve is evaluated as P(t) = sum_k a_k t^k with t in [0, 1], so a displacement of d on a_k
    moves the curve by d * t^k, whose mean over the branch is d / (k + 1).  The radius block holds a
    LOG-radius polynomial, so a displacement of d there moves the surface by rbar * d / (k + 1)
    where rbar is that branch's mean radius.  Multiplying the normalised residual by sd recovers
    raw units; multiplying by these factors puts every dimension in the same millimetres.
    """
    B = len(reps); nb_max = max(r["n_branch"] for r in reps)
    assert nb_max <= max_len, (f"branch count {nb_max} exceeds leverage’s max_len={max_len}; "
                               f"Inconsistency between pack’s L and disp_mae causes direct shape mismatch")
    L = min(nb_max, max_len)
    w = torch.zeros(B, L, feat_d())
    t = np.linspace(0.0, 1.0, 32)
    cur = np.repeat([1.0 / (DEG - j + 1) for j in range(DEG + 1)], 3)          # mean |t^k| per row
    rad = np.array([1.0 / (RDEG - j + 1) for j in range(RDEG + 1)])
    for b, r in enumerate(reps):
        n = min(r["n_branch"], L)
        rbar = np.exp(np.vander(t, RDEG + 1) @ r["rprof"][:n].T).mean(0)       # (n,) mm
        rows = [np.tile(cur, (n, 1)), rbar[:, None] * rad[None, :]]
        if XSEC[0]:
            rows.append(np.ones((n, XSEC_D)))     # shape coefficients: no mm interpretation
        w[b, :n] = torch.from_numpy(np.concatenate(rows, 1) * sd[None, :]).float()
    return w.to(dev)


def pack(reps, mu, sd, dev, max_len=2048):
    # `L = min(max_nb, max_len)` SILENTLY drops every branch past max_len -- no error, just a
    # shorter tree.  CrossAir tops out at 636 branches so 1024 was never reached there, but the
    # VesselTok graphs go to 1767 (18 of 1528 cases, 15 PARSE + 3 HiPaS): those were truncated in
    # training and made `decode_graph` raise at eval, because `junc` still referenced the dropped
    # branches.  The cap is raised past the largest case and the truncation is now an assertion,
    # so a bank that outgrows it fails loudly instead of quietly losing branches.
    B = len(reps); nb_max = max(r["n_branch"] for r in reps)
    assert nb_max <= max_len, (f"branch count {nb_max} exceeds pack’s max_len={max_len}; "
                               f"Truncation silently drops branches; increase max_len")
    L = min(nb_max, max_len)
    x = torch.zeros(B, L, feat_d()); A = torch.zeros(B, L, 7); mk = torch.zeros(B, L, dtype=torch.bool)
    Mm = torch.zeros(B, L, L) if CHAIN[0] else None
    for b, r in enumerate(reps):
        n = min(r["n_branch"], L)
        cv = to_chain(r["curve"], r["parent_idx"]) if CHAIN[0] else r["curve"]
        parts = [cv, r["rprof"]]
        if XSEC[0]:
            parts.append(r["xsec"])          # LAYER 3 enters the same per-branch payload
        f = np.concatenate(parts, 1)[:n]
        x[b, :n] = torch.from_numpy((f - mu) / sd).float()
        A[b, :n, :6] = torch.from_numpy(addresses(r["arity"], r["parent_idx"])[:n]).float()
        A[b, :n, 6] = torch.from_numpy(np.asarray(r["parent_idx"][:n], np.float32))
        mk[b, :n] = True
        if CHAIN[0]:
            Mm[b] = torch.from_numpy(ancestor_matrix(r["parent_idx"], L))
    if CHAIN[0]:
        return x.to(dev), A.to(dev), mk.to(dev), Mm.to(dev)
    return x.to(dev), A.to(dev), mk.to(dev)


def subtree(rep, root):
    """Crop the subtree at `root` into a standalone tree (augmentation; geometry stays root-framed)."""
    par = rep["parent_idx"]; n = len(par)
    kids = [[] for _ in range(n)]
    for i in range(n):
        if par[i] >= 0:
            kids[par[i]].append(i)
    keep, stack = [], [root]
    while stack:
        v = stack.pop(); keep.append(v); stack.extend(reversed(kids[v]))
    remap = {v: k for k, v in enumerate(keep)}
    out = {k: rep[k] for k in ("deg", "rdeg", "root_pos", "root_frame")}
    out["curve"] = rep["curve"][keep]; out["rprof"] = rep["rprof"][keep]
    out["arity"] = rep["arity"][keep]
    if "xsec" in rep:                      # the crop augmentation must carry every payload block
        out["xsec"] = rep["xsec"][keep]
    out["parent_idx"] = np.array([-1 if v == root else remap[par[v]] for v in keep], np.int64)
    out["n_branch"] = len(keep)
    return out
