#!/usr/bin/env python3
"""Adaptive-order branch-wise neural encoder: three mechanisms for "learning how many orders", compared by protocol.

Why do we need this script

EXPERIMENT_LOG 41.1 Measured dynamic stage per branch outperforms any fixed stage across three anatomies and is more bit-efficient;
EVIDENCE 63.1 Another anatomy lost on VesselTok task is COSTA (cerebrovascular)——
COSTA is exactly the type with the highest degree requirement (deg 2 residual 0.20 tube radius, airway only 0.11).
But the dynamic orders at these two locations come from the exhaustive search of explicit RDO, and the learned codeword dimension is fixed at 16-dimensional,
Gain unit adjusts only precision, not order (EXPERIMENT_LOG 36). This script places the order into the *learning* section.

Prerequisite is basis change: under monomial basis, the coefficient magnitude of deg 8 is 1187 times that of Bernstein (empirical, 20 cases, 6028 branches),
Quantization destroys cancellations among higher-order terms, so the encoder correctly rejects higher-order terms. Bernstein is unit decomposition,
Error is point-wise non-amplifying and control points are dimensionally consistent — see `curve_basis.py`.

Three mechanisms (pre-registered in EXPERIMENT_LOG 41.4, implemented here)

The code is divided into G groups, with the k-th group responsible for details from d(k-1)th to d(k)th order (LADDER is the order ladder).

| pattern | Who decides how many groups | structure | edge information |
|---|---|---|---|
| `A` | A small head of an encoder, end-to-end learning (Gumbel routing) | **Prefix** (using 0..o group) | Order symbol, tree context classification entropy model |
| `B` | Decoder performs rate-distortion search during testing, no learning | **prefix** | As above, but the entropy model is fitted separately after the codebook is frozen |
| `C` | a small head of encoder | **Arbitrary subset** (group-wise switching) | G Bernoulli trials, same tree context |
| `fixed` | not determined, fully open (or --fixed-level fix a prefix) | — | none |

`A` vs `B` asks about "encoder prediction" or "decoder search"; `A` vs `C` asks about "prefix (true order)"
Still "free subset (sparse only)". `fixed` is the counterpart under the same base and degree.

Correction to statement in 41.4: The table states B "level does not require additional edge information." This is incorrect—truncation points per branch still require
The decoding end knows: edge information is avoided only when truncation is global (same k across the entire tree), at the cost of losing branch-wise adaptive capability.
The real difference is that decisions occur at test time, λ can be changed without retraining, but it's not free. This script charges according to actual practice.

Discipline

`basis`, `deg`, `ladder`, `mode` all follow rep or checkpoint args — no module-level switches —
EVIDENCE 56 records eight instances of module-level variable state silently reverting to defaults at import boundaries.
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
import os as _os                                                # §82.42.43: Default disable Transformer fast path (under CUDA + eval + no_grad it differs from training functions, §82.42.42.1)
if _os.environ.get("ARBOR_FASTPATH", "0") != "1":              # ARBOR_FASTPATH=1 Replay previous behavior (do not toggle here)
    torch.backends.mha.set_fastpath_enabled(False)
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tree_codec_net2 import (FactorizedPrior, TreeContextPrior, addresses,   # noqa: E402
                             quantise)
from curve_basis import BERN, design                                          # noqa: E402

LADDER = (0, 1, 2, 3, 5, 8)          # Aligned with the order of the ladder in `vt_rdo.MODES`, for direct comparison with explicit RDO
LN2 = math.log(2.0)


# =================================================================================================
# data
# =================================================================================================
def load_rep(f):
    """Read the npz output from running `prep_graph_bank.py --basis bern --ladder ...`."""
    d = np.load(f)
    r = {k: d[k] for k in d.files}
    r["deg"], r["rdeg"], r["n_branch"] = int(r["deg"]), int(r["rdeg"]), int(r["n_branch"])
    r["basis"] = str(r["basis"])
    # Ladder is only used with hierarchical supervision (`--aux-nest > 0`), prefix semantics in mode B, and `--target-level`.
    # Fixed arm (final configuration in this paper) is unnecessary, thus no mandatory requirement—ablation requires comparing bank deg 2,
    # The bank cannot hold ladder (0,1,2,3,5,8) at deg 2. Is it truly necessary to assert by main() according to pattern?.
    r["ladder"] = tuple(int(x) for x in r["ladder"]) if "curve_ladder" in r else None
    r["_file"] = f
    return r


def rows(r):
    """Tree's branch-wise feature matrix (n_branch, feat): curve_block + log_radius_block."""
    return np.concatenate([r["curve"], r["rprof"]], 1)


def ladder_rows(r, k):
    """Level k shape feature: curve takes this level, **radius block does not change with ladder** (rdeg remains 1)."""
    return np.concatenate([r["curve_ladder"][:, k, :], r["rprof"]], 1)


def precompute(r, mu, sd, deg, rdeg, n_level):
    """Normalize features, ladder targets, addresses, and millimeter weights for each tree in one pass; during training, only concatenate.

    Recomputing this at each step will make the Python side the bottleneck (approximately 2700 lines of NumPy loops per step).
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
    """(x, xl, A, mask, w). x is always the highest-order target; xl is (B, len(levels), L, feat), None if empty.

    x and xl are separated: evaluation is always performed on the highest-order target, otherwise the lower-order arm will be fitted with its own lower-order fit
    When ground truth, report a pretty number incomparable to other arms.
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
# Entropy model of edge information
# =================================================================================================
class SymbolPrior(nn.Module):
    """p(symbol) | address, parent_branch_symbol). 'kind="cat"' is G select 1, 'kind="bern"' is G independent switches.

    Context is isomorphic to `TreeContextPrior` (parent branches appear before child branches in DFS order; teacher enforces parallel computation once),
    The order symbol and code follow the same tree context; they do not apply a weaker model to edge information.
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
# codec
# =================================================================================================
class OrderCodec(nn.Module):
    """Divide each branch into G groups; `mode` determines which groups are transmitted.

    Trunk is isomorphic to per-branch arm of tree_codec_net2.Codec2 (set encoder -> branch code ->
    Address condition decoder), differs in only two aspects: feature width comes from parameters rather than module constants, and an additional gate along with its entropy model.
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
        # Prefix mask PRE[k] = first k+1 groups as 1, (G, P)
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
        """return (code, log_gain_per_branch, logits)."""
        h = self.enc(self.geo_in(x) + self.embed_addr(A), src_key_padding_mask=~mask)
        y = self.to_pb(h) * mask[..., None]
        # The gain unit itself is a kind of **branch-wise rate allocation** (Cui et al. CVPR 2021), distinct from order gating
        # Alternative paths. Turn off ablation arm when use_gain=False to clarify whether adaptive order is useful
        # There is already a better-trained continuous allocation path, so the gate is redundant.
        g = self.gain(h).clamp(-4.0, 4.0) if self.use_gain else torch.zeros_like(y[..., :1])
        return y, g, self.to_ord(h)

    def quantise_with_gain(self, y, g, mask):
        return quantise(y * torch.exp(g), self.training) * mask[..., None]

    def decode(self, yq, g, dim_mask, A, mask):
        zc = (yq * dim_mask) * torch.exp(-g)          # Gating before **except back gain**: groups not passed are 0
        h = self.embed_addr(A) + self.from_pb(zc)
        for sa in self.dec_self:
            h = sa(h, src_key_padding_mask=~mask)
        return self.head(h)

    def code_bits(self, yq, A, mask, dim_mask):
        """Only use information available to the decoder as context

        `TreeContextPrior` uses `gather(y, parent)` to obtain the code of the parent branch as context. If the complete `yq` is provided,
        The context contains parent branches not transmitted — the decoder has none of them, thus this bitrate
        Generated using information not present at the decoding side, systematic bias is low. After passing `yq * dim_mask`,
        The transmitted dimensional values remain unchanged (mask is 1); dimensions not transmitted are set to zero in the context, consistent with the decoder.
        """
        ad = self.embed_addr(A)
        tx = yq * dim_mask
        if self.entropy == "tree-context":
            return self.ctx_prior.bits(tx, A, ad, mask, dim_mask)
        return self.prior.bits(tx, mask, dim_mask)

    # ---------------------------------------------------------------------------------------
    def gate(self, ord_logits, A, mask, tau=1.0, force=None):
        """return (per_dimension_mask (B, L, P), edge_info_bits, symbol_tensor).

        Training with straight-through estimation: forward is hard (actually turns off the groups), backward follows soft gradients.
        """
        ad = self.embed_addr(A)
        if self.mode == "fixed":
            k = self.G - 1 if force is None else int(force)
            m = self.PRE[k].view(1, 1, -1).expand(*ord_logits.shape[:2], -1)
            z = torch.zeros((), device=ord_logits.device)
            return m, z, torch.zeros_like(ord_logits)
        if self.mode in ("A", "B"):
            if self.mode == "B":
                # During training, randomly sample a prefix length for each branch to induce nesting properties; during testing, use RD search to determine force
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
            m = sym @ self.PRE                                   # Prefix mask, gradient via sym backflow
            return m, self.sym_prior.bits(sym, A, ad, mask), sym
        # mode C: independent switching per group, any subset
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
# training
# =================================================================================================
def wl1(pred, tgt, w, mask):
    """millimeter protocol per dimension weighted smooth-l1."""
    e = (pred - tgt) * w
    return (F.smooth_l1_loss(e, torch.zeros_like(e), beta=0.05, reduction="none")
            * mask[..., None]).sum() / mask.sum().clamp(min=1)




def _rd_force(model, rep, dev, G, lam):
    """Branch-wise RD stage selection during training: same criterion as post-training rd_choose,
    Just package into module-level functions so that `evaluate` can use them when selecting checkpoints (`--b-select rd`)."""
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
    """Bit-by-branch (B, L): RD search must compare bit-by-branch; summing over the entire tree would bind all branches together and select the same order."""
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
