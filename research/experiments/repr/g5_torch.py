#!/usr/bin/env python3
"""G5 Stage B1 (EXPERIMENT_LOG §82.42.69; design draft experiments/repr/g5_DESIGN.md v1 §1.2 / §1.4 / §1.6 / §3): D/V shared torch-side components.

1. R12Decoder (torch, batched, G4 collate layout: position 0 = root, 1..n = breadth-first branches, padded to T):
     Standardize token x̂0 → clip to ±clip (G4 training set clip_of, stored in G4 config's xcfg.clip) → TokCodec inverse transform (sinh for z dimensions, log s_b, linear for u);
     Operation identical to g4_common.TokCodec.inv) → s_b = exp(log s_b) → Each branch R12n-s control points P0..P3 (P0 distal, P3 proximal connection point):
       seg_k = s_b · (z_k · sd + μ) (k = 0..3, 3D per segment; μ, sd from anatomy, root/non-root based on r12n stats.json; operation order same as r12n_common.decode);
       Root: P3 = seg_3 (Q = origin of root coordinate system); non-root (r12ns): P3 := decoded parent branch P0; P2 = P3 + seg_2, P1 = P2 + seg_1, P0 = P1 + seg_0.
     Two accumulation methods along tree: jump (pointer jump: P0(b) = Σ_{path from b to root} disp, disp = seg_0 + seg_1 + seg_2 (root plus seg_3), ⌈log2 max depth⌉ times gather; default);
       level (level-by-level iteration, floating-point operation order matches r12n_common.decode bit by bit; for verification, also acceptable).
     Root coordinate system → Patient coordinate system (clip box mm): P @ Fr + o (Bernstein basis sums to 1, thus behavior at control points matches that in decode_graph_meta on dense curves).
       Fr given (quantized pose of this case = g4_common.quant_pose), or computed from root string direction t via frame0 (= tree_codec._frame0, containing |t̂·e_z| Change reference axis to e_x when 0.9.
     Differentiable with respect to tokens (gradient is 0 outside CLIP); f32=True simulates g4_common.split_tok float32 rounding (z, s_b through float32); used only for bit-by-bit verification.
     jvp() : J(x0) · dx (torch.func.jvp), for §1.6 linearization of geometric loss.
2. struct_feats (numpy; reverse order by generation = reverse breadth-first accumulation, forward order by generation descent): structural features unrelated to segmentation — leaf number, Strahler order, fork depth (number of ancestors with ≥2 offspring),
     Branch height, single chain index and chain length, sibling rank by leaf count, logarithmic leaf proportion to parent branch, number of children of parent branch; all nodes on segment chains take the head node's value (except chain index and chain length).
     Compare old features (depth, depth proportion, subtree size, height, sibling order, sibling count, root index, sibling rank by subtree size, log subtree proportion, branch count).
     contract_chains: collapse a single chain into a node (used only for invariant checking and reference).
3. crowding (torch): for each branch segment (t ∈ [0.15, 0.85], same as g4_common.SURF_T), the minimum distance to segment points in non-self, non-parent, non-child, non-sibling branches ÷ this branch's s_b
     ((dimless); branches of a multi-rooted tree are not considered siblings (super-root is not a branch). Prune branches at the branch level using bounding sphere (lower bound) |c_i − c_j| − r_i − r_j > branch upper bound i.e. exclude, upper bound =
     distance to nearest comparable branch midpoint; pruning is exact), compute point distance only for candidate pairs. grand=True also excludes grandparent and grandchild (i.e., retain only tree distance ≥ 3, as in §4 crossover protocol).
mix_logprob_interval: mixed defined in TokCodec normalized space; probability of each element = mixed CDF at original value grid
     [q − Δ/2, q + Δ/2] (q = round(x / Δ)·Δ) mapped to the interval [lo, hi] on the same transformation — i.e., G4.collate(quant=True) lo / hi,
     Same lattice and same code length protocol (bit length = discrete code length of original value quantized by Δ, independent of tailing).
     log(σ(a) − σ(b)) = log expm1(a − b) − softplus(a) − softplus(−b) (a > b), float64, numerically stable across domain; logarithmic scale clipped to [LS_MIN, LS_MAX] (same as g1_model).
     cell_bounds: torch version of g4_common.TokCodec.cell (for model-generated tokens; real data uses collate's lo / hi).

Verify (once, inline assertion; read-only Train code bank and Train's os2s2 representation; no training):
  python experiments/repr/g5_torch.py check [--gpu N] [--threads 16]   → outputs/gen5/b1_torch/check.json (+ check.log)
Interpreter nnunet_v4. Does not read Val / Test.
"""
import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "experiments/repr") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments/repr"))
import g4_common as G4                                                               # noqa: E402 (NumPy only; also sets the search path for r12n_common)

if __name__ == "__main__":                                                           # Bind devices only at runtime (must be before import torch); do not modify environment variables at import time
    _g = None
    for _i, _x in enumerate(sys.argv):
        if _x == "--gpu" and _i + 1 < len(sys.argv):
            _g = sys.argv[_i + 1]
        elif _x.startswith("--gpu="):
            _g = _x.split("=", 1)[1]
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if _g in (None, "cpu") else str(_g)

import torch                                                                         # noqa: E402
import torch.nn as nn                                                                # noqa: E402
import torch.nn.functional as F                                                      # noqa: E402

RN, C1, GB = G4.RN, G4.C1, G4.GB
ZD, ZROOT = G4.ZD, G4.ZROOT
LS_MIN, LS_MAX = -9.0, 6.0                                                           # = g1_model.LS_MIN / LS_MAX (log-scale range of mixed component ratios in z̃ units)
SURF_T = G4.SURF_T                                                                   # branch inner segment t ∈ [0.15, 0.85]
G4_CFG = ROOT / "outputs/gen4/diff_R12s_B3/config.json"                              # codec(mean / std / tail / k) with xcfg.clip
G4_DELTA = ROOT / "outputs/gen4/delta_R12s_B3.json"                                  # FREEZE_G4's Δ (geometry c = 0.0002, surface c = 0.002)
BANK = ROOT / "outputs/gen4/bank_R12s_B3"
OUT = ROOT / "outputs/gen5/b1_torch"


# ------------------------------------------------------------------------------------------------
# 0. Root coordinate system
# ------------------------------------------------------------------------------------------------
def frame0(t):
    """= tree_codec._frame0(torch, batchable).t (..., 3) root string direction (not necessarily unit length) → (Fr (..., 3, 3), row = [t̂, u, t̂ × u]);
    sw (...) bool: |t̂·e_z| At 0.9, the reference axis is changed from e_z to e_x (switch flag, one of the conditions in §1.2). The discontinuity at the switch is a property of the convention itself."""
    tn = t / torch.linalg.vector_norm(t, dim=-1, keepdim=True).clamp_min(1e-9)
    sw = tn[..., 2].abs() > 0.9
    ez = torch.zeros_like(tn); ez[..., 2] = 1.0
    ex = torch.zeros_like(tn); ex[..., 0] = 1.0
    u = torch.linalg.cross(tn, torch.where(sw[..., None], ex, ez), dim=-1)
    u = u / torch.linalg.vector_norm(u, dim=-1, keepdim=True).clamp_min(1e-9)
    return torch.stack([tn, u, torch.linalg.cross(tn, u, dim=-1)], -2), sw


def gen_depth(gpar, br):
    """(B, T) generation order parent pointer → depth (super-root 0, root 1; padded position 0). pointer jump, same as g1_common.stream_to_gen's depth."""
    d = br.long(); A = gpar
    for _ in range(max(1, math.ceil(math.log2(max(gpar.shape[1], 2))))):
        d = d + d.gather(1, A); A = A.gather(1, A)
    return d


# ------------------------------------------------------------------------------------------------
# 1. Decode
# ------------------------------------------------------------------------------------------------
class R12Decoder(nn.Module):
    """Standardized token → R12n-s control points in patient coordinate system. See module description item 1. All buffers are float64; computational precision is determined by dtype parameter."""

    def __init__(self, mean, std, tail="asinh", k=3, clip=None, rn_stats=None, anats=None):
        super().__init__()
        assert tail in ("asinh", "none")
        self.tail = tail; self.k = int(k); self.D = ZD + 1 + self.k; self.anats = list(anats or C1.AN_ORDER)
        st = rn_stats if rn_stats is not None else RN.stats()
        self.register_buffer("mean", torch.as_tensor(np.asarray(mean, np.float64)))
        self.register_buffer("std", torch.as_tensor(np.asarray(std, np.float64)))
        self.register_buffer("clip", None if clip is None else torch.as_tensor(np.asarray(clip, np.float64)))
        self.register_buffer("mu", torch.tensor([[st[a]["root"]["mu"], st[a]["child"]["mu"]] for a in self.anats], dtype=torch.float64))   # (A, 2, 12): [anatomy, root / non-root]
        self.register_buffer("sd", torch.tensor([[st[a]["root"]["sd"], st[a]["child"]["sd"]] for a in self.anats], dtype=torch.float64))
        assert self.mean.shape == self.std.shape == (self.D,) and (clip is None or self.clip.shape == (self.D,)) and self.mu.shape == (len(self.anats), 2, ZD)

    @classmethod
    def from_codec(cls, codec, clip=None, **kw):
        return cls(codec.mean, codec.std, codec.tail, codec.k, clip, **kw)

    @classmethod
    def from_g4(cls, cfg_path=G4_CFG, **kw):
        """G4 frozen codec (mean / std / tail / k) with sampling truncation clip (xcfg.clip)."""
        c = json.loads(Path(cfg_path).read_text()); cd = c["codec"]
        return cls(cd["mean"], cd["std"], cd["tail"], cd["k"], c["xcfg"]["clip"], **kw)

    def raw(self, x, clamp=True, dtype=torch.float64):
        """Standardize x (..., D) → (z (..., 12), log s_b (...), u (..., k)), original value (= TokCodec.inv; clamp first to ±clip, same as g4_diff.ddim)."""
        x = x.to(dtype)
        if clamp and self.clip is not None:
            c = self.clip.to(dtype); x = torch.maximum(torch.minimum(x, c), -c)
        y = x * self.std.to(dtype) + self.mean.to(dtype)
        z = torch.sinh(y[..., :ZD]) if self.tail == "asinh" else y[..., :ZD]
        return z, y[..., ZD], y[..., ZD + 1:]

    def geometry(self, z, logsb, b, Fr=None, o=None, t=None, mode="jump", f32=False, check=False):
        """original_z (B, T, 12), log_s_b (B, T) + batch b (gpar, valid, an; depth optional) → dict:
          P (B, T, 4, 3): control points [P0, P1, P2, P3], in patient coordinate system (clip box mm) if Fr or t is given, otherwise in root coordinate system; 0 at beyond root and padding.
          Pl: control point of root coordinate system; sb (B, T); br: branch mask; isroot; Fr (B, 3, 3) or None; sw: switch flag of frame0 (provided only when t is used to establish coordinate system).
        mode: jump (pointer jump)| level (by generation, bit-by-bit same as r12n_common.decode). f32: z, s_b passed through float32 (simulating split_tok). check: assert all pointers have reached the root node."""
        gpar, valid, an = b["gpar"], b["valid"], b["an"]; B, T = gpar.shape; dev = gpar.device; dtype = z.dtype
        pos = torch.arange(T, device=dev)[None].expand(B, T); br = valid & (pos > 0); isroot = br & (gpar == 0)
        if f32:
            z = z.to(torch.float32).to(dtype); s = torch.exp(logsb.to(torch.float64)).to(torch.float32).to(dtype)
        else:
            s = torch.exp(logsb)
        kind = (~isroot).long(); ai = an[:, None].expand(B, T)
        mu = self.mu.to(dtype)[ai, kind]; sd = self.sd.to(dtype)[ai, kind]                          # (B, T, 12)
        seg = (s[..., None] * (z * sd + mu)).reshape(B, T, 4, 3)                                     # seg_k = P_k − P_{k+1} (k ≤ 2); seg_3 = P3 − Q (only valid)
        depth = b.get("depth")
        if mode == "jump":
            zero = torch.zeros_like(seg[:, :, 0])
            disp = seg[:, :, 0] + seg[:, :, 1] + seg[:, :, 2] + torch.where(isroot[..., None], seg[:, :, 3], zero)
            S = torch.where(br[..., None], disp, zero); A = gpar                                     # Superroot S = 0, A = 0: Absorption
            dmax = int(depth.max()) if depth is not None else T
            for _ in range(math.ceil(math.log2(max(dmax, 1)))):
                S = S + S.gather(1, A[..., None].expand(B, T, 3)); A = A.gather(1, A)
            if check:
                assert bool((A == 0).all()), "Pointer jump not converged to super-root (depth inconsistent with gpar?)"
            P0 = S
            P3 = torch.where(isroot[..., None], seg[:, :, 3], P0.gather(1, gpar[..., None].expand(B, T, 3)))
            P2 = P3 + seg[:, :, 2]; P1 = P2 + seg[:, :, 1]
            P = torch.stack([P0, P1, P2, P3], 2) * br[..., None, None].to(dtype)
        elif mode == "level":
            depth = gen_depth(gpar, br) if depth is None else depth
            gf = (gpar + torch.arange(B, device=dev)[:, None] * T).reshape(-1); segf = seg.reshape(B * T, 4, 3)
            idx = torch.nonzero(br.reshape(-1)).squeeze(1); d = depth.reshape(-1)[idx]; o_ = torch.argsort(d, stable=True); idx, d = idx[o_], d[o_]
            cnt = torch.bincount(d, minlength=int(d.max()) + 1 if len(d) else 1).tolist(); rank = torch.zeros(B * T, dtype=torch.long, device=dev)
            parts_i, parts_v, prev, s0 = [], [], None, 0
            for lv in range(1, len(cnt)):
                ii = idx[s0:s0 + cnt[lv]]; s0 += cnt[lv]; sg = segf[ii]
                P3 = sg[:, 3] if lv == 1 else prev[rank[gf[ii]]]                                     # Generation 1 is all root (Q = origin: 0 + seg_3 = seg_3)
                P2 = P3 + sg[:, 2]; P1 = P2 + sg[:, 1]; P0 = P1 + sg[:, 0]
                rank[ii] = torch.arange(len(ii), device=dev); prev = P0
                parts_i.append(ii); parts_v.append(torch.stack([P0, P1, P2, P3], 1))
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
            P = (torch.einsum("btkc,bcd->btkd", Pl, Fr.to(dtype)) + o[:, None, None, :]) * br[..., None, None].to(dtype)
        return dict(P=P, Pl=Pl, sb=s * br.to(dtype), br=br, isroot=isroot, Fr=Fr, sw=sw)

    def forward(self, x, b, Fr=None, o=None, t=None, mode="jump", clamp=True, f32=False, dtype=torch.float64, check=False):
        """x (B, T, D) normalized token (G4 collate layout) → geometry() dict, additionally include original z, logsb, u."""
        z, logsb, u = self.raw(x, clamp, dtype)
        out = self.geometry(z, logsb, b, Fr=Fr, o=o, t=t, mode=mode, f32=f32, check=check)
        out.update(z=z, logsb=logsb, u=u)
        return out

    def jvp(self, x0, dx, b, **kw):
        """(P(x0), J(x0)·dx), J evaluated at x0 (§1.6 linearized geometry loss usage). kw same as forward (f32 must be False)."""
        assert not kw.get("f32", False)
        return torch.func.jvp(lambda x: self.forward(x, b, **kw)["P"], (x0,), (dx,))


# ------------------------------------------------------------------------------------------------
# 2. Structural features (numpy)
# ------------------------------------------------------------------------------------------------
NEW_KEYS = ("leaves", "strahler", "bif_depth", "bif_height", "chain_idx", "chain_len", "sib_rank_leaf", "log_leaf_share", "n_sib_anat")
INV_KEYS = ("leaves", "strahler", "bif_depth", "bif_height", "sib_rank_leaf", "log_leaf_share", "n_sib_anat")   # unchanged after chain contraction (chain index, chain length description of the segment itself)
OLD_KEYS = ("depth", "depth_rel", "size", "height", "sib", "nsib", "rootid", "sib_rank_size", "log_size_share", "nchild")


def struct_feats(nchild, gpar, valid=None):
    """Topological → structural feature dict (numpy; same shape as input, 0 at root and padded positions).
    nchild, gpar: (n + 1,) per tree, or (B, T) padded for batch (G4 collate layout); valid default = position ≤ Σ nchild.
    New feature (independent of segmentation; node takes chain head value, except chain index / chain length):
      leaves: number of leaf nodes; strahler: leaf = 1; if maximum order of subtrees ≥ 2 appears twice, +1; single child node takes the order of its child; bif_depth: number of ancestors with ≥ 2 children (root = 0);
      bif_height: maximum number of nodes (including itself) from root to leaf with at least 2 child nodes (leaf count 0); chain_idx: index in a single chain (head at 0); chain_len: chain length;
      sib_rank_leaf rank of leaf head among siblings in parent fork by leaf count descending (ties by generation position; root ranked among roots); log_leaf_share log(leaf count of leaf head / leaf count of parent fork)
      (Root: for all leaves); n_sib_anat number of siblings of the parent fork (root: number of roots). chain_head is the generation position of the chain head (auxiliary quantity, not a feature).
    Old features (control; affected by cut): depth (0 for beyond root, 1 for root), depth_rel (÷ tree maximum depth), size (number of child branches), height (longest node count to leaf), sib (sibling order),
      nsib, brother count, rootid, sib_rank_size rank of sibling by subtree size, log_size_share log(size / parent's size) (root: ÷ n), nchild."""
    nchild = np.asarray(nchild, np.int64); gpar = np.asarray(gpar, np.int64); single = nchild.ndim == 1
    if single:
        nchild, gpar = nchild[None], gpar[None]; valid = None if valid is None else np.asarray(valid, bool)[None]
    B, T = nchild.shape; pos = np.broadcast_to(np.arange(T), (B, T))
    valid = (pos <= nchild.sum(1, keepdims=True)) if valid is None else np.asarray(valid, bool)
    br = valid & (pos > 0); N = B * T; brf = br.ravel(); nc = nchild.ravel(); pf = pos.ravel()
    gp = (gpar + np.arange(B)[:, None] * T).ravel()
    dep = brf.astype(np.int64); A = gp.copy()                                        # Depth: pointer jump (super-root pointing to itself, depth 0)
    for _ in range(int(np.ceil(np.log2(max(T, 2))))):
        dep = dep + dep[A]; A = A[A]
    bv = np.flatnonzero(brf); o = np.argsort(dep[bv], kind="stable"); bv_s = bv[o]; dmax = int(dep[bv].max()) if len(bv) else 0
    cuts = np.searchsorted(dep[bv_s], np.arange(1, dmax + 2)); levels = [bv_s[cuts[i]:cuts[i + 1]] for i in range(dmax)]
    I = lambda: np.zeros(N, np.int64)
    L, S, Hb, Hn, size, mS, cS, mHb, mHn = I(), I(), I(), I(), I(), I(), I(), I(), I()
    for v in reversed(levels):                                                       # Reverse BFS: all child nodes (next generation) have been computed
        leaf = nc[v] == 0
        L[v] = np.where(leaf, 1, L[v]); size[v] += 1
        S[v] = np.where(leaf, 1, mS[v] + (cS[v] >= 2)); Hb[v] = np.where(leaf, 0, mHb[v] + (nc[v] >= 2)); Hn[v] = np.where(leaf, 0, mHn[v] + 1)
        p = gp[v]
        np.add.at(L, p, L[v]); np.add.at(size, p, size[v])
        np.maximum.at(mS, p, S[v]); np.maximum.at(mHb, p, Hb[v]); np.maximum.at(mHn, p, Hn[v])
        np.add.at(cS, p, (S[v] == mS[p]).astype(np.int64))                          # All children of the same parent are in this generation: maximum is fixed
    bd, ci, head = I(), I(), np.arange(N)
    for li, v in enumerate(levels):                                                  # Parent before child
        if li == 0:
            continue                                                                 # Root: bd 0, self-link, index 0
        p = gp[v]; bif = nc[p] >= 2
        bd[v] = bd[p] + bif; head[v] = np.where(bif, v, head[p]); ci[v] = np.where(bif, 0, ci[p] + 1)
    clen = I(); np.maximum.at(clen, head[bv], ci[bv] + 1)

    def rank_by(key):
        """Among siblings (same gp), sort by key in descending order, then by generation order name."""
        oo = np.lexsort((pf[bv], -key[bv], gp[bv])); g = gp[bv][oo]
        st = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]; r = np.arange(len(oo)) - np.repeat(st, np.diff(np.r_[st, len(oo)]))
        out = I(); out[bv[oo]] = r
        return out
    sib = rank_by(np.zeros(N, np.int64)); rid = I()
    for li, v in enumerate(levels):
        rid[v] = sib[v] if li == 0 else rid[gp[v]]
    ph = gp[head]; dmax_t = np.repeat(np.array([dep[b * T:(b + 1) * T].max() for b in range(B)], np.int64), T)   # Parent fork (parent of chain head); maximum depth per tree
    with np.errstate(divide="ignore", invalid="ignore"):
        f = dict(leaves=L[head], strahler=S, bif_depth=bd, bif_height=Hb, chain_idx=ci, chain_len=clen[head], sib_rank_leaf=rank_by(L)[head],
                 log_leaf_share=np.log(L[head] / np.maximum(L[ph], 1)), n_sib_anat=nc[ph], chain_head=head - (np.arange(N) // T) * T,
                 depth=dep, depth_rel=dep / np.maximum(dmax_t, 1), size=size, height=Hn, sib=sib, nsib=nc[gp], rootid=rid, sib_rank_size=rank_by(size),
                 log_size_share=np.log(size / np.maximum(size[gp], 1)), nchild=nc.copy())
    out = {}
    for k_, v in f.items():
        v = np.where(brf, v, 0).reshape(B, T)
        out[k_] = v[0] if single else v
    return out


def contract_chains(nchild, gpar):
    """Single tree (generation order) → collapse each single chain into a node: (collapse tree's nchild, gpar (generation order), map (n + 1,): original generation position → collapsed tree's generation position).
    The relative order of siblings in the contracted tree is the same as in the original tree (the chain head is numbered according to its original generation position, and bfs_order arranges siblings by this number)."""
    nchild = np.asarray(nchild, np.int64); gpar = np.asarray(gpar, np.int64); n = len(nchild) - 1
    head = struct_feats(nchild, gpar)["chain_head"]; p = np.arange(n + 1)
    heads = np.flatnonzero((p > 0) & (head == p)); hid = np.full(n + 1, -1, np.int64); hid[heads] = np.arange(len(heads))
    ph = gpar[heads]; par_c = np.where(ph == 0, -1, hid[head[ph]])
    g = C1.stream_to_gen(par_c); posc = np.empty(len(heads), np.int64); posc[g["order"]] = np.arange(1, len(heads) + 1)
    mp = np.zeros(n + 1, np.int64); mp[1:] = posc[hid[head[1:]]]
    return g["nchild"], g["gpar"], mp


# ------------------------------------------------------------------------------------------------
# 3. Congestion degree
# ------------------------------------------------------------------------------------------------
def inner_weights(m=8, t_range=SURF_T, dtype=torch.float64, device="cpu"):
    """(m, 4) Bernstein 3rd-order weights on t = linspace(t_range, m), column order [P0, P1, P2, P3] (= curve_basis.design(t, 3, "bern"))."""
    from curve_basis import design, BERN
    return torch.as_tensor(design(np.linspace(t_range[0], t_range[1], m), 3, BERN), dtype=dtype, device=device)


def inner_points(P, m=8, t_range=SURF_T):
    """P (B, T, 4, 3) control point → (B, T, m, 3) inner segment point."""
    return torch.einsum("mk,btkc->btmc", inner_weights(m, t_range, P.dtype, P.device), P)


def _excluded(gp, T, grand):
    """gp(Bc, T) → (Bc, T, T) bool: j is i self / parent / child / sibling (same real parent; exclude root) [/ grandparent / grandchild]."""
    Ii = torch.arange(T, device=gp.device)[None, :, None]; Jj = torch.arange(T, device=gp.device)[None, None, :]
    pi = gp[:, :, None]; pj = gp[:, None, :]
    ex = (Ii == Jj) | (Jj == pi) | (pj == Ii) | ((pi == pj) & (pi > 0))
    if grand:
        gg = gp.gather(1, gp)                                                        # Grandfather (root / root's child: superroot 0)
        ex = ex | ((Jj == gg[:, :, None]) & (gg[:, :, None] > 0)) | ((gg[:, None, :] == Ii) & (Ii > 0))
    return ex


def _pdist(a, b_):
    """(..., n, 3) × (..., k, 3) → (..., n, k) Euclidean distance, compute sum of squared differences directly (without matrix multiplication approximation, same precision as numpy brute-force reference).
    CPU uses cdist's direct algorithm; GPU uses broadcasting (cdist's direct algorithm is about 60x slower on GPU, B1 measured 30 ms vs 0.5 ms)."""
    if a.is_cuda:
        return torch.linalg.vector_norm(a[..., :, None, :] - b_[..., None, :, :], dim=-1)
    return torch.cdist(a, b_, compute_mode="donot_use_mm_for_euclid_dist")


@torch.no_grad()
def _nearest(X, br, gp, grand, max_cells, max_pairs, tol):
    """X (B, T, m, 3) branch point → (dmin (B, T) (no comparable branch = inf), nn (B, T) nearest branch generation position (no = -1))."""
    B, T, m, _ = X.shape; dev = X.device; dt = X.dtype
    c = X.mean(2); r = torch.linalg.vector_norm(X - c[:, :, None], dim=-1).amax(2); mid = X[:, :, m // 2]
    dmin = torch.full((B, T), math.inf, dtype=dt, device=dev); nn_ = torch.full((B, T), -1, dtype=torch.long, device=dev)
    nval = (br.sum(1) + 1).tolist(); b0 = 0; cdist = _pdist
    while b0 < B:                                                                    # Partition tree into blocks: within block, Bc × T'² ≤ max_cells
        b1 = b0 + 1; Tc = nval[b0]
        while b1 < B and (b1 + 1 - b0) * max(Tc, nval[b1]) ** 2 <= max_cells:
            Tc = max(Tc, nval[b1]); b1 += 1
        sl = slice(b0, b1); Bc = b1 - b0; brc = br[sl, :Tc]; gpc = gp[sl, :Tc]
        allowed = ~_excluded(gpc, Tc, grand) & brc[:, :, None] & brc[:, None, :]
        UB = torch.where(allowed, cdist(mid[sl, :Tc], mid[sl, :Tc]), torch.full((), math.inf, dtype=dt, device=dev)).amin(2)   # true point distance ⇒ upper bound
        LB = cdist(c[sl, :Tc], c[sl, :Tc]) - r[sl, :Tc, None] - r[sl, None, :Tc]                                                    # Bounding sphere ⇒ lower bound
        bb, ii, jj = torch.nonzero(allowed & (LB <= UB[:, :, None] + tol), as_tuple=True); del allowed, LB
        dp = torch.empty(len(bb), dtype=dt, device=dev); Xc = X[sl, :Tc]
        for s in range(0, len(bb), max_pairs):
            e = s + max_pairs; dp[s:e] = cdist(Xc[bb[s:e], ii[s:e]], Xc[bb[s:e], jj[s:e]]).flatten(1).amin(1)
        key = bb * Tc + ii; dm = torch.full((Bc * Tc,), math.inf, dtype=dt, device=dev).scatter_reduce(0, key, dp, "amin")
        hit = dp == dm[key]; jb = torch.full((Bc * Tc,), T, dtype=torch.long, device=dev).scatter_reduce(0, key[hit], jj[hit], "amin")
        dmin[sl, :Tc] = dm.view(Bc, Tc); nn_[sl, :Tc] = torch.where(jb < T, jb, torch.full_like(jb, -1)).view(Bc, Tc)
        b0 = b1
    return dmin, nn_


def crowding(P, sb, gpar, valid, m=8, t_range=SURF_T, grand=False, grad=False, max_cells=16_000_000, max_pairs=200_000, tol=1e-6):
    """branch crowding ratio = min distance from segment point to comparable branch (not self / parent / child / sibling [/ grandparent / grandchild]) segment point ÷ branch s_b.
    P (B, T, 4, 3) branch point (in any rigid body coordinate system); sb (B, T); gpar, valid (B, T) → dict(ratio (B, T), dmin (B, T) mm, nn (B, T) position of nearest branch generation);
    branch with no comparable branch: ratio = dmin = inf, nn = −1; same as superroot and padding. grad=True: nearest pair search is not differentiable, and distance is recomputed for selected pairs (differentiable for P, sb)."""
    B, T = gpar.shape; pos = torch.arange(T, device=gpar.device)[None].expand(B, T); br = valid & (pos > 0)
    X = inner_points(P.detach(), m, t_range)
    dmin, nn_ = _nearest(X, br, gpar, grand, max_cells, max_pairs, tol)
    if grad:
        Xg = inner_points(P, m, t_range); ok = nn_ >= 0
        Xj = Xg.gather(1, nn_.clamp(min=0)[:, :, None, None].expand_as(Xg))
        dg = torch.linalg.vector_norm(Xg[:, :, :, None] - Xj[:, :, None], dim=-1).flatten(2).amin(2)
        dmin = torch.where(ok, dg, dmin)
    return dict(ratio=dmin / torch.where(br, sb, torch.ones_like(sb)), dmin=dmin, nn=nn_)


def crowd_feat(ratio, cap=32.0):
    """Bounded network input: log1p(min(ratio, cap)) (inf → log1p(cap))."""
    return torch.log1p(torch.clamp(ratio, max=cap))


# ------------------------------------------------------------------------------------------------
# 4. Interval (discretization) logistic mixture likelihood
# ------------------------------------------------------------------------------------------------
def _softplus(x):
    return torch.clamp_min(x, 0) + torch.log1p(torch.exp(-x.abs()))


def _log_expm1(d):
    """log(e^d - 1), d > 0; evaluate two branches on safe input (the other branch of torch.where does not produce NaN gradients)."""
    big = d > 1.0
    hi = torch.where(big, d, torch.full_like(d, 2.0)); lo = torch.where(big, torch.full_like(d, 0.5), d)
    return torch.where(big, hi + torch.log1p(-torch.exp(-hi)), torch.log(torch.expm1(lo)))


def mix_logprob_interval(par, lo, hi, n_mix, em=None, ls_min=LS_MIN, ls_max=LS_MAX):
    """par (..., 3·n_mix): [weight logit, mean, log scale] (TokCodec normalized space); lo, hi (...): grid boundaries in normalized space (G4.collate(quant=True) lo / hi),
    or cell_bounds) → log P(grid) (...), nat, float64; em=False yields 0. P = Σ_k w_k [σ((hi − μ_k)/s_k) − σ((lo − μ_k)/s_k)]."""
    par = par.to(torch.float64); lo = lo.to(torch.float64); hi = hi.to(torch.float64)
    lw, mu, ls = par[..., :n_mix], par[..., n_mix:2 * n_mix], par[..., 2 * n_mix:3 * n_mix].clamp(ls_min, ls_max)
    inv = torch.exp(-ls); a = (hi[..., None] - mu) * inv; b = (lo[..., None] - mu) * inv; d = ((hi - lo)[..., None] * inv).clamp_min(1e-300)
    lp = torch.logsumexp(F.log_softmax(lw, -1) + _log_expm1(d) - _softplus(a) - _softplus(-b), -1)
    return lp if em is None else torch.where(em, lp, torch.zeros_like(lp))


def mix_cdf(par, y, n_mix, ls_min=LS_MIN, ls_max=LS_MAX):
    """Mixing CDF (float64) in standardized space."""
    par = par.to(torch.float64); lw, mu, ls = par[..., :n_mix], par[..., n_mix:2 * n_mix], par[..., 2 * n_mix:3 * n_mix].clamp(ls_min, ls_max)
    return (torch.softmax(lw, -1) * torch.sigmoid((y.to(torch.float64)[..., None] - mu) * torch.exp(-ls))).sum(-1)


def codec_tensors(codec, device="cpu"):
    """TokCodec → (mean, std, delta) float64 tensor."""
    return tuple(torch.as_tensor(np.asarray(v, np.float64), device=device) for v in (codec.mean, codec.std, codec.delta))


def cell_bounds(x_raw, mean, std, delta, tail="asinh"):
    """= TokCodec.cell(torch, float64): original value (..., D) → (grid_center, lower_bound, upper_bound), all normalized; q = round(x / Δ) · Δ (round half to even, same as np.round)."""
    x = x_raw.to(torch.float64); q = torch.round(x / delta) * delta; h = 0.5 * delta

    def fwd(v):
        if tail == "asinh":
            v = torch.cat([torch.asinh(v[..., :ZD]), v[..., ZD:]], -1)
        return (v - mean) / std
    return fwd(q), fwd(q - h), fwd(q + h)


# ------------------------------------------------------------------------------------------------
# 5. Verify (once; inline assertion)
# ------------------------------------------------------------------------------------------------
def _index_one(p):
    z = np.load(p); par = z["par"]; dep = z["depth"]
    return dict(uid=p.stem, an=str(z["anatomy"]), n=int(len(par)), depth=int(dep.max()), n_root=int((par < 0).sum()))


def _pick(index):
    """Deepest: 3, Max: 3, multiple anatomy with maximum root count: 1, add airway and aorta max: 1, total within 12 (deduplicated)."""
    want = []
    want += sorted(index, key=lambda r: (r["depth"], r["n"]))[-3:]
    want += sorted(index, key=lambda r: (r["n"], r["depth"]))[-3:]
    for an in ("coronary", "cerebral", "mesenteric", "liver", "pulmonary"):
        want.append(max([r for r in index if r["an"] == an], key=lambda r: (r["n_root"], r["n"])))
    for an in ("airway", "aorta"):
        want.append(max([r for r in index if r["an"] == an], key=lambda r: r["n"]))
    seen, out = set(), []
    for r in want:
        if r["uid"] not in seen:
            seen.add(r["uid"]); out.append(r)
    return out[:12]


def _ref_tree(t, rep):
    """G4 decoding path (g4_sample.decode_case): generate sequential token → bitstream index → split_tok → build_rr (this case quantized pose) → control points (root / patient frame)."""
    par = t["par"].astype(np.int64); tok_s = G4.gen_to_stream_tok(t["tok"].astype(np.float64), t["order"])
    z, sb, _ = G4.split_tok(tok_s, par); rr = G4.build_rr(par, z, sb, t["anatomy"], rep, True)
    cl = np.asarray(rr["curve"], np.float64).reshape(-1, 4, 3)
    return cl, cl @ rr["root_frame"] + rr["root_pos"], rr


def _naive_struct(nchild, gpar):
    """Recursive node-by-node reference implementation (for verifying struct_feats only)."""
    n = len(nchild) - 1; kids = [[] for _ in range(n + 1)]
    for v in range(1, n + 1):
        kids[gpar[v]].append(v)
    L = np.zeros(n + 1, np.int64); S = np.zeros(n + 1, np.int64); H = np.zeros(n + 1, np.int64)
    sys.setrecursionlimit(100_000)

    def up(v):
        for c in kids[v]:
            up(c)
        if v == 0:
            return
        if not kids[v]:
            L[v], S[v], H[v] = 1, 1, 0; return
        L[v] = sum(L[c] for c in kids[v]); m = max(S[c] for c in kids[v]); S[v] = m + (sum(S[c] == m for c in kids[v]) >= 2)
        H[v] = max(H[c] for c in kids[v]) + (len(kids[v]) >= 2)
    up(0)
    bd = np.zeros(n + 1, np.int64); ci = np.zeros(n + 1, np.int64); head = np.arange(n + 1)
    for v in range(1, n + 1):                                                       # Generation order: parent first
        p = gpar[v]
        if p > 0:
            bif = len(kids[p]) >= 2; bd[v] = bd[p] + bif; head[v] = v if bif else head[p]; ci[v] = 0 if bif else ci[p] + 1
    clen = np.zeros(n + 1, np.int64)
    for v in range(1, n + 1):
        clen[head[v]] = max(clen[head[v]], ci[v] + 1)
    return dict(leaves=L[head], strahler=S, bif_height=H, bif_depth=bd, chain_idx=ci, chain_len=clen[head])


def _brute_crowd(X, gpar, grand):
    """NumPy brute-force reference: X(n + 1, m, 3) generate sequential segment points (row 0 = super-root) → minimum distance from each branch to comparable branch point (inf = none)."""
    n = X.shape[0] - 1; m = X.shape[1]; gp = np.asarray(gpar, np.int64); pts = X[1:].reshape(-1, 3); own = np.repeat(np.arange(1, n + 1), m)
    gg = gp[gp]; out = np.full(n + 1, np.inf)
    for s in range(1, n + 1, 64):
        rows = np.arange(s, min(n + 1, s + 64)); P_ = X[rows].reshape(-1, 3); ro = np.repeat(rows, m)
        D = np.sqrt(((P_[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
        i = ro[:, None]; j = own[None, :]
        ex = (i == j) | (j == gp[i]) | (gp[j] == i) | ((gp[i] == gp[j]) & (gp[i] > 0))
        if grand:
            ex |= ((j == gg[i]) & (gg[i] > 0)) | (gg[j] == i)
        D[ex] = np.inf; dm = D.min(1).reshape(len(rows), m).min(1); out[rows] = dm
    return out


def _timeit(fn, reps=5, sync=None):
    fn()
    if sync:
        sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn()
        if sync:
            sync()
        ts.append(time.perf_counter() - t0)
    return dict(median_ms=round(1e3 * float(np.median(ts)), 2), min_ms=round(1e3 * float(np.min(ts)), 2), reps=reps)


def cmd_check(a):
    from multiprocessing import Pool
    from common import uids
    from graph_rep import decode_graph_meta
    from curve_basis import design, BERN
    from tree_codec import _frame0, N_DENSE
    import g1_model as GM
    torch.set_num_threads(a.threads); OUTD = Path(a.out); OUTD.mkdir(parents=True, exist_ok=True); t_start = time.time()
    res = dict(section="EXPERIMENT_LOG §82.42.69 B1: g5_torch.py verification (inline assertion, once)", time=time.strftime("%Y-%m-%d %H:%M:%S"), cmd=" ".join(sys.argv),
               commit=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               python=sys.executable, torch=torch.__version__, threads=torch.get_num_threads(), loadavg=os.getloadavg())
    log = lambda *s: print(*s, flush=True)

    # ---- Select tree (read-only Train code bank) ----
    train = {u for _, u in uids("Train")}; files = sorted((BANK / "Train").glob("*.npz")); assert len(files) == len(train) and all(p.stem in train for p in files)
    with Pool(32) as pool:
        index = pool.map(_index_one, files, chunksize=16)
    cases = _pick(index); res["cases"] = cases
    log(f"[check] Train code bank {len(index)} cases, selected {len(cases)} cases: " + "; ".join(f"{r['an']} {r['uid']} N={r['n']} deep={r['depth']} root ={r['n_root']}" for r in cases))
    trees = [GB.load_tree(BANK / "Train" / f"{r['uid']}.npz") for r in cases]; reps = [G4.load_rep(r["uid"], "os2s2") for r in cases]
    stats = json.loads((BANK / "stats.json").read_text()); delta = json.loads(G4_DELTA.read_text())["delta"]
    codec = G4.TokCodec(stats, "asinh", delta); dec = R12Decoder.from_g4()
    assert np.array_equal(dec.mean.numpy(), codec.mean) and np.array_equal(dec.std.numpy(), codec.std), "G4 config’s codec does not match code bank stats.json"
    ds_names = sorted({t["ds"] for t in trees}); pt = [G4.prep_tree(t, ds_names) for t in trees]
    cb = G4.collate(pt, codec, quant=True); b = {k: torch.as_tensor(v) for k, v in cb.items()}; B, T = b["gpar"].shape
    em = cb["em"]; x64 = np.zeros((B, T, codec.D))
    for i, t in enumerate(trees):
        x64[i, :t["n"] + 1] = codec.fwd(t["tok"].astype(np.float64)) * em[i, :t["n"] + 1]                # = collate the x0, but not float32
    clip = dec.clip.numpy(); over = [int(((np.abs(x64[i]) > clip) & em[i]).sum()) for i in range(B)]; res["clip_active_elems"] = over
    log(f"[check] Lot B={B} T={T}; Number of valid elements exceeding clip (per case){over}")

    # -- Reference: G4 decoding path --
    refs = [_ref_tree(t, rep) for t, rep in zip(trees, reps)]
    Fr = torch.as_tensor(np.stack([r[2]["root_frame"] for r in refs])); o = torch.as_tensor(np.stack([r[2]["root_pos"] for r in refs]))
    res["frame_switch"] = [bool(abs(r[2]["root_frame"][0][2]) > 0.9) for r in refs]

    def to_stream(P, i):
        """Generate order (B, T, 4, 3) of the i-th tree → bitstream number (n, 4, 3) (same as G4.gen_to_stream_tok)."""
        out = np.zeros((trees[i]["n"], 4, 3)); out[trees[i]["order"]] = P[i, 1:trees[i]["n"] + 1].detach().cpu().double().numpy()
        return out
    err = lambda P, which: [float(np.abs(to_stream(P, i) - refs[i][which]).max()) for i in range(B)]
    ext = [float(np.abs(r[1]).max()) for r in refs]; res["max_abs_coord_mm"] = ext
    E = {}
    # (a) Original token directly enters geometry (f32 simulation): level should match bit by bit, jump differs only in summation order
    zr = torch.as_tensor(np.stack([np.pad(t["tok"][:, :ZD].astype(np.float64), ((0, T - t["n"] - 1), (0, 0))) for t in trees]))
    lr = torch.as_tensor(np.stack([np.pad(t["tok"][:, ZD].astype(np.float64), (0, T - t["n"] - 1)) for t in trees]))
    for mode in ("level", "jump"):
        g = dec.geometry(zr, lr, b, mode=mode, f32=True, check=True); E[f"raw_{mode}_local"] = err(g["Pl"], 0)
        g = dec.geometry(zr, lr, b, Fr=Fr, o=o, mode=mode, f32=True); E[f"raw_{mode}_patient"] = err(g["P"], 1)
    assert max(E["raw_level_local"]) == 0.0, f"level mode should match r12n_common.decode bit by bit: {E['raw_level_local']}"
    assert max(E["raw_jump_local"]) < 1e-9 and max(E["raw_jump_patient"]) < 1e-9 and max(E["raw_level_patient"]) < 1e-9
    # (b) Full path: standardized token (float64) → clip → inverse transform → decode (f32 simulation)
    xs = torch.as_tensor(x64)
    for mode in ("jump", "level"):
        E[f"std64_{mode}_patient"] = err(dec(xs, b, Fr=Fr, o=o, mode=mode, f32=True)["P"], 1)
    ok = [i for i in range(B) if over[i] == 0]
    assert not ok or max(E["std64_jump_patient"][i] for i in ok) < 1e-9, E["std64_jump_patient"]
    E["std64_jump_patient_noclamp"] = err(dec(xs, b, Fr=Fr, o=o, f32=True, clamp=False)["P"], 1); assert max(E["std64_jump_patient_noclamp"]) < 1e-9
    # (c) Differentiable path for training (float64, no float32 rounding), collated float32 x0 + float32 computation (GPU training protocol)
    E["std64_jump_patient_nof32"] = err(dec(xs, b, Fr=Fr, o=o)["P"], 1)
    E["x0f32_jump_patient_f32compute"] = err(dec(b["x0"], b, Fr=Fr.float(), o=o.float(), dtype=torch.float32)["P"].double(), 1)
    # (d) Establish coordinate system (frame0) along root chord direction t for this case Fr; frame0 relative to numpy_frame0 (including boundary transition on both sides)
    gt = dec(xs, b, t=Fr[:, 0], o=o, f32=True); E["std64_jump_patient_frame_from_t"] = err(gt["P"], 1)
    E["frame0_vs_case_Fr"] = float((gt["Fr"] - Fr).abs().max()); assert E["frame0_vs_case_Fr"] < 1e-12 and max(E["std64_jump_patient_frame_from_t"]) < 1e-9
    assert [bool(s) for s in gt["sw"]] == res["frame_switch"]
    rng = np.random.default_rng(0); tt = rng.standard_normal((4000, 3)); tt[:2000] /= np.linalg.norm(tt[:2000], axis=1, keepdims=True)
    zz = 0.9 + rng.uniform(-1e-6, 1e-6, 1000); ph = rng.uniform(0, 2 * np.pi, 1000); rr_ = np.sqrt(1 - zz ** 2)
    tt[2000:3000] = np.stack([rr_ * np.cos(ph), rr_ * np.sin(ph), zz * rng.choice([-1, 1], 1000)], 1)       # Switch boundary |t_z| = 0.9 near
    tt[3000:] = tt[3000:] * rng.uniform(0.1, 10, (1000, 1))                                                # non-unit length
    F0, sw0 = frame0(torch.as_tensor(tt)); Fn = np.stack([_frame0(v) for v in tt])
    E["frame0_vs_numpy_maxdiff"] = float(np.abs(F0.numpy() - Fn).max()); E["frame0_switch_count"] = int(sw0.sum())
    assert E["frame0_vs_numpy_maxdiff"] < 1e-14 and bool((sw0.numpy() == (np.abs(tt[:, 2] / np.linalg.norm(tt, axis=1)) > 0.9)).all())
    # (e) Real token to reconstructed geometry (code bank z, sb): difference in token stored as float32(log s_b) (inherent property of G4 token format, not decoder)
    E["tok_vs_reconstruction_geometry_local"] = []
    for i, t in enumerate(trees):
        recon = RN.decode(t["z"], t["par"].astype(np.int64), t["sb"].astype(np.float64), t["anatomy"], "r12ns").reshape(-1, 4, 3)
        E["tok_vs_reconstruction_geometry_local"].append(float(np.abs(refs[i][0] - recon).max()))
    # anchor of decode_graph_meta (dense curves of the same t-grid)
    Ac = design(np.linspace(0.0, 1.0, N_DENSE), 3, BERN); Pm = dec(xs, b, Fr=Fr, o=o, f32=True)["P"]; E["anchor_vs_decode_graph_meta"] = []
    for i in range(B):
        C, _, own, tg = decode_graph_meta(refs[i][2], alpha=1.0, K=1.0, synth_junc=False)
        Q = np.einsum("tk,nkc->ntc", Ac, to_stream(Pm, i)); kk = np.rint(tg * (N_DENSE - 1)).astype(np.int64)
        assert np.allclose(np.linspace(0.0, 1.0, N_DENSE)[kk], tg, rtol=0, atol=0)
        E["anchor_vs_decode_graph_meta"].append(float(np.abs(Q[own, kk] - C).max()))
    assert max(E["anchor_vs_decode_graph_meta"]) < 1e-9
    # differentiable: jvp w.r.t. central difference, reverse jvp, jump and level gradients
    sub = [i for i in range(B) if trees[i]["n"] <= 400][:4] or [0]; bs = {k: v[sub] for k, v in b.items()}; Tn = int(bs["valid"].sum(1).max())
    bs = {k: (v[:, :Tn] if v.dim() >= 2 else v) for k, v in bs.items()}; x0 = xs[sub][:, :Tn].clone(); ems = torch.as_tensor(em[sub][:, :Tn])
    v_ = torch.as_tensor(np.random.default_rng(1).standard_normal(x0.shape)) * ems; kw = dict(Fr=Fr[sub], o=o[sub])
    Pv, Jv = dec.jvp(x0, v_, bs, **kw); eps = 1e-6
    fd = (dec(x0 + eps * v_, bs, **kw)["P"] - dec(x0 - eps * v_, bs, **kw)["P"]) / (2 * eps)
    E["jvp_vs_fd_rel"] = float((Jv - fd).abs().max() / Jv.abs().max())
    w = torch.as_tensor(np.random.default_rng(2).standard_normal(Pv.shape)); gx = {}
    for mode in ("jump", "level"):
        xx = x0.clone().requires_grad_(True); (dec(xx, bs, mode=mode, **kw)["P"] * w).sum().backward(); gx[mode] = xx.grad
    E["grad_dot_v_vs_jvp_rel"] = float(abs((gx["jump"] * v_).sum() - (Jv * w).sum()) / abs((Jv * w).sum()))
    E["grad_jump_vs_level_maxdiff"] = float((gx["jump"] - gx["level"]).abs().max())
    assert E["jvp_vs_fd_rel"] < 1e-6 and E["grad_dot_v_vs_jvp_rel"] < 1e-10 and E["grad_jump_vs_level_maxdiff"] < 1e-9
    res["decode"] = E
    log("[check] Decode Max Error (mm): " + "; ".join(f"{k} {max(v) if isinstance(v, list) else v:.3g}" for k, v in E.items()))

    # -- Structural features --
    fb = struct_feats(cb["nchild"], cb["gpar"], cb["valid"]); SF = {}
    for i, t in enumerate(trees):                                                    # Batch = per-tree; New feature = recursive reference
        fi = struct_feats(t["nchild"], t["gpar"]); n1 = t["n"] + 1
        assert all(np.array_equal(fb[k_][i, :n1], fi[k_]) for k_ in fi), "Batch and individual processing inconsistent"
        nv = _naive_struct(t["nchild"].astype(np.int64), t["gpar"].astype(np.int64))
        assert all(np.array_equal(fi[k_][1:], nv[k_][1:]) for k_ in nv), f"Inconsistent with recursive reference: {t['uid']}"
        assert np.array_equal(fi["depth"], t["depth"]) and np.array_equal(fi["sib"], t["sib"]) and np.array_equal(fi["rootid"], t["rootid"])
        assert np.array_equal(fi["size"][1:], np.asarray(t["addr"][1:, 3], np.int64)) and int(fi["leaves"][1:][t["gpar"][1:] == 0].sum()) == int((t["nchild"][1:] == 0).sum())
    # Chain contraction invariance + proportion of old features affected by segmentation: 12 cases + 20 random anatomy cases (Train)
    rng = np.random.default_rng(3); extra = []
    for an in C1.AN_ORDER:
        us = [r["uid"] for r in index if r["an"] == an]; extra += list(rng.choice(us, min(20, len(us)), replace=False))
    pool_t = trees + [GB.load_tree(BANK / "Train" / f"{u}.npz") for u in extra if u not in {r["uid"] for r in cases}]
    chg = {an: {k_: [0, 0] for k_ in OLD_KEYS + INV_KEYS} for an in C1.AN_ORDER}; unary = {an: [0, 0] for an in C1.AN_ORDER}
    for t in pool_t:
        fo = struct_feats(t["nchild"], t["gpar"]); ncc, gpc, mp = contract_chains(t["nchild"], t["gpar"]); fc = struct_feats(ncc, gpc)
        for k_ in INV_KEYS:
            assert np.array_equal(fo[k_][1:], fc[k_][mp[1:]]), f"{k_} Chain contraction has changed: {t['uid']}"
        assert not fc["chain_idx"][1:].any() and (fc["chain_len"][1:] == 1).all()
        for k_ in OLD_KEYS + INV_KEYS:
            d_ = ~np.isclose(fo[k_][1:].astype(np.float64), fc[k_][mp[1:]].astype(np.float64), rtol=0, atol=1e-12)
            chg[t["anatomy"]][k_][0] += int(d_.sum()); chg[t["anatomy"]][k_][1] += len(d_)
        unary[t["anatomy"]][0] += int((t["nchild"][1:] == 1).sum()); unary[t["anatomy"]][1] += t["n"]
    SF["n_trees_invariance"] = len(pool_t)
    SF["frac_changed_by_contraction"] = {an: {k_: round(v[0] / max(v[1], 1), 4) for k_, v in d.items()} for an, d in chg.items()}
    SF["frac_unary_nodes"] = {an: round(v[0] / max(v[1], 1), 4) for an, v in unary.items()}
    res["struct"] = SF
    log("[check] Structural feature: batch = individual = recursive reference; chain contraction invariant (" + str(len(pool_t)) + " Proportion of old features changed by chain contraction (depth / subtree size / height / sibling rank): "
        + "; ".join(f"{an} {d['depth']:.2f}/{d['size']:.2f}/{d['height']:.2f}/{d['sib_rank_size']:.2f}" for an, d in SF["frac_changed_by_contraction"].items()))

    # -- Congestion --
    CR = {}; Pp = dec(xs, b, Fr=Fr, o=o, f32=True); valid = b["valid"]
    for grand in (False, True):
        cr = crowding(Pp["P"], Pp["sb"], b["gpar"], valid, grand=grand)
        for i in sorted({int(np.argmax([t["n"] for t in trees])), next(i for i, t in enumerate(trees) if t["anatomy"] == "coronary"), next(i for i, t in enumerate(trees) if t["n_root"] > 2)}):
            n1 = trees[i]["n"] + 1; ref = _brute_crowd(inner_points(Pp["P"][i:i + 1, :n1]).numpy()[0], trees[i]["gpar"], grand)
            mine = cr["dmin"][i, :n1].numpy(); fin = np.isfinite(ref)
            assert np.array_equal(fin[1:], np.isfinite(mine[1:])) and np.abs(mine[1:][fin[1:]] - ref[1:][fin[1:]]).max() < 1e-9, f"Congestion and violence reference inconsistency: {trees[i]['uid']}"
            CR.setdefault("brute_force_maxdiff_mm", []).append(float(np.abs(mine[1:][fin[1:]] - ref[1:][fin[1:]]).max()))
        rat = cr["ratio"].numpy(); br_ = cb["valid"] & (np.arange(T)[None] > 0)
        CR["grand" if grand else "pcs"] = {trees[i]["anatomy"] + " " + trees[i]["uid"]: dict(median=round(float(np.median(rat[i][br_[i]])), 3),
                                                                                                  frac_lt1=round(float(np.mean(rat[i][br_[i]] < 1)), 4),
                                                                                                  frac_inf=round(float(np.mean(~np.isfinite(rat[i][br_[i]]))), 4)) for i in range(B)}
    c0 = crowding(Pp["P"], Pp["sb"], b["gpar"], valid); Pg = Pp["P"].clone().requires_grad_(True); cg = crowding(Pg, Pp["sb"], b["gpar"], valid, grad=True)
    fin = torch.isfinite(c0["ratio"]); assert torch.equal(fin, torch.isfinite(cg["ratio"])) and float((cg["dmin"][fin] - c0["dmin"][fin]).abs().max()) < 1e-9
    cg["ratio"][fin].sum().backward(); CR["grad_finite"] = bool(torch.isfinite(Pg.grad).all()); assert CR["grad_finite"]
    res["crowding"] = CR
    log(f"[check] Congestion vs. Maximum Difference of Violation Reference {max(CR['brute_force_maxdiff_mm']):.2e} mm; micro-recompute gradient finite")

    # -- Interval mixture likelihood --
    LK = {}; mean_t, std_t, delta_t = codec_tensors(codec)
    tok_all = torch.as_tensor(np.concatenate([t["tok"][1:].astype(np.float64) for t in trees]))
    heavy = tok_all.clone(); heavy[:, :ZD] *= torch.as_tensor(np.random.default_rng(4).standard_t(1.5, heavy[:, :ZD].shape))            # Heavy tail, test large |z|
    for nm, xr in (("bank_tokens", tok_all), ("heavy_tail", heavy)):
        c_t, lo_t, hi_t = cell_bounds(xr, mean_t, std_t, delta_t, codec.tail); c_n, lo_n, hi_n = codec.cell(xr.numpy())
        LK[f"cell_bounds_vs_TokCodec_{nm}"] = float(max(np.abs(c_t.numpy() - c_n).max(), np.abs(lo_t.numpy() - lo_n).max(), np.abs(hi_t.numpy() - hi_n).max()))
        assert LK[f"cell_bounds_vs_TokCodec_{nm}"] < 1e-12
    K = 5; g = torch.Generator().manual_seed(5); LK["normalisation"] = {}
    for j in (0, 9, 12, 13):                                                          # asinh z, root-only z, log s_b (linear), u (linear)
        for sc_name, ls_rng in (("wide", (-2.5, 0.0)), ("narrow", (-8.5, -6.0))):
            par = torch.cat([torch.randn(K, generator=g), torch.rand(K, generator=g) * 4 - 2, torch.rand(K, generator=g) * (ls_rng[1] - ls_rng[0]) + ls_rng[0]])
            mus = par[K:2 * K]; sc = torch.exp(par[2 * K:]); y_lo = float((mus - 30 * sc).min()); y_hi = float((mus + 30 * sc).max())
            if sc_name == "wide":
                y_lo, y_hi = max(y_lo, -8.0), min(y_hi, 8.0)
            yy = torch.tensor([y_lo, y_hi], dtype=torch.float64) * std_t[j] + mean_t[j]
            xr_lo, xr_hi = (torch.sinh(yy) if j < ZD else yy).tolist(); n_lo = math.floor(xr_lo / delta_t[j].item()); n_hi = math.ceil(xr_hi / delta_t[j].item())
            q = torch.arange(n_lo, n_hi + 1, dtype=torch.float64) * delta_t[j]; X = torch.zeros(len(q), codec.D, dtype=torch.float64); X[:, j] = q
            _, lo_, hi_ = cell_bounds(X, mean_t, std_t, delta_t, codec.tail); lo_, hi_ = lo_[:, j], hi_[:, j]
            lp = mix_logprob_interval(par.expand(len(q), 3 * K), lo_, hi_, K); s_grid = float(torch.exp(lp).sum())
            tails = float(mix_cdf(par, lo_[:1], K)[0] + 1 - mix_cdf(par, hi_[-1:], K)[0])
            LK["normalisation"][f"dim{j}_{sc_name}"] = dict(n_cells=len(q), sum_grid=s_grid, tails=tails, sum_plus_tails_minus_1=s_grid + tails - 1.0)
            assert abs(s_grid + tails - 1.0) < 1e-9, LK["normalisation"][f"dim{j}_{sc_name}"]                 # Mesh (truncated to standardized ±8) + bilateral analytical caudal tail = 1
            assert sc_name == "wide" or s_grid > 1 - 1e-9, LK["normalisation"][f"dim{j}_{sc_name}"]           # Narrow mixture: grid covers ±30 scales, grid itself sums ≈ 1
    # Same protocol as g1_model.mix_logprob (linear dim, integer grid, float32, narrow grid midpoint approximation)
    j = 13; par = torch.cat([torch.randn(K, generator=g), torch.rand(K, generator=g) * 4 - 2, torch.rand(K, generator=g) * 2.5 - 3.5])
    nn_ = torch.arange(-3000, 3001); X = torch.zeros(len(nn_), codec.D, dtype=torch.float64); X[:, j] = nn_.double() * delta_t[j]
    _, lo_, hi_ = cell_bounds(X, mean_t, std_t, delta_t, codec.tail); mine = mix_logprob_interval(par.expand(len(nn_), 3 * K), lo_[:, j], hi_[:, j], K)
    g1 = GM.mix_logprob(par.float().expand(len(nn_), 3 * K), nn_, torch.full((len(nn_),), float(delta_t[j])), float(mean_t[j]), float(std_t[j]), K).double()
    sel = mine > -30; LK["vs_g1_mix_logprob_max_abs_nat"] = float((mine[sel] - g1[sel]).abs().max()); assert LK["vs_g1_mix_logprob_max_abs_nat"] < 5e-3
    # Gradient finite (narrow grid, extreme parameters)
    pp = torch.cat([torch.randn(K, generator=g), torch.randn(K, generator=g) * 50, torch.full((K,), -20.0)]).requires_grad_(True)
    lpx = mix_logprob_interval(pp.expand(64, 3 * K), torch.linspace(-60, 60, 64, dtype=torch.float64), torch.linspace(-60, 60, 64, dtype=torch.float64) + 2.7e-4, K)
    lpx.sum().backward(); LK["grad_finite_extreme"] = bool(torch.isfinite(pp.grad).all() and torch.isfinite(lpx).all()); assert LK["grad_finite_extreme"]
    res["likelihood"] = LK
    log("[check] Interval likelihood: grid boundary = TokCodec.cell; grid sum + tail − 1 maximum " + f"{max(abs(v['sum_plus_tails_minus_1']) for v in LK['normalisation'].values()):.2e}; "
        + f"Max difference of g1_model.mix_logprob {LK['vs_g1_mix_logprob_max_abs_nat']:.2e} nat")

    # -- Timing (CPU; additional GPU timing when available, and assert float64 results of GPU and CPU are identical) --
    TM = {}; x32 = b["x0"]; parl0 = torch.randn(B, T, codec.D, 3 * K, generator=torch.Generator().manual_seed(6))

    def bench(dev, sync):
        bd = {k: v.to(dev) for k, v in b.items()}; dd = dec.to(dev); xs_ = xs.to(dev); x32_ = x32.to(dev); Fr_, o_ = Fr.to(dev), o.to(dev); out = {}
        out["decode_fwd_f64_jump"] = _timeit(lambda: dd(xs_, bd, Fr=Fr_, o=o_), sync=sync)
        out["decode_fwd_f32_jump"] = _timeit(lambda: dd(x32_, bd, Fr=Fr_.float(), o=o_.float(), dtype=torch.float32), sync=sync)
        out["decode_fwd_f64_level"] = _timeit(lambda: dd(xs_, bd, Fr=Fr_, o=o_, mode="level"), sync=sync)

        def fb_():
            xx = x32_.clone().requires_grad_(True); dd(xx, bd, Fr=Fr_.float(), o=o_.float(), dtype=torch.float32)["P"].square().sum().backward()
        out["decode_fwd_bwd_f32_jump"] = _timeit(fb_, sync=sync)
        g32 = dd(x32_, bd, Fr=Fr_.float(), o=o_.float(), dtype=torch.float32)
        out["crowding_f32_pcs"] = _timeit(lambda: crowding(g32["P"], g32["sb"], bd["gpar"], bd["valid"]), sync=sync)
        g64 = dd(xs_, bd, Fr=Fr_, o=o_)
        out["crowding_f64_pcs"] = _timeit(lambda: crowding(g64["P"], g64["sb"], bd["gpar"], bd["valid"]), sync=sync)
        parl = parl0.to(dev); lo_d, hi_d, em_d = bd["lo"], bd["hi"], bd["em"]

        def lk_():
            pr = parl.clone().requires_grad_(True); mix_logprob_interval(pr, lo_d, hi_d, K, em_d).sum().backward()
        out["interval_mix_fwd_bwd_K5"] = _timeit(lk_, sync=sync)
        vals = dict(P=g64["P"].cpu(), dmin=crowding(g64["P"], g64["sb"], bd["gpar"], bd["valid"])["dmin"].cpu(), lp=mix_logprob_interval(parl, lo_d, hi_d, K, em_d).cpu())
        return out, vals
    TM["cpu"], vc = bench(torch.device("cpu"), None)
    TM["cpu"]["struct_feats_batch_numpy"] = _timeit(lambda: struct_feats(cb["nchild"], cb["gpar"], cb["valid"]))
    TM["batch"] = dict(B=B, T=T, tokens=B * T, branches=int(sum(t["n"] for t in trees)), threads=torch.get_num_threads())
    if torch.cuda.is_available():
        TM["gpu_name"] = torch.cuda.get_device_name(0); TM["gpu"], vg = bench(torch.device("cuda:0"), torch.cuda.synchronize); dec.to("cpu")
        fin = torch.isfinite(vc["dmin"])
        GV = dict(decode_f64_maxdiff_mm=float((vg["P"] - vc["P"]).abs().max()), crowding_f64_same_finite=bool(torch.equal(fin, torch.isfinite(vg["dmin"]))),
                  crowding_f64_maxdiff_mm=float((vg["dmin"][fin] - vc["dmin"][fin]).abs().max()), interval_mix_maxdiff_nat=float((vg["lp"] - vc["lp"]).abs().max()))
        assert GV["decode_f64_maxdiff_mm"] < 1e-9 and GV["crowding_f64_same_finite"] and GV["crowding_f64_maxdiff_mm"] < 1e-9 and GV["interval_mix_maxdiff_nat"] < 1e-9, GV
        res["gpu_vs_cpu_f64"] = GV; log("[check] GPU vs CPU (float64): " + "; ".join(f"{k} {v}" for k, v in GV.items()))
    res["timing"] = TM
    log("[check] Timing (ms, median) CPU: " + "; ".join(f"{k} {v['median_ms']}" for k, v in TM["cpu"].items())
        + ("" if "gpu" not in TM else "\n[check] GPU (" + TM["gpu_name"] + "): " + "; ".join(f"{k} {v['median_ms']}" for k, v in TM["gpu"].items())))
    res["sec"] = round(time.time() - t_start, 1); res["all_asserts_passed"] = True
    (OUTD / "check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"[check] All assertions pass; {res['sec']} s → {OUTD / 'check.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("check", help="Decode check / Structural features / Congestion degree / Interval likelihood (inline assertion, once; read-only Train)")
    c.add_argument("--gpu", default="cpu", help="CPU (default) or card ID (only for GPU timing)"); c.add_argument("--threads", type=int, default=16); c.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.cmd == "check":
        cmd_check(a)


if __name__ == "__main__":
    main()
