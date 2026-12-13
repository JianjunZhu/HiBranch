#!/usr/bin/env python3
"""Geometry layer (centerline tree) bitstream (EXPERIMENT_LOG §82.30).

The previously reported geometry bytes = TreeContextPrior's ideal code length + boundary padding upper bound (encode_shape.codec_tree). The decoding end also needs but has not accounted for or verified the cost:
  · Branch-wise gain g: continuous value, decoded as yq·exp(−g) (§31 referred to as uncoded edge information);
  Topology: comment in tree_codec_net2.addresses states "topology is free for decoder"; root pose root_pos / root_frame;
  · Stitch group junc: Stitch edges in bank selected by branch_graph via "star connection per node + union-find" are mismatched with DFS-generated tree —
    Val 602/704 case uses "spanning tree + stored complement edges" to reconstruct junc; (same number, so original fixed upper bound values remain unchanged, but the selection of which edges must be rechosen);
    The grouping order decoding end of junc also cannot be inferred, while the branching code of shape code is arranged in this order.
This script places all of them into a single range-encoded bitstream (constriction 0.5.0, queue.RangeEncoder), per-case full-field decode and verification:
  Head anatomy Uniform(7), nb, edge padding count, clip box dimensions Uniform(2^16), voxel spacing 3×float32 (split into 6×Uniform(2^16))
  Topological sequence of sub-branch counts for stack exit (follows stack traversal rules of branch_graph; Val 704/704 case restores same parent pointer),
         Anatomy-based classification distribution (Train count + ½ smoothing)
  Extend edges: beyond "child branch head endpoint ~ parent branch tail endpoint" (Val 292477/292477, same parent-child relationship), restore endpoint pairs required by junc, each endpoint uniformly sampled from Uniform(2nb)
  root_pose 3×Uniform(2^21) (1/256 mm); root_frame = _frame0(t) (bank-wise pose established), t's spherical angle 2×Uniform(2^16)
  See gains_for. For each branch, ĝ = Δ·k. Encode k with a per-anatomy discrete Laplace model with mean α·k_parent + c and a separately fitted root distribution
  latent code yq = round(y · exp(ĝ)), discrete Gaussian of TreeContextPrior; (μ, σ) computed layer-by-layer using float64 CPU copy, same computation at encoding and decoding ends
Decode endpoint derived from topology address A, junction order derived from "spanning tree relation + edge complement" sorted by minimum endpoint index within group junc.

Subcommands
  anatg Train branch gain median (per anatomy gain scheme; constant)
  stats  --split Train|Val: Run codec per tree, record gains g, topology, and distortion for each gain scheme (training target wl1, evaluation protocol MAE, tube radius unit)
         Latent code ideal codeword length.
  select readonly Train stats: choose gain scheme based on codec's own training objective D + λ·bits/branch (λ = checkpoint rate_lambda);
         {"fit_gain_entropy_model": true, "branch_distribution": "sub_branch_count"}.
  code --split Val: per case decode real bitstream + full-field decode verification, report ideal bit length per section vs. actual total bytes.
"""
import argparse, copy, json, math, pickle, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/pylibs"))
sys.path.insert(0, str(ROOT / "experiments/mixed"))
from common import BANK, uids, load_rep, junc_of                     # noqa: E402
from tree_codec_net2 import addresses                                # noqa: E402
from tree_codec import _frame0                                       # noqa: E402
from order_codec import pack, wl1                                    # noqa: E402

AR_N = 64                    # branch support 0..63 (val measured max 44; error on overflow, no silent truncation)
YQ_S = 4095                  # Latent code symbol support ±4095 (error on overflow)
POS_BITS, POS_SCALE = 21, 256.0
ANG = 1 << 16
TREE_STEP = 1.0 / 64         # "Gain quantization step per tree; g ∈ [−4, 4] → 513 levels
G_MAX = 4.0                  # MixedCodec.encode clips g to [−4, 4]
DELTAS = (1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2)
LN2 = math.log(2.0)


def gains_for(anat_g=None, deltas=DELTAS):
    """Gain scheme → function (g, anatomy) ↦ ĝ. cont is current (immutable, for reference only)."""
    out = {"cont": lambda g, an: g}
    for d in deltas:
        out[f"b{round(1 / d)}"] = (lambda dd: lambda g, an: dd * torch.round(g / dd))(d)
    out["tree"] = lambda g, an: torch.full_like(g, TREE_STEP * round(float(g.mean()) / TREE_STEP))
    if anat_g is not None:
        out["anat"] = lambda g, an: torch.full_like(g, float(anat_g[an]))
    return out


def delta_of(name):
    return 1.0 / int(name[1:]) if name.startswith("b") else None


# ------------------------------------------------------------------------------------------------
# Topology: sequence of sub-branch counts in stack exit order ↔ parent pointer
# ------------------------------------------------------------------------------------------------
def pop_order(par):
    """Decoding order of child branch count symbol via branch_graph's stack traversal: when popping b, push its child branch consecutive indices in ascending order."""
    nb = len(par); kids = [[] for _ in range(nb)]
    for c in range(nb):
        if par[c] >= 0:
            kids[par[c]].append(c)
    roots = [i for i in range(nb) if par[i] < 0]
    seq, st, ri = [], [], 0
    while len(seq) < nb:
        if not st:
            st.append(roots[ri]); ri += 1
        while st:
            b = st.pop(); seq.append(b); st.extend(kids[b])
    return seq


def topo_decode(ar_pop, nb):
    par = np.full(nb, -1, np.int64); nxt, k, st = 0, 0, []
    while nxt < nb:
        if not st:
            st.append(nxt); nxt += 1
        while st:
            b = st.pop(); a = int(ar_pop[k]); k += 1
            if nxt + a > nb:
                raise ValueError("Branch count sequence out of bounds")
            ch = list(range(nxt, nxt + a)); nxt += a
            par[ch] = b; st.extend(ch)
    return par


def depth_levels(par):
    nb = len(par); dep = np.zeros(nb, np.int64)
    for c in range(nb):
        if par[c] >= 0:
            dep[c] = dep[par[c]] + 1
    return [np.flatnonzero(dep == d) for d in range(int(dep.max()) + 1)] if nb else []


def addr_matrix(par):
    nb = len(par); ar = np.bincount(par[par >= 0], minlength=nb)
    A = np.zeros((nb, 7), np.float32)
    A[:, :6] = addresses(ar, par)[:nb]; A[:, 6] = par
    return A


# ------------------------------------------------------------------------------------------------
# Suturing group: generate tree relations + add edges → junc (normalized order)
# ------------------------------------------------------------------------------------------------
class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.p[ra] = rb
        return True


def _tree_uf(par):
    uf = UF()
    for c in range(len(par)):
        if par[c] >= 0:
            uf.union(2 * c, 2 * int(par[c]) + 1)          # child_branch_head ~ parent_branch_tail
    return uf


def links_needed(par, junc):
    """endpoints required beyond the generated tree relationships (endpoint indices 2b+e), supplemented by minimum star-shaped endpoints within groups."""
    where = {2 * b + e: gi for gi, g in enumerate(junc) for b, e in g}
    for c in range(len(par)):
        if par[c] >= 0 and (where.get(2 * c) is None or where.get(2 * c) != where.get(2 * int(par[c]) + 1)):
            raise ValueError(f"parent-child relations {par[c]}→{c} Not «child head ~ parent tail», this bitstream does not cover")
    uf = _tree_uf(par); out = []
    for g in junc:
        ks = sorted(2 * b + e for b, e in g)
        for k in ks[1:]:
            if uf.union(ks[0], k):
                out.append((ks[0], k))
    return sorted(out)


def junc_decode(par, links):
    uf = _tree_uf(par)
    for k1, k2 in links:
        uf.union(int(k1), int(k2))
    grp = defaultdict(list)
    for k in list(uf.p):
        grp[uf.find(k)].append(k)
    gs = sorted(sorted(v) for v in grp.values() if len(v) >= 2)
    return [[(k // 2, k % 2) for k in g] for g in gs]


def same_groups(ja, jb):
    return sorted(sorted(map(tuple, g)) for g in ja) == sorted(sorted(map(tuple, g)) for g in jb)


# ------------------------------------------------------------------------------------------------
# root pose
# ------------------------------------------------------------------------------------------------
def pose_sym(root_pos, root_frame):
    q = np.round(np.asarray(root_pos, np.float64) * POS_SCALE).astype(np.int64) + (1 << (POS_BITS - 1))
    if (q < 0).any() or (q >= (1 << POS_BITS)).any():
        raise ValueError("root_pos exceeds 21 bit support")
    t = np.asarray(root_frame, np.float64)[0]
    th = math.acos(max(-1.0, min(1.0, float(t[2])))); ph = math.atan2(float(t[1]), float(t[0]))
    return [int(x) for x in q] + [int(round(th / math.pi * (ANG - 1))), int(round((ph + math.pi) / (2 * math.pi) * ANG)) % ANG]


def pose_from(s):
    pos = (np.asarray(s[:3], np.float64) - (1 << (POS_BITS - 1))) / POS_SCALE
    th = s[3] / (ANG - 1) * math.pi; ph = s[4] / ANG * 2 * math.pi - math.pi
    t = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
    return pos, _frame0(t)


# ------------------------------------------------------------------------------------------------
# Gain entropy model: discrete Laplace (arbitrary mean)
# ------------------------------------------------------------------------------------------------
def lap_logp(k, mu, b):
    k = np.asarray(k, np.float64); mu = np.asarray(mu, np.float64)

    def cdf(x):
        return np.where(x < 0, 0.5 * np.exp(np.minimum(x, 0.0) / b), 1.0 - 0.5 * np.exp(-np.maximum(x, 0.0) / b))
    return np.log(np.maximum(cdf(k + 0.5 - mu) - cdf(k - 0.5 - mu), 1e-300))


def fit_b(k, mu):
    if len(k) == 0:
        return 1.0
    f = lambda lb: -lap_logp(k, mu, math.exp(lb)).sum()
    lo, hi = math.log(0.02), math.log(500.0); gr = (math.sqrt(5) - 1) / 2
    x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo); f1, f2 = f(x1), f(x2)
    for _ in range(40):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1; x1 = hi - gr * (hi - lo); f1 = f(x1)
        else:
            lo, x1, f1 = x1, x2, f2; x2 = lo + gr * (hi - lo); f2 = f(x2)
    return math.exp((lo + hi) / 2)


def fit_gain_model(ks, kps, roots):
    """All branches of the same anatomy: k, parent branch k (root has none), is root → root: mean c_r, scale b_r; non-root: mean α·k_parent + c, scale b (α grid search)."""
    ks = np.asarray(ks, np.float64); kps = np.asarray(kps, np.float64); rt = np.asarray(roots, bool)
    kr = ks[rt]; c_r = float(np.median(kr)) if len(kr) else 0.0; b_r = fit_b(kr, np.full(len(kr), c_r))
    kn, kp = ks[~rt], kps[~rt]; best = None
    for al in np.linspace(0.0, 1.0, 11):
        c = float(np.median(kn - al * kp)); mu = al * kp + c; b = fit_b(kn, mu)
        nll = -lap_logp(kn, mu, b).sum()
        if best is None or nll < best[0]:
            best = (nll, float(al), c, b)
    return dict(c_r=c_r, b_r=b_r, alpha=best[1], c=best[2], b=best[3], n=int(len(ks)))


def gain_means(m, k, par, rows):
    """mean values and scales of these branches (parent branches already resolved)."""
    p = par[rows]; rt = p < 0
    mu = np.where(rt, m["c_r"], m["alpha"] * np.where(rt, 0, k[np.maximum(p, 0)]) + m["c"])
    sc = np.where(rt, m["b_r"], m["b"])
    return mu.astype(np.float64), sc.astype(np.float64)


# ------------------------------------------------------------------------------------------------
# Codec-related
# ------------------------------------------------------------------------------------------------
class Prior64:
    """TreeContextPrior and address embedding float64 CPU copy: encoder and decoder use the same computation per layer to compute (μ, σ)."""

    def __init__(self, codec):
        self.net = copy.deepcopy(codec.ctx_prior.net).double().cpu().eval()
        self.root = codec.ctx_prior.root.detach().double().cpu()
        self.addr = copy.deepcopy(codec.addr).double().cpu().eval()
        self.anat = codec.anat.weight.detach().double().cpu()
        self.anats, self.P = list(codec.anats), int(codec.P)

    @torch.no_grad()
    def embed(self, A, an):
        A = torch.as_tensor(np.asarray(A), dtype=torch.float64)
        d, s, ar, sz, i, n = [A[:, k] for k in range(6)]
        e = self.addr(torch.stack([d / 16.0, s / 4.0, ar / 4.0, torch.log1p(sz) / 6.0, i / n.clamp(min=1),
                                   torch.log1p(n) / 7.0, torch.sin(d), torch.cos(d),
                                   torch.sin(i / 32.0), torch.cos(i / 32.0)], -1))
        return e + self.anat[self.anats.index(an)]

    @torch.no_grad()
    def params(self, ctx, emb, root):
        h = self.net(torch.cat([torch.as_tensor(np.asarray(ctx), dtype=torch.float64), emb], -1))
        mu, ls = h.chunk(2, -1); rt = torch.as_tensor(np.asarray(root))[:, None]
        mu = torch.where(rt, self.root[:self.P].expand_as(mu), mu)
        ls = torch.where(rt, self.root[self.P:].expand_as(ls), ls)
        from entropy_model import qparams                                # §82.31.3: Parameter gridization, bit-by-bit consistent at both ends
        return qparams(mu.numpy(), (F.softplus(ls) + 1e-3).numpy())


@torch.no_grad()
def codec_variants(codec, r, dev, gains):
    """One encoding, per scheme: "quantize gain → recompute yq → decode"; return (x, A, mk, w, y, g, {scheme: dict})."""
    an = r["anatomy"]; x, _, A, mk, w = pack([r], dev)
    y, g = codec.encode(x, A, mk, an)
    res = {}
    for name, fn in gains.items():
        gh = fn(g, an)
        yq = torch.round(y * torch.exp(gh)) * mk[..., None]
        out = codec.decode(yq, gh, A, mk, an)
        res[name] = dict(gh=gh, yq=yq, out=out, D=float(wl1(out, x, w, mk)),
                         mae=float(((out - x) * w).abs()[mk].mean()), bits=float(codec.bits(yq, A, mk, an)),
                         yq_max=int(yq.abs().max()) if yq.numel() else 0)
    return x, A, mk, w, y, g, res


def grid_of(uid):
    d = np.load(BANK / f"{uid}.npz")
    return [int(v) for v in d["crop_shape"]], np.asarray(d["spacing"], np.float32)


# ------------------------------------------------------------------------------------------------
# bitstream
# ------------------------------------------------------------------------------------------------
P_FLOOR = 2.0 ** -24          # constriction leakage quantified as the minimum probability magnitude assigned to each symbol within a support; segment ideal codeword length truncated by it, matching true codeword length in protocol


def _norm_logp(k, mu, sd):
    from scipy.special import ndtr
    return np.log(np.maximum(ndtr((k + 0.5 - mu) / sd) - ndtr((k - 0.5 - mu) / sd), P_FLOOR))


def encode_tree(cfg, P64, an, par, junc, root_pos, root_frame, grid, gsym, yq, enc=None, skip_latent=False):
    """→ (words, ideal_bits_per_branch, links). gsym: branch-wise gain symbol (int, per-branch scheme) / per-tree (int) / None (per-anatomy).

    enc write latent code into this encoder and return words=None; skip_latent disables latent code writing (handled by subsequent entropy model, §82.35.2). Default behavior unchanged."""
    import constriction
    M = constriction.stream.model; own = enc is None
    enc = constriction.stream.queue.RangeEncoder() if own else enc
    nb = len(par); links = links_needed(par, junc); ib = defaultdict(float)
    U = lambda n: M.Uniform(int(n))

    def put(vals, n, part):
        vals = np.asarray(vals, np.int64).reshape(-1)
        if len(vals):
            if (vals < 0).any() or (vals >= n).any():
                raise ValueError(f"{part} exceeds Uniform({n})")
            enc.encode(vals.astype(np.int32), U(n)); ib[part] += len(vals) * math.log2(n)
    ai = P64.anats.index(an); shp, sp = grid
    put([ai], len(P64.anats), "header"); put([nb], 1 << 16, "header"); put([len(links)], 1 << 16, "header")
    put(shp, 1 << 16, "grid"); sb = np.asarray(sp, np.float32).view(np.uint32).astype(np.int64)
    put(np.stack([sb >> 16, sb & 0xFFFF], 1), 1 << 16, "grid")
    ps = pose_sym(root_pos, root_frame); put(ps[:3], 1 << POS_BITS, "pose"); put(ps[3:], ANG, "pose")
    # topology
    ar = np.bincount(par[par >= 0], minlength=nb); arp = ar[pop_order(par)]
    if (arp >= AR_N).any():
        raise ValueError(f"child count {int(arp.max())} outside support {AR_N}")
    pr = np.asarray(cfg["arity"][an], np.float64)
    enc.encode(arp.astype(np.int32), M.Categorical(pr, perfect=False)); ib["topo"] += float(-np.log2(pr[arp] / pr.sum()).sum())
    # additional edges
    put(np.asarray(links, np.int64).reshape(-1), 2 * nb, "links")
    # gain
    lv = depth_levels(par); kind = cfg["gain"]["kind"]
    if kind == "branch":
        m = cfg["gain"]["model"][an]; kmax = int(math.ceil(G_MAX / cfg["gain"]["delta"])) + 1
        k = np.asarray(gsym, np.int64)
        if np.abs(k).max() > kmax:
            raise ValueError("Gain symbol out of support")
        Lq = M.QuantizedLaplace(-kmax, kmax)
        for rows in lv:
            mu, sc = gain_means(m, k, par, rows)
            enc.encode(k[rows].astype(np.int32), Lq, mu, sc)
            ib["gain"] += float(-np.maximum(lap_logp(k[rows], mu, sc), math.log(P_FLOOR)).sum() / LN2)
    elif kind == "tree":
        put([int(gsym) + int(round(G_MAX / TREE_STEP))], 2 * int(round(G_MAX / TREE_STEP)) + 1, "gain")
    # latent code
    yq = np.asarray(yq, np.int64)
    if np.abs(yq).max() > YQ_S:
        raise ValueError(f"latent code symbols {int(np.abs(yq).max())} Beyond support ±{YQ_S}")
    if not skip_latent:
        A = addr_matrix(par); emb = P64.embed(A, an); Gq = M.QuantizedGaussian(-YQ_S, YQ_S)
        for rows in lv:
            p = par[rows]; ctx = np.where((p >= 0)[:, None], yq[np.maximum(p, 0)], 0)
            mu, sd = P64.params(ctx, emb[rows], p < 0)
            enc.encode(yq[rows].ravel().astype(np.int32), Gq, mu.ravel(), sd.ravel())
            ib["latent"] += float(-_norm_logp(yq[rows].ravel(), mu.ravel(), sd.ravel()).sum() / LN2)
    return (enc.get_compressed() if own else None), dict(ib), links


def decode_tree(cfg, P64, words, dec=None, skip_latent=False):
    """bitstream → all fields accessible to the decoder (no information read from the encoder). dec reads from it when given; latent code is not read (yq is None)."""
    import constriction
    M = constriction.stream.model; dec = constriction.stream.queue.RangeDecoder(words) if dec is None else dec
    U = lambda n: M.Uniform(int(n))
    get = lambda cnt, n: dec.decode(U(n), int(cnt)).astype(np.int64)
    an = P64.anats[int(get(1, len(P64.anats))[0])]; nb = int(get(1, 1 << 16)[0]); nl = int(get(1, 1 << 16)[0])
    shp = [int(v) for v in get(3, 1 << 16)]; hl = get(6, 1 << 16).reshape(3, 2)
    sp = ((hl[:, 0] << 16) | hl[:, 1]).astype(np.uint32).view(np.float32)
    ps = list(get(3, 1 << POS_BITS)) + list(get(2, ANG)); pos, Fr = pose_from(ps)
    pr = np.asarray(cfg["arity"][an], np.float64)
    arp = dec.decode(M.Categorical(pr, perfect=False), nb).astype(np.int64)
    par = topo_decode(arp, nb)
    lk = get(2 * nl, 2 * nb).reshape(-1, 2); junc = junc_decode(par, lk)
    lv = depth_levels(par); kind = cfg["gain"]["kind"]; k = None
    if kind == "branch":
        m = cfg["gain"]["model"][an]; kmax = int(math.ceil(G_MAX / cfg["gain"]["delta"])) + 1
        Lq = M.QuantizedLaplace(-kmax, kmax); k = np.zeros(nb, np.int64)
        for rows in lv:
            mu, sc = gain_means(m, k, par, rows); k[rows] = dec.decode(Lq, mu, sc)
    elif kind == "tree":
        k = int(get(1, 2 * int(round(G_MAX / TREE_STEP)) + 1)[0]) - int(round(G_MAX / TREE_STEP))
    A = addr_matrix(par); yq = None
    if not skip_latent:
        emb = P64.embed(A, an); Gq = M.QuantizedGaussian(-YQ_S, YQ_S); yq = np.zeros((nb, P64.P), np.int64)
        for rows in lv:
            p = par[rows]; ctx = np.where((p >= 0)[:, None], yq[np.maximum(p, 0)], 0)
            mu, sd = P64.params(ctx, emb[rows], p < 0)
            yq[rows] = dec.decode(Gq, mu.ravel(), sd.ravel()).reshape(len(rows), P64.P)
    return dict(anatomy=an, nb=nb, grid=(shp, sp), root_pos=pos, root_frame=Fr, pose_sym=ps, parent_idx=par,
                links=lk, junc=junc, gsym=k, yq=yq, A=A)


def gain_value(cfg, an, gsym, nb):
    kind = cfg["gain"]["kind"]
    if kind == "branch":
        return cfg["gain"]["delta"] * np.asarray(gsym, np.float64)
    if kind == "tree":
        return np.full(nb, TREE_STEP * float(gsym))
    return np.full(nb, float(cfg["anat_g"][an]))


def gain_symbols(cfg, an, gh):
    """Encoding end: quantized ĝ (torch, (1, nb, 1)) → gain symbol."""
    v = gh[0, :, 0].double().cpu().numpy(); kind = cfg["gain"]["kind"]
    if kind == "branch":
        return np.round(v / cfg["gain"]["delta"]).astype(np.int64)
    if kind == "tree":
        return int(round(float(v[0]) / TREE_STEP))
    return None


def gain_fn(cfg):
    kind = cfg["gain"]["kind"]
    if kind == "branch":
        d = cfg["gain"]["delta"]; return lambda g, an: d * torch.round(g / d)
    if kind == "tree":
        return lambda g, an: torch.full_like(g, TREE_STEP * round(float(g.mean()) / TREE_STEP))
    return lambda g, an: torch.full_like(g, float(cfg["anat_g"][an]))


@torch.no_grad()
def honest_geometry(codec, stats, cfg, P64, r, dev):
    """Encoder: quantization gain → bitstream → decode → full-field validation → decoder geometry.
    Return (rr: dict used by decode_graph_meta, entirely derived from decoding result; info: byte alignment check). r must be prepared."""
    an = r["anatomy"]; nb = int(r["n_branch"])
    x, A, mk, w, y, g, res = codec_variants(codec, r, dev, {"cont": lambda g, an: g, "q": gain_fn(cfg)})
    q = res["q"]; gs = gain_symbols(cfg, an, q["gh"]); yq = q["yq"][0].round().long().cpu().numpy()
    par = np.asarray(r["parent_idx"], np.int64); junc = junc_of(r); grid = grid_of(r["uid"])
    words, ib, links = encode_tree(cfg, P64, an, par, junc, r["root_pos"], r["root_frame"], grid, gs, yq)
    D = decode_tree(cfg, P64, words)
    ok = dict(topo=bool(np.array_equal(D["parent_idx"], par)), A=bool(np.array_equal(D["A"], A[0].cpu().numpy())),
              junc=same_groups(D["junc"], junc), links=bool(np.array_equal(D["links"], np.asarray(links).reshape(-1, 2))),
              pose=D["pose_sym"] == pose_sym(r["root_pos"], r["root_frame"]),
              grid=D["grid"][0] == grid[0] and bool(np.array_equal(D["grid"][1], grid[1])),
              gain=bool(np.array_equal(np.asarray(D["gsym"]), np.asarray(gs))) if gs is not None else True,
              latent=bool(np.array_equal(D["yq"], yq)), anatomy=D["anatomy"] == an)
    gd = torch.as_tensor(gain_value(cfg, D["anatomy"], D["gsym"], D["nb"]), dtype=torch.float32, device=dev).view(1, -1, 1)
    yd = torch.as_tensor(D["yq"], dtype=torch.float32, device=dev)[None]
    Ad = torch.as_tensor(D["A"], device=dev)[None]; mkd = torch.ones(1, D["nb"], dtype=torch.bool, device=dev)
    out = codec.decode(yd, gd, Ad, mkd, D["anatomy"])
    s = stats[D["anatomy"]]; cd = 3 * (r["deg"] + 1)
    v = out[0].cpu().numpy().astype(np.float64) * s["sd"] + s["mu"]
    rr = dict(curve=v[:, :cd], rprof=v[:, cd:], deg=r["deg"], rdeg=r["rdeg"], basis=r["basis"], root_pos=D["root_pos"],
              root_frame=D["root_frame"], parent_idx=D["parent_idx"], junc=D["junc"], n_branch=D["nb"])
    ideal = sum(ib.values()) / 8.0
    info = dict(bytes=int(words.nbytes), ideal=ideal, parts={k2: v2 / 8.0 for k2, v2 in ib.items()}, ok=all(ok.values()),
                ok_detail=ok, n_links=len(links), n_links_stored=int(np.asarray(r["extra"]).reshape(-1, 4).shape[0]),
                old_estimate=res["cont"]["bits"] / 8.0 + float(r["extra_bits"]) / 8.0,
                D_cont=res["cont"]["D"], D_q=q["D"], mae_cont=res["cont"]["mae"], mae_q=q["mae"],
                bits_cont=res["cont"]["bits"], bits_q=q["bits"], nb=nb)
    info["_sym"] = dict(yq=D["yq"].astype(np.int16), k=np.asarray(D["gsym"] if D["gsym"] is not None else [], np.int16),
                        par=D["parent_idx"].astype(np.int32))           # Geometry integer decoded by decoder (for shape code context model, §82.31)
    return rr, info


def load_cfg(path, codec):
    cfg = json.loads(Path(path).read_text())
    assert cfg["anats"] == list(codec.anats), "Anatomy order in configuration does not match the codec"
    return cfg


# ------------------------------------------------------------------------------------------------
# Subcommands
# ------------------------------------------------------------------------------------------------
def _codec(a):
    from evaluate import load_codec
    from mixed_codec import prepare
    dev = torch.device(a.device); torch.backends.cuda.matmul.allow_tf32 = True      # Set same as encode_shape.main
    codec, stats = load_codec(a.codec, dev)
    lam = float(torch.load(a.codec, map_location="cpu", weights_only=False)["meta"]["args"]["rate_lambda"])
    return codec, stats, prepare, dev, lam


def _ids(split, shards, shard):
    ids = [u for _, u in uids(split)]
    return [u for i, u in enumerate(ids) if i % shards == shard]


def cmd_anatg(a):
    """"Constant for each anatomy in a "gain" scheme: median per-branch gain of the training set (only coded, not decoded)."""
    codec, stats, prepare, dev, lam = _codec(a)
    acc = defaultdict(list)
    for u in _ids("Train", 1, 0):
        r = load_rep(u, codec.rep_version); prepare([r], stats)
        with torch.no_grad():
            x, _, A, mk, w = pack([r], dev); _, g = codec.encode(x, A, mk, r["anatomy"])
        acc[r["anatomy"]].append(g[0, :, 0].cpu().numpy())
    anat_g = {an: float(np.median(np.concatenate(v))) for an, v in acc.items()}
    a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(anat_g, indent=1))
    print("Median gain in stepwise anatomy (Train)", anat_g, flush=True)


def cmd_stats(a):
    codec, stats, prepare, dev, lam = _codec(a)
    anat_g = json.loads(Path(a.anat_g).read_text()) if a.anat_g else None
    extra = tuple(1.0 / int(x) for x in a.extra_deltas.split(",") if x) if a.extra_deltas else ()
    gains = gains_for(anat_g, DELTAS + extra); rows = []; t0 = time.monotonic()      # §82.35.3: Coarse tier can amplify gain mesh
    for i, u in enumerate(_ids(a.split, a.shards, a.shard)):
        r = load_rep(u, codec.rep_version); prepare([r], stats)
        x, A, mk, w, y, g, res = codec_variants(codec, r, dev, gains)
        rows.append(dict(uid=u, ds=u.split("__")[0], anatomy=r["anatomy"], nb=int(r["n_branch"]),
                         par=np.asarray(r["parent_idx"], np.int32), g=g[0, :, 0].cpu().numpy().astype(np.float32),
                         junc=junc_of(r), extra_bits=float(r["extra_bits"]),
                         v={k: dict(D=v["D"], mae=v["mae"], bits=v["bits"], yq_max=v["yq_max"]) for k, v in res.items()}))
        if i % 200 == 0:
            print(f"  {i} cases {time.monotonic() - t0:.0f}s", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(rows=rows, lam=lam, anat_g=anat_g, codec=str(a.codec)), open(a.out, "wb"))
    print(f"{a.split} {len(rows)} cases → {a.out} ({time.monotonic() - t0:.0f}s)")


def _load_stats(paths):
    rows, lam, anat_g, ck = [], None, None, None
    for p in paths:
        d = pickle.load(open(p, "rb")); rows += d["rows"]; lam, anat_g, ck = d["lam"], d["anat_g"], d["codec"]
    return rows, lam, anat_g, ck


def gain_bits_rows(rows, name, models):
    """Gain per tree in ideal bits (according to this scheme's entropy model)."""
    out = []
    for r in rows:
        if name == "anat":
            out.append(0.0); continue
        if name == "tree":
            out.append(math.log2(2 * round(G_MAX / TREE_STEP) + 1)); continue
        d = delta_of(name); k = np.round(r["g"].astype(np.float64) / d).astype(np.int64); par = r["par"].astype(np.int64)
        m = models[name][r["anatomy"]]; mu, sc = gain_means(m, k, par, np.arange(len(k)))
        out.append(float(-lap_logp(k, mu, sc).sum() / LN2))
    return np.asarray(out)


def fit_gain_models(rows):
    """each branch-wise scheme (name b<1/Δ>) calculated in stats is fitted with a corresponding branch-anatomy gain entropy model."""
    models = {}
    for name in [n for n in rows[0]["v"] if n.startswith("b")]:
        d = delta_of(name); per = defaultdict(lambda: ([], [], []))
        for r in rows:
            k = np.round(r["g"].astype(np.float64) / d).astype(np.int64); par = r["par"].astype(np.int64)
            ks, kps, rts = per[r["anatomy"]]
            ks += list(k); kps += list(np.where(par >= 0, k[np.maximum(par, 0)], 0)); rts += list(par < 0)
        models[name] = {an: fit_gain_model(*v) for an, v in per.items()}
    return models


def J_of(vals_by_ds, how="mean"):
    f = np.mean if how == "mean" else np.median
    return float(np.mean([f(v) for v in vals_by_ds.values()]))


def variant_table(rows, lam, models, title):
    names = [n for n in rows[0]["v"]]; tab = {}
    for n in names:
        gb = gain_bits_rows(rows, n, models) if n != "cont" else np.zeros(len(rows))
        L, Dm, M, by_b, byl = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
        for r, b in zip(rows, gb):
            v = r["v"][n]; ds = r["ds"]
            L[ds].append(v["D"] + lam * (v["bits"] + b) / r["nb"]); Dm[ds].append(v["D"]); M[ds].append(v["mae"])
            by_b[ds].append((v["bits"] + b) / 8.0); byl[ds].append(b / r["nb"])
        tab[n] = dict(L=J_of(L), D=J_of(Dm), mae=J_of(M), bytes=J_of(by_b, "median"), gbits=J_of(byl),
                      yq_max=max(r["v"][n]["yq_max"] for r in rows))
    print(f"{title} {len(rows)} Example, λ = {lam}; Dataset equally weighted: RD cost L = D + λ·(latent code + gain) bits/branch")
    print(f"{'scheme':6s} {'L':>9s} {'D':>9s} {'MAE':>8s} {'gain bit/branch':>12s} {'latent code + gain B/tree':>14s} {'|yq|max':>8s}")
    for n in names:
        t = tab[n]
        print(f"{n:6s} {t['L']:9.5f} {t['D']:9.5f} {t['mae']:8.4f} {t['gbits']:12.2f} {t['bytes']:14.0f} {t['yq_max']:8d}")
    return tab


def cmd_table(a):
    """Gain schemes table for each Val protocol (entropy model uses Train fit from configuration; only report, no selection)."""
    rows, lam, anat_g, ck = _load_stats(a.stats); cfg = json.loads(Path(a.config).read_text())
    tab = variant_table(rows, lam, cfg["gain_models_all"], a.title)
    if a.json:
        Path(a.json).write_text(json.dumps(tab, indent=1))


def cmd_select(a):
    rows, lam, anat_g, ck = _load_stats(a.stats)
    models = fit_gain_models(rows); names = [n for n in rows[0]["v"]]
    tab = variant_table(rows, lam, models, "Train")
    cand = [n for n in names if n != "cont"]; best = min(cand, key=lambda n: tab[n]["L"])
    kind = "branch" if best.startswith("b") else best
    # Branch number distribution
    cnt = defaultdict(lambda: np.zeros(AR_N))
    for r in rows:
        par = r["par"].astype(np.int64); ar = np.bincount(par[par >= 0], minlength=len(par))
        cnt[r["anatomy"]] += np.bincount(np.minimum(ar, AR_N - 1), minlength=AR_N)[:AR_N]
        assert ar.max() < AR_N, "Number of child branches in Train exceeds support"
    arity = {an: list((c + 0.5) / (c + 0.5).sum()) for an, c in cnt.items()}
    cfg = dict(section="EXPERIMENT_LOG §82.30", codec=ck, stats=[str(p) for p in a.stats], lam=lam, n_train=len(rows),
               anats=sorted(arity), arity=arity, anat_g=anat_g, table=tab,
               gain=dict(kind=kind, name=best, delta=delta_of(best), model=models.get(best)),
               gain_models_all=models)
    a.out.write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    print(f"Select gain scheme {best} ({kind})→ {a.out}")
    if kind == "branch":
        for an, m in sorted(models[best].items()):
            print(f"  {an:10s} root c={m['c_r']:.1f} b={m['b_r']:.2f}; non-root α={m['alpha']:.2f} c={m['c']:.1f} b={m['b']:.2f} ({m['n']} branches)")


def cmd_code(a):
    codec, stats, prepare, dev, lam = _codec(a)
    cfg = load_cfg(a.config, codec); P64 = Prior64(codec)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["uid"] for l in open(a.out)} if a.out.exists() else set()
    t0 = time.monotonic(); n = 0
    with open(a.out, "a") as fh:
        for u in _ids(a.split, a.shards, a.shard):
            if u in done:
                continue
            try:
                r = load_rep(u, codec.rep_version); prepare([r], stats)
                rr, info = honest_geometry(codec, stats, cfg, P64, r, dev)
                row = dict(uid=u, ds=u.split("__")[0], anatomy=r["anatomy"]) | {k: v for k, v in info.items() if k != "_sym"}
            except Exception as e:
                row = dict(uid=u, error=repr(e)[:300])
            fh.write(json.dumps(row) + "\n"); fh.flush(); n += 1
    print(f"{a.split} index {a.shard}/{a.shards} shard {n} Example ({time.monotonic() - t0:.0f}s)→ {a.out}")


def cmd_summary(a):
    rows = {}
    for p in a.runs:
        for l in open(p):
            r = json.loads(l); rows[r["uid"]] = r
    err = [u for u, r in rows.items() if "error" in r]; ok = [r for r in rows.values() if "error" not in r]
    bad = [r["uid"] for r in ok if not r["ok"]]
    by = defaultdict(list)
    for r in ok:
        by[r["ds"]].append(r)
    med = lambda f: float(np.mean([np.median([f(x) for x in v]) for v in by.values()]))
    J = dict(bytes=med(lambda x: x["bytes"]), ideal=med(lambda x: x["ideal"]), old=med(lambda x: x["old_estimate"]),
             **{f"part_{k}": med(lambda x, k=k: x["parts"].get(k, 0.0)) for k in ("header", "grid", "pose", "topo", "links", "gain", "latent")},
             mae_cont=float(np.mean([np.mean([x["mae_cont"] for x in v]) for v in by.values()])),
             mae_q=float(np.mean([np.mean([x["mae_q"] for x in v]) for v in by.values()])),
             links=med(lambda x: x["n_links"]), links_stored=med(lambda x: x["n_links_stored"]))
    print(f"{len(rows)} Example ({len(by)} Error in dataset) {len(err)}, Decoding verification failed {len(bad)}")
    print(f"geometry bitstream {J['bytes']:.0f} B-tree (ideal {J['ideal']:.0f}; Old protocol estimate {J['old']:.0f})")
    print("  Item ideal code length B/tree: " + "  ".join(f"{k[5:]} {J[k]:.1f}" for k in J if k.startswith("part_")))
    print(f"  Geometry MAE (tube radius) continuous gain {J['mae_cont']:.4f} → Quantized gain {J['mae_q']:.4f}; additional edges {J['links']:.1f}(available {J['links_stored']:.1f})per tree")
    for ds in sorted(by):
        v = by[ds]
        print(f"  {ds:16s} n={len(v):3d} real {np.median([x['bytes'] for x in v]):7.0f}  previous estimate {np.median([x['old_estimate'] for x in v]):7.0f}"
              f"  topology {np.median([x['parts'].get('topo', 0) for x in v]):5.0f}  gain {np.median([x['parts'].get('gain', 0) for x in v]):5.0f}"
              f"  latent code {np.median([x['parts'].get('latent', 0) for x in v]):6.0f}  additional edges {np.median([x['parts'].get('links', 0) for x in v]):5.0f}")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(J=J, n=len(rows), errors=err, decode_fail=bad), indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("anatg", "stats", "code"):
        s = sub.add_parser(name)
        s.add_argument("--codec", type=Path, default=ROOT / "outputs/mixed/codec_os2s2/codec_l1e-3/ckpt_300000.pt")
        s.add_argument("--split", default="Val", choices=["Train", "Val"])
        s.add_argument("--shards", type=int, default=1); s.add_argument("--shard", type=int, default=0)
        s.add_argument("--device", default="cuda:4"); s.add_argument("--out", type=Path, required=True)
        s.add_argument("--threads", type=int, default=4)
        if name == "stats":
            s.add_argument("--anat-g", default=None, help="Median gain per anatomy in JSON (anatg subcommand on Train to compute); not run if not provided for ’per anatomy’ scheme")
            s.add_argument("--extra-deltas", default="", help="Additional inverse branch gain step sizes, e.g., 128, 256 (default: none, §82.35.3)")
        elif name == "code":
            s.add_argument("--config", type=Path, required=True)
    s = sub.add_parser("select"); s.add_argument("--stats", type=Path, nargs="+", required=True); s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("summary"); s.add_argument("runs", type=Path, nargs="+"); s.add_argument("--json", type=Path, default=None)
    s = sub.add_parser("table"); s.add_argument("--stats", type=Path, nargs="+", required=True)
    s.add_argument("--config", type=Path, required=True); s.add_argument("--title", default="Val"); s.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    if a.cmd in ("anatg", "stats", "code"):
        torch.set_num_threads(a.threads)
    dict(anatg=cmd_anatg, stats=cmd_stats, select=cmd_select, table=cmd_table, code=cmd_code, summary=cmd_summary)[a.cmd](a)


if __name__ == "__main__":
    main()
