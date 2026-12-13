#!/usr/bin/env python3
"""G5 framework D (diffusion): design draft experiments/repr/g5_DESIGN.md v1 §1.2 / §1.4–§1.6 / §2; protocol EXPERIMENT_LOG §82.42.70 (FREEZE_G5_PROTOCOL.json).

Add conditions and training items on G4 (g4_diff.py, EXPERIMENT_LOG §82.42.66); noise table, v target, denoising network trunk, variational lower bound protocol, EMA, batch, continuation, checkpoint selection all inherit from G4
(directly import g4_diff / g13_diff, without copying). Fully zero-initialize the last layer of all new inputs: identical bit-wise to G4's function when all switches are off (--self-check assertion).

Switch (independent from each other):
  --pose-cond     pose conditions: 9 elements of Fr + axis swap flag (_frame0 in |t·z| > 0.9 when changing reference axis) + root position o (dataset normalized, Train = G1 training set mean / std)
                  = 13 dim → conditional network (c_net) → ① one block adaLN (apply (1 + scale)·h + shift to outputs of two LayerNorm; low-rank: silu(c) → shared 64-d bottleneck → per block Linear(64, 4d), latter zero-initialized); ② global token at position 0 (super-root)
                  (Projection zero initialization). Training uses this case's own pose (outputs/gen5/pose/Train.npz, bit-by-bit identical to g4_common.quant_pose).
  --struct-feats structural features unrelated to segmentation (9 new features in g5_torch.struct_feats: leaf count, Strahler, fork depth/height, chain index/chain length, sibling rank by leaf count),
                  Log leaf ratio, parent fork child count; count via log1p, normalized by Train → linear layer (zero-initialized) added to structure embedding.
  --self-cond two self-conditioning passes: during training, with 0.5 probability run once without gradient computation to obtain ŵ0 → g5_torch.R12Decoder decodes in patient frame (P @ Fr, origin = root coordinate system origin)
                  → feature [x̂0 (D-dimensional, clipped), asinh(P0..P3 / 50 mm) (12-dimensional), congestion log1p(min(ratio, 32)) (1-dimensional), with self-conditioning flag 1] → MLP (last layer zero-initialized)
                  Added to content embedding (also passed through parent content channel to children). With 0.5 probability, features are all zero. Sampling uses previous ŷ₀; variational lower bound uses "two instances at the same t".
  --lambda-abs λ linearization (Gauss–Newton) geometry loss (design draft §1.6), v unit:
                    L_abs = Σ_tree w(t) · [Σ_b ω_b ‖(J(x0)·(v̂ − v))_b‖² / N_tree] / B,
                  J = R12Decoder's Jacobian at clean code x0 via torch.func.jvp; containing only geometric dimensions z, log s_b), (x̂0 − x0)/σ_t = −(v̂ − v);
                  ω_b = w_b^0.5 / mean_tree(w_b^0.5), w_b = s_b² · (1 + children_count);
                  "Scale² N_tree = E_r[Σ_b ω_b ‖(J r)_b‖²] / n_geo (r ~ N(0, I) only on effective geometry elements, 2-probe Hutchinson estimate, not differentiated; n_geo = number of effective geometry elements)
                  Thus, when v̂ − v elements are independent and homoscedastic with variance σ², the expected value of L_abs = σ², sharing the same magnitude as v's loss; λ = 1 implies both terms are of the same order.
                  (§82.42.72: Previously in small batches, S was set as the geometric mean of s_b within the tree, with L_abs being 300–600 times the v-loss and gradients 100–1000 times larger; this has been changed.)
                  Count only on trees where SNR_t ≥ 1, w(t) = min(SNR, 5) / (SNR + 1) (v-target's min-SNR-5 weight); λ linearly warm-up for the first 2,000 steps;
                  Record the gradient norms of two terms separately (once every --log-every step: first backpropagate v loss, then backpropagate λ·L_abs; the difference yields the latter's gradient).
  --global-arm    A0: no global vector.
                  A1: explicit g_e = [g_topo(log N, main branch leaf proportion, root Strahler, max branching depth; by T algorithm), g_geo(root control point bounding box three sides log(ext + 1 mm)),
                      Main axis (PCA first principal axis, symbol aligned with root chord)], standardized by Train, fed into conditional network; training uses true case g_geo; sampling by
                      small diffusion prior p(g_geo | g_topo, a, d) provided.
                  A2: learn g: light encoder (topology encoder output + clean code Fourier features → 2 layers d=192 → attention pooling, ≤ 2M parameters) → q(g) | x), d_g ≤ 16;
                      KL to N(0, I) with rate capping: L_g = [Σ_tree KL + γ Σ_tree relu(KL − C)] / num_effective_elements; g-dropout 0.1 (g set to 0, existence flag 0);
                      Prior is g5_gprior.py, a small diffusion model trained on posterior samples (≤ 0.2 M). Upper bound = E_q[−log p(x) | g)] + KL(q ‖ N(0, I)).
  --geo-drop p    clean geometry condition dropout: drop out geometry dimensions (z, log s_b) with probability p, use clean values (no noise), add "geometry known" flag (conditional network + per token)
                  embedding, zero initialization), this tree only computes loss on u → p(u | Geometry) is the model's exact conditional distribution (sampled with knobs["geo_exact"], replacing G4 condG's substitution method).
The rest (--n-content 12, d=384, AdamW 3e-4 cosine, warmup 500, --max-tokens 24000, EMA 0.9999, ds-drop 0.1, holdout upper bound every 2000 steps) is the same as G4;
Add early stopping: holdout (sel_ref) stop after consecutive --patience evaluations without improvement (max --max-steps 40,000).
holdout upper bound (early stopping) Δ default = G4 training and selected checkpoint actual 0.01 × Train original value standard deviation (--delta-json empty). Note (§82.42.72 discovered): g4_diff --bits takes codec from checkpoint,
  Ignore --delta-json, so G4's "select by final Δ" (best_newdelta.json) effectively uses this default Δ; to report bits using final Δ (delta_R12s_B3.json), use this script bits --bits-delta-json
  or Generator.bits(delta=...) (replaces codec's grid width; affects only L_0).

Subcommands:
  train Training (see main's parameters). End / save last.pt after each evaluation (resume training: original and EMA weights, optimizer, steps/epochs/batch index, best/hist/bad, random number state).
  bits holdout set upper bound per tree (same as g4_diff --bits).
  check small batch verification: decoding (R12Decoder + current pose vs g4_common.build_rr path), JVP backpropagation, full off state bit-by-bit identical to G4 Denoiser.
  sample-check: use a checkpoint to traverse load_generator → sample (η ∈ {0, 1}, with known root token) → decode, against bits().
Generator interface (for g5_sample.py): load_generator(ckpt, dev, prior=None) → Generator, .sample(batch, seed, knobs) and .bits(batch), see Generator documentation.
Interpreter nnunet_v4. Read only Train (G1 training set training, sel_ref holdout); do not read Val / Test.
"""
import argparse, contextlib, copy, json, math, os, random, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g4_diff as DG                                                                 # noqa: E402 (imported with --gpu device binding; disable Transformer fast path)
import torch                                                                         # noqa: E402
import torch.nn as nn                                                                # noqa: E402
import torch.nn.functional as F                                                      # noqa: E402
import g4_common as G4                                                               # noqa: E402
import g5_torch as GT                                                                # noqa: E402
C1, C2, GM, DF = DG.C1, DG.C2, DG.GM, DG.DF
GPU = DG.GPU
ROOT = C1.ROOT
ZD = G4.ZD
TD, NFQ, LN2 = DG.TD, DG.NFQ, DG.LN2
amp, fp32, to_dev = DG.amp, DG.fp32, DG.to_dev

POSE_NPZ = ROOT / "outputs/gen5/pose/Train.npz"
DELTA_G4 = ROOT / "outputs/gen4/delta_R12s_B3.json"
BANK_DEF = ROOT / "outputs/gen4/bank_R12s_B3"
N_POSE, N_SF, N_GT, N_GG = 13, 9, 4, 6
SF_KEYS = ("leaves", "strahler", "bif_depth", "bif_height", "chain_idx", "chain_len", "sib_rank_leaf", "log_leaf_share", "n_sib_anat")
SC_SCALE = 50.0                                                                      # Conditional coordinate feature: asinh(P / 50 mm)
MINSNR_G = 5.0
D_ADA = 64                                                                           # adaLN bottleneck dimensions (per block Linear(64, 4d); full-rank Linear(d, 4d) increases parameter count by +26%)
N_PARAMS_G4 = 27_864_208                                                             # Parameter count of G4 diff_R12s_B3 (config.json); Protocol P2: capacity difference ≤ 20%
TAG_X, TAG_K, TAG_E, TAG_G = 0x6734, 0x6735, 0x6737, 0x6738                          # x_T, noise substitution (same as g4_sample), η noise, g prior


# ------------------------------------------------------------------------------------------------
# 1. The additional value per tree (pose, structural features, explicit global vector)
# ------------------------------------------------------------------------------------------------
def load_pose_bank():
    d = np.load(POSE_NPZ, allow_pickle=False)
    return {str(u): i for i, u in enumerate(d["uid"])}, {k: d[k] for k in d.files}


def sf_raw(nchild, gpar):
    """Topological generation order → (n + 1, 9) original structural features (count with log1p), subtree size (n + 1,), remaining struct_feats amount."""
    f = GT.struct_feats(nchild, gpar)
    X = np.stack([np.log1p(f[k]) if k != "log_leaf_share" else f[k] for k in SF_KEYS], -1).astype(np.float64)
    X[0] = 0.0
    return X, f


def g_topo_of(nchild, gpar, f):
    """g_topo = [log N, proportion_of_primary_branches, root_Strahler, max_branch_depth]. Primary branch: multi-root tree = split between roots; single-root = first node along single chain with ≥ 2 children
    (Pure chain = 1). Leaf ratio = max children tree leaf count ÷ node leaf count."""
    nchild = np.asarray(nchild, np.int64); gpar = np.asarray(gpar, np.int64); n = len(nchild) - 1; L = f["leaves"]
    kids_of = lambda v: np.flatnonzero((gpar == v) & (np.arange(n + 1) > 0))
    if nchild[0] >= 2:
        k = kids_of(0); share = L[k].max() / max(L[k].sum(), 1)
    else:
        v = 1
        while nchild[v] == 1:
            v = int(kids_of(v)[0])
        k = kids_of(v); share = 1.0 if len(k) == 0 else L[k].max() / max(L[v], 1)
    roots = kids_of(0)
    return np.array([math.log(n), share, f["strahler"][roots].max(), f["bif_depth"][1:].max()], np.float64)


def augment(t, Fr, o, sw=None):
    """In-place addition to tree dict (G4.prep_tree / topo_tree format): Fr, o, sw, sf (original structural features), size, g_topo."""
    t["Fr"] = np.asarray(Fr, np.float64); t["o"] = np.asarray(o, np.float64)
    t["sw"] = bool(abs(t["Fr"][0, 2]) > 0.9) if sw is None else bool(sw)
    X, f = sf_raw(t["nchild"], t["gpar"]); t["sf"] = X.astype(np.float32); t["size"] = f["size"].astype(np.int64)
    t["g_topo"] = g_topo_of(t["nchild"], t["gpar"], f)
    return t


def make_dec(codec, clip, dev):
    return GT.R12Decoder(codec.mean, codec.std, codec.tail, codec.k, clip).to(dev)


@torch.no_grad()
def g_geo_batch(dec, b, x0):
    """Clean code (standardized) → (B, 6) g_geo original: root system control point outer boundary three sides log(ext + 1), PCA principal axis (symbol: root chord direction component ≥ 0)."""
    g = dec(x0.double(), b, mode="jump"); Pl = g["Pl"]; br = g["br"]; out = np.zeros((Pl.shape[0], N_GG))
    for i in range(Pl.shape[0]):
        X = Pl[i][br[i]].reshape(-1, 3).cpu().numpy()
        ext = X.max(0) - X.min(0); C = np.cov((X - X.mean(0)).T); w, V = np.linalg.eigh(C); a = V[:, -1]
        j = int(np.argmax(np.abs(a) > 1e-6)); a = a * (1.0 if a[0] > 0 or (abs(a[0]) <= 1e-6 and a[j] >= 0) else -1.0)
        out[i] = np.r_[np.log(ext + 1.0), a]
    return out


def attach_g_geo(trees, codec, clip, dev, tokens=48_000):
    dec = make_dec(codec, clip, dev); bs = C1.make_batches(np.array([t["n"] for t in trees]), tokens)
    for bt in bs:
        ts = [trees[i] for i in bt]; b = to_dev(G4.collate(ts, codec), dev)
        x64 = torch.zeros(b["x0"].shape, dtype=torch.float64, device=dev)
        for x, t in enumerate(ts):                                                    # But float32, same as g5_torch check
            m = G4.elem_mask(t["n"], t["droot"], codec.D); x64[x, :t["n"] + 1] = torch.as_tensor(codec.fwd(t["tok"].astype(np.float64)) * m, device=dev)
        gg = g_geo_batch(dec, b, x64)
        for x, t in enumerate(ts):
            t["g_geo"] = gg[x]


def norm_stats(trees, pose_rows, P):
    """Standardized quantities on training (G1 training set): structural features, g_e, root position by dataset."""
    S = np.concatenate([t["sf"][1:] for t in trees]); sfm, sfs = S.mean(0), S.std(0) + 1e-6
    G = np.stack([np.r_[t["g_topo"], t.get("g_geo", np.zeros(N_GG))] for t in trees]); gem, ges = G.mean(0), G.std(0) + 1e-6
    ost = {}
    for ds in sorted({t["ds"] for t in trees}):
        O = np.stack([P["o"][pose_rows[t["uid"]]] for t in trees if t["ds"] == ds]); ost[ds] = [O.mean(0).tolist(), (O.std(0) + 1.0).tolist()]
    O = np.stack([P["o"][pose_rows[t["uid"]]] for t in trees]); ost["_all"] = [O.mean(0).tolist(), (O.std(0) + 1.0).tolist()]
    return dict(sf_mean=sfm.tolist(), sf_std=sfs.tolist(), ge_mean=gem.tolist(), ge_std=ges.tolist(), o_stats=ost)


def collate_g5(trees, codec, ns, ds_drop=None, quant=False):
    """G4.collate + pose (B, 13), Fr (B, 3, 3), sf (B, T, 9) (standardized), size (B, T), ge (B, 10) (standardized; geometry part is 0 if g_geo is missing, ge_ok = False)."""
    out = G4.collate(trees, codec, ds_drop, quant); B, T = out["nchild"].shape
    sfm, sfs = np.asarray(ns["sf_mean"]), np.asarray(ns["sf_std"]); gem, ges = np.asarray(ns["ge_mean"]), np.asarray(ns["ge_std"])
    pose = np.zeros((B, N_POSE), np.float32); Fr = np.zeros((B, 3, 3), np.float64); sf = np.zeros((B, T, N_SF), np.float32); size = np.zeros((B, T), np.int64)
    ge = np.zeros((B, N_GT + N_GG), np.float32); ge_ok = np.zeros(B, bool)
    for x, t in enumerate(trees):
        n = t["n"] + 1; om, osd = ns["o_stats"].get(t["ds"], ns["o_stats"]["_all"])
        pose[x] = np.r_[t["Fr"].ravel(), float(t["sw"]), (t["o"] - np.asarray(om)) / np.asarray(osd)]; Fr[x] = t["Fr"]
        sf[x, 1:n] = (t["sf"][1:] - sfm) / sfs; size[x, :n] = t["size"]
        gg = t.get("g_geo"); ge_ok[x] = gg is not None
        ge[x] = (np.r_[t["g_topo"], gg if gg is not None else gem[N_GT:]] - gem) / ges
    out.update(pose=pose, Fr=Fr, sf=sf, size=size, ge=ge, ge_ok=ge_ok)
    return out


# ------------------------------------------------------------------------------------------------
# 2. Denoising Network
# ------------------------------------------------------------------------------------------------
class GEnc(nn.Module):
    """A2's light encoder: topology encoder output (_se_x) + Fourier features of clean code → 2-layer self-attention → learned queries for attention pooling → (μ, log σ²)."""

    def __init__(self, d, D, nfq, d_e=192, d_g=16, layers=2, heads=4, drop=0.1):
        super().__init__()
        self.nfq = nfq; self.in_s = nn.Linear(d, d_e); self.in_x = nn.Linear(D * (1 + 2 * nfq), d_e)
        self.blocks = nn.ModuleList([GM.Block(d_e, heads, drop) for _ in range(layers)]); self.q = nn.Parameter(torch.randn(1, 1, d_e) * 0.02)
        self.pool = GM.Attn(d_e, heads); self.norm = nn.LayerNorm(d_e); self.head = nn.Linear(d_e, 2 * d_g)
        with torch.no_grad():
            self.head.weight.zero_(); self.head.bias.zero_()

    def forward(self, se_x, x0, em, valid, pos):
        emf = em.float(); br = (valid & (pos > 0))
        with fp32(x0.device):
            f = (GM.fourier(x0.float() * emf, self.nfq) * emf[..., None]).flatten(-2)
        h = (self.in_s(se_x.float()) + self.in_x(f)) * br[..., None]
        mask = br[:, None, None, :]
        for blk in self.blocks:
            h = blk(h, mask=mask)
        p = self.pool(self.q.expand(h.shape[0], 1, -1), h, mask)[:, 0]
        with fp32(x0.device):
            mu, lv = self.head(self.norm(p.float())).chunk(2, -1)
        return mu, lv.clamp(-10.0, 4.0)


class DenoiserD(DG.Denoiser):
    """G4 Denoiser + G5 Block D's conditional (see module description). gcfg: pose_cond, struct_feats, self_cond, arm, d_g, geo_drop."""

    def __init__(self, cfg, D, clip, gcfg, te_d=256, te_layers=4, te_heads=4, nfq=NFQ, t_sin=64):
        super().__init__(cfg, D, clip, te_d=te_d, te_layers=te_layers, te_heads=te_heads, nfq=nfq, t_sin=t_sin)
        g = self.gcfg = dict(gcfg); d = cfg.d
        nc = (N_POSE if g["pose_cond"] else 0) + ((N_GT + N_GG) if g["arm"] == "A1" else 0) + ((g["d_g"] + 1) if g["arm"] == "A2" else 0) \
            + (1 if g["geo_drop"] > 0 else 0)
        self.nc = nc; self.c_net = self.c_tok = self.ada = self.sf_in = self.sc_in = self.geo_tok = self.genc = None
        if nc:
            self.c_net = nn.Sequential(nn.Linear(nc, d), nn.GELU(), nn.Linear(d, d))
            self.c_tok = nn.Linear(d, d); self.ada_in = nn.Linear(d, D_ADA); self.ada = nn.ModuleList([nn.Linear(D_ADA, 4 * d) for _ in self.content])   # Low-rank adaLN: shared 64-dimensional bottleneck
            for lin in [self.c_tok, *self.ada]:
                with torch.no_grad():
                    lin.weight.zero_(); lin.bias.zero_()
        if g["struct_feats"]:
            self.sf_in = nn.Linear(N_SF, d)
            with torch.no_grad():
                self.sf_in.weight.zero_(); self.sf_in.bias.zero_()
        if g["self_cond"]:
            self.sc_in = nn.Sequential(nn.Linear(D + 14, d), nn.GELU(), nn.Linear(d, d))
            with torch.no_grad():
                self.sc_in[-1].weight.zero_(); self.sc_in[-1].bias.zero_()
        if g["geo_drop"] > 0:
            self.geo_tok = nn.Embedding(2, d)
            with torch.no_grad():
                self.geo_tok.weight.zero_()
        if g["arm"] == "A2":
            self.genc = GEnc(d, D, nfq, d_g=g["d_g"], drop=cfg.drop)

    def set_topo(self, b):
        self.set_topology(b["nchild"], b["an"], b["ds"], b.get("addr"))

    def encode_g(self, b, x0):
        """A2: → (μ, log σ²) (B, d_g); must first set_topo(b)."""
        B, T = b["nchild"].shape; pos = torch.arange(T, device=x0.device)[None].expand(B, T)
        return self.genc(self._se_x, x0, b["em"], b["valid"], pos)

    def forward(self, b, xt, t, sc=None, cv=None, geo_known=None, topo_ready=False):
        """b: batch of collate_g5 (tensor); xt (B, T, D); t (B,); sc (B, T, D + 14) self-condition features or None; cv (B, nc) condition vector or None;
        geo_known (B,) bool or None; topo_ready: topo has been set_topo (skipped in forward passes within the same batch); → v̂ (B, T, D) (fp32, 0 outside mask).
        All newly input None / 0 are identical to G4 Denoiser.forward."""
        c = self.cfg; nchild, gpar, valid, em = b["nchild"], b["gpar"], b["valid"], b["em"]; B, T = nchild.shape; dev = nchild.device
        pos = torch.arange(T, device=dev)[None].expand(B, T)
        if not topo_ready:
            self.set_topo(b)
        nsib = nchild.gather(1, gpar); pend = 1 + (nchild.cumsum(1) - nchild) - pos
        se = self.struct_emb(pos, gpar, b["depth"], b["sib"], nsib, b["rootid"], pend.clamp(min=0))
        br = (valid & (pos > 0))[..., None]; emf = em.float()
        if self.sf_in is not None:
            se = se + self.sf_in(b["sf"].float()) * br
        with fp32(dev):
            f = (GM.fourier(xt.float() * emf, self.nfq) * emf[..., None]).flatten(-2)
        ce = self.c_mix(self.x_in(f)) * br
        if self.sc_in is not None and sc is not None:
            ce = ce + self.sc_in(sc.float()) * br
        cpar = ce.gather(1, gpar[..., None].expand(B, T, c.d))
        te = self.t_mlp(GM.sincos(t, self.t_sin))
        x = ce + se + self.cond(b["an"], b["ds"])[:, None] + self.par_c(cpar) + te[:, None]
        mods = None
        if self.c_net is not None:
            assert cv is not None and cv.shape == (B, self.nc), (None if cv is None else cv.shape, self.nc)
            ch = self.c_net(cv.float()); x = x + self.c_tok(ch)[:, None] * (pos == 0)[..., None]
            sh = F.silu(self.ada_in(F.silu(ch))); mods = [a(sh) for a in self.ada]
        if self.geo_tok is not None:
            gk = torch.zeros(B, dtype=torch.long, device=dev) if geo_known is None else geo_known.long()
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


def build(cfg, xcfg, gcfg, dev):
    keep = {k: xcfg[k] for k in ("D", "clip", "te_d", "te_layers", "te_heads", "nfq", "t_sin")}
    return DenoiserD(cfg, gcfg=gcfg, **keep).to(dev)


def load_model(path, dev):
    """→ (EMA-weighted model (eval, freeze), TokCodec, checkpoint dict)."""
    ck = torch.load(path, map_location="cpu", weights_only=False); m = build(GM.Cfg(**ck["cfg"]), ck["xcfg"], ck["gcfg"], dev); m.load_state_dict(ck["model"]); m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, G4.TokCodec.from_dict(ck["codec"]), ck


# ------------------------------------------------------------------------------------------------
# 3. Conditional vector, self-conditioned features, geometry loss
# ------------------------------------------------------------------------------------------------
def build_cv(model, b, g=None, gpres=None, geo_known=None):
    gc = model.gcfg; B = b["nchild"].shape[0]; dev = b["nchild"].device; parts = []
    if gc["pose_cond"]:
        parts.append(b["pose"].float())
    if gc["arm"] == "A1":
        parts.append(b["ge"].float())
    if gc["arm"] == "A2":
        gp = torch.ones(B, device=dev) if gpres is None else gpres.float()
        parts += [g.float() * gp[:, None], gp[:, None]]
    if gc["geo_drop"] > 0:
        parts.append((torch.zeros(B, device=dev) if geo_known is None else geo_known.float())[:, None])
    return torch.cat(parts, -1) if parts else None


@torch.no_grad()
def sc_feats(dec, b, xh):
    """x̂0 (normalized) → conditional features (B, T, D + 14): [x̂0 clipped (0 outside mask), asinh(patient P / 50) (12), congestion feature (1), 1]."""
    em = b["em"]; emf = em.float(); B, T = em.shape[:2]
    with fp32(xh.device):
        g = dec(xh.float(), b, mode="jump", dtype=torch.float32)
        Pp = torch.einsum("btkc,bcd->btkd", g["Pl"], b["Fr"].float())
        cr = GT.crowding(g["Pl"], g["sb"], b["gpar"], b["valid"])["ratio"]
        br = g["br"].float()[..., None]
        xc = torch.maximum(torch.minimum(xh.float(), dec.clip.float()), -dec.clip.float()) * emf
        f = torch.cat([xc, torch.asinh(Pp.reshape(B, T, 12) / SC_SCALE), GT.crowd_feat(cr)[..., None], torch.ones(B, T, 1, device=xh.device)], -1) * br
    return f


def geo_loss(dec, b, x0, dv, t_snr, sel, gen=None, n_probe=2):
    """Linearized geometry loss (see module description). x0 (B, T, D) clean code; dv = v̂ − v (with gradient); t_snr (B,) SNR_t; sel (B,) bool: included tree;
    gen: probe random number generator → scalar (÷ B)."""
    B = x0.shape[0]
    if not bool(sel.any()):
        return dv.sum() * 0.0
    ix = torch.nonzero(sel).squeeze(1); bs = {k: v[ix] for k, v in b.items() if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == B}
    gd = torch.zeros(x0.shape[-1], dtype=torch.bool, device=x0.device); gd[:ZD + 1] = True
    with fp32(x0.device):
        xs = x0[ix].float(); tv = dv[ix].float() * gd.float() * bs["em"].float()
        fP = lambda x: dec(x, bs, mode="jump", dtype=torch.float32)["P"]
        _, JP = torch.func.jvp(fP, (xs,), (tv,))
        g0 = dec(xs, bs, mode="jump", dtype=torch.float32); br = g0["br"]; brf = br.float()
        e = (JP ** 2).sum((-1, -2))                                                    # (b, T) mm²
        sb = g0["sb"].clamp_min(1e-6); nb = brf.sum(1).clamp_min(1)
        w = sb * torch.sqrt(bs["size"].float().clamp_min(1)) * brf; om = w / ((w.sum(1) / nb)[:, None]).clamp_min(1e-12)
        gm = gd.float() * bs["em"].float(); ng = gm.sum((1, 2)).clamp_min(1)
        with torch.no_grad():                                                          # Scale²: Hutchinson's line estimation
            den = torch.zeros_like(nb)
            for _ in range(n_probe):
                r = torch.randn(xs.shape, generator=gen, device=xs.device, dtype=xs.dtype) * gm
                _, Jr = torch.func.jvp(fP, (xs,), (r,)); den += (om * (Jr ** 2).sum((-1, -2)) * brf).sum(1)
            den = (den / n_probe / ng).clamp_min(1e-12)
        Lt = (om * e * brf).sum(1) / (ng * den)
        snr = t_snr[ix].float(); wt = torch.clamp(snr, max=MINSNR_G) / (snr + 1)
        return (wt * Lt).sum() / B


def kl_g(mu, lv):
    return 0.5 * (mu.double() ** 2 + torch.exp(lv.double()) - 1 - lv.double()).sum(-1)


# ------------------------------------------------------------------------------------------------
# 4. forward step, variational upper bound, sampling
# ------------------------------------------------------------------------------------------------
def predict(model, dec, sc, b, x0, t, eps, cv, dev):
    """→ (x_t, v̂, x̂_0), float64. Self-condition: same t twice (first iteration features are 0), return second. Must call set_topo(b) first."""
    m = b["em"].double(); a = sc.sa[t][:, None, None]; s = sc.sn[t][:, None, None]; xt = (a * x0.double() + s * eps.double()) * m
    feats = None
    if model.sc_in is not None:
        with amp(dev):
            vh = model(b, xt.float(), t, sc=torch.zeros(*xt.shape[:2], model.D + 14, device=dev), cv=cv, topo_ready=True)
        feats = sc_feats(dec, b, (a * xt - s * vh.double()) * m)
    with amp(dev):
        vh = model(b, xt.float(), t, sc=feats, cv=cv, topo_ready=True)
    vh = vh.double()
    return xt, vh, (a * xt - s * vh) * m


@torch.no_grad()
def vlb_batch(model, dec, sc, b, gen, n_strata=32, exact=False):
    """Same as g4_diff.vlb_batch (variant A / B per tree per dimension); also returns KLg (B,) (A2: KL(q(g | x) ‖ N(0, I)), nat; otherwise 0)."""
    dev = b["nchild"].device; em = b["em"]; m = em.double(); x0 = b["xq"].double() * m; B = x0.shape[0]; T = sc.T
    rnd = lambda: torch.randn(x0.shape, generator=gen, device=dev, dtype=torch.float32)
    KLg = torch.zeros(B, dtype=torch.float64, device=dev); g = None; MU = None
    with amp(dev):
        model.set_topo(b)
        if model.genc is not None:
            mu, lv = model.encode_g(b, b["x0"])
    if model.genc is not None:
        KLg = kl_g(mu, lv); MU = torch.cat([mu.double(), (0.5 * (mu.double() ** 2 + torch.exp(lv.double()) - 1 - lv.double()))], -1)
        g = mu + torch.exp(0.5 * lv) * torch.randn(mu.shape, generator=gen, device=dev, dtype=torch.float32)
    cv = build_cv(model, b, g)
    abT = sc.ab[T]; LT = (0.5 * (abT * x0 ** 2 + (1 - abT) - 1 - torch.log(1 - abT)) * m).sum(1)
    t1 = torch.ones(B, dtype=torch.long, device=dev); _, _, xh = predict(model, dec, sc, b, x0, t1, rnd(), cv, dev)
    lp = DG.log_cell_prob(b["lo"].double(), b["hi"].double(), xh, torch.sqrt(sc.beta[1]))
    L0 = -torch.where(em, lp, torch.zeros_like(lp)).sum(1)
    klA = torch.zeros_like(LT); klB = torch.zeros_like(LT); ne = m.sum(1)
    if exact:
        tl = [(torch.full((B,), t, dtype=torch.long, device=dev), 1.0) for t in range(2, T + 1)]
    else:
        edges = np.linspace(2, T + 1, n_strata + 1); tl = []
        for j in range(n_strata):
            lo_, hi_ = int(math.ceil(edges[j] - 1e-9)), int(math.ceil(edges[j + 1] - 1e-9))
            u = torch.rand(B, generator=gen, device=dev); tl.append(((lo_ + torch.floor(u * (hi_ - lo_)).long()).clamp(max=hi_ - 1), float(hi_ - lo_)))
    for t, w in tl:
        _, _, xh = predict(model, dec, sc, b, x0, t, rnd(), cv, dev); se = (((x0 - xh) ** 2) * m).sum(1)
        klA += w * sc.wA[t][:, None] * se; klB += w * (sc.cB[t][:, None] * ne + sc.wB[t][:, None] * se)
    return dict(LT=LT, L0=L0, klA=klA, klB=klB, ne=ne, nb=(b["valid"].sum(1) - 1).double(), KLg=KLg, MU=MU)


@torch.no_grad()
def evaluate(model, dec, sc, codec, ns, trees, batches, dev, seed=1234, n_strata=32, exact=False, per_tree=False):
    """holdout upper bound (same protocol as g4_diff.evaluate); KL(q ‖ N(0, I)) for A2 counted in total (single column bits_g_per_tree)."""
    was = model.training; model.eval(); na = len(C1.AN_ORDER); gd = torch.as_tensor(codec.geo_dims, device=dev); sd = torch.as_tensor(codec.surf_dims, device=dev)
    S = np.zeros((na, 4, 2)); NB = np.zeros(na); NT = np.zeros(na); NE = np.zeros((na, 2)); KG = np.zeros(na); rows = {}; MUs = []
    for j, bt in enumerate(batches):
        ts = [trees[i] for i in bt]; b = to_dev(collate_g5(ts, codec, ns, quant=True), dev); gen = torch.Generator(device=dev); gen.manual_seed(seed * 100_003 + j)
        r = vlb_batch(model, dec, sc, b, gen, n_strata, exact)
        v = torch.stack([torch.stack([r[k][:, gd].sum(1), r[k][:, sd].sum(1)], 1) for k in ("LT", "L0", "klA", "klB")], 1).cpu().numpy()
        ne = torch.stack([r["ne"][:, gd].sum(1), r["ne"][:, sd].sum(1)], 1).cpu().numpy(); nb = r["nb"].cpu().numpy(); kg = r["KLg"].cpu().numpy()
        if r["MU"] is not None:
            MUs.append(r["MU"].cpu().numpy())
        for x, t in enumerate(ts):
            ai = t["an_idx"]; S[ai] += v[x]; NB[ai] += nb[x]; NT[ai] += 1; NE[ai] += ne[x]; KG[ai] += kg[x]
            if per_tree:
                rows[t["uid"]] = dict(an=t["an"], nb=t["n"], KLg=float(kg[x]), **{f"{k}_{g}": float(v[x, i, gi]) for i, k in enumerate(("LT", "L0", "klA", "klB"))
                                                                                  for gi, g in enumerate(("geo", "surf"))})

    def summ(s, nb, nt, ne, kg):
        a = s[0] + s[1] + s[2]; bb = s[0] + s[1] + s[3]
        return dict(vlb=float((a.sum() + kg) / nb), vlb_B=float((bb.sum() + kg) / nb), vlb_bits_per_tree=float((a.sum() + kg) / nt / LN2),
                    bits_geo_per_tree=float(a[0] / nt / LN2), bits_surf_per_tree=float(a[1] / nt / LN2), bits_g_per_tree=float(kg / nt / LN2),
                    bits_geo_per_dim=float(a[0] / max(ne[0], 1) / LN2), bits_surf_per_dim=float(a[1] / max(ne[1], 1) / LN2),
                    L0_per_branch=float(s[1].sum() / nb), LT_per_branch=float(s[0].sum() / nb), klA_per_branch=float(s[2].sum() / nb), n_branch=int(round(nb)), n_tree=int(nt))
    out = dict(summ(S.sum(0), NB.sum(), NT.sum(), NE.sum(0), KG.sum()), exact=bool(exact), n_strata=None if exact else n_strata,
               by_anat={an: summ(S[i], NB[i], NT[i], NE[i], KG[i]) for i, an in enumerate(C1.AN_ORDER) if NT[i] > 0})
    if MUs:                                                                            # A2: Active units of the posterior mean (Var_x E_q[g_j] > 0.01) and per-dimensional KL
        M = np.concatenate(MUs); dg = M.shape[1] // 2; var = M[:, :dg].var(0)
        out.update(g_active_units=int((var > 0.01).sum()), g_d=int(dg), g_mu_var=[round(float(v), 5) for v in var], g_kl_per_dim=[round(float(v), 4) for v in M[:, dg:].mean(0)])
    if per_tree:
        out["rows"] = rows
    if was:
        model.train()
    return out


@torch.no_grad()
def ddim(model, dec, sc, b, xT, steps, eta=0.0, zs=None, cv=None, known=None, kmask=None, keps=None, geo_exact=False):
    """DDIM (η ∈ [0, 1]). xT (B, T, D) standard normal → normalized x̂_0 (B, T, D) float64; clip each step x̂_0 to ±clip.
    zs: noise (S, B, T, D) at each step when η > 0. Conditional: feature takes x̂_0 from previous step (0 at first step).
    known / kmask: replace method (same as g4_diff.ddim; use known root token). geo_exact: set geometry dimension (z, log s_b) to known clean values step-by-step and enable "geometry known" flag
    (Must train with --geo-drop > 0; i.e. p(u | Exact condition sampling) of geometry)."""
    dev = xT.device; m = b["em"].double(); x = xT.double() * m; B = x.shape[0]; ts = DF.ddim_steps(steps, sc.T); cl = model.clip
    with amp(dev):
        model.set_topo(b)
    D = x.shape[-1]
    gd = torch.zeros(D, dtype=torch.bool, device=dev); gd[:ZD + 1] = True
    gk = None
    if known is not None:
        known = known.double() * m; kmask = kmask & b["em"]; keps = (keps if keps is not None else torch.zeros_like(known)).double()
    if geo_exact:
        assert known is not None and model.geo_tok is not None, "geo_exact requires known and a model trained with --geo-drop"
        gmask = gd.expand_as(known) & b["em"]; kmask = kmask & ~gmask; gk = torch.ones(B, dtype=torch.bool, device=dev)   # cv must be constructed by the caller with geo_known
    feats = torch.zeros(B, x.shape[1], D + 14, device=dev) if model.sc_in is not None else None
    for i, t in enumerate(ts):
        tp = ts[i + 1] if i + 1 < len(ts) else 0; tt = torch.full((B,), t, dtype=torch.long, device=dev)
        if known is not None:
            x = torch.where(kmask, sc.sa[t] * known + sc.sn[t] * keps, x)
        if geo_exact:
            x = torch.where(gmask, known, x)
        with amp(dev):
            vh = model(b, x.float(), tt, sc=feats, cv=cv, geo_known=gk, topo_ready=True)
        a, s = sc.sa[t], sc.sn[t]; x0 = torch.minimum(torch.maximum(a * x - s * vh.double(), -cl), cl)
        if known is not None:
            x0 = torch.where(kmask, known, x0)
        if geo_exact:
            x0 = torch.where(gmask, known, x0)
        if model.sc_in is not None:
            feats = sc_feats(dec, b, x0 * m)
        eps = (x - a * x0) / s; abp = sc.ab[tp]; abt = sc.ab[t]
        if eta > 0 and tp > 0:
            sig = eta * torch.sqrt((1 - abp) / (1 - abt)) * torch.sqrt(1 - abt / abp)
            x = (torch.sqrt(abp) * x0 + torch.sqrt((1 - abp - sig ** 2).clamp_min(0)) * eps + sig * zs[i].double()) * m
        else:
            x = (sc.sa[tp] * x0 + sc.sn[tp] * eps) * m
    if known is not None:
        x = torch.where(kmask, known, x)
    if geo_exact:
        x = torch.where(gmask, known, x)
    return x


# ------------------------------------------------------------------------------------------------
# Generator interface (for g5_sample.py)
# ------------------------------------------------------------------------------------------------
class Generator:
    """The return value of load_generator(ckpt, dev, prior=None).
    batch: list of tree dicts (G4.prep_tree / G4.topo_tree format: an, ds, n, nchild, gpar, depth, sib, rootid, addr, droot, tok), plus:
      "Fr" (3, 3), "o" (3,): cropping box (mm); required when pose_cond or self_cond; i.e., g5_pose_bank's Fr / o or output from pose layer;
      "known" (n + 1, D) original token and "kmask" (n + 1, D) bool (optional; if multiple layout layers provide root token [z, log s_b], inject via replacement method);
      "g_geo" (6,) (optional, A1: default from prior p(g_geo | g_topo, a, d) ; "g" (d_g,) (optional, A2: default from prior p(g | a, d) Sampling).
    seed: int (the i-th tree uses seed + i) or a list of int per tree (protocol R2: SEED_BASE + 100000·s + 10000·m + i). noise = default_rng(SeedSequence([seed_i, anatomy_id, TAG])).
    knobs: dict(eta=0 | 1, steps=50, geo_exact=False, tokens=48000).
    sample → one per tree (n + 1, D) float64: normalized token (G4 layout; rows 0 outside mask are 0); original value = self.codec.inv(x) * em.
    bits → one dict per tree (bit; upper bound estimate, variant A): bits_ub, bits_geo_ub, bits_surf_ub, bits_g (KL(q ‖ N(0, I)) of A2); tree must carry true tok."""

    def __init__(self, ckpt, dev, prior=None):
        self.model, self.codec, self.ck = load_model(ckpt, dev); self.dev = dev; self.sc = DF.Sched(dev); self.gc = self.model.gcfg
        self.ns = self.ck["norm"]; self.ds_names = list(self.model.cfg.datasets); self.D = self.codec.D; self.step = int(self.ck["step"])
        self.dec = make_dec(self.codec, self.ck["xcfg"]["clip"], dev); self.prior = None
        if prior is not None:
            import g5_gprior as GP
            self.prior = GP.load_prior(prior, dev)
        assert self.prior is None or self.prior.arm == self.gc["arm"], "Prior arm does not match model"

    def _prep(self, trees):
        out = []
        for t in trees:
            t = dict(t); t["an_idx"] = C1.AN_ORDER.index(t["an"]); t["ds_idx"] = (self.ds_names.index(t["ds"]) + 1) if t["ds"] in self.ds_names else 0
            if "Fr" not in t:
                assert not (self.gc["pose_cond"] or self.gc["self_cond"]), "This model requires pose Fr/o"
                t["Fr"], t["o"] = np.eye(3), np.zeros(3)
            out.append(augment(t, t["Fr"], t["o"]))
        return out

    def _globals(self, ts, seeds, b):
        """A1: g_geo (tree given or prior sample); A2: g (tree given or prior sample). → (g tensor or None)."""
        arm = self.gc["arm"]
        if arm == "A1":
            miss = [x for x, t in enumerate(ts) if t.get("g_geo") is None]
            if miss:
                assert self.prior is not None, "A1 requires g_geo or g_geo prior (load_generator(..., prior=))"
                gg = self.prior.sample([ts[x] for x in miss], [seeds[x] for x in miss])
                for x, gv in zip(miss, gg):
                    ts[x]["g_geo"] = gv
            return None
        if arm == "A2":
            G = np.zeros((len(ts), self.gc["d_g"]), np.float32); miss = [x for x, t in enumerate(ts) if t.get("g") is None]
            for x, t in enumerate(ts):
                if t.get("g") is not None:
                    G[x] = t["g"]
            if miss:
                assert self.prior is not None, "A2 requires g or g prior (load_generator(..., prior=))"
                G[miss] = np.stack(self.prior.sample([ts[x] for x in miss], [seeds[x] for x in miss]))
            return torch.as_tensor(G, device=self.dev)
        return None

    @torch.no_grad()
    def sample(self, batch, seed, knobs=None):
        k = dict(eta=0.0, steps=50, geo_exact=False, tokens=48_000); k.update(knobs or {})
        trees = self._prep(batch); N = len(trees); seeds = [int(seed) + i for i in range(N)] if np.isscalar(seed) else [int(s) for s in seed]
        assert len(seeds) == N; out = [None] * N; order = np.argsort([t["n"] for t in trees], kind="stable"); s0 = 0; S = len(DF.ddim_steps(int(k["steps"]), self.sc.T))
        while s0 < N:
            e = s0 + 1
            while e < N and (e + 1 - s0) * (trees[order[e]]["n"] + 1) <= k["tokens"]:
                e += 1
            cur = [int(i) for i in order[s0:e]]; s0 = e; ts = [trees[i] for i in cur]; sd = [seeds[i] for i in cur]
            g = self._globals(ts, sd, None)
            b = to_dev(collate_g5(ts, self.codec, self.ns), self.dev); B, Tm = b["nchild"].shape
            xT = np.zeros((B, Tm, self.D), np.float32); ke = np.zeros_like(xT); zs = np.zeros((S, B, Tm, self.D), np.float32)
            kn = np.zeros((B, Tm, self.D), np.float64); km = np.zeros((B, Tm, self.D), bool); has_known = False
            for x, t in enumerate(ts):
                n1 = t["n"] + 1; ai = t["an_idx"]
                xT[x, :n1] = np.random.default_rng(np.random.SeedSequence([sd[x], ai, TAG_X])).standard_normal((n1, self.D))
                ke[x, :n1] = np.random.default_rng(np.random.SeedSequence([sd[x], ai, TAG_K])).standard_normal((n1, self.D))
                if k["eta"] > 0:
                    zs[:, x, :n1] = np.random.default_rng(np.random.SeedSequence([sd[x], ai, TAG_E])).standard_normal((S, n1, self.D))
                if t.get("known") is not None:
                    has_known = True; m_ = G4.elem_mask(t["n"], t["droot"], self.D)
                    kn[x, :n1] = self.codec.fwd(np.asarray(t["known"], np.float64)) * m_; km[x, :n1] = np.asarray(t["kmask"], bool) & m_
            cv = build_cv(self.model, b, g, None, torch.ones(B, dtype=torch.bool, device=self.dev) if k["geo_exact"] else None)
            kw = dict(known=torch.as_tensor(kn, device=self.dev), kmask=torch.as_tensor(km, device=self.dev), keps=torch.as_tensor(ke, device=self.dev)) \
                if (has_known or k["geo_exact"]) else {}
            x = ddim(self.model, self.dec, self.sc, b, torch.as_tensor(xT, device=self.dev), int(k["steps"]), eta=float(k["eta"]),
                     zs=torch.as_tensor(zs, device=self.dev) if k["eta"] > 0 else None, cv=cv, geo_exact=bool(k["geo_exact"]), **kw).cpu().numpy()
            em = b["em"].cpu().numpy()
            for x_, i in enumerate(cur):
                n1 = trees[i]["n"] + 1; out[i] = x[x_, :n1] * em[x_, :n1]
        return out

    @torch.no_grad()
    def bits(self, batch, exact=False, seed=4321, n_strata=32, tokens=24_000, delta=None):
        """delta: width per grid dimension (in original units); default uses the delta from the checkpoint codec during training. If final delta: json.load(delta_R12s_B3.json)["delta"]."""
        codec = self.codec
        if delta is not None:
            codec = G4.TokCodec.from_dict(dict(self.codec.to_dict(), delta=list(map(float, delta))))
        trees = self._prep(batch)
        for t in trees:
            t.setdefault("uid", f"b{id(t)}")
        if self.gc["arm"] == "A1":
            attach_g_geo([t for t in trees if t.get("g_geo") is None], self.codec, self.ck["xcfg"]["clip"], self.dev)
        rb = C1.make_batches(np.array([t["n"] for t in trees]), tokens)
        ev = evaluate(self.model, self.dec, self.sc, codec, self.ns, trees, rb, self.dev, seed=seed, n_strata=n_strata, exact=exact, per_tree=True)
        out = []
        for t in trees:
            r = ev["rows"][t["uid"]]; geo = (r["LT_geo"] + r["L0_geo"] + r["klA_geo"]) / LN2; surf = (r["LT_surf"] + r["L0_surf"] + r["klA_surf"]) / LN2
            out.append(dict(bits_ub=geo + surf + r["KLg"] / LN2, bits_geo_ub=geo, bits_surf_ub=surf, bits_g=r["KLg"] / LN2))
        return out


def load_generator(ckpt, dev, prior=None):
    return Generator(ckpt, dev, prior)


# ------------------------------------------------------------------------------------------------
# 6. Data
# ------------------------------------------------------------------------------------------------
def load_sets(a, dev):
    """g4_diff.load_sets + orientation / structure_features / g_e → (training_tree, holdout_tree, dataset_list, codec, description, orientation_bank_row, orientation_bank)."""
    tr, ref, ds_names, codec, dinfo = DG.load_sets(a)
    rows, P = load_pose_bank(); miss = [t["uid"] for t in tr + ref if t["uid"] not in rows]
    if miss and not a.smoke:
        raise SystemExit(f"missing pose bank {len(miss)} cases: {miss[:5]}")
    for t in tr + ref:
        i = rows.get(t["uid"])
        if i is None:                                                                   # Only smoke (Val) will walk to
            augment(t, np.eye(3), np.zeros(3))
        else:
            assert str(P["anatomy"][i]) == t["an"] and str(P["ds"][i]) == t["ds"]
            augment(t, P["Fr"][i], P["o"][i], bool(P["switch"][i]))
    return tr, ref, ds_names, codec, dinfo, rows, P


# ------------------------------------------------------------------------------------------------
# 7. training
# ------------------------------------------------------------------------------------------------
def add_common(ap):
    ap.add_argument("--gpu", required=True); ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--bank", type=Path, default=BANK_DEF); ap.add_argument("--stats", type=Path, default=None); ap.add_argument("--bank-split", default="Train", choices=["Train", "Val"])
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--tail", default="asinh", choices=["asinh", "none"]); ap.add_argument("--delta-json", default=""); ap.add_argument("--delta-scale", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--limit-per-anat", type=int, default=0); ap.add_argument("--limit-ref-per-anat", type=int, default=0)
    ap.add_argument("--mem-gb", type=float, default=20.0); ap.add_argument("--eval-tokens", type=int, default=24000); ap.add_argument("--n-strata", type=int, default=32)


def setup(a):
    a.stats = a.stats or (a.bank / "stats.json")
    dev = torch.device("cpu" if GPU == "cpu" else "cuda:0"); torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed); torch.set_num_threads(4)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory), 0)
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    a.run.mkdir(parents=True, exist_ok=True)
    return dev


def cmd_train(a):
    dev = setup(a)
    last = a.run / "last.pt"; st = torch.load(last, map_location="cpu", weights_only=False) if (a.resume and last.exists()) else None
    tr, ref, ds_names, codec, dinfo, prow, P = load_sets(a, dev)
    if st is None:
        cfg = GM.Cfg(drop=a.drop, context="full", anats=list(C1.AN_ORDER), datasets=ds_names, n_content=a.n_content)
        xcfg = dict(D=codec.D, clip=DG.clip_of(tr, codec).tolist(), te_d=256, te_layers=4, te_heads=4, nfq=NFQ, t_sin=64)
        gcfg = dict(pose_cond=bool(a.pose_cond), struct_feats=bool(a.struct_feats), self_cond=bool(a.self_cond), arm=a.global_arm, d_g=int(a.d_g),
                    geo_drop=float(a.geo_drop), lambda_abs=float(a.lambda_abs), abs_warmup=int(a.abs_warmup), g_kl_cap=float(a.g_kl_cap), g_kl_gamma=float(a.g_kl_gamma),
                    g_drop=float(a.g_drop), sc_prob=float(a.sc_prob))
    else:
        cfg = GM.Cfg(**st["cfg"]); xcfg = st["xcfg"]; gcfg = st["gcfg"]; codec = G4.TokCodec.from_dict(st["codec"]); assert cfg.datasets == ds_names
    if gcfg["arm"] == "A1":
        attach_g_geo(tr + ref, codec, xcfg["clip"], dev)
    ns = st["norm"] if st is not None else norm_stats(tr, prow, P)
    sc = DF.Sched(dev); model = build(cfg, xcfg, gcfg, dev); ema = copy.deepcopy(model).eval(); dec = make_dec(codec, xcfg["clip"], dev)
    for p in ema.parameters():
        p.requires_grad_(False)
    npar = GM.n_params(model); nenc = GM.n_params(model.genc) if model.genc is not None else 0
    assert npar <= 1.2 * N_PARAMS_G4 and nenc <= 2_000_000, (npar, nenc, npar / N_PARAMS_G4)
    skip = ("e_", "t_depth", "t_ar"); P_ = list(model.named_parameters())
    decp = [p for n, p in P_ if p.ndim >= 2 and not n.startswith(skip)]; nod = [p for n, p in P_ if not (p.ndim >= 2 and not n.startswith(skip))]
    opt = torch.optim.AdamW([dict(params=decp, weight_decay=a.wd), dict(params=nod, weight_decay=0.0)], lr=a.lr, betas=(0.9, 0.95))
    lens = np.array([t["n"] for t in tr]); rb = C1.make_batches(np.array([t["n"] for t in ref]), a.eval_tokens)
    step = 0; epoch = 0; bi0 = 0; best = None; hist = []; bad = 0
    if st is not None:
        model.load_state_dict(st["raw"]); ema.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        step, epoch, bi0, best, hist, bad = st["step"], st["epoch"], st["bi"], st["best"], st["hist"], st.get("bad", 0)
        if st.get("rng") is not None:
            DG.set_rng_state(st["rng"])
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if st is None:
        (a.run / "config.json").write_text(json.dumps(dict(section="EXPERIMENT_LOG §82.42.72 (G5 frame D)", cfg=cfg.to_dict(), xcfg=xcfg, gcfg=gcfg, norm=ns,
                                                           codec=codec.to_dict(), stats=str(a.stats), args={k: str(v) for k, v in vars(a).items()}, n_params=npar, n_params_genc=nenc,
                                                           n_train=len(tr), n_ref=len(ref), data=dinfo, gpu=GPU, host=os.uname().nodename, commit=commit, cmd=" ".join(sys.argv),
                                                           T=TD, schedule="cosine(s=0.008)", target="v", smoke=bool(a.smoke)), indent=1, ensure_ascii=False), encoding="utf-8")
    fh = open(a.run / "train_log.jsonl", "a", encoding="utf-8"); log = lambda **kw: (fh.write(json.dumps(kw, ensure_ascii=False) + "\n"), fh.flush())
    log(kind="resume" if st is not None else "start", step=step, n_params=npar, n_params_genc=nenc, gcfg=gcfg, time=time.strftime("%Y-%m-%d %H:%M:%S"), pid=os.getpid(),
        gpu=GPU, host=os.uname().nodename, max_tokens=a.max_tokens)
    print(f"parameter count {npar:,}(G4 {npar / N_PARAMS_G4:.3f} times; g encoder {nenc:,}); gcfg {gcfg}; training {len(tr)} trees, holdout {len(ref)} trees, starting at {step} Step begins; device {dev}", flush=True)
    model.train(); t0 = time.monotonic(); tl = t0; acc = np.zeros(9); gen = torch.Generator(device=dev); ev = None; gn_split = (float("nan"), float("nan"))
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    mem = (lambda: (torch.cuda.max_memory_allocated() / 2 ** 30, torch.cuda.max_memory_reserved() / 2 ** 30)) if dev.type == "cuda" else (lambda: (None, None))
    gd = torch.zeros(codec.D, dtype=torch.bool, device=dev); gd[:ZD + 1] = True
    gc = gcfg; stop_reason = "Reach fixed step count"

    def save_last(bi):
        tmp = a.run / "last.pt.tmp"
        torch.save(dict(cfg=cfg.to_dict(), xcfg=xcfg, gcfg=gcfg, norm=ns, codec=codec.to_dict(), model=ema.state_dict(), raw=model.state_dict(), opt=opt.state_dict(),
                        step=step, epoch=epoch, bi=bi, best=best, hist=hist, bad=bad, n_params=npar, rng=DG.rng_state()), tmp)
        os.replace(tmp, last)

    def save_ckpt(name):
        tmp = a.run / (name + ".tmp")
        torch.save(dict(cfg=cfg.to_dict(), xcfg=xcfg, gcfg=gcfg, norm=ns, codec=codec.to_dict(), model=ema.state_dict(), step=step, eval=ev, n_params=npar, weights="EMA"), tmp)
        os.replace(tmp, a.run / name)
    bi = bi0; done = False
    while step < a.max_steps and not done:
        batches = C1.make_batches(lens, a.max_tokens, np.random.default_rng([a.seed, 1, epoch]))
        for bi in range(bi0, len(batches)):
            ts = [tr[i] for i in batches[bi]]; r2 = np.random.default_rng([a.seed, 2, step]); B = len(ts)
            b = to_dev(collate_g5(ts, codec, ns, r2.random(B) < a.ds_drop), dev)
            for gq in opt.param_groups:
                gq["lr"] = C2.lr_at(step, a.lr, a.warmup, a.max_steps)
            tt = 1 + np.floor((r2.permutation(B) + r2.random()) / B * TD).astype(np.int64).clip(0, TD - 1); t = torch.as_tensor(tt, device=dev)
            gen.manual_seed(a.seed * 1_000_003 + step); m = b["em"].float(); x0 = b["x0"] * m; eps = torch.randn(x0.shape, generator=gen, device=dev) * m
            sa = sc.sa[t][:, None, None].float(); sn = sc.sn[t][:, None, None].float(); xt = sa * x0 + sn * eps; v = (sa * eps - sn * x0) * m
            # The random variables for new components use independent numpy streams ([seed, 3, step]), without perturbing G4's noise stream: fully off matches G4's sequence
            r3 = np.random.default_rng([a.seed, 3, step])
            gk = None; lm = m
            if gc["geo_drop"] > 0:
                gk = torch.as_tensor(r3.random(B) < gc["geo_drop"], device=dev)
                gmask = gk[:, None, None] & gd[None, None, :]
                xt = torch.where(gmask, x0, xt); lm = m * (~gmask).float()
            g = gpres = None; klv = torch.zeros(B, dtype=torch.float64, device=dev)
            with amp(dev):                                                             # Same as G4: topology encoder under bf16 automatic mixed precision (called by G4 in forward)
                model.set_topo(b)
                if model.genc is not None:
                    mu, lv = model.encode_g(b, x0)
            if model.genc is not None:
                klv = kl_g(mu, lv)
                g = mu + torch.exp(0.5 * lv) * torch.as_tensor(r3.standard_normal(mu.shape), dtype=torch.float32, device=dev)
                gpres = torch.as_tensor(r3.random(B) >= gc["g_drop"], device=dev)
            cv = build_cv(model, b, g, gpres, gk)
            feats = None; used_sc = False
            if model.sc_in is not None:
                feats = torch.zeros(B, xt.shape[1], codec.D + 14, device=dev)
                if r3.random() < gc["sc_prob"]:
                    used_sc = True
                    with torch.no_grad(), amp(dev):
                        vh1 = model(b, xt, t, sc=feats, cv=cv, geo_known=gk, topo_ready=True)
                    xh1 = (sa * xt - sn * vh1.float()) * m
                    if gk is not None:
                        xh1 = torch.where(gmask, x0, xh1)
                    feats = sc_feats(dec, b, xh1.double())
            with amp(dev):
                vh = model(b, xt, t, sc=feats, cv=cv, geo_known=gk, topo_ready=True)
            ne = float(lm.sum()); loss_v = (((vh.float() - v) ** 2) * lm).sum() / ne
            loss_g = torch.zeros((), device=dev)
            if model.genc is not None:
                loss_g = ((klv.sum() + gc["g_kl_gamma"] * torch.relu(klv - gc["g_kl_cap"]).sum()) / ne).float()
            lam = gc["lambda_abs"] * min(1.0, step / max(1, gc["abs_warmup"])) if gc["lambda_abs"] > 0 else 0.0
            loss_a = torch.zeros((), device=dev)
            if gc["lambda_abs"] > 0:
                snr = (sc.ab[t] / (1 - sc.ab[t]))
                sel = (snr >= 1.0) if gk is None else ((snr >= 1.0) & ~gk)
                gp_ = torch.Generator(device=dev); gp_.manual_seed(a.seed * 1_000_033 + step)
                loss_a = geo_loss(dec, b, x0, (vh.float() - v), snr, sel, gp_)
            loss = loss_v + loss_g + lam * loss_a
            if not torch.isfinite(loss):
                log(kind="stop", step=step, reason="Nonfinite loss", loss_v=float(loss_v), loss_a=float(loss_a), loss_g=float(loss_g)); raise SystemExit("Nonfinite loss")
            opt.zero_grad(set_to_none=True)
            if lam > 0 and (step + 1) % a.log_every == 0:                              # Separate gradient norms of two terms (only at recording step)
                (loss_v + loss_g).backward(retain_graph=True)
                gm = [p.grad.detach().clone() if p.grad is not None else None for p in model.parameters()]
                gn_main = float(torch.sqrt(sum((x.float() ** 2).sum() for x in gm if x is not None)))
                (lam * loss_a).backward()
                gn_abs = float(torch.sqrt(sum(((p.grad.float() - (x.float() if x is not None else 0)) ** 2).sum() for p, x in zip(model.parameters(), gm) if p.grad is not None)))
                gn_split = (gn_main, gn_abs); del gm
            else:
                loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
            with torch.no_grad():
                dcy = min(a.ema, (1 + step) / (10 + step))
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(p.detach(), 1 - dcy)
            acc += [float(loss_v), float((b["valid"].sum() - B).item()), B, 1, float(loss_a), float(klv.mean()), float(used_sc), float(gk.float().mean()) if gk is not None else 0.0,
                    float(gn) > 1.0]
            if step % a.log_every == 0:
                sync(); ma, mr = mem(); n_ = acc[3]
                log(kind="train", step=step, epoch=epoch, loss=acc[0] / n_, loss_abs=acc[4] / n_, lam=lam, kl_g=acc[5] / n_, sc_frac=acc[6] / n_, geo_known_frac=acc[7] / n_,
                    branches_per_step=acc[1] / n_, trees_per_step=acc[2] / n_, grad_norm=float(gn), grad_norm_main=gn_split[0], grad_norm_abs=gn_split[1], clip_frac=acc[8] / n_,
                    sec_per_step=(time.monotonic() - tl) / n_, elapsed=time.monotonic() - t0, mem_alloc_gb=ma, mem_reserved_gb=mr)
                print(f"steps {step} loss {acc[0] / n_:.4f} abs {acc[4] / n_:.4g} klg {acc[5] / n_:.3g} ({acc[2] / n_:.0f} tree / {acc[1] / n_:.0f} branches per step, "
                      f"{(time.monotonic() - tl) / n_:.3f} s/step)", flush=True)
                acc[:] = 0; tl = time.monotonic()
            if step % a.eval_every == 0 or step >= a.max_steps:
                te = time.monotonic(); ev = evaluate(ema, dec, sc, codec, ns, ref, rb, dev, n_strata=a.n_strata)
                evr = evaluate(model, dec, sc, codec, ns, ref, rb, dev, n_strata=a.n_strata)
                log(kind="eval", step=step, elapsed=time.monotonic() - t0, eval_sec=time.monotonic() - te, weights="EMA", raw_vlb=evr["vlb"], raw_vlb_bits_per_tree=evr["vlb_bits_per_tree"], **ev)
                if "g_active_units" in ev:
                    print(f"steps {step} g active unit {ev['g_active_units']} / {ev['g_d']}; per tree KL {sum(ev['g_kl_per_dim']):.2f} nat", flush=True)
                print(f"steps {step} Holdout upper bound (EMA){ev['vlb']:.3f} nat/branch ({ev['vlb_bits_per_tree']:.0f} bit/tree = geometry {ev['bits_geo_per_tree']:.0f} + surface {ev['bits_surf_per_tree']:.0f}"
                      f" + g {ev['bits_g_per_tree']:.1f}); unaveraged {evr['vlb']:.3f}; evaluation {time.monotonic() - te:.0f} s", flush=True)
                hist.append(dict(step=step, vlb=ev["vlb"])); name = f"ckpt_{step:06d}.pt"; save_ckpt(name)
                if best is None or ev["vlb"] < best["vlb"]:
                    best = dict(step=step, vlb=ev["vlb"]); bad = 0; shutil.copyfile(a.run / name, a.run / "best.pt.tmp"); os.replace(a.run / "best.pt.tmp", a.run / "best.pt")
                else:
                    bad += 1
                save_last(bi + 1); acc[:] = 0; tl = time.monotonic()
                if a.patience > 0 and bad >= a.patience:
                    stop_reason = f"Early stopping after consecutive holdout upper bounds {a.patience} Next assessment not descended"; done = True; break
            if step >= a.max_steps:
                break
            if a.stop_after and step >= a.stop_after:
                stop_reason = f"--stop-after {a.stop_after}(Truncate only the step count; the learning rate schedule remains based on --max-steps"; done = True; break
        else:
            epoch += 1; bi0 = 0; continue
        break
    save_ckpt("final.pt"); save_last(bi + 1)
    (a.run / "best.json").write_text(json.dumps(dict(best=best, hist=hist, stop=stop_reason, rule="Every eval-every step, compute variational upper bound (EMA, variant A, Δ = --delta-json) on the holdout set (sel_ref), and select the minimum; "
                                                     f"consecutive {a.patience} Not descended yet, stop"), indent=1, ensure_ascii=False), encoding="utf-8")
    log(kind="stop", step=step, reason=stop_reason, elapsed=time.monotonic() - t0, best=best); print(f"End ({stop_reason}); best at {best['step']} steps {best['vlb']:.3f} nat/branch", flush=True)


def cmd_bits(a):
    dev = setup(a); gen = Generator(a.ckpt, dev); _, ref, ds_names, _, dinfo, _, _ = load_sets(a, dev); assert ds_names == gen.ds_names
    if gen.gc["arm"] == "A1":
        attach_g_geo(ref, gen.codec, gen.ck["xcfg"]["clip"], dev)
    dl = json.loads(Path(a.bits_delta_json).read_text())["delta"] if a.bits_delta_json else None
    t0 = time.monotonic(); rows = gen.bits(ref, exact=a.bits_exact, n_strata=a.n_strata, tokens=a.eval_tokens, delta=dl)
    out = dict(note="holdout set (sel_ref) per tree −log2 P(classified by grid Δ-quantized [z, log s_b, u]) | Variational upper bound (variant A, stochastic estimate) for topology, pose [, g_e]); A2 additionally add KL(q(g|x) ‖ N(0,I))."
                    "posture, topology, g_geo prior bits accounted.", ckpt=str(a.ckpt), step=gen.step, exact=bool(a.bits_exact), delta_json=a.bits_delta_json or "checkpoint codec (Δ during training)",
               rows={t["uid"]: dict(an=t["an"], **r) for t, r in zip(ref, rows)}, sec=round(time.monotonic() - t0, 1), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    out["median_by_anat"] = {an: float(np.median([r["bits_ub"] for r in out["rows"].values() if r["an"] == an])) for an in C1.AN_ORDER if any(r["an"] == an for r in out["rows"].values())}
    p = a.run / f"bits_{Path(a.ckpt).stem}.json"; p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8"); print(out["median_by_anat"], "→", p, flush=True)


# ------------------------------------------------------------------------------------------------
# 8. Small batch verification
# ------------------------------------------------------------------------------------------------
def cmd_check(a):
    """Decoding: R12Decoder (standardized x0 + this case pose Fr, o) on g4_common's reconstruction decoding path (split_tok → build_rr → r12n decode → @ Fr + o);
    ② All switches off: DenoiserD and G4 Denoiser output bit-wise identical under the same weight; ③ JVP backpropagation is finite and non-zero; ④ All switches on: forward and backward passes are finite."""
    dev = setup(a); a.limit_per_anat = a.limit_per_anat or 4; a.limit_ref_per_anat = a.limit_ref_per_anat or 2
    tr, ref, ds_names, codec, _, prow, P = load_sets(a, dev); res = {}
    clip_g4 = json.loads((ROOT / "outputs/gen4/diff_R12s_B3/config.json").read_text())["xcfg"]["clip"]   # Full Train's clip_of (small batch quantum computation yields clipped output that is too small)
    ts = ref[:6]; dec = make_dec(codec, clip_g4, dev)
    errs = []
    for t in ts:
        raw = G4.GB.load_tree(Path(a.bank) / a.bank_split / f"{t['uid']}.npz"); rep = G4.load_rep(t["uid"], "os2s2")
        par = raw["par"].astype(np.int64); tok_s = G4.gen_to_stream_tok(raw["tok"].astype(np.float64), raw["order"]); z, sb, _ = G4.split_tok(tok_s, par)
        rr = G4.build_rr(par, z, sb, raw["anatomy"], rep, True); cl = np.asarray(rr["curve"], np.float64).reshape(-1, 4, 3) @ rr["root_frame"] + rr["root_pos"]
        assert np.array_equal(rr["root_frame"], t["Fr"]) and np.array_equal(rr["root_pos"], t["o"]), "Pose bank inconsistent with quant_pose"
        b = to_dev(collate_g5([t], codec, norm_stats(tr, prow, P)), dev); x64 = torch.as_tensor(codec.fwd(raw["tok"].astype(np.float64)) * G4.elem_mask(t["n"], t["droot"], codec.D), device=dev)[None]
        Pm = dec(x64, b, Fr=torch.as_tensor(t["Fr"], device=dev)[None], o=torch.as_tensor(t["o"], device=dev)[None], f32=True)["P"][0, 1:].cpu().numpy()
        out = np.zeros_like(cl); out[raw["order"]] = Pm; errs.append(float(np.abs(out - cl).max()))
    res["decode_vs_g4_path_maxabs_mm"] = errs; print("Decode G4 path (mm)", errs, flush=True)
    assert max(errs) < 1e-6
    ns = norm_stats(tr, prow, P)
    cfg = GM.Cfg(drop=0.0, context="full", anats=list(C1.AN_ORDER), datasets=ds_names, n_content=2)
    xcfg = dict(D=codec.D, clip=DG.clip_of(tr, codec).tolist(), te_d=256, te_layers=4, te_heads=4, nfq=NFQ, t_sin=64)
    off = dict(pose_cond=False, struct_feats=False, self_cond=False, arm="A0", d_g=16, geo_drop=0.0, lambda_abs=0.0, abs_warmup=2000, g_kl_cap=32.0, g_kl_gamma=10.0, g_drop=0.1, sc_prob=0.5)
    torch.manual_seed(0); m4 = DG.build(cfg, xcfg, dev).eval(); torch.manual_seed(0); m5 = build(cfg, xcfg, off, dev).eval(); m5.load_state_dict(m4.state_dict())
    b = to_dev(collate_g5(ref[:4], codec, ns), dev); tt = torch.tensor([10, 300, 600, 900][:len(ref[:4])], device=dev); xt = torch.randn(b["x0"].shape, device=dev) * b["em"]
    with torch.no_grad():
        d0 = float((m4(b, xt, tt) - m5(b, xt, tt)).abs().max())
    res["all_off_vs_g4_maxabs"] = d0; print("Full closure vs G4", d0, flush=True); assert d0 == 0.0
    on = dict(off, pose_cond=True, struct_feats=True, self_cond=True, geo_drop=0.1, lambda_abs=1.0)
    for arm in ("A1", "A2"):
        gc_ = dict(on, arm=arm); torch.manual_seed(0); mm = build(cfg, xcfg, gc_, dev).train(); torch.manual_seed(0); m0 = build(cfg, xcfg, off, dev)
        missing = mm.load_state_dict(m0.state_dict(), strict=False)
        if arm == "A1":
            attach_g_geo(ref[:4], codec, xcfg["clip"], dev)
        b = to_dev(collate_g5(ref[:4], codec, ns), dev); mm.set_topo(b); g = gp = None
        if arm == "A2":
            mu, lv = mm.encode_g(b, b["x0"]); g = mu + torch.exp(0.5 * lv) * torch.randn_like(mu); gp = torch.ones(len(ref[:4]), dtype=torch.bool, device=dev)
        cv = build_cv(mm, b, g, gp, torch.zeros(len(ref[:4]), dtype=torch.bool, device=dev)); feats = sc_feats(dec, b, b["x0"].double())
        with torch.no_grad():
            d1 = float((mm(b, xt, tt, sc=feats, cv=cv, topo_ready=True) - m0.eval()(b, xt, tt)).abs().max())   # Zero initialization: new input does not alter output (training mode dropout = 0)
        vh = mm(b, xt, tt, sc=feats, cv=cv, topo_ready=True); v = torch.randn_like(vh) * b["em"]
        sch = DF.Sched(dev); snr = sch.ab[tt] / (1 - sch.ab[tt])
        la = geo_loss(dec, b, b["x0"], vh - v, snr, torch.ones(len(ref[:4]), dtype=torch.bool, device=dev))
        (((vh - v) ** 2).mean() + la).backward()
        gsum = {n: float(p.grad.abs().sum()) for n, p in mm.named_parameters() if p.grad is not None}
        res[f"on_{arm}"] = dict(zero_init_out_diff=d1, geo_loss=float(la), finite=bool(torch.isfinite(la)), n_params=GM.n_params(mm), n_params_genc=GM.n_params(mm.genc) if mm.genc else 0,
                                sc_feat_absmax=float(feats.abs().max()), grad_head_nonzero=gsum.get("head.2.weight", 0) > 0, missing_keys=len(missing.missing_keys))
        print(arm, res[f"on_{arm}"], flush=True)
        assert d1 < 1e-5 and torch.isfinite(la) and float(la) > 0
    (a.run / "check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


def cmd_sample_check(a):
    """Walk generator interface via checkpoint: sel_ref several trees (true topology, this case pose; root token [z, log s_b] known), η ∈ {0, 1}; decoded coordinates are finite; bits()."""
    dev = setup(a); G = load_generator(a.ckpt, dev, a.prior or None); a.limit_ref_per_anat = a.limit_ref_per_anat or 2; a.limit_per_anat = a.limit_per_anat or 2
    _, ref, _, codec, _, _, _ = load_sets(a, dev); ts = ref[: a.n_check]; res = dict(ckpt=str(a.ckpt), step=G.step, n=len(ts))
    batch = []
    for t in ts:
        t = dict(t); km = np.zeros((t["n"] + 1, codec.D), bool); km[np.flatnonzero(t["droot"]), :ZD + 1] = True; t["known"] = t["tok"]; t["kmask"] = km
        batch.append(t)
    for eta in (0, 1):
        t0 = time.monotonic(); xs = G.sample(batch, 1000, dict(eta=eta, steps=50)); sec = time.monotonic() - t0
        b = to_dev(collate_g5(G._prep(batch), codec, G.ns), dev); X = torch.zeros(b["x0"].shape, dtype=torch.float64, device=dev)
        for i, x in enumerate(xs):
            X[i, :len(x)] = torch.as_tensor(x, device=dev)
        Pp = G.dec(X, b, Fr=b["Fr"], o=torch.as_tensor(np.stack([t["o"] for t in batch]), device=dev))["P"]
        kerr = max(float(np.abs((codec.inv(x) - t["tok"])[t["kmask"]]).max()) for x, t in zip(xs, batch))
        res[f"eta{eta}"] = dict(sec=round(sec, 2), finite=bool(all(np.isfinite(x).all() for x in xs)), coords_finite=bool(torch.isfinite(Pp).all()),
                                coord_absmax_mm=float(Pp.abs().max()), known_root_maxerr=kerr, x_absmax=float(max(np.abs(x).max() for x in xs)))
        print(eta, res[f"eta{eta}"], flush=True)
    xs2 = G.sample(batch, 1000, dict(eta=1, steps=50)); res["eta1_reproducible"] = bool(all(np.array_equal(x, y) for x, y in zip(xs2, G.sample(batch, 1000, dict(eta=1, steps=50)))))
    if G.gc["geo_drop"] > 0:
        gb = []
        for t in batch:
            t = dict(t); t["kmask"] = np.zeros_like(t["kmask"]); gb.append(t)
        xg = G.sample(gb, 7, dict(eta=0, steps=50, geo_exact=True))
        res["geo_exact_geo_maxerr"] = max(float(np.abs((codec.inv(x) - t["tok"])[:, :ZD + 1][G4.elem_mask(t["n"], t["droot"], codec.D)[:, :ZD + 1]]).max()) for x, t in zip(xg, gb))
    t0 = time.monotonic(); bb = G.bits(ts); res["bits"] = dict(sec=round(time.monotonic() - t0, 1), median_bits_ub=float(np.median([r["bits_ub"] for r in bb])),
                                                                finite=bool(all(np.isfinite(r["bits_ub"]) for r in bb)), median_bits_g=float(np.median([r["bits_g"] for r in bb])))
    print(res, flush=True); (a.run / f"sample_check_{Path(a.ckpt).stem}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("train"); add_common(p)
    p.add_argument("--resume", action="store_true"); p.add_argument("--n-content", type=int, default=12); p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=500); p.add_argument("--drop", type=float, default=0.1); p.add_argument("--ds-drop", type=float, default=0.1); p.add_argument("--ema", type=float, default=0.9999)
    p.add_argument("--max-tokens", type=int, default=24000); p.add_argument("--max-steps", type=int, default=40000); p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=20); p.add_argument("--patience", type=int, default=5, help="Holdout upper bound evaluation count before stopping if no improvement (0 = no early stop)")
    p.add_argument("--stop-after", type=int, default=0, help="Small batch: stop at this step (learning rate table still follows --max-steps for easy synchronization with long-running step counts)")
    p.add_argument("--pose-cond", action="store_true"); p.add_argument("--struct-feats", action="store_true"); p.add_argument("--self-cond", action="store_true")
    p.add_argument("--sc-prob", type=float, default=0.5); p.add_argument("--lambda-abs", type=float, default=0.0); p.add_argument("--abs-warmup", type=int, default=2000)
    p.add_argument("--global-arm", default="A0", choices=["A0", "A1", "A2"]); p.add_argument("--d-g", type=int, default=16)
    p.add_argument("--g-kl-cap", type=float, default=32.0, help="A2: Total KL upper limit C (nat) per tree"); p.add_argument("--g-kl-gamma", type=float, default=10.0, help="A2: Penalty beyond C section")
    p.add_argument("--g-drop", type=float, default=0.1); p.add_argument("--geo-drop", type=float, default=0.0, help="Probability of clean geometry condition dropout (0 = none)")
    p = sp.add_parser("bits"); add_common(p); p.add_argument("--ckpt", type=Path, required=True); p.add_argument("--bits-exact", action="store_true")
    p.add_argument("--bits-delta-json", default="", help="Delta used by report bits (e.g., outputs/gen4/delta_R12s_B3.json); default = Delta of the checkpoint codec")
    p = sp.add_parser("check"); add_common(p)
    p = sp.add_parser("sample-check"); add_common(p); p.add_argument("--ckpt", type=Path, required=True); p.add_argument("--prior", default=""); p.add_argument("--n-check", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "train":
        assert 0 < a.d_g <= 16
        cmd_train(a)
    elif a.cmd == "bits":
        cmd_bits(a)
    elif a.cmd == "check":
        cmd_check(a)
    else:
        cmd_sample_check(a)


if __name__ == "__main__":
    main()
