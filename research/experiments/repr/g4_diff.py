#!/usr/bin/env python3
"""G4 Stage 2 (EXPERIMENT_LOG §82.42.66): Given complete topology, perform code space diffusion simultaneously across all tree branches on [geometry z, log s_b, surface code u] with (geometry + surface joint denoising).

Rewritten from g13_diff.py (G1.3 geometry segment); changes only in "object" and "mask"; noise schedule, v target, denoising network structure, variational lower bound decomposition, EMA, checkpoint selection rules all inherited from G1.3:
Object: each branch D = 12 + 1 + k dim x = [z_geo(R12n-s, 12 dim), log s_b, u_b (surface layer B-k code, k dim)] (code bank g4_bank.py). continuous values;
  Standardized via g4_common.TokCodec (--tail asinh: asinh-tail-correct z across dimensions, Step 0 of §82.42.63; log s_b, u only standardized; statistic = code bank stats.json, using only Train).
  **Non-root branch z's 9–11th dimension (P3 − Q, R12n-s not exist) masking**: element-wise mask em is 0 at these positions — network input set to 0, no loss contribution, no upper bound, sampled as 0.
Diffusion: discrete time T = 1,000, cosine noise schedule (g13_diff.Sched), x_t = √ᾱ_t x_0 + √(1−ᾱ_t) ε; network prediction v; loss = mean of (v̂ − v)² over effective elements; one t per tree (in-batch stratified sampling).
Denoiser: same as g13_diff.Denoiser (inherits g12_geo.Geo: condition = anatomy + dataset, structural embedding, bidirectional encoder of the entire topology with 10 address features, parent branch content),
  12-layer full attention content flow, d=384, 8 heads, time step embedding added before each block), only modify input and output dimensions: input = Fourier features of noisy x_t (2^0 ... 2^8) × element-wise mask,
  Output head D-dimensional (final layer zero-initialized). Input embedding and output head fp32, trunk bf16 automatic mixed precision (GPU).
variational upper bound (−log P(discrete code of the entire tree quantized by grid Δ)) | upper bound of topology, condition), in bits; retain G1.3 protocol L = L_T + Σ_{t=2..T} KL_t + L_0):
  x_0 is the grid center of the original value quantized by Δ (after the same transformation standardized); KL_t = ½(SNR_{t−1} − SNR_t)·‖x_0 − x̂_0‖² (variance taken as β̃_t, variant A, main protocol);
  L_0 = −log ∫_bin N(x; x̂_0(x_1), β_1) dx. The bin is [q − Δ/2, q + Δ/2] mapped into standardized coordinates. The monotonic asinh transform preserves the interval
  "The code length of the quantized discrete code "original value by Δ" (independent of tail compression); L_T = KL(q(x_T) | x_0) ‖ N(0, I)). Element-wise summable; separately listed as geometry part (z + log s_b) and surface part (u).
  Δ: grid width per dimension (original value unit), --delta-json specified; default = --delta-scale (0.01) × training original value standard deviation.
  TODO (pre-registration §82.42.66): Δ Set on Val the maximum grid width where Dice drop ≤ 0.05 upon quantization (decode z / s_b / u → Dice, compared to unquantized);
        Finalize and write delta.json, then pass it using --delta-json; prior to that, upper bound values are for training monitoring only and not for conclusions.
training: AdamW, cosine 3e-4 → 3e-5, warmup 500 steps, 40000 steps, seed 0; per step ≤ --max-tokens positions; EMA (0.9999, with warmup); every --eval-every steps on holdout set
  Compute variational upper bound (EMA, 32-layer t-draw), save ckpt_<step>.pt (containing only EMA weights), store best.pt for the lowest upper bound; last.pt contains all states needed for continued training
  (EMA with original weights, optimizer, steps/epochs/batch index, best/hist, and random states of torch/cuda/numpy/random; recorded at evaluation and termination time, --resume for continued training.
Data and holdout (same as G1.x): training = train from outputs/repr/g1/split.json (G1 training set, Train − sel_ref − same group), holdout = sel_ref (704 cases within Train), code bank = bank_<arm>/Train.
  Val is not involved in training or checkpoint selection. Smoke: --bank-split Val --smoke (use existing cases from Val code bank for both training and holdout, validate code paths only).
Diagnosis reading of G1.3 (paired chamfer of g1_reading) not carried over (TODO: need a reading parser based on R12n-s).

Usage:
  # Official (Train code bank and stats.json completed; one card)
  python experiments/repr/g4_diff.py --gpu 0 --bank outputs/gen4/bank_R12s_B3 --run outputs/gen4/diff_R12s_B3
  python experiments/repr/g4_diff.py --gpu 0 --bank outputs/gen4/bank_R12s_B3 --run outputs/gen4/diff_R12s_B3 --resume  # continued training
  # Bit (holdout set per tree, t all computed; GPU)
  python experiments/repr/g4_diff.py --gpu 0 --bank outputs/gen4/bank_R12s_B3 --run outputs/gen4/diff_R12s_B3 --bits outputs/gen4/diff_R12s_B3/best.pt --bits-exact
  Smoking (CPU, 3-step forward backward + one holdout upper bound)
  python experiments/repr/g4_diff.py --gpu cpu --bank <scratch>/bank/bank_R12s_B3 --stats <scratch>/bank/bank_R12s_B3/stats_smoke.json \\
      --bank-split Val --smoke --run <scratch>/diff --max-steps 3 --eval-every 3 --log-every 1 --n-content 2 --max-tokens 3000
Interpreter nnunet_v4. Read-only Train (read Val code bank during small test).
"""
import argparse, contextlib, copy, json, math, os, random, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g1_common as C1                                                               # noqa: E402


def pin_device():
    """--gpu N: same as g1_common.pin_gpu; --gpu cpu: hide all GPUs (smoke). Must be before import torch."""
    g = None
    for i, x in enumerate(sys.argv):
        if x == "--gpu" and i + 1 < len(sys.argv):
            g = sys.argv[i + 1]
        elif x.startswith("--gpu="):
            g = x.split("=", 1)[1]
    if g == "cpu" or any(arg in ("-h", "--help") for arg in sys.argv):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""; return "cpu"
    return C1.pin_gpu()


GPU = pin_device() if "torch" not in sys.modules else os.environ.get("CUDA_VISIBLE_DEVICES")   # Device is bound when g4_sample.py is imported
import torch                                                                         # noqa: E402
import torch.nn as nn                                                                # noqa: E402
import g12_common as C2                                                              # noqa: E402
import g1_model as GM                                                                # noqa: E402
import g12_geo as GE                                                                 # noqa: E402 (disable Transformer fast path at import time)
import g13_diff as DF                                                                # noqa: E402 (Sched, ddim_steps reused)
import g4_common as G4                                                               # noqa: E402

TD = DF.TD
NFQ = DF.NFQ
LN2 = math.log(2)


def amp(dev):
    return torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else contextlib.nullcontext()


def fp32(dev):
    return torch.autocast("cuda", enabled=False) if dev.type == "cuda" else contextlib.nullcontext()


# ------------------------------------------------------------------------------------------------
# Denoising network
# ------------------------------------------------------------------------------------------------
class Denoiser(GE.Geo):
    DROP = DF.Denoiser.DROP

    def __init__(self, cfg, D, clip, te_d=256, te_layers=4, te_heads=4, nfq=NFQ, t_sin=64):
        super().__init__(cfg, te_d=te_d, te_layers=te_layers, te_heads=te_heads, readout=False)
        for n in self.DROP:                                                  # Autoregressive dedicated component (same as G1.3)
            delattr(self, n)
        d = cfg.d; self.D = D; self.nfq = nfq; self.t_sin = t_sin
        self.xcfg = dict(D=D, clip=[float(v) for v in clip], te_d=te_d, te_layers=te_layers, te_heads=te_heads, nfq=nfq, t_sin=t_sin)
        self.register_buffer("clip", torch.tensor(self.xcfg["clip"], dtype=torch.float64))
        self.x_in = nn.Sequential(nn.Linear(D * (1 + 2 * nfq), d), nn.GELU(), nn.Linear(d, d))
        self.t_mlp = nn.Sequential(nn.Linear(2 * t_sin, d), nn.GELU(), nn.Linear(d, d)); self.t_blk = nn.ModuleList([nn.Linear(d, d) for _ in self.content])
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, D))
        with torch.no_grad():
            self.head[-1].weight.zero_(); self.head[-1].bias.zero_()

    def forward(self, b, xt, t):
        """b: batch of g4_common.collate; xt (B, T, D) noisy normalized values; t (B,) integer 1..T → v̂ (B, T, D) (fp32, 0 outside mask)."""
        c = self.cfg; nchild, gpar, valid, em = b["nchild"], b["gpar"], b["valid"], b["em"]; B, T = nchild.shape; dev = nchild.device
        pos = torch.arange(T, device=dev)[None].expand(B, T)
        self.set_topology(nchild, b["an"], b["ds"], b.get("addr"))
        nsib = nchild.gather(1, gpar); pend = 1 + (nchild.cumsum(1) - nchild) - pos
        se = self.struct_emb(pos, gpar, b["depth"], b["sib"], nsib, b["rootid"], pend.clamp(min=0))
        br = (valid & (pos > 0))[..., None]; emf = em.float()
        with fp32(dev):
            f = (GM.fourier(xt.float() * emf, self.nfq) * emf[..., None]).flatten(-2)
        ce = self.c_mix(self.x_in(f)) * br                                   # No content at superroot and padding location
        cpar = ce.gather(1, gpar[..., None].expand(B, T, c.d))
        te = self.t_mlp(GM.sincos(t, self.t_sin))
        x = ce + se + self.cond(b["an"], b["ds"])[:, None] + self.par_c(cpar) + te[:, None]
        mask = valid[:, None, None, :]                                       # Full attention: mask only padding positions
        for blk, tl in zip(self.content, self.t_blk):
            x = blk(x + tl(te)[:, None].to(x.dtype), mask=mask)
        with fp32(dev):
            return self.head(self.norm_c(x.float())) * emf


def build(cfg, xcfg, dev):
    return Denoiser(cfg, **xcfg).to(dev)


def load_model(path, dev):
    """→ (EMA-weighted model (eval), TokCodec, checkpoint)."""
    ck = torch.load(path, map_location="cpu", weights_only=False); m = build(GM.Cfg(**ck["cfg"]), ck["xcfg"], dev); m.load_state_dict(ck["model"]); m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, G4.TokCodec.from_dict(ck["codec"]), ck


def to_dev(b, dev):
    out = {}
    for k, v in b.items():
        v = torch.as_tensor(v)
        out[k] = v.to(dev)
    return out


# ------------------------------------------------------------------------------------------------
# forward step, variational upper bound, sampling
# ------------------------------------------------------------------------------------------------
def predict(model, sc, b, x0, t, eps, dev):
    """→ (x_t, v̂, x̂_0), float64; t (B,) integer. x_t is 0 outside the mask."""
    m = b["em"].double(); a = sc.sa[t][:, None, None]; s = sc.sn[t][:, None, None]; xt = (a * x0.double() + s * eps.double()) * m
    with amp(dev):
        vh = model(b, xt.float(), t)
    vh = vh.double()
    return xt, vh, (a * xt - s * vh) * m


def log_cell_prob(lo, hi, mu, sig):
    """Log probability of N(mu, sig²) falling in [lo, hi); right bin flipped to left to avoid 1 - 1 cancellation (float64)."""
    u = (hi - mu) / sig; l = (lo - mu) / sig
    flip = l > 0; u2 = torch.where(flip, -l, u); l2 = torch.where(flip, -u, l)
    lu = torch.special.log_ndtr(u2); ll = torch.special.log_ndtr(l2)
    return lu + torch.log(-torch.expm1((ll - lu).clamp(max=-1e-12)))


@torch.no_grad()
def vlb_batch(model, sc, b, gen, n_strata=32, exact=False):
    """Variational upper bounds per tree (nat), per dimension (B, D): → dict(LT, L0, klA, klB, ne (B, D) effective elements, nb (B)).
    exact: t = 2..T sum; otherwise sample one t per n_strata layer, multiply by layer width."""
    dev = b["nchild"].device; em = b["em"]; m = em.double(); x0 = b["xq"].double() * m; B = x0.shape[0]; T = sc.T
    rnd = lambda: torch.randn(x0.shape, generator=gen, device=dev, dtype=torch.float32)
    abT = sc.ab[T]; LT = (0.5 * (abT * x0 ** 2 + (1 - abT) - 1 - torch.log(1 - abT)) * m).sum(1)
    t1 = torch.ones(B, dtype=torch.long, device=dev); _, _, xh = predict(model, sc, b, x0, t1, rnd(), dev)
    lp = log_cell_prob(b["lo"].double(), b["hi"].double(), xh, torch.sqrt(sc.beta[1]))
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
        _, _, xh = predict(model, sc, b, x0, t, rnd(), dev); se = (((x0 - xh) ** 2) * m).sum(1)
        klA += w * sc.wA[t][:, None] * se; klB += w * (sc.cB[t][:, None] * ne + sc.wB[t][:, None] * se)
    return dict(LT=LT, L0=L0, klA=klA, klB=klB, ne=ne, nb=(b["valid"].sum(1) - 1).double())


@torch.no_grad()
def evaluate(model, sc, codec, trees, batches, dev, seed=1234, n_strata=32, exact=False, per_tree=False):
    """Variational upper bound on holdout set. Main protocol vlb = (L_T + Σ KL_t(β̃) + L_0) sum ÷ branch count (nat/branch); also reported bit/tree (total, geometry, surface) and per anatomy."""
    was = model.training; model.eval(); na = len(C1.AN_ORDER); D = codec.D; gd = torch.as_tensor(codec.geo_dims, device=dev); sd = torch.as_tensor(codec.surf_dims, device=dev)
    S = np.zeros((na, 4, 2)); NB = np.zeros(na); NT = np.zeros(na); NE = np.zeros((na, 2)); rows = {}
    for j, bt in enumerate(batches):
        ts = [trees[i] for i in bt]; b = to_dev(G4.collate(ts, codec, quant=True), dev); gen = torch.Generator(device=dev); gen.manual_seed(seed * 100_003 + j)
        r = vlb_batch(model, sc, b, gen, n_strata, exact)
        v = torch.stack([torch.stack([r[k][:, gd].sum(1), r[k][:, sd].sum(1)], 1) for k in ("LT", "L0", "klA", "klB")], 1).cpu().numpy()   # (B, 4, 2)
        ne = torch.stack([r["ne"][:, gd].sum(1), r["ne"][:, sd].sum(1)], 1).cpu().numpy(); nb = r["nb"].cpu().numpy()
        for x, t in enumerate(ts):
            ai = t["an_idx"]; S[ai] += v[x]; NB[ai] += nb[x]; NT[ai] += 1; NE[ai] += ne[x]
            if per_tree:
                rows[t["uid"]] = dict(an=t["an"], nb=t["n"], **{f"{k}_{g}": float(v[x, i, gi]) for i, k in enumerate(("LT", "L0", "klA", "klB")) for gi, g in enumerate(("geo", "surf"))})
    A = lambda s: s[0] + s[1] + s[2]                                         # (2,) : geometry, surface
    Bv = lambda s: s[0] + s[1] + s[3]

    def summ(s, nb, nt, ne):
        a = A(s); bb = Bv(s)
        return dict(vlb=float(a.sum() / nb), vlb_B=float(bb.sum() / nb), vlb_bits_per_tree=float(a.sum() / nt / LN2), bits_geo_per_tree=float(a[0] / nt / LN2),
                    bits_surf_per_tree=float(a[1] / nt / LN2), bits_geo_per_dim=float(a[0] / max(ne[0], 1) / LN2), bits_surf_per_dim=float(a[1] / max(ne[1], 1) / LN2),
                    L0_per_branch=float(s[1].sum() / nb), LT_per_branch=float(s[0].sum() / nb), klA_per_branch=float(s[2].sum() / nb), n_branch=int(round(nb)), n_tree=int(nt))
    out = dict(summ(S.sum(0), NB.sum(), NT.sum(), NE.sum(0)), exact=bool(exact), n_strata=None if exact else n_strata,
               by_anat={an: summ(S[i], NB[i], NT[i], NE[i]) for i, an in enumerate(C1.AN_ORDER) if NT[i] > 0})
    if per_tree:
        out["rows"] = rows
    if was:
        model.train()
    return out


@torch.no_grad()
def ddim(model, sc, b, xT, steps, known=None, kmask=None, keps=None):
    """DDIM (η = 0). xT (B, T, D) standard normal → standardized x̂_0 (B, T, D), float64; clip each x̂_0 to ±clip.
    known / kmask: given standardized values and "which elements are known" (conditional sampling, replacement method: at each step replace known elements with q(x_t)) | sample (known values) with noise keps fixed,
    Replace known elements of x̂_0 with known values; final known elements = known values). For "given true geometry sample u" and "given u sample geometry"."""
    dev = xT.device; m = b["em"].double(); x = xT.double() * m; B = x.shape[0]; ts = DF.ddim_steps(steps, sc.T); cl = model.clip
    if known is not None:
        known = known.double() * m; kmask = kmask & b["em"]; keps = (keps if keps is not None else torch.zeros_like(known)).double()
    for i, t in enumerate(ts):
        tp = ts[i + 1] if i + 1 < len(ts) else 0; tt = torch.full((B,), t, dtype=torch.long, device=dev)
        if known is not None:
            x = torch.where(kmask, sc.sa[t] * known + sc.sn[t] * keps, x)
        with amp(dev):
            vh = model(b, x.float(), tt)
        a, s = sc.sa[t], sc.sn[t]; x0 = torch.minimum(torch.maximum(a * x - s * vh.double(), -cl), cl)
        if known is not None:
            x0 = torch.where(kmask, known, x0)
        eps = (x - a * x0) / s
        x = (sc.sa[tp] * x0 + sc.sn[tp] * eps) * m
    if known is not None:
        x = torch.where(kmask, known, x)
    return x


@torch.no_grad()
def sample_trees(model, sc, codec, trees, noises, steps, dev, tokens=48_000, known=None, kmask=None, keps=None):
    """trees: g4_common.collate edible trees (using only topology and conditions; known when tok is given); noises: x_T (n + 1, D) of each tree.
    known: None or "tok" (use tok of the tree itself as known value); kmask: (D,) bool, indicating which dimensions are known → [original value token (n + 1, D) float64 (generated in order, rows outside mask are 0)]."""
    out = [None] * len(trees); order = np.argsort([t["n"] for t in trees], kind="stable"); s = 0
    while s < len(order):
        e = s + 1
        while e < len(order) and (e + 1 - s) * (trees[order[e]]["n"] + 1) <= tokens:
            e += 1
        cur = [int(i) for i in order[s:e]]; s = e; ts = [trees[i] for i in cur]; b = to_dev(G4.collate(ts, codec), dev); Tm = b["nchild"].shape[1]
        xT = np.zeros((len(cur), Tm, codec.D), np.float32); ke = np.zeros_like(xT)
        for x, i in enumerate(cur):
            xT[x, :trees[i]["n"] + 1] = noises[i]
            if keps is not None:
                ke[x, :trees[i]["n"] + 1] = keps[i]
        kw = {}
        if known is not None:
            km = torch.as_tensor(np.broadcast_to(np.asarray(kmask, bool), xT.shape).copy(), device=dev)
            kw = dict(known=b["x0"], kmask=km, keps=torch.as_tensor(ke, device=dev))
        x = ddim(model, sc, b, torch.as_tensor(xT, device=dev), steps, **kw).cpu().numpy(); em = b["em"].cpu().numpy()
        for x_, i in enumerate(cur):
            n = trees[i]["n"] + 1; out[i] = codec.inv(x[x_, :n]) * em[x_, :n]
    return out


# ------------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------------
def load_sets(a):
    """→ (training tree, holdout tree, dataset list, TokCodec, description)."""
    stats = G4.jload(a.stats); bank = Path(a.bank) / a.bank_split
    delta = G4.jload(a.delta_json)["delta"] if a.delta_json else None
    codec = G4.TokCodec(stats, a.tail, delta, a.delta_scale)
    if a.bank_split == "Train":
        sp = C1.load_split(); want_tr = {an: list(sp["train"][an]) for an in C1.AN_ORDER}; want_ref = {an: list(sp["sel_ref"][an]) for an in C1.AN_ORDER}
    else:
        assert a.smoke, "--bank-split Val is only for smoke (add --smoke)"
        allu = sorted(p.stem for p in bank.glob("*.npz")); raw = {u: G4.GB.load_tree(bank / f"{u}.npz") for u in allu}
        want_tr = {an: [u for u in allu if raw[u]["anatomy"] == an] for an in C1.AN_ORDER}; want_ref = want_tr
    rng = np.random.default_rng([a.seed, 77]); raw_tr, raw_ref, miss = [], [], 0
    for an in C1.AN_ORDER:
        tu, ru = want_tr[an], want_ref[an]
        if a.limit_per_anat and len(tu) > a.limit_per_anat:
            tu = [tu[i] for i in sorted(rng.choice(len(tu), a.limit_per_anat, replace=False))]
        if a.limit_ref_per_anat and len(ru) > a.limit_ref_per_anat:
            ru = ru[:a.limit_ref_per_anat]
        for us, dst in ((tu, raw_tr), (ru, raw_ref)):
            for u in us:
                p = bank / f"{u}.npz"
                if p.exists():
                    dst.append(G4.GB.load_tree(p))
                else:
                    miss += 1
    if miss and not (a.allow_partial or a.smoke):
        raise SystemExit(f"missing code bank {miss} case (Train code bank not fully output? smoke test can add --allow-partial)")
    ks = {t["k"] for t in raw_tr + raw_ref}; assert ks == {codec.k}, (ks, codec.k)
    ds_names = sorted({t["ds"] for t in raw_tr})
    tr = [G4.prep_tree(t, ds_names) for t in raw_tr]; ref = [G4.prep_tree(t, ds_names) for t in raw_ref]
    return tr, ref, ds_names, codec, dict(n_missing=miss, bank=str(bank))


def clip_of(trees, codec, margin=1.25):
    """Truncation of ŷ_0 during sampling: per dimension = margin × maximum absolute value of the standardized value in that dimension across the training tree."""
    mx = np.zeros(codec.D)
    for t in trees:
        m = G4.elem_mask(t["n"], t["droot"], codec.D); x = np.abs(codec.fwd(t["tok"])) * m; mx = np.maximum(mx, x.max(0))
    return np.maximum(margin * mx, 3.0)


def rng_state():
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, numpy=np.random.get_state(), py=random.getstate())


def set_rng_state(s):
    torch.set_rng_state(s["torch"].cpu())                                    # map_location will move the random number state, and it must be a CPU ByteTensor (same as sb_model.set_rng_state)
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in s["cuda"]])
    np.random.set_state(s["numpy"]); random.setstate(s["py"])


def cmd_bits(a, dev):
    """Holdout set variational upper bound (bits): geometry (z + log s_b) and surface (u) split. Code bank / holdout set rules same as training; codec takes checkpoint (consistent with training)."""
    model, codec, ck = load_model(a.bits, dev); _, ref, ds_names, _, dinfo = load_sets(a); assert ds_names == model.cfg.datasets, "Dataset list does not match checkpoint"
    sc = DF.Sched(dev); rb = C1.make_batches(np.array([t["n"] for t in ref]), a.eval_tokens); t0 = time.monotonic()
    ev = evaluate(model, sc, codec, ref, rb, dev, seed=4321, n_strata=a.n_strata, exact=a.bits_exact, per_tree=True); rows = ev.pop("rows")
    for r in rows.values():
        r["bits_geo_ub"] = (r["LT_geo"] + r["L0_geo"] + r["klA_geo"]) / LN2; r["bits_surf_ub"] = (r["LT_surf"] + r["L0_surf"] + r["klA_surf"]) / LN2
        r["bits_ub"] = r["bits_geo_ub"] + r["bits_surf_ub"]
    med = lambda an, k: float(np.median([r[k] for r in rows.values() if r["an"] == an]))
    out = dict(note="holdout set (sel_ref) per tree −log2 P(classified by grid Δ-quantized [z, log s_b, u]) | Variational upper bound (variant A; noise sampled once per (tree, t)), stochastic estimate of the upper bound."
                    "Topology and scale bits (G1.2 frozen topology segment exact value) See outputs/repr/g1/g12/bits_sel_ref.json.", ckpt=str(a.bits), step=int(ck["step"]), codec=codec.to_dict(),
               exact=bool(a.bits_exact), agg={k: v for k, v in ev.items() if k != "by_anat"}, agg_by_anat=ev["by_anat"],
               median_by_anat={an: {k: med(an, k) for k in ("bits_ub", "bits_geo_ub", "bits_surf_ub")} for an in C1.AN_ORDER if any(r["an"] == an for r in rows.values())},
               rows=rows, data=dinfo, sec=round(time.monotonic() - t0, 1), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    p = a.run / f"bits_{Path(a.bits).stem}.json"; p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["median_by_anat"], ensure_ascii=False), f"→ {p}", flush=True)


# ------------------------------------------------------------------------------------------------
# training
# ------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", required=True, help="Card number, or CPU (smoke)"); ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--bank", type=Path, required=True, help="Code bank directory outputs/gen4/bank_<arm> (containing Train/, Val/, stats.json)")
    ap.add_argument("--stats", type=Path, default=None, help="Default <bank>/stats.json"); ap.add_argument("--bank-split", default="Train", choices=["Train", "Val"])
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--tail", default="asinh", choices=["asinh", "none"]); ap.add_argument("--delta-json", default="", help="{’delta’: [D columns width (original unit)]}; default see --delta-scale")
    ap.add_argument("--delta-scale", type=float, default=0.01, help="Default gap width = this value × Train original value standard deviation (TODO: determined by pre-registration on Val)")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--n-content", type=int, default=12); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--drop", type=float, default=0.1); ap.add_argument("--ds-drop", type=float, default=0.1); ap.add_argument("--ema", type=float, default=0.9999)
    ap.add_argument("--max-tokens", type=int, default=24000); ap.add_argument("--eval-tokens", type=int, default=24000); ap.add_argument("--max-steps", type=int, default=40000)
    ap.add_argument("--eval-every", type=int, default=2000); ap.add_argument("--log-every", type=int, default=20); ap.add_argument("--n-strata", type=int, default=32)
    ap.add_argument("--limit-per-anat", type=int, default=0); ap.add_argument("--limit-ref-per-anat", type=int, default=0); ap.add_argument("--mem-gb", type=float, default=40.0)
    ap.add_argument("--bits", type=Path, default=None, help="Only bits: variational upper bound on holdout set (per tree) at this checkpoint, written as <run>/bits_<checkpoint_name>.json; no training")
    ap.add_argument("--bits-exact", action="store_true", help="--bits at time t = 2..T, calculate all (for counting; otherwise sample by --n-strata stratified)")
    a = ap.parse_args(); a.stats = a.stats or (a.bank / "stats.json")
    dev = torch.device("cpu" if GPU == "cpu" else "cuda:0"); torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed); torch.set_num_threads(4)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory), 0)
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    a.run.mkdir(parents=True, exist_ok=True)
    if a.bits is not None:
        return cmd_bits(a, dev)
    last = a.run / "last.pt"; st = torch.load(last, map_location="cpu", weights_only=False) if (a.resume and last.exists()) else None
    tr, ref, ds_names, codec, dinfo = load_sets(a)
    if st is None:
        cfg = GM.Cfg(drop=a.drop, context="full", anats=list(C1.AN_ORDER), datasets=ds_names, n_content=a.n_content)
        xcfg = dict(D=codec.D, clip=clip_of(tr, codec).tolist(), te_d=256, te_layers=4, te_heads=4, nfq=NFQ, t_sin=64)
    else:
        cfg = GM.Cfg(**st["cfg"]); xcfg = st["xcfg"]; codec = G4.TokCodec.from_dict(st["codec"]); assert cfg.datasets == ds_names, "The dataset list for continued training does not match the code bank"
    sc = DF.Sched(dev); model = build(cfg, xcfg, dev); ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    npar = GM.n_params(model); assert npar <= 30_000_000, npar
    skip = ("e_", "t_depth", "t_ar"); P_ = list(model.named_parameters())
    dec = [p for n, p in P_ if p.ndim >= 2 and not n.startswith(skip)]; nod = [p for n, p in P_ if not (p.ndim >= 2 and not n.startswith(skip))]
    opt = torch.optim.AdamW([dict(params=dec, weight_decay=a.wd), dict(params=nod, weight_decay=0.0)], lr=a.lr, betas=(0.9, 0.95))
    lens = np.array([t["n"] for t in tr]); rb = C1.make_batches(np.array([t["n"] for t in ref]), a.eval_tokens)
    step = 0; epoch = 0; bi0 = 0; best = None; hist = []
    if st is not None:
        model.load_state_dict(st["raw"]); ema.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step, epoch, bi0, best, hist = st["step"], st["epoch"], st["bi"], st["best"], st["hist"]
        if st.get("rng") is not None:
            set_rng_state(st["rng"])
    commit = subprocess.run(["git", "-C", str(C1.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if st is None:
        (a.run / "config.json").write_text(json.dumps(dict(section="EXPERIMENT_LOG §82.42.66 Stage 2 (G4: geometry + surface joint code space diffusion)", cfg=cfg.to_dict(), xcfg=xcfg,
                                                           codec=codec.to_dict(), dims=G4.GB.dim_names(codec.k), stats=str(a.stats), args={k: str(v) for k, v in vars(a).items()},
                                                           n_params=npar, n_train=len(tr), n_ref=len(ref), data=dinfo, gpu=GPU, commit=commit, cmd=" ".join(sys.argv), T=TD,
                                                           schedule="cosine(s=0.008)", target="v", smoke=bool(a.smoke)), indent=1, ensure_ascii=False), encoding="utf-8")
    fh = open(a.run / "train_log.jsonl", "a", encoding="utf-8"); log = lambda **kw: (fh.write(json.dumps(kw, ensure_ascii=False) + "\n"), fh.flush())
    log(kind="resume" if st is not None else "start", step=step, n_params=npar, time=time.strftime("%Y-%m-%d %H:%M:%S"), pid=os.getpid(), gpu=GPU, max_tokens=a.max_tokens)
    print(f"parameter count {npar:,}; D = {codec.D} (k = {codec.k}); training {len(tr)} trees, holdout {len(ref)} trees, starting at {step} Step begins; device {dev}", flush=True)
    model.train(); t0 = time.monotonic(); tl = t0; acc = np.zeros(4); gen = torch.Generator(device=dev); ev = None
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    mem = (lambda: (torch.cuda.max_memory_allocated() / 2 ** 30, torch.cuda.max_memory_reserved() / 2 ** 30)) if dev.type == "cuda" else (lambda: (None, None))

    def save_last(bi):
        tmp = a.run / "last.pt.tmp"
        torch.save(dict(cfg=cfg.to_dict(), xcfg=xcfg, codec=codec.to_dict(), model=ema.state_dict(), raw=model.state_dict(), opt=opt.state_dict(), step=step, epoch=epoch, bi=bi,
                        best=best, hist=hist, n_params=npar, rng=rng_state()), tmp)
        os.replace(tmp, last)

    def save_ckpt(name):
        tmp = a.run / (name + ".tmp")
        torch.save(dict(cfg=cfg.to_dict(), xcfg=xcfg, codec=codec.to_dict(), model=ema.state_dict(), step=step, eval=ev, n_params=npar, weights="EMA"), tmp); os.replace(tmp, a.run / name)
    bi = bi0
    while step < a.max_steps:
        batches = C1.make_batches(lens, a.max_tokens, np.random.default_rng([a.seed, 1, epoch]))
        for bi in range(bi0, len(batches)):
            ts = [tr[i] for i in batches[bi]]; r2 = np.random.default_rng([a.seed, 2, step]); B = len(ts)
            b = to_dev(G4.collate(ts, codec, r2.random(B) < a.ds_drop), dev)
            for gq in opt.param_groups:
                gq["lr"] = C2.lr_at(step, a.lr, a.warmup, a.max_steps)
            tt = 1 + np.floor((r2.permutation(B) + r2.random()) / B * TD).astype(np.int64).clip(0, TD - 1); t = torch.as_tensor(tt, device=dev)   # Stratification within batch
            gen.manual_seed(a.seed * 1_000_003 + step); m = b["em"].float(); x0 = b["x0"] * m; eps = torch.randn(x0.shape, generator=gen, device=dev) * m
            sa = sc.sa[t][:, None, None].float(); sn = sc.sn[t][:, None, None].float(); xt = sa * x0 + sn * eps; v = (sa * eps - sn * x0) * m
            with amp(dev):
                vh = model(b, xt, t)
            ne = float(m.sum()); loss = (((vh.float() - v) ** 2) * m).sum() / ne
            if not torch.isfinite(loss):
                log(kind="stop", step=step, reason="Nonfinite loss"); raise SystemExit("Nonfinite loss")
            opt.zero_grad(set_to_none=True); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
            with torch.no_grad():
                dcy = min(a.ema, (1 + step) / (10 + step))
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(p.detach(), 1 - dcy)
            acc += [float(loss), float((b["valid"].sum() - B).item()), B, 1]
            if step % a.log_every == 0:
                sync(); ma, mr = mem()
                log(kind="train", step=step, epoch=epoch, loss=acc[0] / acc[3], branches_per_step=acc[1] / acc[3], trees_per_step=acc[2] / acc[3], grad_norm=float(gn),
                    sec_per_step=(time.monotonic() - tl) / acc[3], elapsed=time.monotonic() - t0, mem_alloc_gb=ma, mem_reserved_gb=mr)
                print(f"steps {step} loss {acc[0] / acc[3]:.4f} ({acc[2] / acc[3]:.0f} tree / {acc[1] / acc[3]:.0f} (branch per step)", flush=True)
                acc[:] = 0; tl = time.monotonic()
            if step % a.eval_every == 0 or step >= a.max_steps:
                te = time.monotonic(); ev = evaluate(ema, sc, codec, ref, rb, dev, n_strata=a.n_strata); evr = evaluate(model, sc, codec, ref, rb, dev, n_strata=a.n_strata)
                log(kind="eval", step=step, elapsed=time.monotonic() - t0, eval_sec=time.monotonic() - te, weights="EMA", raw_vlb=evr["vlb"], raw_vlb_bits_per_tree=evr["vlb_bits_per_tree"], **ev)
                print(f"steps {step} Holdout variational upper bound (EMA){ev['vlb']:.3f} nat/branch ({ev['vlb_bits_per_tree']:.0f} bit/tree = geometry {ev['bits_geo_per_tree']:.0f} + surface {ev['bits_surf_per_tree']:.0f}; "
                      f"L0 {ev['L0_per_branch']:.2f}); unaveraged weights {evr['vlb']:.3f}", flush=True)
                hist.append(dict(step=step, vlb=ev["vlb"])); name = f"ckpt_{step:06d}.pt"; save_ckpt(name)
                if best is None or ev["vlb"] < best["vlb"]:
                    best = dict(step=step, vlb=ev["vlb"]); shutil.copyfile(a.run / name, a.run / "best.pt.tmp"); os.replace(a.run / "best.pt.tmp", a.run / "best.pt")
                save_last(bi + 1); acc[:] = 0; tl = time.monotonic()
            if step >= a.max_steps:
                break
        else:
            epoch += 1; bi0 = 0; continue
        break
    save_ckpt("final.pt"); save_last(bi + 1)                                  # Leave a continuation state (can later add --max-steps for fine-tuning)
    (a.run / "best.json").write_text(json.dumps(dict(best=best, hist=hist, rule="Every eval-every step, compute variational upper bound (EMA weights, variant A) on holdout set (sel_ref), take the minimum"),
                                                indent=1, ensure_ascii=False), encoding="utf-8")
    log(kind="stop", step=step, reason="Reach fixed step count", elapsed=time.monotonic() - t0, best=best); print(f"Done. Best checkpoint at {best['step']} steps, {best['vlb']:.3f} nat/branch", flush=True)


if __name__ == "__main__":
    main()
