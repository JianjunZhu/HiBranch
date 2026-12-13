#!/usr/bin/env python3
"""G5 Multi-root layout layer (design draft experiments/repr/g5_DESIGN.md v1 §1.3; protocol §82.42.70: model family ≤ 2 tiers, selected by neg-log-likelihood of sel_ref).
ReadOnly Train: training = G1 training set (outputs/repr/g1/split.json's train), early stopping and selection between two tiers = sel_ref; do not read Val / Test.

Object: root token x_r = [z(12), log s_b] (first 13 dimensions of tok from code bank outputs/gen4/bank_R12s_B3/Train, original values).
  Root order: the first root (bitstream first root = generation position 1, its root chord defines pose Fr, its proximal endpoint defines origin o) is always first; the remaining roots are ordered by leaf count from largest to smallest
  (Sort by generation position (parallel). Design note: "Sort by leaf count descending": in the training set, the first root has the highest leaf count ratio—coronary 518/587, liver 84/93, rest all;
  The first root must be generated first (it is a pose anchor, with dimensions 9–11 approximating constants), so it is fixed at the front here (noted for protocol explanation).
  Constant dim: 9–11th dim of first root (P3 − origin) — on training set, per anatomy, check std dev; 3D std dev < 0.05 for anatomy (brain, lung, coronary, liver, mesentery) are masked as constant
  (Take mean of training set (ignoring bits); trachea, aorta are 3D non-constants (std ≈ 1; their root statistics have small sd, normalized to noise); model as usual.
Model: Autoregressive by root. The conditional c_r = [anatomy one-hot, dataset one-hot (21 + "none"), 9 elements of Fr, axis flip flag, log(1 + L_r), log(1 + L_total),
  L_r / L_total, log(1 + root count), one-hot root index (0..5, capped at 5), normalized token of the first root (zero for r = 0), normalized token of the previous root,
  Mean values of standardized tokens generated: log(1 + L_0), log(1 + L_prev) (L = leaf count, topologically derived).
  n_mix = 5 components (TokCodec normalized space), likelihood = g5_torch.mix_logprob_interval on original Δ grid (FREEZE_G4's Δ) interval probability——
  Bit protocol is the same as G4/D/V (original value quantized by Δ into discrete code length). Two tiers:
    ind per dimension independent (given c_r): MLP(c_r) → 13 × 15;
    ar MLP([c_r, x̃_{<j} (others 0), one-hot(j)]) → 15,13 dim parallel computation (teacher-forced).
  MLP: 3 layers × 256, SiLU. Training: Adam 1e-3, cosine to 1e-5, 256 trees per batch, up to 400 epochs; compute exact bits/tree on sel_ref per epoch, stop if no improvement for 40 consecutive epochs, select best model.
  Hyperparams set once, not tuned; train once per tier, select min of (sel_ref bit / tree (all 704 trees)).
Sampling: Layout.load(path, dev).sample_tree(nchild, gpar, pose, an, ds, rng) → (num_root, 13) original values, ordered by generation position 1..num_root; draw continuous values dimensionally from the mixture
  (Standardized space, clipped to ±clip of G4, inverted back to original value and quantized to Δ grid center; last_bits = exact bits (float64) of the actual tree value.
subcommand: fit --variant ind|ar (→ outputs/gen5/rootlayout/<tier>/), select (compare two tiers → outputs/gen5/rootlayout/select.json, link winner as best.pt),
  check (sampling → teacher-forced bit matching + multi-root offset reading). Interpreter nnunet_v4; default CPU.
"""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
if __name__ == "__main__":
    _g = None
    for _i, _x in enumerate(sys.argv):
        if _x == "--gpu" and _i + 1 < len(sys.argv):
            _g = sys.argv[_i + 1]
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if _g in (None, "cpu") else str(_g)
import g4_common as G4                                                               # noqa: E402
import torch                                                                         # noqa: E402
import torch.nn as nn                                                                # noqa: E402
import g5_torch as GT                                                                # noqa: E402

C1 = G4.C1
OUT = ROOT / "outputs/gen5/rootlayout"
BANK = G4.OUT / "bank_R12s_B3" / "Train"
POSE = ROOT / "outputs/gen5/pose/Train.npz"
G4_CFG = G4.OUT / "diff_R12s_B3" / "config.json"
FREEZE_G4 = G4.OUT / "FREEZE_G4.json"
NX = G4.ZD + 1                                                                        # 13-dimensional GenToken
N_MIX, WIDTH, DEPTH = 5, 256, 3
N_RIDX = 6
CONST_DIMS = list(G4.ZROOT)                                                           # 9, 10, 11
CONST_STD = 0.05
LN2 = math.log(2.0)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def g4_codec():
    """G4 frozen codec (mean / std / tail) + FREEZE_G4's Δ (Δ from training config is old value, not used)."""
    cd = json.loads(G4_CFG.read_text())["codec"]; cd = dict(cd, delta=json.loads(FREEZE_G4.read_text())["delta"]["delta"])
    return G4.TokCodec.from_dict(cd), np.asarray(json.loads(G4_CFG.read_text())["xcfg"]["clip"], np.float64)


def leaves_gen(nchild, gpar):
    nchild = np.asarray(nchild); gpar = np.asarray(gpar); n = len(nchild) - 1; lv = np.zeros(n + 1)
    for i in range(n, 0, -1):
        if nchild[i] == 0:
            lv[i] += 1
        lv[gpar[i]] += lv[i]
    return lv


def root_order(L):
    """Root 0 comes first; the rest are ordered by leaf count (descending) and then by position. L: leaf count of each root (by generation position)."""
    rest = sorted(range(1, len(L)), key=lambda r: (-L[r], r))
    return [0] + rest


# ------------------------------------------------------------------------------------------------
# conditional feature
# ------------------------------------------------------------------------------------------------
class Feat:
    def __init__(self, ds_names):
        self.ds_names = list(ds_names); self.n_an = len(C1.AN_ORDER); self.n_ds = len(self.ds_names) + 1
        self.dim = self.n_an + self.n_ds + 9 + 1 + 4 + N_RIDX + 3 * NX + 2

    def row(self, an, ds, Fr, L, order, k, Xs_done):
        """Condition for step k (generating root order[k]): Xs_done: standardized tokens of the k generated roots (in autoregressive order)."""
        f = np.zeros(self.dim, np.float32); o = 0
        f[o + C1.AN_ORDER.index(an)] = 1; o += self.n_an
        f[o + (self.ds_names.index(ds) + 1 if ds in self.ds_names else 0)] = 1; o += self.n_ds
        f[o:o + 9] = np.asarray(Fr, np.float64).reshape(-1); o += 9
        f[o] = float(abs(float(Fr[0][2])) > 0.9); o += 1
        Lr, Lt, R = L[order[k]], float(np.sum(L)), len(L)
        f[o:o + 4] = [math.log1p(Lr), math.log1p(Lt), Lr / max(Lt, 1.0), math.log1p(R)]; o += 4
        f[o + min(k, N_RIDX - 1)] = 1; o += N_RIDX
        if k > 0:
            f[o:o + NX] = Xs_done[0]; f[o + NX:o + 2 * NX] = Xs_done[k - 1]; f[o + 2 * NX:o + 3 * NX] = np.mean(Xs_done[:k], 0)
        o += 3 * NX
        f[o] = math.log1p(L[order[0]]); f[o + 1] = math.log1p(L[order[k - 1]]) if k > 0 else 0.0
        return f


class Net(nn.Module):
    def __init__(self, din, variant):
        super().__init__(); self.variant = variant
        dx = din + (NX + NX if variant == "ar" else 0); dout = 3 * N_MIX * (1 if variant == "ar" else NX)
        L = [];  d = dx
        for _ in range(DEPTH):
            L += [nn.Linear(d, WIDTH), nn.SiLU()]; d = WIDTH
        L.append(nn.Linear(d, dout)); self.mlp = nn.Sequential(*L)
        with torch.no_grad():
            self.mlp[-1].weight.mul_(0.1); self.mlp[-1].bias.zero_()

    def params(self, c, xs=None):
        """c (B, din); xs (B, 13) normalized ground truth (ar teacher forcing) → (B, 13, 3·n_mix)."""
        B = c.shape[0]
        if self.variant == "ind":
            return self.mlp(c).view(B, NX, 3 * N_MIX)
        eye = torch.eye(NX, device=c.device, dtype=c.dtype); low = torch.tril(torch.ones(NX, NX, device=c.device, dtype=c.dtype), -1)   # low[j, i] = 1 when i < j
        xin = xs[:, None, :] * low[None]                                                   # (B, 13, 13): The j-th row contains only x_<j
        inp = torch.cat([c[:, None, :].expand(B, NX, c.shape[1]), xin, eye[None].expand(B, NX, NX)], -1)
        return self.mlp(inp)

    def params_dim(self, c, x_prev, j):
        """ar sampling: parameter of the j-th dimension. x_prev (B, 13) (0 at ≥ j)."""
        B = c.shape[0]; e = torch.zeros(B, NX, device=c.device, dtype=c.dtype); e[:, j] = 1
        if self.variant == "ind":
            return self.mlp(c).view(B, NX, 3 * N_MIX)[:, j]
        return self.mlp(torch.cat([c, x_prev, e], -1))


# ------------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------------
def load_rows(uids, codec, feat, const):
    """→ Root-level arrays: c (N, din), xs (N, 13) normalized grid centers, lo / hi (N, 13), em (N, 13) (False = constant dimension), tree (N,), an (N,)."""
    pz = np.load(POSE); pidx = {u: i for i, u in enumerate(pz["uid"])}
    C, XS, LO, HI, EM, TR, AN, NR = [], [], [], [], [], [], [], []
    for ti, u in enumerate(uids):
        t = G4.GB.load_tree(BANK / f"{u}.npz"); an = t["anatomy"]; R = int(t["nchild"][0]); Fr = pz["Fr"][pidx[u]]
        L = leaves_gen(t["nchild"], t["gpar"])[1:R + 1]; order = root_order(L)
        tok = t["tok"][1:R + 1].astype(np.float64)                                    # Generation position 1..R
        full = np.zeros((R, codec.D)); full[:, :NX] = tok[:, :NX]
        cq, lo, hi = codec.cell(full); cq, lo, hi = cq[:, :NX], lo[:, :NX], hi[:, :NX]
        Xs = [cq[r] for r in order]
        for k, r in enumerate(order):
            C.append(feat.row(an, t["ds"], Fr, L, order, k, Xs)); XS.append(cq[r]); LO.append(lo[r]); HI.append(hi[r])
            em = np.ones(NX, bool)
            if k == 0 and const.get(an) is not None:
                em[CONST_DIMS] = False
            EM.append(em); TR.append(ti); AN.append(C1.AN_ORDER.index(an)); NR.append(R)
    f = lambda v, dt: np.asarray(v, dt)
    return dict(c=f(C, np.float32), xs=f(XS, np.float64), lo=f(LO, np.float64), hi=f(HI, np.float64), em=f(EM, bool), tree=f(TR, np.int64), an=f(AN, np.int64),
                nroot=f(NR, np.int64), n_tree=len(uids))


def const_values(uids, codec):
    """Anatomy: Training set mean/std of the first root, dimensions 9–11 (original values); mark as constant if all 3D std < CONST_STD."""
    acc = {}
    for u in uids:
        t = G4.GB.load_tree(BANK / f"{u}.npz"); acc.setdefault(t["anatomy"], []).append(t["tok"][1, CONST_DIMS])
    out, stat = {}, {}
    for an, v in acc.items():
        v = np.asarray(v, np.float64); m, s = v.mean(0), v.std(0); stat[an] = dict(mean=m.round(5).tolist(), std=s.round(5).tolist())
        out[an] = m.tolist() if (s < CONST_STD).all() else None
    return out, stat


def tree_bits(net, D, dev, bs=4096):
    """→ exact bits (float64) per tree."""
    lp = []
    with torch.no_grad():
        for i in range(0, len(D["c"]), bs):
            c = torch.as_tensor(D["c"][i:i + bs], device=dev); xs = torch.as_tensor(D["xs"][i:i + bs], device=dev, dtype=torch.float32)
            par = net.params(c, xs)
            l = GT.mix_logprob_interval(par, torch.as_tensor(D["lo"][i:i + bs], device=dev), torch.as_tensor(D["hi"][i:i + bs], device=dev), N_MIX,
                                        em=torch.as_tensor(D["em"][i:i + bs], device=dev))
            lp.append(l.sum(-1).cpu().numpy())
    lp = np.concatenate(lp); return -np.bincount(D["tree"], weights=lp, minlength=D["n_tree"]) / LN2


def ds_names_g4():
    return list(json.loads(G4_CFG.read_text())["cfg"]["datasets"])


def cmd_fit(a):
    t0 = time.time(); torch.manual_seed(20261022); np.random.seed(20261022); torch.set_num_threads(a.threads)
    dev = torch.device("cuda:0" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu")
    sp = C1.load_split(); tr = [u for an in C1.AN_ORDER for u in sp["train"][an]]; te = [u for an in C1.AN_ORDER for u in sp["sel_ref"][an]]
    codec, clip = g4_codec(); feat = Feat(ds_names_g4()); const, cstat = const_values(tr, codec)
    Dtr = load_rows(tr, codec, feat, const); Dte = load_rows(te, codec, feat, const)
    out = OUT / a.variant; out.mkdir(parents=True, exist_ok=True)
    net = Net(feat.dim, a.variant).to(dev); opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    # Batch = tree (the root of the same tree is in the same batch)
    tids = np.arange(Dtr["n_tree"]); rows_of = [np.where(Dtr["tree"] == i)[0] for i in tids]
    nb = math.ceil(len(tids) / a.batch); total = a.epochs * nb; sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total, eta_min=a.lr * 1e-2)
    T = lambda k, D, idx, dt=torch.float32: torch.as_tensor(D[k][idx], device=dev, dtype=dt)
    best, bad, log = (np.inf, -1), 0, []; rng = np.random.default_rng(20261022); step = 0
    for ep in range(a.epochs):
        net.train(); perm = rng.permutation(tids); tl = 0.0
        for b in range(nb):
            idx = np.concatenate([rows_of[i] for i in perm[b * a.batch:(b + 1) * a.batch]])
            par = net.params(T("c", Dtr, idx), T("xs", Dtr, idx))
            lp = GT.mix_logprob_interval(par, T("lo", Dtr, idx, torch.float64), T("hi", Dtr, idx, torch.float64), N_MIX, em=T("em", Dtr, idx, torch.bool))
            loss = -lp.sum() / len(perm[b * a.batch:(b + 1) * a.batch]) / LN2                # bit / tree
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sched.step(); step += 1; tl += float(loss)
        net.eval(); bt = tree_bits(net, Dte, dev); v = float(bt.mean()); log.append(dict(epoch=ep, step=step, train_bits_per_tree=tl / nb, sel_ref_bits_per_tree=v))
        if v < best[0] - 1e-6:
            best = (v, ep); bad = 0; torch.save(dict(net=net.state_dict(), variant=a.variant, din=feat.dim, ds_names=feat.ds_names, const=const, epoch=ep, step=step,
                                                    sel_ref_bits_per_tree=v, codec=codec.to_dict(), clip=clip.tolist()), out / "best.pt")
        else:
            bad += 1
        if ep % 10 == 0 or bad == 0:
            print(f"[rootlayout {a.variant}] wheel {ep} training {tl / nb:.3f} sel_ref {v:.3f} bit/tree (optimal {best[0]:.3f} @ {best[1]})", flush=True)
        if bad >= a.patience:
            break
    torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep, step=step, rng_np=rng.bit_generator.state,
                    rng_torch=torch.get_rng_state(), variant=a.variant), out / "last.pt")
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False); net.load_state_dict(ck["net"]); net.eval()
    bt = tree_bits(net, Dte, dev); multi = np.array([int((Dte["tree"] == i).sum()) >= 2 for i in range(Dte["n_tree"])])
    an_of = np.array([C1.AN_ORDER[Dte["an"][Dte["tree"] == i][0]] for i in range(Dte["n_tree"])])
    res = dict(section="EXPERIMENT_LOG §82.42.71: G5 Multi-root Layout Layer (Design Draft v1 §1.3)", variant=a.variant, script_sha256=sha(__file__), best_epoch=int(ck["epoch"]),
               best_step=int(ck["step"]), stopped_epoch=ep, sel_ref_bits_per_tree=float(bt.mean()), sel_ref_bits_per_tree_multi=float(bt[multi].mean()),
               n_multi=int(multi.sum()), n_tree=int(len(bt)), n_root_train=int(len(Dtr["c"])), n_root_sel_ref=int(len(Dte["c"])),
               bits_by_anat={an: dict(mean=float(bt[an_of == an].mean()), mean_multi=float(bt[(an_of == an) & multi].mean()) if ((an_of == an) & multi).any() else None,
                                      n=int((an_of == an).sum()), n_multi=int(((an_of == an) & multi).sum())) for an in C1.AN_ORDER},
               const_dims=dict(dims=CONST_DIMS, rule=f"first root: training set anatomy-wise 3D standard deviation all < {CONST_STD}", values=const, train_stats=cstat),
               hyper=dict(n_mix=N_MIX, width=WIDTH, depth=DEPTH, lr=a.lr, batch_trees=a.batch, epochs_max=a.epochs, patience=a.patience),
               n_params=int(sum(p.numel() for p in net.parameters())), best_sha256=sha(out / "best.pt"), last_sha256=sha(out / "last.pt"),
               wall_s=round(time.time() - t0, 1), device=str(dev), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "fit.json").write_text(json.dumps(res, indent=1, ensure_ascii=False)); (out / "train_log.jsonl").write_text("\n".join(json.dumps(x) for x in log))
    print(json.dumps({k: v for k, v in res.items() if k not in ("const_dims",)}, ensure_ascii=False, indent=1))


def cmd_select(a):
    r = {v: json.loads((OUT / v / "fit.json").read_text()) for v in ("ind", "ar") if (OUT / v / "fit.json").exists()}
    win = min(r, key=lambda v: r[v]["sel_ref_bits_per_tree"])
    out = dict(rule="Two tiers (ind / ar) take the smaller value based on sel_ref precision bit / tree (all 704 trees); early stopping also uses sel_ref (same as topology prior approach)", chosen=win,
               sel_ref_bits_per_tree={v: x["sel_ref_bits_per_tree"] for v, x in r.items()}, sel_ref_bits_per_tree_multi={v: x["sel_ref_bits_per_tree_multi"] for v, x in r.items()},
               best_sha256={v: x["best_sha256"] for v, x in r.items()}, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    (OUT / "select.json").write_text(json.dumps(out, indent=1, ensure_ascii=False)); print(json.dumps(out, ensure_ascii=False, indent=1))


# ------------------------------------------------------------------------------------------------
# Sampling (bank usage)
# ------------------------------------------------------------------------------------------------
class Layout:
    def __init__(self, ck, dev, path):
        self.dev = dev; self.feat = Feat(ck["ds_names"]); self.net = Net(ck["din"], ck["variant"]).to(dev); self.net.load_state_dict(ck["net"]); self.net.eval()
        self.codec = G4.TokCodec.from_dict(ck["codec"]); self.clip = np.asarray(ck["clip"], np.float64)[:NX]; self.const = ck["const"]; self.variant = ck["variant"]
        self.path = str(path); self.sha256 = sha(path); self.last_bits = None

    @classmethod
    def load(cls, path=None, dev=None):
        if path is None:
            path = OUT / json.loads((OUT / "select.json").read_text())["chosen"] / "best.pt"
        return cls(torch.load(path, map_location="cpu", weights_only=False), dev or torch.device("cpu"), path)

    def info(self):
        return dict(variant=self.variant, path=self.path, sha256=self.sha256, section="§82.42.71 (g5_rootlayout.py)")

    @torch.no_grad()
    def sample_tree(self, nchild, gpar, pose, an, ds, rng):
        R = int(nchild[0]); L = leaves_gen(nchild, gpar)[1:R + 1]; order = root_order(L); D = self.codec.D
        Xs_done, raw = [], np.zeros((R, NX)); bits = 0.0
        mean, std, delta = (np.asarray(v, np.float64)[:NX] for v in (self.codec.mean, self.codec.std, self.codec.delta))
        for k, r in enumerate(order):
            c = torch.as_tensor(self.feat.row(an, ds, pose["Fr"], L, order, k, Xs_done)[None], device=self.dev)
            xs = np.zeros(NX); xr = np.zeros(NX)
            cst = (k == 0 and self.const.get(an) is not None)
            for j in range(NX):
                if cst and j in CONST_DIMS:
                    xr[j] = self.const[an][CONST_DIMS.index(j)]; xr[j] = np.round(xr[j] / delta[j]) * delta[j]
                    full = np.zeros(D); full[j] = xr[j]; xs[j] = self.codec.fwd(full)[j]; continue
                p = self.net.params_dim(c, torch.as_tensor(xs[None], device=self.dev, dtype=torch.float32), j)[0].double().cpu().numpy()
                lw, mu, ls = p[:N_MIX], p[N_MIX:2 * N_MIX], np.clip(p[2 * N_MIX:], GT.LS_MIN, GT.LS_MAX)
                w = np.exp(lw - lw.max()); w /= w.sum(); kk = int(rng.choice(N_MIX, p=w)); u = min(max(rng.random(), 1e-12), 1 - 1e-12)
                y = float(np.clip(mu[kk] + math.exp(ls[kk]) * math.log(u / (1 - u)), -self.clip[j], self.clip[j]))
                full = np.zeros(D); full[j] = y; v = self.codec.inv(full)[j]; v = np.round(v / delta[j]) * delta[j]       # Quantized to Δ grid center
                full = np.zeros(D); full[j] = v; cq, lo, hi = self.codec.cell(full); xs[j] = cq[j]; xr[j] = v
                bits -= float(GT.mix_logprob_interval(torch.as_tensor(p[None]), torch.as_tensor([lo[j]]), torch.as_tensor([hi[j]]), N_MIX)[0]) / LN2
            raw[r] = xr; Xs_done.append(xs.copy())
        self.last_bits = bits
        return raw


def cmd_check(a):
    """Sampling → enforce teacher-recomputed bit kernel check; descriptive reading: relative offset modulus of the r-th root start (r ≥ 1) from the 0-th root start (local coordinate, mm) W1, generated vs. real."""
    from scipy.stats import wasserstein_distance as W
    dev = torch.device("cpu"); lay = Layout.load(a.ckpt, dev); sp = C1.load_split(); pz = np.load(POSE); pidx = {u: i for i, u in enumerate(pz["uid"])}
    codec = lay.codec; feat = lay.feat; rng = np.random.default_rng(20261022); out = {}; dmax = 0.0
    for an in C1.AN_ORDER:
        offs_g, offs_r, n = [], [], 0
        for u in sp["sel_ref"][an]:
            t = G4.GB.load_tree(BANK / f"{u}.npz"); R = int(t["nchild"][0])
            if R < 2 or (a.limit and n >= a.limit):
                continue
            n += 1; Fr = pz["Fr"][pidx[u]]; pose = dict(Fr=Fr)
            raw = lay.sample_tree(t["nchild"], t["gpar"], pose, an, t["ds"], rng)
            # Teacher forced validation (same protocol as load_rows)
            L = leaves_gen(t["nchild"], t["gpar"])[1:R + 1]; order = root_order(L); full = np.zeros((R, codec.D)); full[:, :NX] = raw
            cq, lo, hi = codec.cell(full); Xs = [cq[r, :NX] for r in order]; tb = 0.0
            for k, r in enumerate(order):
                c = torch.as_tensor(feat.row(an, t["ds"], Fr, L, order, k, Xs)[None]); em = np.ones(NX, bool)
                if k == 0 and lay.const.get(an) is not None:
                    em[CONST_DIMS] = False
                par = lay.net.params(c, torch.as_tensor(cq[r, :NX][None], dtype=torch.float32))
                tb -= float(GT.mix_logprob_interval(par, torch.as_tensor(lo[r, :NX][None]), torch.as_tensor(hi[r, :NX][None]), N_MIX, em=torch.as_tensor(em[None])).sum()) / LN2
            dmax = max(dmax, abs(tb - lay.last_bits))
            # Offset: root token enters real code, decode root's P3 (local coordinates)
            par_s = t["par"].astype(np.int64); ro = np.where(par_s < 0)[0]
            for src, acc in ((t["tok"][1:R + 1, :NX], offs_r), (raw, offs_g)):
                z = t["z"].astype(np.float32).copy(); sb = t["sb"].astype(np.float64).copy()
                z[ro] = np.asarray(src[:, :G4.ZD], np.float32); sb[ro] = np.exp(np.asarray(src[:, G4.ZD], np.float64)).astype(np.float32).astype(np.float64)
                z[np.ix_(par_s >= 0, CONST_DIMS)] = 0
                Dc = G4.RN.decode(z, par_s, sb, an, G4.VARIANT).reshape(-1, 4, 3); P3 = Dc[ro, 3]
                acc += np.linalg.norm(P3[1:] - P3[0], axis=1).tolist()
        if n:
            out[an] = dict(n_tree=n, n_off=len(offs_g), off_mm_p50_gen=round(float(np.median(offs_g)), 2), off_mm_p50_real=round(float(np.median(offs_r)), 2),
                           off_W1_mm=round(float(W(offs_g, offs_r)), 2))
            print(an, out[an], flush=True)
    res = dict(max_abs_bits_sample_vs_teacher=dmax, by_anat=out, note="offset = distance from root P3 at rank r ≥ 1 to root P3 at rank 0 (local coordinates; other branch codes are actual values; only root token is replaced); descriptive")
    (OUT / "check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False)); print("Sample cumulative vs. teacher-forced bit maximum difference", dmax)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fit"); s.add_argument("--variant", required=True, choices=["ind", "ar"]); s.add_argument("--gpu", default="cpu")
    s.add_argument("--lr", type=float, default=1e-3); s.add_argument("--batch", type=int, default=256); s.add_argument("--epochs", type=int, default=400)
    s.add_argument("--patience", type=int, default=40); s.add_argument("--threads", type=int, default=16)
    sub.add_parser("select")
    s = sub.add_parser("check"); s.add_argument("--ckpt", default=None); s.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); {"fit": cmd_fit, "select": cmd_select, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
