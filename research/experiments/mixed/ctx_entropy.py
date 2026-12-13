#!/usr/bin/env python3
"""Contextual entropy model of shape code (EXPERIMENT_LOG §82.31).

Branch code S (branch × 6 control points × 8D): each dimension sampled from discrete Laplace(μ, b), (μ, log b) = MLP(context), autoregressive across dimensions within the same control point (§82.31.1).
Context uses only quantities available in the decoding end; encoder and decoder are bit-aligned:
  anatomy, k (one-hot); topology (depth, child_branch_count, subtree_size, is_root);
  Branch geometry (length, average radius, length/radius, end radii, log): from geometry bitstream's integers (latent code yq, gain symbol, parent pointer)
    float64 CPU forward computation for weaving decoder, no floating-point geometry on GPU;
  this branch's first two control points, parent branch's all six control points, this control point's already solved first d dimensions (and d's one-hot).
Encoding order: parent before child, level-by-level; within layer k = 0...5, d = 0...7 in batches; MLP uses float64 CPU; fork code and FiLM still use P_v1 (§82.29).
Real bitstream: constriction QuantizedLaplace (±255), per-case decode kernel verification; (μ, b) initially placed on fixed lattice (§82.31.3), encoding/decoding single-threaded, decoder independently re-computes geometry features.

Subcommands
  train --runs <Train run directory...>: read symbol and geometry bitstreams integers → sample → training (holdout 10% per case early stopping; width 128/256 selected by holdout NLL)
  code --run <Val run directory>: per-case true encoding + decoding verification, paired with true bytes (run's rc field) of the same symbols under P_v1
  summary: aggregate output of code
"""
import argparse, copy, glob, json, math, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/pylibs"))
sys.path.insert(0, str(ROOT / "experiments/mixed"))
import entropy_model as EM                                            # noqa: E402
from build_bank import ANATOMY                                        # noqa: E402
from common import load_rep                                           # noqa: E402
from curve_basis import design                                        # noqa: E402
from geo_bitstream import addr_matrix, depth_levels, gain_value      # noqa: E402

NK, D = 6, 8
SUP = 255
B_MIN = 0.02
LN2 = math.log(2.0)


# ------------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------------
def load_run(run, q="0.1"):
    """→ [dict(uid, ds, an, S, J, F, par, yq, k, rc)]; only cases with integer geometry bitstream."""
    rows = {}
    for f in sorted(glob.glob(str(Path(run) / "val_s*.jsonl"))):
        for l in open(f):
            r = json.loads(l); rows[r["uid"]] = r
    out, miss = [], 0
    for u, r in sorted(rows.items()):
        if "error" in r or "shape_codec" not in r or q not in r["shape_codec"]["res"]:
            continue
        e = r["shape_codec"]; fp = Path(e["res"][q]["sym_file"]); fp = fp if fp.is_absolute() else ROOT / fp
        z = np.load(fp)
        if "geo_yq" not in z.files:
            miss += 1; continue
        s = z["sym"].astype(np.int64); nb, nj = e["n_branch"], e["n_junc"]
        out.append(dict(uid=u, ds=u.split("__")[0], an=ANATOMY[u.split("__")[0]], S=s[:nb * NK * D].reshape(nb, NK, D),
                        J=s[nb * NK * D:].reshape(nj, D), F=z["sym_film"].astype(np.int64) if "sym_film" in z.files else None,
                        par=z["geo_par"].astype(np.int64), yq=z["geo_yq"].astype(np.int64), k=z["geo_k"].astype(np.int64),
                        rc=e["res"][q].get("rc"), geo_bytes=e.get("geo_bytes")))
    if miss:
        print(f"  {run}: {miss} Example has no geometry bitstream integer, skip", flush=True)
    return out


class GeoFeat:
    """geometry bitstream integer → branch geometry features (float64 CPU forward, encoding and decoding ends share same computation)."""

    def __init__(self, codec, stats, cfg):
        self.c64 = copy.deepcopy(codec).double().cpu().eval()
        self.stats, self.cfg = stats, cfg

    @torch.no_grad()
    def __call__(self, c):
        an, par, yq = c["an"], c["par"], c["yq"]; nb = len(par)
        rep = load_rep(c["uid"], self.c64.rep_version)             # Only take the order and base (per anatomy fixed)
        gh = gain_value(self.cfg, an, c["k"] if self.cfg["gain"]["kind"] in ("branch", "tree") else None, nb)
        A = torch.as_tensor(addr_matrix(par), dtype=torch.float64)[None]
        out = self.c64.decode(torch.as_tensor(yq, dtype=torch.float64)[None], torch.as_tensor(gh, dtype=torch.float64).view(1, -1, 1),
                              A, torch.ones(1, nb, dtype=torch.bool), an)
        s = self.stats[an]; v = out[0].numpy() * np.asarray(s["sd"], np.float64) + np.asarray(s["mu"], np.float64)
        deg, rdeg, basis = rep["deg"], rep["rdeg"], rep["basis"]; cd = 3 * (deg + 1)
        t = np.linspace(0.0, 1.0, 32); Ac, Ar = design(t, deg, basis), design(t, rdeg, basis)
        cur = v[:, :cd].reshape(nb, deg + 1, 3); rp = v[:, cd:]
        L = np.array([np.linalg.norm(np.diff(Ac @ cur[i], axis=0), axis=1).sum() for i in range(nb)])
        Rr = np.exp(np.clip(rp @ Ar.T, -6.0, 6.0)); R = Rr.mean(1)
        return np.stack([np.log(L + 1e-3), np.log(R), np.log(L / R + 1e-3), np.log(Rr[:, 0]), np.log(Rr[:, -1])], 1)


def topo_feat(par):
    A = addr_matrix(par)
    return np.stack([A[:, 0] / 16.0, np.minimum(A[:, 2], 6) / 4.0, np.log1p(A[:, 3]) / 6.0, (par < 0).astype(np.float64)], 1)


ANS = sorted(set(ANATOMY.values()))


N_IN = len(ANS) + NK + 4 + 5 + 2 * D + NK * D + 2 * D


def features(an, k, rows, par, S, topo, geo, gstat, d):
    """context of the k-th control point in dimension d of these branches (S reads only causal part: control points in this branch < k, dimensions in this control point < d, all parent branches)."""
    m = len(rows); X = np.zeros((m, N_IN))
    X[:, ANS.index(an)] = 1.0; X[:, len(ANS) + k] = 1.0; o = len(ANS) + NK
    X[:, o:o + 4] = topo[rows]; o += 4
    X[:, o:o + 5] = (geo[rows] - gstat[0]) / gstat[1]; o += 5
    if k >= 1:
        X[:, o:o + D] = S[rows, k - 1] / 4.0
    o += D
    if k >= 2:
        X[:, o:o + D] = S[rows, k - 2] / 4.0
    o += D
    p = par[rows]; hp = p >= 0
    X[hp, o:o + NK * D] = S[p[hp]].reshape(int(hp.sum()), NK * D) / 4.0; o += NK * D
    X[:, o + d] = 1.0; o += D                                          # §82.31.1: Dimension-wise Autoregressive
    if d >= 1:
        X[:, o:o + d] = S[rows, k, :d] / 4.0
    return X


def dl_bits(y, mu, b):
    """Discrete Laplace's −log2 P (torch; protocol matching constriction, clip probability at 2^-24)."""
    def cdf(x):
        return torch.where(x < 0, 0.5 * torch.exp(x.clamp(max=0) / b), 1 - 0.5 * torch.exp(-x.clamp(min=0) / b))
    return -torch.log2((cdf(y + 0.5 - mu) - cdf(y - 0.5 - mu)).clamp(min=2.0 ** -24))


class Net(torch.nn.Module):
    def __init__(self, d_in, H):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(d_in, H), torch.nn.GELU(), torch.nn.Linear(H, H), torch.nn.GELU(),
                                     torch.nn.Linear(H, 2))

    def forward(self, x):
        o = self.f(x)
        return o[:, 0], torch.exp(o[:, 1]).clamp(min=B_MIN)


# ------------------------------------------------------------------------------------------------
# training
# ------------------------------------------------------------------------------------------------
def build(cases, geos, gstat):
    X, Y, W = [], [], []
    for ci, (c, g) in enumerate(zip(cases, geos)):
        tp = topo_feat(c["par"]); rows = np.arange(len(c["par"]))
        Sf = c["S"].astype(np.float64)
        for k in range(NK):
            for d in range(D):
                X.append(features(c["an"], k, rows, c["par"], Sf, tp, g, gstat, d)); Y.append(c["S"][:, k, d]); W.append(np.full(len(rows), ci))
    return (torch.tensor(np.concatenate(X), dtype=torch.float32), torch.tensor(np.concatenate(Y), dtype=torch.float32), np.concatenate(W))


def pick_device(want, need_gb):
    """auto: the GPU among 4–7 with the most available VRAM and ≥ need_gb, otherwise CPU; falls back to CPU if the specified GPU's VRAM is insufficient."""
    if want == "cpu":
        return want
    import subprocess
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    free = {int(i): (int(t) - int(u)) / 1024 for i, u, t in (l.split(",") for l in out.strip().splitlines()) if 4 <= int(i) <= 7}
    if want.startswith("cuda:"):
        g = int(want.split(":")[1]); return want if free.get(g, 0) >= need_gb else "cpu"
    g = max(free, key=free.get) if free else None
    return f"cuda:{g}" if g is not None and free[g] >= need_gb else "cpu"


def cmd_train(a):
    from evaluate import load_codec
    from geo_bitstream import load_cfg
    torch.set_num_threads(a.threads)
    codec, stats = load_codec(a.codec, torch.device("cpu")); cfg = load_cfg(a.geo_cfg, codec); GF = GeoFeat(codec, stats, cfg)
    cases = [c for r in a.runs for c in load_run(r)]
    t0 = time.monotonic(); geos = [GF(c) for c in cases]
    print(f"Train {len(cases)} Example ({len({c['ds'] for c in cases})} (a dataset), geometry features {time.monotonic() - t0:.0f}s", flush=True)
    G = np.concatenate(geos); gstat = (G.mean(0), G.std(0) + 1e-6)
    X, Y, W = build(cases, geos, gstat)
    rng = np.random.default_rng(0); hold = set(rng.choice(len(cases), max(1, len(cases) // 10), replace=False).tolist())
    mt = torch.tensor([w not in hold for w in W]); mh = ~mt
    dev = torch.device(pick_device(a.device, need_gb=3 * X.numel() * 4 / 2 ** 30 + 2)); Xd, Yd = X.to(dev), Y.to(dev); res = {}
    print(f"samples {len(X)}, features {X.shape[1]}, device {dev}", flush=True)
    for H in (128, 256):
        torch.manual_seed(0); net = Net(X.shape[1], H).to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3)
        best, bad = (float("inf"), None, -1), 0; idx_t = torch.nonzero(mt).squeeze(1).to(dev); idx_h = torch.nonzero(mh).squeeze(1).to(dev)
        for ep in range(a.epochs):
            net.train(); perm = idx_t[torch.randperm(len(idx_t), device=dev)]
            for i in range(0, len(perm), 4096):
                j = perm[i:i + 4096]; mu, b = net(Xd[j]); loss = dl_bits(Yd[j], mu, b).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                mu, b = net(Xd[idx_h]); h = float(dl_bits(Yd[idx_h], mu, b).mean())
            if h < best[0]:
                best, bad = (h, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, ep), 0
            else:
                bad += 1
                if bad >= a.patience:
                    break
        res[H] = best
        print(f"  width {H}: holdout {best[0]:.4f} bits/symbol (index {best[2]} best epoch)", flush=True)
    H = min(res, key=lambda h: res[h][0])
    torch.save(dict(state=res[H][1], H=H, d_in=int(X.shape[1]), gstat=[g.tolist() for g in gstat], anats=ANS,
                    held_out_bits={int(h): float(v[0]) for h, v in res.items()}, n_cases=len(cases), runs=[str(r) for r in a.runs],
                    hold=sorted(int(x) for x in hold), codec=str(a.codec), geo_cfg=str(a.geo_cfg), section="EXPERIMENT_LOG §82.31"), a.out)
    print(f"selected width {H} → {a.out}")


# ------------------------------------------------------------------------------------------------
# real bitstream
# ------------------------------------------------------------------------------------------------
class Coder:
    def __init__(self, ck, prior):
        self.net = Net(ck["d_in"], ck["H"]); self.net.load_state_dict(ck["state"]); self.net = self.net.double().eval()
        self.gstat = (np.asarray(ck["gstat"][0]), np.asarray(ck["gstat"][1])); self.prior = prior

    @torch.no_grad()
    def params(self, X):
        mu, b = self.net(torch.as_tensor(X, dtype=torch.float64))
        return EM.qparams(mu.numpy(), b.numpy())                       # §82.31.3: Gridization

    def encode(self, c, geo):
        import constriction
        M = constriction.stream.model; Lq = M.QuantizedLaplace(-SUP, SUP); enc = constriction.stream.queue.RangeEncoder()
        S, par, an = c["S"], c["par"], c["an"]; tp = topo_feat(par); Sf = S.astype(np.float64); ib = 0.0
        if np.abs(S).max(initial=0) > SUP or np.abs(c["J"]).max(initial=0) > SUP:
            raise ValueError("Symbol exceeds support")
        for rows in depth_levels(par):
            for k in range(NK):
                for d in range(D):
                    mu, b = self.params(features(an, k, rows, par, Sf, tp, geo, self.gstat, d))
                    y = S[rows, k, d]; enc.encode(y.astype(np.int32), Lq, mu, b)
                    ib += float(dl_bits(torch.as_tensor(y, dtype=torch.float64), torch.as_tensor(mu), torch.as_tensor(b)).sum())
        rest, sc = self._rest(c)
        if len(rest):
            enc.encode(rest.astype(np.int32), Lq, np.zeros(len(rest)), sc)
            ib += EM.ideal_bits(rest, sc)
        return enc.get_compressed(), ib / 8.0

    def _rest(self, c):
        """Split code + FiLM symbol with P_v1 scale (same protocol as §82.29)."""
        nb, nj = len(c["S"]), len(c["J"]); F = c["F"]
        cls = EM.classes(nb, nj, NK - 1, D, None if F is None else F.shape)
        sc = EM.scales_for(self.prior, c["an"], cls)[nb * NK * D:]
        rest = np.concatenate([c["J"].reshape(-1)] + ([] if F is None else [F.reshape(-1)]))
        return rest, sc

    def decode(self, words, c, geo):
        """Only use quantities available at the decoder: bitstream, topology (parent pointers), geometric features, anatomy, branching number, and FiLM shape."""
        import constriction
        M = constriction.stream.model; Lq = M.QuantizedLaplace(-SUP, SUP); dec = constriction.stream.queue.RangeDecoder(words)
        par, an = c["par"], c["an"]; nb = len(par); tp = topo_feat(par); Sd = np.zeros((nb, NK, D))
        for rows in depth_levels(par):
            for k in range(NK):
                for d in range(D):
                    mu, b = self.params(features(an, k, rows, par, Sd, tp, geo, self.gstat, d))
                    Sd[rows, k, d] = dec.decode(Lq, mu, b)
        _, sc = self._rest(c)
        rest = dec.decode(Lq, np.zeros(len(sc)), sc) if len(sc) else np.zeros(0, np.int64)
        return Sd.astype(np.int64), rest


def cmd_code(a):
    from evaluate import load_codec
    from geo_bitstream import load_cfg
    torch.set_num_threads(1)                                            # §82.31.3: Codec single-threaded, fixed computation order
    codec, stats = load_codec(a.codec, torch.device("cpu")); cfg = load_cfg(a.geo_cfg, codec); GF = GeoFeat(codec, stats, cfg)
    ck = torch.load(a.model, map_location="cpu", weights_only=False); coder = Coder(ck, EM.load(a.prior))
    cases = load_run(a.run); cases = [c for i, c in enumerate(cases) if i % a.shards == a.shard]
    a.out.parent.mkdir(parents=True, exist_ok=True); t0 = time.monotonic()
    with open(a.out, "w") as fh:
        for c in cases:
            try:
                geo = GF(c); words, ideal = coder.encode(c, geo)
                Sd, rest = coder.decode(words, c, GF(c))                 # Decoder independently recomputes geometry features from integer geometry bitstream
                r0, _ = coder._rest(c)
                ok = bool(np.array_equal(Sd, c["S"]) and np.array_equal(rest, r0))
                row = dict(uid=c["uid"], ds=c["ds"], bytes=int(words.nbytes), ideal=ideal, ok=ok,
                           pv1=(c["rc"]["code"] + c["rc"].get("film", 0)) if c.get("rc") else None,
                           pv1_ok=c["rc"]["ok"] if c.get("rc") else None, geo_bytes=c.get("geo_bytes"), nb=len(c["S"]))
            except Exception as e:
                row = dict(uid=c["uid"], error=repr(e)[:300])
            fh.write(json.dumps(row) + "\n"); fh.flush()
    print(f"{a.run} index {a.shard}/{a.shards} shard {len(cases)} Example ({time.monotonic() - t0:.0f}s)→ {a.out}")


def cmd_summary(a):
    rows = {}
    for p in a.runs:
        for l in open(p):
            r = json.loads(l); rows[r["uid"]] = r
    err = [u for u, r in rows.items() if "error" in r]; ok = [r for r in rows.values() if "error" not in r]
    bad = [r["uid"] for r in ok if not r["ok"]]
    if a.geo_override:                                                   # §82.31.3: Geometry byte take re-encoded bitstream
        G = {}
        for p in a.geo_override:
            G.update({u: v for u, v in json.loads(Path(p).read_text()).items() if v.get("ok")})
        miss = [r["uid"] for r in ok if r["uid"] not in G]
        if miss:
            raise SystemExit(f"Geometry reencoding missing {len(miss)} cases: {miss[:3]}")
        for r in ok:
            r["geo_bytes"] = G[r["uid"]]["bytes"]
    by = defaultdict(list)
    for r in ok:
        by[r["ds"]].append(r)
    J = lambda f: float(np.mean([np.median([f(x) for x in v]) for v in by.values()]))
    out = dict(n=len(rows), errors=err, decode_fail=bad, J_ctx=J(lambda x: x["bytes"]), J_ideal=J(lambda x: x["ideal"]),
               geo_override=[str(p) for p in (a.geo_override or [])])
    have = all(r["pv1"] is not None for r in ok)
    if have:
        out["J_pv1"] = J(lambda x: x["pv1"])
        out["J_total_ctx"] = J(lambda x: x["bytes"] + x["geo_bytes"]); out["J_total_pv1"] = J(lambda x: x["pv1"] + x["geo_bytes"])
    print(f"{len(rows)} Example ({len(by)} Error in dataset) {len(err)}, Decoding verification failed {len(bad)}")
    print(f"Shape code + FiLM real bytes: context model {out['J_ctx']:.0f}(ideal {out['J_ideal']:.0f})" +
          (f"; P_v1 {out['J_pv1']:.0f} ({100 * (out['J_ctx'] / out['J_pv1'] - 1):+.1f}%) ; whole tree {out['J_total_pv1']:.0f} → {out['J_total_ctx']:.0f}"
           f" ({100 * (out['J_total_ctx'] / out['J_total_pv1'] - 1):+.1f}%)" if have else ""))
    for ds in sorted(by):
        v = by[ds]
        print(f"  {ds:16s} n={len(v):3d} context {np.median([x['bytes'] for x in v]):7.0f}" +
              (f"  P_v1 {np.median([x['pv1'] for x in v]):7.0f}  {100 * (np.median([x['bytes'] / x['pv1'] for x in v]) - 1):+.1f}%" if have else ""))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "code"):
        s = sub.add_parser(name)
        s.add_argument("--codec", type=Path, default=ROOT / "outputs/mixed/codec_os2s2/codec_l1e-3/ckpt_300000.pt")
        s.add_argument("--geo-cfg", type=Path, default=ROOT / "outputs/mixed/geo/geo_cfg.json")
        s.add_argument("--threads", type=int, default=8)
        if name == "train":
            s.add_argument("--runs", type=Path, nargs="+", required=True); s.add_argument("--out", type=Path, required=True)
            s.add_argument("--epochs", type=int, default=150); s.add_argument("--patience", type=int, default=10)
            s.add_argument("--device", default="auto")
        else:
            s.add_argument("--run", type=Path, required=True); s.add_argument("--model", type=Path, required=True)
            s.add_argument("--prior", type=Path, default=ROOT / "outputs/mixed/v2/prior_v1.json")
            s.add_argument("--shards", type=int, default=1); s.add_argument("--shard", type=int, default=0)
            s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("summary"); s.add_argument("runs", type=Path, nargs="+"); s.add_argument("--json", type=Path, default=None)
    s.add_argument("--geo-override", type=Path, nargs="*", default=None, help="recode_geo.py output: geometry bytes use reencoded bitstream")
    a = ap.parse_args()
    dict(train=cmd_train, code=cmd_code, summary=cmd_summary)[a.cmd](a)


if __name__ == "__main__":
    main()
