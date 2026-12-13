#!/usr/bin/env python3
"""Item 4 (EXPERIMENT_LOG §82.36): Shape context entropy model of branch-adaptive order for branch bitstream.

encode_shape.py --deg-cap: d_b = min(5, n_b − 1) (n_b is the number of anchors on encoded geometry; −1 = no coding),
Symbol file saved as sym_deg. This module is based on ctx_entropy (§82.31):
  · Iteratively assign d_b per branch: distribute according to anatomy classification, condition that the decoder reconstructs anchor points n̂_b (truncated to 7) from geometric bitstream integer float64, via training fit;
  · Branch code only encodes control points with k ≤ d_b; context adds d_b one-hot, whether parent branch has code, parent branch block is changed to the 48 values of parent branch control points raised to 5th order;
  · Fork code and FiLM still use P_v1. Robustness measures as in §82.31.3. Adopted ctx_entropy.py is not modified.
subcommand: train / code / summary (same as ctx_entropy)."""
import argparse, glob, json, math, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/mixed"))
sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
import ctx_entropy as CE                                              # noqa: E402
import entropy_model as EM                                            # noqa: E402
from curve_basis import BERN, elevate                                 # noqa: E402
from geo_bitstream import depth_levels, gain_value, addr_matrix      # noqa: E402

NK, D = CE.NK, CE.D
NH = 8                                                                # n̂ clipped to 0..7
ELEV = [np.stack([elevate(np.eye(d + 1)[i][:, None], NK - 1, BERN).ravel() for i in range(d + 1)], 1) for d in range(NK)]   # (6, d+1)
N_IN = CE.N_IN + NK + 1


def load_run(run, q="0.1"):
    """For cases of ctx_entropy.load_run, additionally load branch order sym_deg (skip if not present)."""
    cases = CE.load_run(run, q); rows = {}
    for f in sorted(glob.glob(str(Path(run) / "val_s*.jsonl"))):
        for l in open(f):
            r = json.loads(l); rows[r["uid"]] = r
    keep = []
    for c in cases:
        e = rows[c["uid"]]["shape_codec"]; fp = Path(e["res"][q]["sym_file"]); fp = fp if fp.is_absolute() else ROOT / fp
        z = np.load(fp)
        if "sym_deg" in z.files:
            c["deg"] = z["sym_deg"].astype(np.int64); keep.append(c)
    return keep


class GeoFeatDeg(CE.GeoFeat):
    """geometry features + decoded anchor count n̂_b (float64 decoded → same resampling rule as encoding)."""

    @torch.no_grad()
    def both(self, c):
        from common import load_rep, junc_of
        from graph_rep import decode_graph_meta
        geo = self(c); an, par = c["an"], c["par"]; nb = len(par)
        rep = load_rep(c["uid"], self.c64.rep_version)
        gh = gain_value(self.cfg, an, c["k"] if self.cfg["gain"]["kind"] in ("branch", "tree") else None, nb)
        out = self.c64.decode(torch.as_tensor(c["yq"], dtype=torch.float64)[None], torch.as_tensor(gh, dtype=torch.float64).view(1, -1, 1),
                              torch.as_tensor(addr_matrix(par), dtype=torch.float64)[None], torch.ones(1, nb, dtype=torch.bool), an)
        s = self.stats[an]; v = out[0].numpy() * np.asarray(s["sd"], np.float64) + np.asarray(s["mu"], np.float64); cd = 3 * (rep["deg"] + 1)
        rr = dict(curve=v[:, :cd], rprof=v[:, cd:], deg=rep["deg"], rdeg=rep["rdeg"], basis=rep["basis"], root_pos=rep["root_pos"],
                  root_frame=rep["root_frame"], parent_idx=par, junc=junc_of(rep))
        _, _, own, _ = decode_graph_meta(rr, alpha=1.0, K=2.0, synth_junc=True)
        return geo, np.bincount(own[own >= 0], minlength=nb)


def elevated(S, deg, rows):
    """raise control points of these branches to 5th order ((m, 6, 8); branches without code are 0)."""
    out = np.zeros((len(rows), NK, D))
    for i, b in enumerate(rows):
        d = deg[b]
        if d >= 0:
            out[i] = ELEV[d] @ S[b, :d + 1]
    return out


def features(an, k, rows, par, S, Se, deg, topo, geo, gstat, d):
    """Set the parent branch block of ctx_entropy.features to the upgraded parent control point (Se), and add the one-hot encoding of d_b with whether the parent branch has code."""
    X0 = CE.features(an, k, rows, par, S, topo, geo, gstat, d)
    o = len(CE.ANS) + NK + 4 + 5 + 2 * D; p = par[rows]; hp = p >= 0
    X0[:, o:o + NK * D] = 0.0
    X0[hp, o:o + NK * D] = Se[p[hp]].reshape(int(hp.sum()), NK * D) / 4.0
    X = np.zeros((len(rows), N_IN)); X[:, :CE.N_IN] = X0
    X[np.arange(len(rows)), CE.N_IN + deg[rows]] = 1.0
    X[:, CE.N_IN + NK] = hp & (deg[np.maximum(p, 0)] >= 0)
    return X


def deg_table(cases, nhats):
    cnt = defaultdict(lambda: np.full((NH, NK + 1), 0.5))
    for c, nh in zip(cases, nhats):
        for b in range(len(c["deg"])):
            cnt[c["an"]][min(nh[b], NH - 1), c["deg"][b] + 1] += 1
    return {an: (v / v.sum(1, keepdims=True)).tolist() for an, v in cnt.items()}


def build(cases, geos, gstat):
    X, Y, W = [], [], []
    for ci, (c, g) in enumerate(zip(cases, geos)):
        S = c["S"].astype(np.float64); par, deg = c["par"], c["deg"]; tp = CE.topo_feat(par)
        Se = elevated(S, deg, np.arange(len(S)))
        for k in range(NK):
            rows = np.flatnonzero(deg >= k)
            if not len(rows):
                continue
            for d in range(D):
                X.append(features(c["an"], k, rows, par, S, Se, deg, tp, g, gstat, d)); Y.append(c["S"][rows, k, d]); W.append(np.full(len(rows), ci))
    return (torch.tensor(np.concatenate(X), dtype=torch.float32), torch.tensor(np.concatenate(Y), dtype=torch.float32), np.concatenate(W))


def cmd_train(a):
    from evaluate import load_codec
    from geo_bitstream import load_cfg
    torch.set_num_threads(a.threads)
    codec, stats = load_codec(a.codec, torch.device("cpu")); cfg = load_cfg(a.geo_cfg, codec); GF = GeoFeatDeg(codec, stats, cfg)
    cases = [c for r in a.runs for c in load_run(r)]
    t0 = time.monotonic(); gn = [GF.both(c) for c in cases]; geos = [g for g, _ in gn]; nh = [n for _, n in gn]
    agree = float(np.mean(np.concatenate([np.minimum(c["deg"], NK - 1) == np.minimum(NK - 1, n - 1) for c, n in zip(cases, nh)])))
    print(f"Train {len(cases)} Example: geometric features and anchors {time.monotonic() - t0:.0f}s; d_b matches the order produced by the decoding end n̂_b {100 * agree:.2f}%", flush=True)
    G = np.concatenate(geos); gstat = (G.mean(0), G.std(0) + 1e-6)
    X, Y, W = build(cases, geos, gstat)
    rng = np.random.default_rng(0); hold = set(rng.choice(len(cases), max(1, len(cases) // 10), replace=False).tolist())
    mt = np.array([w not in hold for w in W])
    dev = torch.device(CE.pick_device(a.device, need_gb=3 * X.numel() * 4 / 2 ** 30 + 2)); Xd, Yd = X.to(dev), Y.to(dev); res = {}
    print(f"samples {len(X)}, features {X.shape[1]}, device {dev}", flush=True)
    ti = torch.as_tensor(np.flatnonzero(mt), device=dev); hi = torch.as_tensor(np.flatnonzero(~mt), device=dev)
    for H in (128, 256):
        torch.manual_seed(0); net = CE.Net(X.shape[1], H).to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3)
        best, bad = (float("inf"), None, -1), 0
        for ep in range(a.epochs):
            net.train(); perm = ti[torch.randperm(len(ti), device=dev)]
            for i in range(0, len(perm), 4096):
                j = perm[i:i + 4096]; mu, b = net(Xd[j]); loss = CE.dl_bits(Yd[j], mu, b).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                mu, b = net(Xd[hi]); h = float(CE.dl_bits(Yd[hi], mu, b).mean())
            if h < best[0]:
                best, bad = (h, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, ep), 0
            else:
                bad += 1
                if bad >= a.patience:
                    break
        res[H] = best; print(f"  width {H}: holdout {best[0]:.4f} bits/symbol (index {best[2]} best epoch)", flush=True)
    H = min(res, key=lambda h: res[h][0])
    torch.save(dict(state=res[H][1], H=H, d_in=int(X.shape[1]), gstat=[g.tolist() for g in gstat], anats=CE.ANS, deg=True,
                    deg_table=deg_table(cases, nh), held_out_bits={int(h): float(v[0]) for h, v in res.items()}, n_cases=len(cases),
                    runs=[str(r) for r in a.runs], codec=str(a.codec), geo_cfg=str(a.geo_cfg), section="EXPERIMENT_LOG §82.36"), a.out)
    print(f"selected width {H} → {a.out}")


class Coder(CE.Coder):
    def __init__(self, ck, prior):
        super().__init__(ck, prior); self.table = {an: np.asarray(v) for an, v in ck["deg_table"].items()}

    def _tab(self, an):
        return self.table.get(an, np.full((NH, NK + 1), 1.0 / (NK + 1)))

    def encode(self, c, geo, nhat):
        import constriction
        M = constriction.stream.model; Lq = M.QuantizedLaplace(-CE.SUP, CE.SUP); enc = constriction.stream.queue.RangeEncoder()
        S, par, an, deg = c["S"], c["par"], c["an"], c["deg"]; tp = CE.topo_feat(par); Sf = S.astype(np.float64); ib = 0.0
        pr = self._tab(an)[np.minimum(nhat, NH - 1)]                       # (nb, 7)
        enc.encode((deg + 1).astype(np.int32), M.Categorical(perfect=False), pr)
        ib += float(-np.log2(pr[np.arange(len(deg)), deg + 1] / pr.sum(1)).sum())
        Se = elevated(Sf, deg, np.arange(len(S)))
        for rows in depth_levels(par):
            for k in range(NK):
                act = rows[deg[rows] >= k]
                if not len(act):
                    continue
                for d in range(D):
                    mu, b = self.params(features(an, k, act, par, Sf, Se, deg, tp, geo, self.gstat, d))
                    y = S[act, k, d]; enc.encode(y.astype(np.int32), Lq, mu, b)
                    ib += float(CE.dl_bits(torch.as_tensor(y, dtype=torch.float64), torch.as_tensor(mu), torch.as_tensor(b)).sum())
        rest, sc = self._rest(c)
        if len(rest):
            enc.encode(rest.astype(np.int32), Lq, np.zeros(len(rest)), sc); ib += EM.ideal_bits(rest, sc)
        return enc.get_compressed(), ib / 8.0

    def decode(self, words, c, geo, nhat):
        import constriction
        M = constriction.stream.model; Lq = M.QuantizedLaplace(-CE.SUP, CE.SUP); dec = constriction.stream.queue.RangeDecoder(words)
        par, an = c["par"], c["an"]; nb = len(par); tp = CE.topo_feat(par)
        pr = self._tab(an)[np.minimum(nhat, NH - 1)]
        deg = dec.decode(M.Categorical(perfect=False), pr).astype(np.int64) - 1
        Sd = np.zeros((nb, NK, D)); Se = np.zeros((nb, NK, D))
        for rows in depth_levels(par):
            for k in range(NK):
                act = rows[deg[rows] >= k]
                if not len(act):
                    continue
                for d in range(D):
                    mu, b = self.params(features(an, k, act, par, Sd, Se, deg, tp, geo, self.gstat, d))
                    Sd[act, k, d] = dec.decode(Lq, mu, b)
            Se[rows] = elevated(Sd, deg, rows)                              # Once this layer is solved, the child branch uses its elevated control point
        _, sc = self._rest(c)
        rest = dec.decode(Lq, np.zeros(len(sc)), sc) if len(sc) else np.zeros(0, np.int64)
        return Sd.astype(np.int64), deg, rest


def cmd_code(a):
    from evaluate import load_codec
    from geo_bitstream import load_cfg
    torch.set_num_threads(1)
    codec, stats = load_codec(a.codec, torch.device("cpu")); cfg = load_cfg(a.geo_cfg, codec); GF = GeoFeatDeg(codec, stats, cfg)
    ck = torch.load(a.model, map_location="cpu", weights_only=False); coder = Coder(ck, EM.load(a.prior))
    cases = [c for i, c in enumerate(load_run(a.run)) if i % a.shards == a.shard]
    a.out.parent.mkdir(parents=True, exist_ok=True); t0 = time.monotonic()
    with open(a.out, "w") as fh:
        for c in cases:
            try:
                geo, nh = GF.both(c); words, ideal = coder.encode(c, geo, nh)
                geo_d, nh_d = GF.both(c)                                    # Decoding end independently recomputes
                Sd, deg_d, rest = coder.decode(words, c, geo_d, nh_d)
                r0, _ = coder._rest(c); S0 = c["S"].copy()
                for b in range(len(S0)):
                    S0[b, c["deg"][b] + 1:] = 0                             # Untransmitted control points are verified against 0
                ok = bool(np.array_equal(Sd, S0) and np.array_equal(deg_d, c["deg"]) and np.array_equal(rest, r0))
                row = dict(uid=c["uid"], ds=c["ds"], bytes=int(words.nbytes), ideal=ideal, ok=ok, geo_bytes=c.get("geo_bytes"),
                           nb=len(c["S"]), n_ctrl=int((c["deg"] + 1).sum()), nhat_agree=float(np.mean(np.minimum(NK - 1, nh - 1) == c["deg"])))
            except Exception as e:
                row = dict(uid=c["uid"], error=repr(e)[:300])
            fh.write(json.dumps(row) + "\n"); fh.flush()
    print(f"{a.run} index {a.shard}/{a.shards} shard {len(cases)} Example ({time.monotonic() - t0:.0f}s)→ {a.out}")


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
    a = ap.parse_args()
    dict(train=cmd_train, code=cmd_code)[a.cmd](a)


if __name__ == "__main__":
    main()
