#!/usr/bin/env python3
"""Global vector prior for framework D of G5 (design draft v1 §1.5; EXPERIMENT_LOG §82.42.72): small diffusion (≤ 0.2M parameters), provided to g5_diff.Generator during sampling.
  A1: p(g_geo | g_topo, a, d) —— g_geo = log(ext + 1) of root inner/outer frame three sides, main axis (6D, g5_diff.g_geo_batch); g_topo derived from topological computation (4D, g5_diff.g_topo_of).
      Training objective = Train (G1 training set) real cases' g_geo; independent of D's checkpoint, can be trained first.
  A2: p(g | a, d) — training objective = encoder posterior sample g ~ q(g | x) (draw with replacement per step), --d-ckpt given.
Network: Input [g_t, time sinusoidal features 64, anatomy embedding 16, dataset embedding 16 (0 = none, drop 10% during training), condition (A1: normalized g_topo)] → 3-layer MLP (256, GELU) → ŷ (last layer zero-initialized).
Diffusion: cosine schedule T = 1000 (g13_diff.Sched), v target; AdamW 1e-3 cosine, batch 256, compute layer-wise 32 t v-MSE (fixed noise) every 500 steps on sel_ref,
  Continue --patience times without decay then stop; best.pt (EMA 0.999) and last.pt (resume training: weights, EMA, optimizer, steps, best/bad, random state).
Sampling: DDIM (default 50 steps, η = 1), ŵ₀ clipped to ±clip (1.25 times the maximum absolute value of training normalized values, at least 3); after sampling, the principal axis of A1 is normalized to unit length.
Usage:
  python experiments/repr/g5_gprior.py train --gpu cpu --arm A1 --out outputs/gen5/gprior/A1
  python experiments/repr/g5_gprior.py train --gpu 0 --arm A2 --d-ckpt <D's A2 checkpoint> --out outputs/gen5/gprior/A2_<run_name>
  python experiments/repr/g5_gprior.py sample-check --gpu cpu --ckpt outputs/gen5/gprior/A1/best.pt
Module interface: load_prior(ckpt, dev) → Prior; .arm; .sample(trees, seeds, steps=50, eta=1.0) → one prior array per tree (A1: g_geo (6,); A2: g (d_g,)).
Interpreter nnunet_v4. Read-only Train.
"""
import argparse, copy, json, math, os, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g5_diff as GD                                                                 # noqa: E402 (bind device by --gpu)
import torch                                                                         # noqa: E402
import torch.nn as nn                                                                # noqa: E402
C1, GM, DF, DG, G4 = GD.C1, GD.GM, GD.DF, GD.DG, GD.G4
TAG_G = GD.TAG_G


class PriorNet(nn.Module):
    def __init__(self, k, n_extra, n_an, n_ds, h=256, t_sin=32):
        super().__init__()
        self.k, self.n_extra, self.t_sin = k, n_extra, t_sin
        self.e_an = nn.Embedding(n_an, 16); self.e_ds = nn.Embedding(n_ds + 1, 16)
        self.net = nn.Sequential(nn.Linear(k + 2 * t_sin + 32 + n_extra, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, k))
        with torch.no_grad():
            self.net[-1].weight.zero_(); self.net[-1].bias.zero_()

    def forward(self, xt, t, an, ds, extra):
        parts = [xt.float(), GM.sincos(t, self.t_sin), self.e_an(an), self.e_ds(ds)]
        if self.n_extra:
            parts.append(extra.float())
        return self.net(torch.cat(parts, -1))


def tree_cond(trees, ns, ds_names):
    an = np.array([C1.AN_ORDER.index(t["an"]) for t in trees], np.int64); ds = np.array([(ds_names.index(t["ds"]) + 1) if t["ds"] in ds_names else 0 for t in trees], np.int64)
    ex = np.stack([(np.asarray(t["g_topo"]) - ns["gt_mean"]) / ns["gt_std"] for t in trees]).astype(np.float32) if ns.get("gt_mean") is not None else np.zeros((len(trees), 0), np.float32)
    return an, ds, ex


class Prior:
    def __init__(self, ckpt, dev):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False); self.ck = ck; self.arm = ck["arm"]; self.dev = dev
        self.ns = {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in ck["norm"].items()}; self.ds_names = ck["ds_names"]
        self.net = PriorNet(**ck["ncfg"]).to(dev); self.net.load_state_dict(ck["model"]); self.net.eval(); self.sc = DF.Sched(dev)
        self.clip = torch.as_tensor(np.asarray(ck["clip"]), device=dev, dtype=torch.float64)

    @torch.no_grad()
    def sample(self, trees, seeds, steps=50, eta=1.0):
        an, ds, ex = tree_cond(trees, self.ns, self.ds_names); B = len(trees); k = self.net.k; ts = DF.ddim_steps(steps, self.sc.T)
        Z = [np.random.default_rng(np.random.SeedSequence([int(s), int(a), TAG_G])).standard_normal((1 + len(ts), k)) for s, a in zip(seeds, an)]
        Z = torch.as_tensor(np.stack(Z), device=self.dev); x = Z[:, 0]
        an_t, ds_t, ex_t = (torch.as_tensor(v, device=self.dev) for v in (an, ds, ex))
        for i, t in enumerate(ts):
            tp = ts[i + 1] if i + 1 < len(ts) else 0; tt = torch.full((B,), t, dtype=torch.long, device=self.dev)
            vh = self.net(x, tt, an_t, ds_t, ex_t).double(); a, s = self.sc.sa[t], self.sc.sn[t]
            x0 = torch.minimum(torch.maximum(a * x - s * vh, -self.clip), self.clip); eps = (x - a * x0) / s; abp, abt = self.sc.ab[tp], self.sc.ab[t]
            if eta > 0 and tp > 0:
                sig = eta * torch.sqrt((1 - abp) / (1 - abt)) * torch.sqrt(1 - abt / abp)
                x = torch.sqrt(abp) * x0 + torch.sqrt((1 - abp - sig ** 2).clamp_min(0)) * eps + sig * Z[:, i + 1]
            else:
                x = self.sc.sa[tp] * x0 + self.sc.sn[tp] * eps
        y = x.cpu().numpy() * self.ns["y_std"] + self.ns["y_mean"]
        if self.arm == "A1":
            y[:, 3:6] /= np.maximum(np.linalg.norm(y[:, 3:6], axis=1, keepdims=True), 1e-9)
        return [y[i] for i in range(B)]


def load_prior(ckpt, dev):
    return Prior(ckpt, dev)


def targets(a, dev):
    """→ (tr, ref, ds_names, Y_tr or posterior (μ, log σ²), Y_ref, n_extra)."""
    a.bank_split = "Train"; a.smoke = False; a.allow_partial = False; a.tail = "asinh"; a.delta_json = ""; a.delta_scale = 0.01; a.bank = GD.BANK_DEF
    a.stats = a.bank / "stats.json"; a.limit_ref_per_anat = a.limit_ref_per_anat if hasattr(a, "limit_ref_per_anat") else 0
    tr, ref, ds_names, codec, _, _, _ = GD.load_sets(a, dev)
    if a.arm == "A1":
        GD.attach_g_geo(tr + ref, codec, DG.clip_of(tr, codec).tolist(), dev)
        return tr, ref, ds_names, np.stack([t["g_geo"] for t in tr]), np.stack([t["g_geo"] for t in ref]), GD.N_GT
    G = GD.Generator(a.d_ckpt, dev); assert G.gc["arm"] == "A2" and G.ds_names == ds_names; post = []
    for S in (tr, ref):
        mu_l, lv_l = [], []
        for bt in C1.make_batches(np.array([t["n"] for t in S]), 24_000):
            ts = [S[i] for i in bt]; b = GD.to_dev(GD.collate_g5(ts, G.codec, G.ns), dev)
            with torch.no_grad(), GD.amp(dev):
                G.model.set_topo(b); mu, lv = G.model.encode_g(b, b["x0"])
            mu_l.append((bt, mu.float().cpu().numpy())); lv_l.append(lv.float().cpu().numpy())
        M = np.zeros((len(S), G.gc["d_g"])); L = np.zeros_like(M)
        for (bt, mu), lv in zip(mu_l, lv_l):
            M[bt] = mu; L[bt] = lv
        post.append((M, L))
    return tr, ref, ds_names, post[0], post[1], 0


def cmd_train(a):
    dev = torch.device("cpu" if GD.GPU == "cpu" else "cuda:0"); torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed); torch.set_num_threads(8)
    a.out.mkdir(parents=True, exist_ok=True); tr, ref, ds_names, Ytr, Yref, n_extra = targets(a, dev)
    last = a.out / "last.pt"; st = torch.load(last, map_location="cpu", weights_only=False) if (a.resume and last.exists()) else None
    if a.arm == "A1":
        ym, ys = Ytr.mean(0), Ytr.std(0) + 1e-6; GT_ = np.stack([t["g_topo"] for t in tr]); ns = dict(y_mean=ym, y_std=ys, gt_mean=GT_.mean(0), gt_std=GT_.std(0) + 1e-6)
        draw = lambda Y, idx, rng: (Y[idx] - ym) / ys
        k = Ytr.shape[1]; clip = np.maximum(1.25 * np.abs((Ytr - ym) / ys).max(0), 3.0)
    else:
        k = Ytr[0].shape[1]; ns = dict(y_mean=np.zeros(k), y_std=np.ones(k), gt_mean=None, gt_std=None)
        draw = lambda Y, idx, rng: Y[0][idx] + np.exp(0.5 * Y[1][idx]) * rng.standard_normal((len(idx), k))
        clip = np.full(k, 6.0)
    if st is not None:
        ns = {kk: (np.asarray(v) if isinstance(v, list) else v) for kk, v in st["norm"].items()}
    ncfg = dict(k=int(k), n_extra=int(n_extra), n_an=len(C1.AN_ORDER), n_ds=len(ds_names)); net = PriorNet(**ncfg).to(dev); ema = copy.deepcopy(net).eval()
    npar = GM.n_params(net); assert npar <= 200_000, npar
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4); sc = DF.Sched(dev)
    an_tr, ds_tr, ex_tr = (torch.as_tensor(v, device=dev) for v in tree_cond(tr, ns, ds_names)); an_rf, ds_rf, ex_rf = (torch.as_tensor(v, device=dev) for v in tree_cond(ref, ns, ds_names))
    step, best, bad, hist = 0, None, 0, []
    if st is not None:
        net.load_state_dict(st["raw"]); ema.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step, best, bad, hist = st["step"], st["best"], st["bad"], st["hist"]; DG.set_rng_state(st["rng"])
    nsj = {kk: (v.tolist() if isinstance(v, np.ndarray) else v) for kk, v in ns.items()}
    fh = open(a.out / "train_log.jsonl", "a", encoding="utf-8"); log = lambda **kw: (fh.write(json.dumps(kw, ensure_ascii=False) + "\n"), fh.flush())
    log(kind="start" if st is None else "resume", step=step, arm=a.arm, n_params=npar, n_train=len(tr), n_ref=len(ref), pid=os.getpid(), time=time.strftime("%F %T"))
    print(f"prior {a.arm}: {npar:,} Parameters; training {len(tr)}, holdout {len(ref)}; k = {k}", flush=True)

    def pack(model_sd, extra=None):
        d = dict(arm=a.arm, ncfg=ncfg, norm=nsj, clip=clip.tolist(), ds_names=ds_names, model=model_sd, step=step, n_params=npar, d_ckpt=str(a.d_ckpt) if a.d_ckpt else None)
        d.update(extra or {})
        return d

    @torch.no_grad()
    def evaluate():
        rng = np.random.default_rng(4321); Y = torch.as_tensor(draw(Yref, np.arange(len(ref)), rng), device=dev, dtype=torch.float64); tot = 0.0
        for j in range(32):
            t = torch.as_tensor(1 + np.clip(np.floor((j + rng.random(len(ref))) / 32 * DF.TD), 0, DF.TD - 1).astype(np.int64), device=dev)
            e = torch.as_tensor(rng.standard_normal(Y.shape), device=dev); a_, s_ = sc.sa[t][:, None], sc.sn[t][:, None]
            vh = ema(a_ * Y + s_ * e, t, an_rf, ds_rf, ex_rf).double(); tot += float(((vh - (a_ * e - s_ * Y)) ** 2).mean())
        return tot / 32
    t0 = time.monotonic(); stop = "Reached maximum steps"
    while step < a.max_steps:
        rng = np.random.default_rng([a.seed, step]); idx = rng.integers(0, len(tr), a.batch)
        Y = torch.as_tensor(draw(Ytr, idx, rng), device=dev, dtype=torch.float32); t = torch.as_tensor(rng.integers(1, DF.TD + 1, a.batch), device=dev)
        e = torch.as_tensor(rng.standard_normal(Y.shape), device=dev, dtype=torch.float32); a_, s_ = sc.sa[t][:, None].float(), sc.sn[t][:, None].float()
        dsi = torch.where(torch.as_tensor(rng.random(a.batch) < 0.1, device=dev), torch.zeros_like(ds_tr[idx]), ds_tr[idx])
        vh = net(a_ * Y + s_ * e, t, an_tr[idx], dsi, ex_tr[idx]); loss = ((vh - (a_ * e - s_ * Y)) ** 2).mean()
        for g in opt.param_groups:
            g["lr"] = a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / a.max_steps))))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - min(0.999, (1 + step) / (10 + step)))
        if step % a.eval_every == 0 or step >= a.max_steps:
            ev = evaluate(); hist.append(dict(step=step, ref_vmse=ev)); log(kind="eval", step=step, train_loss=float(loss), ref_vmse=ev, elapsed=time.monotonic() - t0)
            print(f"steps {step} training {float(loss):.4f} holdout v-MSE {ev:.4f}", flush=True)
            if best is None or ev < best["ref_vmse"]:
                best = dict(step=step, ref_vmse=ev); bad = 0; torch.save(pack(ema.state_dict()), a.out / "best.pt")
            else:
                bad += 1
            torch.save(pack(ema.state_dict(), dict(raw=net.state_dict(), opt=opt.state_dict(), best=best, bad=bad, hist=hist, rng=DG.rng_state())), a.out / "last.pt")
            if bad >= a.patience:
                stop = f"Early stopping: consecutive {a.patience} steps without improvement"; break
    (a.out / "best.json").write_text(json.dumps(dict(best=best, hist=hist, stop=stop), indent=1, ensure_ascii=False), encoding="utf-8")
    log(kind="stop", step=step, reason=stop, best=best); print(stop, best, flush=True)


def cmd_sample_check(a):
    dev = torch.device("cpu" if GD.GPU == "cpu" else "cuda:0"); P = load_prior(a.ckpt, dev)
    a.arm = P.arm; a.d_ckpt = P.ck.get("d_ckpt"); a.limit_ref_per_anat = 0
    tr, ref, ds_names, Ytr, Yref, _ = targets(a, dev); ts = ref[: a.n_check]
    y1 = P.sample(ts, list(range(len(ts)))); y2 = P.sample(ts, list(range(len(ts))))
    res = dict(ckpt=str(a.ckpt), arm=P.arm, n=len(ts), finite=bool(np.isfinite(np.stack(y1)).all()), reproducible=bool(np.array_equal(np.stack(y1), np.stack(y2))),
               sample_mean=np.stack(y1).mean(0).tolist(), sample_std=np.stack(y1).std(0).tolist())
    print(json.dumps(res, ensure_ascii=False), flush=True); (Path(a.ckpt).parent / "sample_check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("train"); p.add_argument("--gpu", required=True); p.add_argument("--arm", required=True, choices=["A1", "A2"]); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--d-ckpt", default=""); p.add_argument("--seed", type=int, default=0); p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--batch", type=int, default=256)
    p.add_argument("--max-steps", type=int, default=20000); p.add_argument("--eval-every", type=int, default=500); p.add_argument("--patience", type=int, default=10)
    p.add_argument("--limit-per-anat", type=int, default=0); p.add_argument("--limit-ref-per-anat", type=int, default=0); p.add_argument("--resume", action="store_true")
    p = sp.add_parser("sample-check"); p.add_argument("--gpu", required=True); p.add_argument("--ckpt", type=Path, required=True); p.add_argument("--n-check", type=int, default=64)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--limit-per-anat", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "train":
        assert a.arm == "A1" or a.d_ckpt, "A2 requires --d-ckpt"
        cmd_train(a)
    else:
        cmd_sample_check(a)


if __name__ == "__main__":
    main()
