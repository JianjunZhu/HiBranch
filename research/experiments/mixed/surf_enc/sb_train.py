#!/usr/bin/env python3
"""§82.42.49 Bottleneck surface layer training (unquantized). -- arm ∈ {T0, T64, T256, T1024, B1, B4}.

Each step: train trees (sample trees according to dataset temperature 0.5). Each tree: encoder end → bottleneck (fp32 continuous value, no rounding, no noise) → expansion network → continuous code → decoding network;
loss = se_model.fit_loss(formula_of_distortion_terms_from_appendix_82.42.41_including_global_surface_supervision) + lam_code · (mean Zs² + mean Zj²). no straight-through rounding, no code length term.
shared model = expanded network + reading network (reading network co-tuned, learning rate reduced by one order of magnitude); fixed steps, cosine annealing to 0, take last step; no Val evaluation during training.
Sampling is a function of (seed, step, tree_slot); checkpoint saving: all weights, optimizer, step count, random number generator state (torch / cuda / numpy / python).
"""
import argparse, json, os, sys, time
from pathlib import Path

if "--gpu" in sys.argv:                                      # First set CUDA_VISIBLE_DEVICES then import torch
    os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[sys.argv.index("--gpu") + 1]
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/mixed/surf_enc")); sys.path.insert(0, str(ROOT / "experiments/mixed"))
import se_model as SM  # noqa: E402
import sb_model as SB  # noqa: E402
from common import uids, dataset_weights  # noqa: E402

PT_KEYS = ("b_P", "b_idx", "b_y", "f_P", "f_idx", "f_sgn", "s_P", "s_idx", "s_sgn", "c_idx")


class DS(torch.utils.data.Dataset):
    """sample i = tree at step i // trees, with index i % trees; which tree and which nodes are drawn solely determined by (seed, i)."""

    def __init__(self, cache, ids, a):
        self.cache, self.ids, self.a = cache, ids, a
        by = {}
        for i, (ds, _) in enumerate(ids):
            by.setdefault(ds, []).append(i)
        self.by = by; self.ks, self.pw = dataset_weights({k: len(v) for k, v in by.items()}, 0.5)

    def __len__(self):
        return self.a.steps * self.a.trees

    def __getitem__(self, i):
        a = self.a; rng = np.random.default_rng([a.seed, int(i)])
        ds = self.ks[int(rng.choice(len(self.ks), p=self.pw))]; u = self.ids[self.by[ds][int(rng.integers(len(self.by[ds])))]][1]
        d = np.load(self.cache / f"{u}.npz"); out = {k: d[k] for k in SM.ENC_KEYS}
        for pre, n in (("b", a.pts), ("f", a.far_pts), ("s", a.dense_pts)):
            m = len(d[pre + "_idx"]); j = rng.integers(0, m, n) if m else np.zeros(0, np.int64); vk = pre + ("_y" if pre == "b" else "_sgn")
            out[pre + "_P"], out[pre + "_idx"], out[vk] = d[pre + "_P"][j], d[pre + "_idx"][j], d[vk][j].astype(np.float32)
        out["c_idx"] = d["c_idx"]; out["uid"] = u
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(SB.ARMS)); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("work/surface_cache"))
    ap.add_argument("--shape", type=Path, default=ROOT / "outputs/mixed/shape_v1/shape_150000.pt")
    ap.add_argument("--steps", type=int, required=True); ap.add_argument("--trees", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--pts", type=int, default=8192); ap.add_argument("--far-pts", type=int, default=2048); ap.add_argument("--dense-pts", type=int, default=16384)
    ap.add_argument("--hidden", type=int, default=192); ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--uids-file", type=Path, default=None, help="Small batch: use only cached cases from the list")
    ap.add_argument("--save-every", type=int, default=5000); ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--loader-workers", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--gpu", default=None)
    a = ap.parse_args()
    torch.set_num_threads(2); torch.manual_seed(a.seed); np.random.seed(a.seed); dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    a.out.mkdir(parents=True, exist_ok=True)
    gen, dec, ck = SM.load_readout(a.shape, dev); A = ck["args"]; K = float(ck["K"]); lam_code = A["lam_code"]
    net = SB.BNeck(a.arm, a.hidden, a.layers).to(dev)
    ro = list(gen.parameters()) + list(dec.parameters())
    for p in ro:
        p.requires_grad_(True)
    groups = [{"params": list(net.parameters()), "lr": a.lr}, {"params": ro, "lr": a.lr / 10}]
    opt = torch.optim.AdamW(groups, weight_decay=0.0); base = [g["lr"] for g in groups]
    lr_at = lambda st: min(1.0, st / max(a.warmup, 1)) * 0.5 * (1 + np.cos(np.pi * min(st, a.steps) / a.steps))
    st0 = 0; last = a.out / "last.pt"
    if a.resume and last.exists():
        s = torch.load(last, map_location=dev, weights_only=False)
        net.load_state_dict(s["net"]); gen.load_state_dict(s["gen"]); dec.load_state_dict(s["dec"]); opt.load_state_dict(s["opt"]); st0 = s["step"]; SB.set_rng_state(s["rng"])
        print(f"Continuation: from step {st0}", flush=True)
    ids = uids("Train")
    if a.uids_file:
        want = {l.strip() for l in open(a.uids_file) if l.strip()}; ids = [x for x in ids if x[1] in want]
    miss = [u for _, u in ids if not (a.cache / f"{u}.npz").exists()]
    if miss:
        print(f"missing cache {len(miss)} cases (e.g. {miss[:3]}), These cases are not involved in training", flush=True); ids = [x for x in ids if x[1] not in set(miss)]
    if not ids:
        raise ValueError("No training records have a corresponding surface cache.")
    npar = dict(expand=sum(p.numel() for p in net.expand.parameters()), encoder=sum(p.numel() for p in net.parameters()) - sum(p.numel() for p in net.expand.parameters()),
                readout=sum(p.numel() for p in ro))
    print(f"arm {a.arm}; Train {len(ids)} cases; parameters {npar}; steps {a.steps} × {a.trees} tree; PID {os.getpid()}", flush=True)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()} | dict(n_param=npar, n_train=len(ids))
    (a.out / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    dset = DS(a.cache, ids, a)
    dl = iter(torch.utils.data.DataLoader(dset, batch_size=None, sampler=range(st0 * a.trees, a.steps * a.trees), num_workers=a.loader_workers, **({"prefetch_factor": 4, "persistent_workers": True} if a.loader_workers else {})))
    T = lambda v: torch.as_tensor(v).to(dev, non_blocking=True)
    acc = {}; tl = time.monotonic(); logf = open(a.out / "train_log.jsonl", "a")

    def save(path, st):
        s = dict(net=net.state_dict(), gen=gen.state_dict(), dec=dec.state_dict(), opt=opt.state_dict(), step=st, rng=SB.rng_state(), arm=a.arm, hidden=a.hidden, layers=a.layers, args=cfg)
        tmp = Path(str(path) + ".tmp"); torch.save(s, tmp); tmp.replace(path)

    for st in range(st0 + 1, a.steps + 1):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * lr_at(st)
        loss = 0.0
        for _ in range(a.trees):
            d = next(dl); x = SM.to_dev(d, K, dev)
            s = {k: (T(d[k]).long() if k.endswith("idx") else T(d[k]).float()) for k in PT_KEYS}
            Zs, Zj, bq = net(x)
            z = SM.latent(gen, x, Zs, Zj)
            L, parts = SM.fit_loss(z, dec, x, s, A)
            l2 = lam_code * (Zs.pow(2).mean() + Zj.pow(2).mean()); Lt = L + l2
            loss = loss + Lt / a.trees
            ext = dict(l2=l2, total=Lt, code_abs=Zs.abs().mean()) | ({} if bq is None else dict(b_abs=bq.abs().mean()))
            for k, v in (parts | ext).items():
                acc[k] = acc.get(k, 0.0) + float(v) / a.trees
        if not torch.isfinite(loss):
            save(a.out / f"nan_step{st}.pt", st); raise RuntimeError(f"non-finite loss step {st}")
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(list(net.parameters()) + ro, 1.0)
        opt.step(); acc["gnorm"] = acc.get("gnorm", 0.0) + float(gn)
        if st % a.log_every == 0 or st == a.steps:
            n = a.log_every if st % a.log_every == 0 else st % a.log_every
            row = dict(step=st, ms=round(1000 * (time.monotonic() - tl) / n, 1), mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                       lr=opt.param_groups[0]["lr"], t=time.strftime("%F %T")) | {k: round(v / n, 5) for k, v in acc.items()}
            logf.write(json.dumps(row) + "\n"); logf.flush(); print(json.dumps(row), flush=True); acc = {}; tl = time.monotonic()
        if st % a.save_every == 0 or st == a.steps:
            save(last, st)
            if st % 50000 == 0:
                save(a.out / f"step_{st:07d}.pt", st)
    save(a.out / "final.pt", a.steps)
    ck2 = dict(ck); ck2["gen"] = gen.state_dict(); ck2["dec"] = dec.state_dict(); ck2["surf_bneck"] = str(a.out)
    torch.save(ck2, a.out / "shape_joint.pt")                # The tuned readout network, in the same format as shape_150000.pt
    print("Training complete", flush=True)


if __name__ == "__main__":
    main()
