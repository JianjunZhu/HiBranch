#!/usr/bin/env python3
"""§82.42.53 Readout network retraining: follow shape_v1 original recipe (after_rb2.sh → shape_readout.py --K 3 --deg-code 3 --sign-w 1.0 --center-w 1.0)
--step 150000, default otherwise: latent 8, decoder 128 × 3, lr 1e-3 (cosine), code lr 1e-2, lam_code 1e-3, 4 trees per step, shell 8192 points, offset from surface 2048 points,
keep_band 30000, keep_far 12000, temp 0.5, seed 0), only replace training data: anchor take N24 radius geometry (sidecar of nr_cache.py, same as rb2 format).
training loop iterates line by line through shape_readout.main (same Tree / Gen / Decoder / Loss / Sampling / Random number call order), with only the following differences:
  1. Data directory --cache, sidecar name --tag (shape_readout._load reads global BANK, here point it to --cache);
  2. Do not evaluate Val: original script evaluates 300 steps of proxy error on 21 Val trees every eval_every steps, for recording and post-checkpoint validation; this task uses only the last step.
     Proxy fitting uses its own random number generator and network freezing, without affecting the training trajectory;
  3. Save full trainable state apart from the original format shape_XXXXXX.pt (gen, dec, K, etc., directly readable by encode_shape.load_shape) every eval_every steps
     state_XXXXXX.pt (two optimizers, scheduler, shape codes of all training trees, torch/CUDA/numpy/sampler states) --resume continue training.
"""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/mixed/norad"))
import nr_common as NC  # noqa: E402
from common import uids, dataset_weights  # noqa: E402
import shape_readout as SR  # noqa: E402
from shape_readout import Tree  # noqa: E402
from generalize_b1 import Gen  # noqa: E402
from learned_local import Decoder  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--K", type=float, default=3.0)
    ap.add_argument("--cache", type=Path, required=True); ap.add_argument("--tag", default="nr24_K3")
    ap.add_argument("--steps", type=int, default=150000); ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--latent-dim", type=int, default=8); ap.add_argument("--dec-hidden", type=int, default=128)
    ap.add_argument("--dec-layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--lr-code", type=float, default=1e-2)
    ap.add_argument("--lam-code", type=float, default=1e-3); ap.add_argument("--center-w", type=float, default=1.0)
    ap.add_argument("--trees-per-step", type=int, default=4); ap.add_argument("--pts", type=int, default=8192)
    ap.add_argument("--far-pts", type=int, default=2048); ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--keep-band", type=int, default=30000); ap.add_argument("--keep-far", type=int, default=12000)
    ap.add_argument("--sign-w", type=float, default=1.0); ap.add_argument("--sign-m", type=float, default=0.25)
    ap.add_argument("--deg-code", type=int, default=3)
    ap.add_argument("--datasets", default=""); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--uids-file", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--resume", type=Path, default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    SR.BANK = a.cache                                       # _load read BANK / f"{uid}.{tag}.npz"
    dev = torch.device(a.device); a.out.mkdir(parents=True, exist_ok=True); tag = a.tag
    dss = set(a.datasets.split(",")) if a.datasets else None
    tr_ids = uids("Train", dss)
    if a.limit:
        tr_ids = [x for ds in sorted({d for d, _ in tr_ids}) for x in [y for y in tr_ids if y[0] == ds][:a.limit]]
    if a.uids_file:
        want = {l.strip() for l in open(a.uids_file) if l.strip()}; tr_ids = [x for x in tr_ids if x[1] in want]
    t0 = time.monotonic()
    with Pool(32) as p:
        tr_raw = p.map(SR._load, [(u, tag, a.keep_band, a.keep_far, a.deg_code) for _, u in tr_ids], chunksize=4)
    D = a.latent_dim
    train = [Tree(t, dev, D) for t in tr_raw]; del tr_raw
    by = {}
    for i, t in enumerate(train):
        by.setdefault(t.ds, []).append(i)
    ks, pw = dataset_weights({k: len(v) for k, v in by.items()}, a.temp)
    print(f"Load Train {len(train)} tree (not pronounced Val), {time.monotonic()-t0:.0f}s; GPU memory {torch.cuda.memory_allocated(dev)/2**30:.1f} GB", flush=True)
    gen = Gen(0, 7, D).to(dev); dec = Decoder(D, a.dec_hidden, a.dec_layers).to(dev)
    print(f"Read out network parameters Gen {sum(q.numel() for q in gen.parameters())} + Decoder {sum(q.numel() for q in dec.parameters())}", flush=True)
    codes = [t.new_codes(D, dev) for t in train]
    code_params = []
    for Zs, Zj in codes:
        Zs.requires_grad_(True); Zj.requires_grad_(True); code_params += [Zs, Zj]
    opt = torch.optim.Adam(list(gen.parameters()) + list(dec.parameters()), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    opt_c = torch.optim.Adam(code_params, lr=a.lr_code)
    g = torch.Generator(device=dev).manual_seed(a.seed); start = 1
    if a.resume is not None:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        gen.load_state_dict(ck["gen"]); dec.load_state_dict(ck["dec"])
        with torch.no_grad():
            for (Zs, Zj), (s, j) in zip(codes, ck["codes"]):
                Zs.copy_(s); Zj.copy_(j)
        opt.load_state_dict(ck["opt"]); opt_c.load_state_dict(ck["opt_c"]); sch.load_state_dict(ck["sch"])
        torch.set_rng_state(ck["rng_torch"]); torch.cuda.set_rng_state(ck["rng_cuda"], dev); np.random.set_state(ck["rng_np"]); g.set_state(ck["rng_g"])
        start = int(ck["step"]) + 1
        print(f"from {a.resume} (step {ck['step']})resume training", flush=True)
    tl = time.monotonic()
    for st in range(start, a.steps + 1):
        loss = 0.0
        for _ in range(a.trees_per_step):
            ds = ks[int(np.random.choice(len(ks), p=pw))]; i = by[ds][np.random.randint(len(by[ds]))]
            Zs, Zj = codes[i]; t = train[i]
            z = t.latent(gen, Zs, Zj)
            loss = loss + t.loss(z, dec, a.pts, a.far_pts, a.center_w, g, a.sign_w, a.sign_m) + a.lam_code * (Zs.pow(2).mean() + Zj.pow(2).mean())
        loss = loss / a.trees_per_step
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss step {st}")
        opt.zero_grad(set_to_none=True); opt_c.zero_grad(set_to_none=True); loss.backward()
        opt.step(); opt_c.step(); sch.step()
        if st % a.log_every == 0:
            print(f"  step {st:6d} loss {float(loss):.4f}  {(time.monotonic()-tl)/a.log_every*1000:.0f} ms/step", flush=True); tl = time.monotonic()
        if st % a.eval_every == 0 or st == a.steps:
            ck = {"gen": gen.state_dict(), "dec": dec.state_dict(), "K": a.K, "latent_dim": D, "dec_hidden": a.dec_hidden,
                  "dec_layers": a.dec_layers, "deg_code": a.deg_code, "feature": "anchor_features_canon", "step": st,
                  "val_proxy": None, "J": None, "args": vars(a) | {"out": str(a.out), "cache": str(a.cache), "resume": str(a.resume) if a.resume else None}}
            tmp = a.out / f"shape_{st:06d}.pt.tmp"; torch.save(ck, tmp); tmp.replace(a.out / f"shape_{st:06d}.pt")
            full = dict(ck, codes=[(Zs.detach(), Zj.detach()) for Zs, Zj in codes], opt=opt.state_dict(), opt_c=opt_c.state_dict(), sch=sch.state_dict(),
                        rng_torch=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state(dev), rng_np=np.random.get_state(), rng_g=g.get_state())
            tmp = a.out / f"state_{st:06d}.pt.tmp"; torch.save(full, tmp); tmp.replace(a.out / f"state_{st:06d}.pt")
            print(f"  [keep] step {st} → shape_{st:06d}.pt / state_{st:06d}.pt", flush=True)
    (a.out / "DONE").write_text(f"{a.steps}\n")
    print("Training complete", flush=True)


if __name__ == "__main__":
    main()
