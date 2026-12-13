#!/usr/bin/env python3
"""Training of the central line geometry codec: retraining with original recipe of the final geometry codec codec_os2s2/codec_l1e-3, removing only the log radius channel.

--rep os2s2 --steps 300000 --rate-lambda 1e-3 --batch 8 --lr 3e-4
--seed 0 --d-model 256 --layers 4 --groups 6 --group-dim 4 --temp 0.5, AdamW(wd 1e-2) + OneCycle(pct 0.05), gradient clipping 1.0, TF32 on.
The training loop of this script proceeds line by line as mixed_codec.main (same model class MixedCodec, same wl1 distortion, same codeword term, same sampling and random number call order), with the following differences only:
  1. Feature contains only curve control points (nr_common.cl_stats / prepare_cl), outputs header of 3(d+1) dimensions;
  During training, Val is not read (original script computes MAE on Val every eval_every steps for recording and post-hoc checkpoint selection; for this task, Val is only read once after freezing).
     Evaluation is performed in eval mode with no_grad, not consuming training random numbers, so removing it does not alter the training trajectory;
  3. Save the full trainable state every eval_every steps (model, optimizer, scheduler, step, torch/CUDA/numpy random states) --resume to continue training;
  Latent code dimension = --groups × --group-dim (N24:6 × 4; N18:6 × 3).
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/mixed/norad"))
import nr_common as NC  # noqa: E402  (must precede common, see nr_common explanation)
from common import uids, load_rep, dataset_weights  # noqa: E402
from order_codec import wl1  # noqa: E402
import mixed_codec as MC  # noqa: E402  (disable Transformer fast path when importing)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=300000); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rate-lambda", type=float, default=1e-3)
    ap.add_argument("--d-model", type=int, default=256); ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--groups", type=int, default=6); ap.add_argument("--group-dim", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=10000, help="Checkpoint interval for storing full state (without reading Val)")
    ap.add_argument("--datasets", default=""); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rep", default="os2s2", choices=["os2s2"])
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--resume", type=Path, default=None, help="Resume training from full-state checkpoint")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(a.device); a.out.mkdir(parents=True, exist_ok=True)
    dss = set(a.datasets.split(",")) if a.datasets else None
    t0 = time.monotonic()
    tr_ids = uids("Train", dss)
    if a.limit:
        tr_ids = [x for ds in sorted({d for d, _ in tr_ids}) for x in [y for y in tr_ids if y[0] == ds][:a.limit]]
    train = [load_rep(u, a.rep) for _, u in tr_ids]
    stats = NC.cl_stats(train)
    NC.prepare_cl(train, stats)
    tr_by = {}
    for r in train:
        tr_by.setdefault(r["ds"], []).append(r)
    ks, pw = dataset_weights({k: len(v) for k, v in tr_by.items()}, a.temp)
    feats = {k: v["feat"] for k, v in stats.items()}
    print(f"Load Train {len(train)} tree (not pronounced Val), {len(tr_by)} datasets, {time.monotonic()-t0:.0f}s", flush=True)
    for k, v in stats.items():
        print(f"  {k:10s} degree {v['deg']} features {v['feat']}(original {v['feat_full']}, Remove logarithmic radius {v['rdeg'] + 1} (Median radius) {v['r_med']:.3f} mm  Train {v['n_tree']}", flush=True)
    print("  sampling probability " + "  ".join(f"{k}:{p:.3f}" for k, p in zip(ks, pw)), flush=True)
    model = MC.MixedCodec(feats, a.d_model, a.layers, G=a.groups, grp=a.group_dim).to(dev)
    print(f"parameters {sum(q.numel() for q in model.parameters())/1e6:.3f}M latent code {model.P} λ ={a.rate_lambda}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.steps + 1, pct_start=0.05)
    meta = dict(args=vars(a) | {"out": str(a.out), "resume": str(a.resume) if a.resume else None, "norad": True},
                stats={k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()} for k, v in stats.items()},
                anats=model.anats, datasets=sorted(tr_by))
    start = 1
    if a.resume is not None:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
        torch.set_rng_state(ck["rng_torch"]); torch.cuda.set_rng_state(ck["rng_cuda"], dev); np.random.set_state(ck["rng_np"])
        start = int(ck["step"]) + 1
        print(f"from {a.resume} (step {ck['step']})resume training", flush=True)
    model.train(); tl = time.monotonic()
    for step in range(start, a.steps + 1):
        ds = ks[int(np.random.choice(len(ks), p=pw))]
        pool = tr_by[ds]
        reps = [pool[i] for i in np.random.choice(len(pool), a.batch, replace=len(pool) < a.batch)]
        o = model(reps, dev)
        D = wl1(o["out"], o["x"], o["w"], o["mk"])
        nb = o["mk"].sum().clamp(min=1)
        loss = D + a.rate_lambda * o["bits"] / nb
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss step {step} ds {ds}")
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
        if step % 500 == 0:
            print(f"  step {step:6d} {ds:15s} D {float(D):.4f} bits/branch {float(o['bits'])/float(nb):.1f} "
                  f"{(time.monotonic()-tl)/500*1000:.0f} ms/step", flush=True); tl = time.monotonic()
        if step % a.eval_every == 0 or step == a.steps:
            tmp = a.out / f"ckpt_{step:06d}.pt.tmp"
            torch.save({"model": model.state_dict(), "meta": meta, "step": step, "opt": opt.state_dict(), "sch": sch.state_dict(),
                        "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(dev), "rng_np": np.random.get_state()}, tmp)
            tmp.replace(a.out / f"ckpt_{step:06d}.pt")
            print(f"  [keep] step {step} → ckpt_{step:06d}.pt", flush=True)
    (a.out / "DONE").write_text(f"{a.steps}\n")
    print(f"Training finished, last step {a.steps}, checkpoint at {a.out}", flush=True)


if __name__ == "__main__":
    main()
