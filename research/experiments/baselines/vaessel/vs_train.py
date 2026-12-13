#!/usr/bin/env python3
"""B2 VAEsselSparse training (EXPERIMENT_LOG §82.42.2; rewritten according to paper, non-official implementation; settings see outputs/baselines/vaessel/PREREG.md).

Must run in conda environment pcgc (MinkowskiEngine 0.5.4). Use only Train; cases are taken solely from splits_v2.json; exit if any Test case is encountered.

data --data bank: preprocessed mask (native mesh) in the bank; --data iso05: 0.5 mm isotropic foreground coordinates exported by vs_iso05.py (only airway subset).
       each sample = one case (no cropping); 1/2 probability flip along each axis, then overall translation by random integer in [0, r_s) (changing block phase).
       For each epoch: randomly permute all training cases, split into batches (discard remaining insufficient for a batch).
Loss L = mean_b [ BCE_b + β · KL_b ]
       BCE_b: binary cross-entropy average over Ω = decoder evaluation coordinates (⊇ ground truth foreground); KL_b: sum of KL divergences over all latent elements.
Optimize with AdamW (lr 1e-4, weight decay 0.01), linear warm-up before warm-up steps, constant thereafter, gradient norm clipping 1.0, fp32 + TF32.
checkpoint every --ckpt-min minutes and save last.pt at end (for resume); final step only (no validation selection).
Faithful version --faithful (§82.42.36): no flipping/translation augmentation, no learning rate warming-up (constant lr), no gradient clipping; all else unchanged. Behavior is identical to original step-by-step when this switch is not added.
       Fallback (NaN / retrain from scratch after divergence) using --faithful-clip 1.0 recovery clipping.
Log: config.json (parameters, parameter count, git HEAD, script sha256), history.jsonl (one entry per --log-every step).
"""
import argparse, gc, hashlib, json, os, signal, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vs_common import BANK, WORK, ROOT, assert_not_test, read_uids, split_uids   # noqa: E402

KEY_BITS = 12                                                         # Each axis coordinate < 4096 (originally 11; 0.5 mm full bank longest axis 3055, see iso05/stats_all_summary.json. Keys are used only for coordinate pairing, results remain unchanged when coordinates < 2048)


class CaseData:
    def __init__(self, uids, data, rs, seed, aug=True):
        self.uids, self.data, self.rs, self.seed, self.aug = list(uids), data, rs, seed, aug

    def coords(self, uid):
        if self.data == "bank":
            d = np.load(BANK / f"{uid}.npz"); shape = tuple(int(x) for x in d["crop_shape"])
            m = np.unpackbits(d["mask_bits"])[: int(np.prod(shape))].reshape(shape)
            return np.argwhere(m).astype(np.int32), np.array(shape)
        z = np.load(WORK / "iso05" / "pts" / f"{uid}.npz")
        return z["coords"].astype(np.int32), z["shape"].astype(np.int64)

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, item):
        i, pos = item
        P, shape = self.coords(self.uids[i])
        if self.aug:
            rng = np.random.default_rng([self.seed, pos])
            for ax in range(3):
                if rng.random() < 0.5:
                    P[:, ax] = shape[ax] - 1 - P[:, ax]
            P = P + rng.integers(0, self.rs, size=3)[None, :].astype(np.int32)
        q = (P // self.rs).astype(np.int64)
        nblk = len(np.unique((q[:, 0] << 22) | (q[:, 1] << 11) | q[:, 2]))      # Bottleneck coordinate count (only for micro-batch slicing, does not affect computation)
        return P, i, nblk


class EpochStream:
    """Infinite (case_index, global_sample_id) stream: randomly shuffled once per epoch; starts from the 'start' sample (for continued training)."""
    def __init__(self, n, batch, seed, start=0):
        self.n, self.batch, self.seed, self.start = n, batch, seed, start
        self.per_epoch = (n // batch) * batch

    def __iter__(self):
        pos = self.start
        while True:
            e, k = divmod(pos, self.per_epoch)
            perm = np.random.default_rng([self.seed, 7919, e]).permutation(self.n)[: self.per_epoch]
            yield (int(perm[k]), pos)
            pos += 1


def collate(items):
    return [p for p, _, _ in items], [i for _, i, _ in items], [n for _, _, n in items]


def micro_batches(nblk, budget):
    """Greedy slice micro-batches by bottleneck coordinate count (total blocks per batch ≤ budget; each case exceeding threshold gets its own batch). For VRAM only: GN, window attention, loss are per case,
    The accumulated gradient of loss per mini-batch, weighted by the number of examples, is mathematically equivalent to a full-batch forward pass."""
    out, cur, tot = [], [], 0
    for j, n in enumerate(nblk):
        if cur and tot + n > budget:
            out.append(cur); cur, tot = [], 0
        cur.append(j); tot += n
    return out + [cur] if cur else out


def keys_of(C):
    """[M, 4] (batch_index, x, y, z) → int64 key."""
    C = C.long()
    return (((C[:, 0] << KEY_BITS) | C[:, 1]) << KEY_BITS | C[:, 2]) << KEY_BITS | C[:, 3]


def loss_fn(model, x, beta, sample=True):
    import torch
    from vs_model import onehot_batch
    logits, mu, logvar, h = model(x, sample=sample)
    Cin, Cout = x.C, logits.C
    kin = torch.sort(keys_of(Cin)).values; kout = keys_of(Cout)
    j = torch.searchsorted(kin, kout).clamp_max(len(kin) - 1)
    tgt = (kin[j] == kout).float()
    b = Cout[:, 0].long(); B = int(Cin[:, 0].max()) + 1
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits.F.squeeze(1), tgt, reduction="none")
    O = onehot_batch(b, B)                                                # Per-case summation via matrix multiplication (see vs_model.onehot_batch)
    bce_b = (O.t() @ bce) / O.sum(0)
    kl = 0.5 * (mu * mu + logvar.exp() - 1.0 - logvar).sum(1)
    kl_b = onehot_batch(h.C[:, 0].long(), B).t() @ kl
    covered = int(((kin[torch.searchsorted(kin, kout).clamp_max(len(kin) - 1)] == kout).sum()))
    stats = dict(n_in=int(len(Cin)), n_out=int(len(Cout)), n_tok=int(len(mu)), covered=covered,
                 pos_frac=float(tgt.mean()), acc=float(((logits.F.squeeze(1) > 0).float() == tgt).float().mean()))
    return (bce_b + beta * kl_b).mean(), bce_b.mean(), kl_b.mean(), stats


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--c", type=int, default=2)
    ap.add_argument("--data", choices=["bank", "iso05"], default="bank")
    ap.add_argument("--datasets", nargs="*", default=None, help="Only use these datasets’ Train (airway subset: ATM22 CrossAir)")
    ap.add_argument("--uids-file", type=Path, default=None, help="Small batch: use only these Train cases")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--beta", type=float, default=1e-6)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--down4", action="store_true",
                    help="4th tier downsample (r_s=16) low-byte tier, §82.42.26: bottleneck voxels ÷8, with --c 5 yields ~4.3 kB")
    ap.add_argument("--rs-extra", type=int, default=None,
                    help="§82.42.61: Additional levels beyond three downsampling (r_s = 8·2^k); default remains --down4, behavior unchanged")
    ap.add_argument("--ckpt-dec", action="store_true", help="§82.42.61: Decode side residual block activation recompute, only memory saving (same numerical expression); default off, behavior unchanged")
    ap.add_argument("--faithful", action="store_true",
                    help="Disable augmentation, warmup and gradient clipping to match the original setup. Ignore --warmup and --clip.")
    ap.add_argument("--faithful-clip", type=float, default=0.0, help="Effective only under --faithful; >0 = pre-registered fallback, gradient norm clipping")
    ap.add_argument("--empty-cache", action="store_true",
                    help="torch.cuda.empty_cache() after each micro-batch (to prevent fragmentation OOM: 0.5 mm max case singleton peak ~73 GB; do not modify values)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-min", type=float, default=30.0)
    ap.add_argument("--mb-blocks", type=int, default=10000, help="Upper limit of bottleneck coordinate count for micro-batch (gradient accumulation, solely for VRAM limitation)")
    ap.add_argument("--keep-every", type=int, default=0, help=">0: save a copy every so many steps as step_<n>.pt (for backup only, not for selection)")
    a = ap.parse_args()
    if a.faithful:
        a.warmup = 0; a.clip = a.faithful_clip                              # clip ≤ 0 = no clipping (only norm calculation below)

    if a.uids_file:
        uids = read_uids(a.uids_file)
        train = set(split_uids("Train"))
        bad = [u for u in uids if u not in train]
        if bad:
            raise SystemExit(f"--uids-file contains cases that do not belong to Train: {bad[:3]}")
    else:
        uids = split_uids("Train", a.datasets)
    assert_not_test(uids)

    import torch
    import MinkowskiEngine as ME
    from vs_model import VAEsselSparse, n_params
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    model = VAEsselSparse(c=a.c, window=a.window, down4=a.down4, extra=a.rs_extra).to(dev)
    if a.ckpt_dec:
        model.enable_dec_ckpt()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    step = 0
    ck = a.out / "last.pt"
    if ck.is_file():
        s = torch.load(ck, map_location="cpu")                              # rng_cpu must be a CPU ByteTensor (setting map_location=dev moves it to CUDA, causing TypeError in set_rng_state)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); step = int(s["step"])
        torch.set_rng_state(s["rng_cpu"]); torch.cuda.set_rng_state(s["rng_cuda"])  # torch 1.13 set_rng_state accepts only CPU ByteTensor (internal CUDA transfer)
        print(f"Resuming at {step} steps", flush=True)
    else:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        here = Path(__file__).resolve().parent
        cfg = dict(args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, n_params=n_params(model),
                   widths=list(model.widths), n_train=len(uids), datasets=sorted({u.split("__")[0] for u in uids}), rs=model.rs,
                   git_head=head, sha256={f: sha256(here / f) for f in ("vs_train.py", "vs_model.py", "vs_common.py")},
                   gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=torch.__version__, me=ME.__version__,
                   started=time.strftime("%Y-%m-%d %H:%M:%S"),
                   epochs=round(a.steps * a.batch / len(uids), 2))
        (a.out / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
        (a.out / "train_uids.txt").write_text("\n".join(uids) + "\n")
        print(f"parameter count {n_params(model):,}; training cases {len(uids)}; {a.steps} step × batch {a.batch} ≈ {cfg['epochs']} epoch", flush=True)

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))                  # kill <PID> gracefully pops stack, DataLoader worker process exits accordingly (no orphans occupying GPU memory)
    ds = CaseData(uids, a.data, model.rs, a.seed, aug=not a.faithful)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, sampler=EpochStream(len(uids), a.batch, a.seed, step * a.batch),
                                     collate_fn=collate, num_workers=a.workers, prefetch_factor=4, persistent_workers=a.workers > 0)
    model.train()
    hist = open(a.out / "history.jsonl", "a")
    acc = dict(loss=0.0, bce=0.0, kl=0.0, n=0, sec=0.0, n_in=0, n_out=0, n_tok=0, acc=0.0, pos=0.0, n_mb=0)
    t_ck = time.monotonic(); it = iter(dl); torch.cuda.reset_peak_memory_stats()
    while step < a.steps:
        t0 = time.monotonic()
        P, idx, nblk = next(it)
        lr = a.lr * min(1.0, (step + 1) / max(a.warmup, 1))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        mbs = micro_batches(nblk, a.mb_blocks)
        loss = bce = kl = 0.0; st = dict(n_in=0, n_out=0, n_tok=0, covered=0, acc=0.0, pos_frac=0.0)
        for mb in mbs:
            if a.empty_cache:
                torch.cuda.empty_cache()
            coords = ME.utils.batched_coordinates([torch.from_numpy(P[j]) for j in mb], dtype=torch.int32, device=dev)
            x = ME.SparseTensor(torch.ones(len(coords), 1, device=dev), coordinates=coords, device=dev)
            l_mb, b_mb, k_mb, s_mb = loss_fn(model, x, a.beta)
            if not torch.isfinite(l_mb):
                (a.out / "NONFINITE.json").write_text(json.dumps(dict(step=step, uids=[uids[idx[j]] for j in mb], loss=float(l_mb))))
                raise SystemExit(f"index {step} Step loss is not finite: {[uids[idx[j]] for j in mb]}")
            w = len(mb) / len(P)
            (l_mb * w).backward()
            loss += float(l_mb) * w; bce += float(b_mb) * w; kl += float(k_mb) * w
            for k in ("n_in", "n_out", "n_tok", "covered"):
                st[k] += s_mb[k]
            st["acc"] += s_mb["acc"] * w; st["pos_frac"] += s_mb["pos_frac"] * w
            del x, l_mb
            if a.empty_cache:                                               # The graph and coordinate manager (kernel mapped in VRAM) of the previous micro-batch is carried over to the next micro-batch
                del b_mb, k_mb, coords; gc.collect()
        if a.clip > 0:
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        else:                                                               # Fidelity version: no cropping, only record norm
            gn = torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None))
            if not torch.isfinite(gn):
                (a.out / "NONFINITE.json").write_text(json.dumps(dict(step=step, uids=[uids[j] for j in idx], grad_norm=float(gn))))
                raise SystemExit(f"index {step} step gradient norm not finite: {[uids[j] for j in idx]}")
        opt.step(); step += 1
        torch.cuda.synchronize()
        dt = time.monotonic() - t0
        acc["loss"] += loss; acc["bce"] += bce; acc["kl"] += kl; acc["n"] += 1; acc["sec"] += dt
        acc["n_in"] += st["n_in"]; acc["n_out"] += st["n_out"]; acc["n_tok"] += st["n_tok"]; acc["acc"] += st["acc"]; acc["pos"] += st["pos_frac"]
        acc["n_mb"] += len(mbs)
        if st["covered"] != st["n_in"]:
            raise SystemExit(f"Decoding evaluated coordinates do not cover all ground truth foreground: {st}")
        if step % a.log_every == 0 or step == a.steps:
            n = acc["n"]
            rec = dict(step=step, lr=lr, loss=round(acc["loss"] / n, 6), bce=round(acc["bce"] / n, 6), kl=round(acc["kl"] / n, 2),
                       acc=round(acc["acc"] / n, 5), pos_frac=round(acc["pos"] / n, 4), grad_norm=round(float(gn), 4),
                       n_in=acc["n_in"] // n, n_out=acc["n_out"] // n, n_tok=acc["n_tok"] // n, micro_per_step=round(acc["n_mb"] / n, 3),
                       sec_per_step=round(acc["sec"] / n, 4), mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                       t=time.strftime("%H:%M:%S"))
            hist.write(json.dumps(rec) + "\n"); hist.flush(); print(json.dumps(rec), flush=True)
            acc = {k: 0 if k != "sec" else 0.0 for k in acc}
        if time.monotonic() - t_ck > a.ckpt_min * 60 or step == a.steps or (a.keep_every and step % a.keep_every == 0):
            s = dict(model=model.state_dict(), opt=opt.state_dict(), step=step, c=a.c, window=a.window, rs=model.rs, widths=model.widths,
                     down4=model.down4, extra=model.n_extra,
                     rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state())
            tmp = a.out / "last.pt.tmp"; torch.save(s, tmp); tmp.replace(ck); t_ck = time.monotonic()
            if a.keep_every and step % a.keep_every == 0:
                torch.save(s, a.out / f"step_{step}.pt")
    (a.out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + f" step {step}\n")
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
