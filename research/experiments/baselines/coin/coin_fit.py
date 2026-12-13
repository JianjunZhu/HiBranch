#!/usr/bin/env python3
"""§82.42.50 Contrast method COIN (Dupont et al., arXiv:2103.03123v2): official code third_party/coin @ a21e507 (MIT) adapter for mixed bank 3D binary mask.

One case fits one SIREN (official siren.py imported exactly as is, no modifications), no network sharing; representation = all network parameters (disk precision 16-bit, same as official half-precision).
Only the five configurations from Appendix A or official README (num_layers × layer_size): L5W20, L5W30, L10W28, L10W40, L13W49.

Follow official retained behavior (source see experiment log §82.42.50 append record 1):
  Network Siren(dim_in, dim_hidden=W, dim_out, num_layers=L, final_activation=Identity, w0_initial=30, w0=30):
          L layers of "linear + sin(30·)" followed by 1 linear output layer; initialized as in siren.py: (first layer U(±1/dim_in), remaining layers U(±sqrt(6/dim_in)/30), biases in the same interval)
  optimize with torch.optim.Adam(parameters, lr=2e-4) (rest default), 50,000 iterations, MSELoss, constant learning rate, no regularization
  copy line by line from training.py: at each step, compute psnr = −10·log10(MSE) using the prediction before update (official get_clamped_psnr in training actually only clamps)
          target rounded, no truncation for predictions, so this quantity corresponds one-to-one with training loss; psnr exceeds the maximum value across all previous steps and i > num_iters / 2,
          Copy the "weights after this step's update" into best_model; best_model's initial value is the initial weights (when the maximum value is never refreshed in the latter phase, the initial weights are output as per official specification)
  Save; training in fp32; best_model converted to half-precision (.half()) then evaluated on GPU using half-precision coordinates for final reconstruction (officially reported hp row)

Differences from official main.py / training.py / util.py (only these; numbered to match the four registered adaptations, followed by implementation-level differences):
  1. Input 2D → 3D. Coordinates: voxel index i_k ∈ {0..n_k−1} mapped axis-wise to [−1, 1]: x_k = 2·(i_k / (n_k − 1) − 0.5), same computation order as official
     util.to_coordinates_and_features. [Note]Official code divides both axes by (img.shape[1] − 1) (i.e., normalizes only by height), the width axis of Kodak banner images actually falls within
     [-1, 2.0], inconsistent with Appendix A of the paper "coordinate normalized to [-1, 1]"; here follows the paper text and Pre-registration Item 1 (linear mapping of each axis to [-1, 1]), not reproducing this one-only
     Code details on meaningful aspect ratio in 2D images. Domain = entire array of preprocessed mask in bank (same as B3a array).
  Output 3 channels → 1 channel; regression target = mask value {0, 1} (float32); loss = MSE; decode = half-precision output at all voxel centers > 0.5. No connected component processing.
  3. Batch: --batch 0 = full batch (official). When voxel count exceeds TRAIN_CHUNK, gradient accumulation is performed block-wise (per-block loss = sum of squared errors within block / total voxels, mathematically equivalent to full batch).
     --batch N > 0 = [deviation from the paper, enabled only when the budget condition of pre-registration item 3 holds]at each step, uniformly randomly sample N with replacement across all voxels (unbiased estimate of the same loss),
     Number of iterations unchanged; cases with voxel count ≤ N still use full batch. Step selection see 4b.
  4. No image PSNR: the learning rate step in training is originally −10·log10(training MSE), directly computable; full-batch mode proceeds as per official, unchanged.
     4b. [Second deviation arising from deviation 3; to be determined in small batch, see additional record 2] In sampling mode, the MSE used at a step does not take the points from that batch (sampling noise: the first half coincidentally)
     A very small step will permanently prevent the later half from updating the maximum value, resulting in output equal to initial weights under official rules (occurring 4 out of 5 small-batch 5-fit iterations), instead of every SELECT_EVERY = 1,000 steps
     Compute once training MSE over all voxels (i.e., the official metric, just temporally subsampled); follow official unchanged: record maximum throughout, copy only in second half, initial weights as initial weights.
  Random seed: official default random.randint(1, 1e6) (not fixed), set once per dataset per process. Here, before each fitting: torch.manual_seed(seed) +
     torch.cuda.manual_seed_all(seed) (default 0), results are independent of job order and process partitioning; initial weights are identical across cases within the same tier.
     Officially uses set_default_tensor_type('torch.cuda.FloatTensor') for GPU initialization; here, initializes on CPU and transfers to GPU (same distribution, different specific random numbers).
  torch version: official 1.7.0, here a6000's vesseltok environment uses torch 2.5.1 (Adam default uses foreach implementation, math is identical).
  7. No tqdm, no step-wise logging (officially logs loss / psnr per step); here log loss every LOG_EVERY steps, and additionally record the selected step number and refresh count.
  8. Save: weights/<uid>.pt = half-precision state_dict + array shape (decode only this file); weights_fp32/<uid>.pt = official best_model (fp32),
     corresponds to official best_model_{i}.pt) + last step weights + optimizer state (for subsequent training / diagnosis).
  9. Decode chunk evaluation (DECODE_CHUNK, same at encoding and decoding); calculate coordinates first in fp32 then convert to half-precision (same as official coordinates.half()).

Output per case per tier (--arm-template, e.g., <out>/coin_{tier}):
  masks/<uid>.npz        bits = np.packbits(mask.ravel()), shape (same as mask in bank, C-order); no connected component processing
  weights/<uid>.pt       See above
  bytes.jsonl            uid, ds, tier, n_scalars (number of network parameters), side_scalars = 3 (array shape), bytes = 2 × (n_scalars) + 2 × 3, ok and diagnostics
  logs/<uid>.json        loss curve, etc
ok = fitting completed, no NaN; after writing and reading back half-precision weights, the mask decoded from the network built solely from this file matches the half-precision reconstruction voxel-wise at the end of fitting.

Paths are provided by environment variables (the native and a6000 share the same script):
  COIN_BANK mixed bank (default: data/mixed_bank_v1), COIN_SPLITS split files, COIN_REPO official repository, COIN_OUT output root directory.
The list is drawn only from the Train/Val split; any uid present in the Test list is excluded. Set CUDA_VISIBLE_DEVICES before running (the script checks before import torch).

subcommands: fit (fit + decode + verify + save to disk), time (measure time per step only, no results saved).
"""
import argparse, fcntl, importlib.util, json, math, os, sys, time
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BANK = Path(os.environ.get("COIN_BANK", "data/mixed_bank_v1"))
SPLITS = Path(os.environ.get("COIN_SPLITS", ROOT / "configs/experiments/splits_v2.json"))
REPO = Path(os.environ.get("COIN_REPO", ROOT / "third_party/coin"))
OUT = Path(os.environ.get("COIN_OUT", ROOT / "outputs/baselines"))

# python main.py -fd --num_layers L --layer_size W
TIERS = OrderedDict([("L5W20", (5, 20)), ("L5W30", (5, 30)), ("L10W28", (10, 28)), ("L10W40", (10, 40)), ("L13W49", (13, 49))])
NUM_ITERS = 50000      # main.py --num_iters default (Appendix A of the paper: 50k iterations)
LR = 2e-4              # main.py --learning_rate default (Appendix A of the paper)
W0 = 30.0              # main.py --w0 default
W0_INITIAL = 30.0      # main.py --w0_initial default
SEED = 0               # Official does not fix seed; here fixed (difference 5)
TRAIN_CHUNK = 1 << 21  # Block of blocks for full batch gradient accumulation (approx. 2.1 million points; L13W49 activation per point ~5 kB → approx. 11 GB)
DECODE_CHUNK = 1 << 20 # Decode block (encoding and decoding ends are identical)
LOG_EVERY = 100
SELECT_EVERY = 1000    # Sampling mode: compute training MSE on all voxels every X steps for step selection (difference 4b); batch mode not used, proceed as official
PROGRESS_EVERY = 5000
SIDE_SCALARS = 3       # Array shape: 3 numbers (uint16)


# ---------------------------------------------------------------- Data entry (same as experiments/mixed/common.py, inr_codec.train20)

def _splits():
    return json.load(open(SPLITS))["datasets"]


def uids(split):
    if split not in ("Train", "Val"):
        raise SystemExit(f"Refusing to read split {split!r}: Only use Train / Val (do not read Test)")
    return [(ds, f"{ds}__{c.replace('/', '~')}") for ds, e in _splits().items() for c in e[split]]


def train20():
    ids = uids("Train")
    return [x[1] for ds in sorted({d for d, _ in ids}) for x in [y for y in ids if y[0] == ds][:2]][:20]


def assert_not_test(ids):
    test = {f"{ds}__{c.replace('/', '~')}" for ds, e in _splits().items() for c in e["Test"]}
    bad = [u for u in ids if u in test]
    if bad:
        raise SystemExit(f"Refuse to process case Test {len(bad)} cases: {bad[:3]}")
    return list(ids)


def resolve_uids(spec):
    if spec == "val704":
        out = [u for _, u in uids("Val")]
    elif spec == "train20":
        out = train20()
    else:
        out = [u for u in spec.split(",") if u]
    return assert_not_test(out)


def load_mask(uid):
    d = np.load(BANK / f"{uid}.npz")
    shape = tuple(int(x) for x in d["crop_shape"])
    return np.unpackbits(d["mask_bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)


# Official Network and Coordinates

def official_siren():
    spec = importlib.util.spec_from_file_location("coin_siren", REPO / "siren.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.Siren


def make_model(Siren, L, W):
    import torch
    # Line 59–67 of official main.py: dim_in 2 → 3, dim_out 3 → 1
    return Siren(dim_in=3, dim_hidden=W, dim_out=1, num_layers=L, final_activation=torch.nn.Identity(),
                 w0_initial=W0_INITIAL, w0=W0)


class Grid:
    """Flatten voxel index → normalized coordinates. Official util.to_coordinates_and_features: coordinates / (n - 1) - 0.5, then *= 2 (fp32)."""

    def __init__(self, shape, dev):
        import torch
        self.shape = tuple(int(x) for x in shape); self.N = int(np.prod(self.shape)); self.dev = dev
        self.den = torch.tensor([max(n - 1, 1) for n in self.shape], dtype=torch.float32, device=dev)
        self.HW = self.shape[1] * self.shape[2]; self.W = self.shape[2]

    def coords(self, idx):
        import torch
        z = torch.div(idx, self.HW, rounding_mode="floor"); r = idx - z * self.HW
        y = torch.div(r, self.W, rounding_mode="floor"); x = r - y * self.W
        c = torch.stack([z, y, x], 1).float()
        c = c / self.den - 0.5
        c *= 2
        return c


def n_params_of(L, W):
    return (3 * W + W) + (L - 1) * (W * W + W) + (W + 1)


# Fitting (official training.Trainer loop)

def full_mse(model, grid, target):
    """Current weight training MSE (fp32, no gradient, block-wise) used only in sampling mode step selection (difference 4b)."""
    import torch
    sse = torch.zeros((), device=grid.dev, dtype=torch.float64)
    with torch.no_grad():
        for s in range(0, grid.N, TRAIN_CHUNK):
            idx = torch.arange(s, min(s + TRAIN_CHUNK, grid.N), device=grid.dev)
            sse += (model(grid.coords(idx))[:, 0] - target[idx].float()).pow(2).sum(dtype=torch.float64)
    return (sse / grid.N).float()


def fit(model, grid, target, num_iters, batch, seed, log_every=LOG_EVERY, tag=None, select_every=SELECT_EVERY):
    """target: flattened bool tensor (GPU). batch = 0 means full batch; for > 0 and < N, uniformly sample batch indices with replacement (difference 3)."""
    import torch
    dev = grid.dev; N = grid.N
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)                 # training.py line 18
    loss_func = torch.nn.MSELoss()                                          # training.py line 21
    best_vals = {"psnr": 0.0, "loss": 1e8}                                  # training.py line 22
    best_model = OrderedDict((k, v.detach().clone()) for k, v in model.state_dict().items())   # Line 25: initial_value = initial_weight
    sampled = 0 < batch < N
    g = torch.Generator(device=dev); g.manual_seed(seed + 1)
    all_idx = None if (sampled or N > TRAIN_CHUNK) else torch.arange(N, device=dev)
    coords_all = grid.coords(all_idx) if all_idx is not None else None
    feats_all = target.float().unsqueeze(1) if all_idx is not None else None
    curve, best_iter, n_best, nan, sel_curve = [], -1, 0, False, []
    t_print = time.monotonic()
    for i in range(num_iters):
        optimizer.zero_grad()
        if sampled:
            idx = torch.randint(N, (batch,), device=dev, generator=g)
            predicted = model(grid.coords(idx))
            loss = loss_func(predicted, target[idx].float().unsqueeze(1))
            loss.backward()
        elif coords_all is not None:
            predicted = model(coords_all)
            loss = loss_func(predicted, feats_all)
            loss.backward()
        else:                                                               # Full-batch, block-wise gradient accumulation (mathematically equivalent to full-batch)
            loss = torch.zeros((), device=dev)
            for s in range(0, N, TRAIN_CHUNK):
                idx = torch.arange(s, min(s + TRAIN_CHUNK, N), device=dev)
                predicted = model(grid.coords(idx))
                part = (predicted - target[idx].float().unsqueeze(1)).pow(2).sum() / N
                part.backward()
                loss = loss + part.detach()
        optimizer.step()
        # psnr = get_clamped_psnr(predicted, features) = 20·log10(1) − 10·log10(mean((predicted − features)²))
        lv = loss.item()
        psnr = 20. * np.log10(1.) - 10. * loss.detach().log10().item()
        if not math.isfinite(lv):
            nan = True
            break
        if sampled:
            # Difference 4b: Sampling noise in MSE at single-step batches causes low values in the first half to permanently freeze the maximum value in the second half (official rule output = initial weights).
            # So convert the selected quantity back to the original scale—total voxel training MSE—without computing it at every step, instead compute it every select_every steps (using weights updated at this step);
            # The rest follows official: record the maximum PSNR throughout, copy only when i > num_iters / 2, best_model initial value = initial weights.
            if (i + 1) % select_every != 0:
                sel = None
            else:
                fl = full_mse(model, grid, target); sel = (fl.item(), 20. * np.log10(1.) - 10. * fl.log10().item())
                sel_curve.append([i, round(sel[0], 8)])
        else:
            sel = (lv, psnr)
        if sel is not None:
            if sel[0] < best_vals["loss"]:
                best_vals["loss"] = sel[0]
            if sel[1] > best_vals["psnr"]:
                best_vals["psnr"] = sel[1]
                if i > int(num_iters / 2.):
                    for k, v in model.state_dict().items():
                        best_model[k].copy_(v)
                    best_iter = i; n_best += 1
        if i % log_every == 0 or i == num_iters - 1:
            curve.append(round(lv, 8))
        if tag and (i % PROGRESS_EVERY == 0 or time.monotonic() - t_print > 600):   # Only monitor if logs are progressing (officially using tqdm)
            t_print = time.monotonic()
            print(f"  {tag} iter {i} loss {lv:.6f} {time.strftime('%T')}", flush=True)
    return dict(best_model=best_model, best_vals=best_vals, best_iter=best_iter, n_best=n_best, curve=curve, nan=nan, sel_curve=sel_curve,
                sampled=bool(sampled), optimizer=optimizer, last_iter=i)


def decode(Siren, sd, L, W, shape, dev, half=True):
    """Evaluate all voxel centers > 0.5 → bool volume (no connected component processing). half: convert model and coordinates to half precision (official main.py lines 102–103)."""
    import torch
    model = make_model(Siren, L, W).to(dev); model.load_state_dict(sd)
    if half:
        model = model.half()
    grid = Grid(shape, dev); out = torch.empty(grid.N, dtype=torch.bool, device=dev)
    with torch.no_grad():
        for s in range(0, grid.N, DECODE_CHUNK):
            idx = torch.arange(s, min(s + DECODE_CHUNK, grid.N), device=dev)
            c = grid.coords(idx)
            if half:
                c = c.half()
            out[s:s + len(idx)] = model(c)[:, 0] > 0.5
    return out.view(*grid.shape).cpu().numpy()


def dice(P, Lm):
    s = int(P.sum()) + int(Lm.sum())
    return 2.0 * int(np.logical_and(P, Lm).sum()) / s if s else 1.0


def append_jsonl(path, rec):
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX); fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush(); fcntl.flock(fh, fcntl.LOCK_UN)


def done_uids(arm):
    f = arm / "bytes.jsonl"
    return {r["uid"] for r in map(json.loads, open(f)) if r.get("ok")} if f.is_file() else set()


def claim(arm, name, uid):
    d = arm / name; d.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(d / uid, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()} {os.environ.get('CUDA_VISIBLE_DEVICES', '?')} {time.strftime('%F %T')}\n".encode()); os.close(fd)
    return True


def run_case(Siren, uid, tier, arm, a, dev):
    import torch
    L, W = TIERS[tier]; t0 = time.monotonic()
    mk = load_mask(uid); shape = mk.shape
    for sub in ("masks", "weights", "weights_fp32", "logs"):
        (arm / sub).mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)          # main.py lines 35–36 (difference 5)
    model = make_model(Siren, L, W).to(dev)
    n_par = int(sum(p.numel() for p in model.parameters())); assert n_par == n_params_of(L, W)
    grid = Grid(shape, dev); target = torch.from_numpy(np.ascontiguousarray(mk).ravel()).to(dev)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t1 = time.monotonic()
    R = fit(model, grid, target, a.num_iters, a.batch, a.seed, tag=f"{uid} {tier}", select_every=a.select_every)
    torch.cuda.synchronize(); t2 = time.monotonic()
    last = OrderedDict((k, v.detach().clone()) for k, v in model.state_dict().items())
    best = R["best_model"]
    torch.save(dict(best_model={k: v.cpu() for k, v in best.items()}, last_model={k: v.cpu() for k, v in last.items()},
                    optimizer=R["optimizer"].state_dict(), last_iter=R["last_iter"], best_iter=R["best_iter"],
                    num_layers=L, layer_size=W, shape=list(shape), seed=a.seed, batch=a.batch), arm / "weights_fp32" / f"{uid}.pt")
    hp = OrderedDict((k, v.half().cpu()) for k, v in best.items())          # main.py line 102 func_rep.half()
    wpath = arm / "weights" / f"{uid}.pt"
    torch.save(dict(state_dict=hp, num_layers=L, layer_size=W, shape=list(shape)), wpath)
    P_end = decode(Siren, OrderedDict((k, v.half()) for k, v in best.items()), L, W, shape, dev, half=True)   # Half-precision reconstruction at fitting completion
    z = torch.load(wpath, map_location="cpu")                               # Decoder reads only the disk file
    same_w = all(z["state_dict"][k].dtype == torch.float16 and torch.equal(z["state_dict"][k], hp[k]) for k in hp)
    P = decode(Siren, z["state_dict"], z["num_layers"], z["layer_size"], tuple(z["shape"]), dev, half=True)
    mask_ok = bool(P.shape == mk.shape and np.array_equal(P, P_end))
    np.savez(arm / "masks" / f"{uid}.npz", bits=np.packbits(P.ravel()), shape=np.array(P.shape))
    P_fp = decode(Siren, best, L, W, shape, dev, half=False)                # Diagnosis: fp32's best_model (official fp row)
    P_last = decode(Siren, last, L, W, shape, dev, half=False)              # Diagnosis: last step (fp32)
    t3 = time.monotonic()
    cv = R["curve"]
    rec = dict(uid=uid, ds=uid.split("__")[0], tier=tier, num_layers=L, layer_size=W, n_scalars=n_par, side_scalars=SIDE_SCALARS,
               bytes=2 * n_par + 2 * SIDE_SCALARS, bytes_weights_only=2 * n_par,
               ok=bool(same_w and mask_ok and not R["nan"]), weights_ok=bool(same_w), mask_ok=mask_ok, nan=bool(R["nan"]),
               mode="sample" if R["sampled"] else "full", batch=int(a.batch) if R["sampled"] else int(grid.N), n_vox=int(grid.N),
               num_iters=a.num_iters, seed=a.seed, select_every=int(a.select_every) if R["sampled"] else 1, best_iter=R["best_iter"], n_best_updates=R["n_best"],
               dice=round(dice(P, mk), 6), dice_fp32=round(dice(P_fp, mk), 6), dice_last_fp32=round(dice(P_last, mk), 6),
               n_diff_hp_vs_fp32=int((P != P_fp).sum()), fg_ref=int(mk.sum()), fg_pred=int(P.sum()),
               loss_first=cv[0], loss_last=cv[-1], loss_best=round(R["best_vals"]["loss"], 8), psnr_best=round(R["best_vals"]["psnr"], 4),
               shape=list(shape), prep_sec=round(t1 - t0, 2), fit_sec=round(t2 - t1, 2), decode_sec=round(t3 - t2, 2),
               total_sec=round(time.monotonic() - t0, 2), peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
               gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "?"), host=os.uname().nodename, host_pid=os.getpid(), torch=torch.__version__,
               finished=time.strftime("%F %T"))
    (arm / "logs" / f"{uid}.json").write_text(json.dumps(dict(rec, loss_curve=cv, log_every=LOG_EVERY, select_curve=R["sel_curve"]), ensure_ascii=False))
    del target, grid, model, R; torch.cuda.empty_cache()
    return rec


def fit_main(a):
    import torch
    torch.set_num_threads(a.threads)
    dev = torch.device("cuda"); Siren = official_siren()
    todo = resolve_uids(a.uids)
    if a.shuffle:
        todo = [todo[i] for i in np.random.RandomState(0).permutation(len(todo))]   # Datasets interleaved; independent random number object
    if a.sort_size:                                                        # Process cases with fewer voxels first (read only crop_shape)
        todo = sorted(todo, key=lambda u: int(np.prod(np.load(BANK / f"{u}.npz")["crop_shape"])))
    k, n = (int(x) for x in a.shard.split("/")); todo = todo[k::n]
    arms = {t: Path(a.arm_template.format(tier=t)) for t in a.tiers}
    for arm in arms.values():
        arm.mkdir(parents=True, exist_ok=True)
    print(f"pid {os.getpid()} gpu {os.environ.get('CUDA_VISIBLE_DEVICES')}: {len(todo)} case × {a.tiers}, batch = {a.batch}(0 = (all batches), "
          f"num_iters = {a.num_iters}, torch {torch.__version__}", flush=True)
    jobs = [(u, t) for t in a.tiers for u in todo] if a.order == "tier" else [(u, t) for u in todo for t in a.tiers]
    for uid, t in jobs:
        if a.deadline and time.time() > a.deadline:
            print(f"DEADLINE has passed ({time.strftime('%F %T')}), Do not start a new fit", flush=True)
            break
        if True:
            arm = arms[t]
            if uid in done_uids(arm) or (a.claim and not claim(arm, a.claim, uid)):
                continue
            for attempt in range(a.oom_retries + 1):
                try:
                    rec = run_case(Siren, uid, t, arm, a, dev); rec["oom_retries"] = attempt
                    break
                except torch.cuda.OutOfMemoryError as ex:
                    import traceback; traceback.print_exc()
                    rec = dict(uid=uid, ds=uid.split("__")[0], tier=t, ok=False, error=repr(ex)[:300])
                    if attempt < a.oom_retries:
                        torch.cuda.empty_cache(); print(f"OOM {uid} {t}, {a.oom_wait} s before retrying the entire case (attempt {attempt + 1} )", flush=True)
                        time.sleep(a.oom_wait)
                except Exception as ex:
                    import traceback; traceback.print_exc()
                    rec = dict(uid=uid, ds=uid.split("__")[0], tier=t, ok=False, error=repr(ex)[:300]); break
            append_jsonl(arm / "bytes.jsonl", rec)
            print(json.dumps({kk: rec.get(kk) for kk in ("uid", "tier", "ok", "mode", "batch", "dice", "dice_fp32", "dice_last_fp32", "best_iter",
                                                         "n_best_updates", "loss_first", "loss_last", "fit_sec", "total_sec", "peak_mem_gb", "error")},
                             ensure_ascii=False), flush=True)
    print("ALL_DONE", flush=True)


def time_main(a):
    """Measure time per step: run warm + n steps of official loop for each (case, tier, batch), report seconds per step; no results saved."""
    import torch
    dev = torch.device("cuda"); Siren = official_siren()
    for uid in resolve_uids(a.uids):
        mk = load_mask(uid); grid = Grid(mk.shape, dev); target = torch.from_numpy(np.ascontiguousarray(mk).ravel()).to(dev)
        for t in a.tiers:
            L, W = TIERS[t]
            for b in a.batches:
                torch.manual_seed(a.seed); model = make_model(Siren, L, W).to(dev)
                steps = a.steps_full if (b == 0 or b >= grid.N) else a.steps
                fit(model, grid, target, a.warm, b, a.seed); torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(); t0 = time.monotonic()
                fit(model, grid, target, steps, b, a.seed); torch.cuda.synchronize()
                dt = (time.monotonic() - t0) / steps
                print(json.dumps(dict(uid=uid, tier=t, n_vox=grid.N, batch=b, sec_per_step=round(dt, 5), steps=steps,
                                      pts_per_sec=round((grid.N if (b == 0 or b >= grid.N) else b) / dt),
                                      peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                                      est_sec_50k=round(dt * NUM_ITERS, 1), tag=a.tag)), flush=True)
                del model; torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--uids", required=True, help="val704 | train20 | comma-separated uid")
    f.add_argument("--tiers", nargs="+", default=list(TIERS), choices=list(TIERS))
    f.add_argument("--arm-template", default=str(OUT / "coin_{tier}"))
    f.add_argument("--batch", type=int, default=0, help="0 = full batch (official); N > 0 = uniformly random sample N voxels per step (deviation from paper setting)")
    f.add_argument("--num-iters", type=int, default=NUM_ITERS)
    f.add_argument("--seed", type=int, default=SEED)
    f.add_argument("--select-every", type=int, default=SELECT_EVERY, help="Sampling mode: how many steps between calculating training MSE over all voxels (full batch mode is invalid)")
    f.add_argument("--claim", default="", help="Assign task as <arm>/<name>/<uid> atomic claim (multi-process dynamic load balancing); upon process exit, switch name and rerun to make up for the gap")
    f.add_argument("--shard", default="0/1"); f.add_argument("--shuffle", action="store_true")
    f.add_argument("--order", default="case", choices=["case", "tier"], help="case: complete each tier per case; tier: process all cases in order of --tiers before moving to the next tier")
    f.add_argument("--threads", type=int, default=2)
    f.add_argument("--sort-size", action="store_true", help="Cases sorted by voxel count ascending")
    f.add_argument("--deadline", type=float, default=0, help="Unix time; do not start new fits after completion (once a fit is done). 0 = disabled")
    f.add_argument("--oom-retries", type=int, default=3); f.add_argument("--oom-wait", type=int, default=60)
    t = sub.add_parser("time")
    t.add_argument("--uids", required=True); t.add_argument("--tiers", nargs="+", default=list(TIERS), choices=list(TIERS))
    t.add_argument("--batches", type=int, nargs="+", default=[0])
    t.add_argument("--warm", type=int, default=5); t.add_argument("--steps", type=int, default=200); t.add_argument("--steps-full", type=int, default=10)
    t.add_argument("--seed", type=int, default=SEED); t.add_argument("--tag", default="")
    a = ap.parse_args()
    {"fit": fit_main, "time": time_main}[a.cmd](a)


if __name__ == "__main__":
    main()
