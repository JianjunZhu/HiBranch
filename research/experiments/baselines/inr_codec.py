#!/usr/bin/env python3
"""§82.41 Experiment 4(a): Per-case INR Codec Baseline (COIN / TrIND-style). A separate MLP is overfitted per case, with no shared network.

Coding (per case):
  x_k = (2 * i_k + 1) / n_k - 1
  Fixed random Fourier features γ(x) = [sin 2πBx, cos 2πBx], B = σ·B0, B0 ∈ R^{64×3} ~ N(0,1),
          seed FOURIER_SEED fixed, same encoding and decoding ends, no bitstream; σ ∈ {4, 8, 16} using only first 20 cases of Train (w = 32) selected
  Network MLP 128 → w → w → w → w → 1 (4 hidden layers, SiLU), output 1 occupancy logit
  training    step 64k points = 32k surface (|symbol EDT| < 2 voxel center) + 32k uniformly sampled voxel centers within clipping box;
          BCE; Adam lr 1e-3 cosine annealing to 0, 15000 steps
  Quantify, per-slice (weights and biases separated) Δ = max|θ| / 127, Δ take float16 (consistent with head storage); integer ∈ [−127, 127];
          STE quantization-aware fine-tuning 2000 steps (Adam lr 1e-4, constant)
  Entropy coding: per-tensor zero-mean discrete Laplace, scale fitted by maximum likelihood (entropy_model.fit_scale) then cast to float16;
          constriction QuantizedLaplace(-127, 127) interval coding, all tensors in one bitstream; decoding checks integer bit-by-bit equality
  bitstream header 51 B = cropping size 3×uint16 (6 B) + σ index uint8 + 4 hidden layer widths uint8 + 10 tensors' (Δ, scale) each float16;
          Following comes the uint32 words output by the interval encoder. bytes = bitstream file size (including header)
Decode: read bitstream file → integers → dequantize → compute logit > 0 on all voxel centers → keep_components (same connected components retention).
ok = the decoded integer matches the encoded end bit by bit AND the decoded end reconstruction matches the encoded end final reconstruction bit by bit.

Superficial zone: |symbol EDT| < 2 voxels ⟺ there exists another voxel in the 26-neighborhood with integer squared Euclidean distance (squared distance is integer, < 4 implies 1, 2, 3),
So use 3×3×3 expansion/erosion calculation on GPU (no boundary handling outside array, consistent with scipy EDT considering only array interior).

Subcommands:
  encode training + quantization + encoding + decode bitstream file verification + store reconstructed; --shard k/n distribute the task table among multiple processes
  choose σ selection: Train first 20 cases, w = 32, final reconstructed Dice median per σ within grid, take maximum → inr_choice.json
  redecode in new process (swap card) re-decodes entire arm cases solely from bitstream file, bit-by-bit comparison with existing reconstruction → redecode_gpu<card_number>.jsonl

§82.42.2 (B3a extended to Val 704 case) adds only optional parameters; default behavior matches §82.41 execution bit by bit:
  encode --uids val704 (Val all 704 cases); --choice specify σ selection file (default inr_choice.json);
         --claim: Multiple processes run the same job table, atomically claim job via <arm>/claims/<uid> (dynamic allocation, replacing static --shard);
         Each case record adds n_scalars (= n_params, number of free scalar values per case);
         --oom-retries N (default 0): wait for OOM for oom_wait seconds before retrying the entire case (same seed, same result), record oom_retries.
  choose --grid 1,2,4 (default 4,8,16), --out (default inr_choice.json); criterion unchanged.
  redecode --shard k/n; skip cases already output in this card; only verify cases marked "ok" in bytes.jsonl; --oom-retries same as above.
σ table SIGMAS (bitstream header) unchanged, original bitstream remains decodable.

§82.42.55(2026-10-14, comparison method wrap-up, "all methods compared by fp32, by parameter count") adds only an optional switch; default behavior remains unchanged:
  encode --fp32-only: run only the original floating-point training segment (same as --steps 15000, same seed, same σ, same initialization and sampling random stream),
         No quantized perception fine-tuning, no quantization, no entropy coding, no keep_components;
         Store fp32 weights <arm>/weights_fp32/<uid>.pt (params list + widths / sigma / shape); decoding end reads only this file → all voxel centers logit > 0
         → Original mask <arm>/masks/<uid>.npz (compressed npz, bits/shape convention as above).
         ok = weight write-back read-back per slice matches both the mask decoded from the file and the reconstructed voxel-wise values in memory at training end.
         Each case record: n_scalars = number of network parameters, side_scalars = 3 (array shape), bytes = 4 × n_params + 2 × 3 (nominal, uncompressed);
         dice = mask on reference unchanged; dice_kc_diag = Dice after keep_components on same mask (only for diagnosis: should be identical per case to the original dice_float),
         That is the same floating-point segment + KC reading).
"""
import argparse, fcntl, json, math, os, struct, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/pylibs"))
sys.path.insert(0, str(ROOT / "experiments/mixed")); sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
from common import BANK, load_mask, uids                                   # noqa: E402
from entropy_model import fit_scale, _dl_logp                              # noqa: E402
from tree_reconstruct import keep_components                               # noqa: E402

GRID = (4.0, 8.0, 16.0)          # §82.41 Pre-registered σ grid (default grid for choose)
SIGMAS = GRID + (2.0, 1.0)       # Head σ index table (fixed, order immutable: bitstream decoded according to it); grid {1, 2, 4} in §82.42.2 uses choose --grid
N_FREQ = 64                    # 64 sin / cos → input 128-dimensional
FOURIER_SEED = 20261001         # Seed of frequency matrix: constant shared at encoder and decoder ends, not embedded in bitstream
QMAX = 127
CHUNK = 1 << 20                 # Block-wise evaluation of primitive values (encoding and decoding ends are identical)
HDR = struct.Struct("<3HB4B")   # Clip size: 3×uint16 + σ index + 4 hidden layers, width = 11 B
TEN = struct.Struct("<ee")      # Each tensor (Δ, Laplace scale) has float16 = 4 B
OUT = ROOT / "outputs/baselines"
CHOICE = OUT / "inr_choice.json"


def dev42():
    ids = uids("Val")
    return [x[1] for ds in sorted({d for d, _ in ids}) for x in [y for y in ids if y[0] == ds][:2]]


def train20():
    ids = uids("Train")
    return [x[1] for ds in sorted({d for d, _ in ids}) for x in [y for y in ids if y[0] == ds][:2]][:20]


def resolve_uids(spec):
    if spec == "dev42":
        return dev42()
    if spec == "train20":
        return train20()
    if spec == "val704":                                      # §82.42.2: Val all (dataset order of splits_v2)
        return [u for _, u in uids("Val")]
    return [u for u in spec.split(",") if u]


# Network and Coordinates (shared between encoding and decoding ends)

def fourier(sigma, dev):
    import torch
    B0 = np.random.default_rng(FOURIER_SEED).standard_normal((N_FREQ, 3))
    return torch.from_numpy((2.0 * math.pi * float(sigma) * B0).astype(np.float32)).to(dev)


def coords_of(idx, shape):
    """Flatten voxel index → normalized coordinates (n, 3), along axis (2i+1)/n − 1."""
    import torch
    D, H, W = shape
    z = idx // (H * W); r = idx - z * (H * W); y = r // W; x = r - y * W
    n = torch.tensor([D, H, W], dtype=torch.float32, device=idx.device)
    return (2.0 * torch.stack([z, y, x], 1).float() + 1.0) / n - 1.0


def feats(x, Bm):
    import torch
    p = x @ Bm.T
    return torch.cat([torch.sin(p), torch.cos(p)], 1)


def mlp(x, params):
    """params: [W1, b1, ..., W5, b5] (flattened)."""
    import torch.nn.functional as F
    n = len(params) // 2
    for i in range(n):
        x = F.linear(x, params[2 * i], params[2 * i + 1])
        if i < n - 1:
            x = F.silu(x)
    return x[:, 0]


def tensor_shapes(widths):
    dims = [2 * N_FREQ] + list(widths) + [1]
    out = []
    for i in range(len(dims) - 1):
        out += [(dims[i + 1], dims[i]), (dims[i + 1],)]
    return out


def init_params(widths, seed, dev):
    import torch
    torch.manual_seed(seed)
    dims = [2 * N_FREQ] + list(widths) + [1]
    ps = []
    for i in range(len(dims) - 1):
        lin = torch.nn.Linear(dims[i], dims[i + 1])           # PyTorch default initialization
        ps += [lin.weight.detach().clone().to(dev).requires_grad_(True), lin.bias.detach().clone().to(dev).requires_grad_(True)]
    return ps


def delta_of(t):
    """Δ = max|θ| / 127, take float16 (returning a float32 tensor with value exactly equal to a float16)."""
    import torch
    d = (t.abs().max() / QMAX).to(torch.float16).to(torch.float32)
    return torch.where(d > 0, d, torch.ones_like(d))


def fake_quant(t):
    import torch
    d = delta_of(t.detach())
    q = torch.clamp(torch.round(t.detach() / d), -QMAX, QMAX)
    return t + (q * d - t).detach()                            # STE


def dequant(ints, deltas, dev):
    import torch
    return [torch.from_numpy(np.asarray(q, np.float32)).to(dev) * torch.tensor(np.float32(d), device=dev)
            for q, d in zip(ints, deltas)]


def reconstruct(params, sigma, shape, dev):
    """All voxel centers with logit > 0 → bool volume (no connected component preservation)."""
    import torch
    Bm = fourier(sigma, dev); N = int(np.prod(shape)); out = torch.empty(N, dtype=torch.bool, device=dev)
    with torch.no_grad():
        for s in range(0, N, CHUNK):
            idx = torch.arange(s, min(s + CHUNK, N), device=dev, dtype=torch.int64)
            out[s:s + len(idx)] = mlp(feats(coords_of(idx, shape), Bm), params) > 0
    return out.view(*shape).cpu().numpy()


def keep(P):
    return keep_components(P) if P.any() else P


def dice(P, L):
    s = int(P.sum()) + int(L.sum())
    return 2.0 * int(np.logical_and(P, L).sum()) / s if s else 1.0


# Entropy coding and bitstream

def rc_model():
    import constriction
    return constriction.stream.model.QuantizedLaplace(-QMAX, QMAX)


def rc_encode(sym, scales):
    import constriction
    enc = constriction.stream.queue.RangeEncoder()
    enc.encode(np.asarray(sym, np.int32), rc_model(), np.zeros(len(sym)), np.asarray(scales, np.float64))
    return np.asarray(enc.get_compressed(), np.uint32)


def rc_decode(words, scales):
    import constriction
    dec = constriction.stream.queue.RangeDecoder(np.asarray(words, np.uint32))
    return np.asarray(dec.decode(rc_model(), np.zeros(len(scales)), np.asarray(scales, np.float64)), np.int32)


def encode_stream(shape, sigma, widths, ints, deltas):
    scales = []
    for q in ints:
        s = np.float16(fit_scale(q.ravel()))
        scales.append(s if (np.isfinite(s) and s > 0) else np.float16(1.0))
    sym = np.concatenate([q.ravel() for q in ints]).astype(np.int32)
    sc = np.concatenate([np.full(q.size, float(s), np.float64) for q, s in zip(ints, scales)])
    words = rc_encode(sym, sc)
    hdr = HDR.pack(*[int(x) for x in shape], SIGMAS.index(float(sigma)), *[int(w) for w in widths])
    hdr += b"".join(TEN.pack(float(d), float(s)) for d, s in zip(deltas, scales))
    ideal = float(-_dl_logp(sym, sc).sum() / math.log(2))
    return hdr + words.astype("<u4").tobytes(), dict(header_bytes=len(hdr), payload_bytes=int(words.nbytes),
                                                     ideal_payload_bytes=round(ideal / 8, 1),
                                                     scales=[float(s) for s in scales], deltas=[float(d) for d in deltas])


def decode_stream(buf, dev):
    """Decode from bitstream bytes: header → tensor shape → interval decode integers → dequantize → voxel evaluation → keep_components."""
    v = HDR.unpack_from(buf, 0); shape, si, widths = tuple(v[:3]), v[3], list(v[4:8]); off = HDR.size
    shapes = tensor_shapes(widths); deltas, scales = [], []
    for _ in shapes:
        d, s = TEN.unpack_from(buf, off); off += TEN.size; deltas.append(np.float16(d)); scales.append(np.float16(s))
    words = np.frombuffer(buf[off:], dtype="<u4").astype(np.uint32)
    counts = [int(np.prod(s)) for s in shapes]
    sc = np.concatenate([np.full(c, float(s), np.float64) for c, s in zip(counts, scales)])
    sym = rc_decode(words, sc)
    ints, o = [], 0
    for c, s in zip(counts, shapes):
        ints.append(sym[o:o + c].reshape(s)); o += c
    P_raw = reconstruct(dequant(ints, deltas, dev), SIGMAS[si], shape, dev)
    return keep(P_raw), ints, P_raw


# ---------------------------------------------------------------- training

class CaseData:
    def __init__(self, mk, dev):
        import torch
        import torch.nn.functional as F
        self.shape = mk.shape; self.N = int(mk.size); self.dev = dev
        self.m = torch.from_numpy(np.ascontiguousarray(mk).ravel()).to(dev)
        vol = self.m.view(1, 1, *self.shape).half()
        dil = F.max_pool3d(vol, 3, 1, 1); ero = -F.max_pool3d(-vol, 3, 1, 1)
        self.band = torch.nonzero(((dil > 0.5) & (ero < 0.5)).view(-1)).squeeze(1)
        del vol, dil, ero
        self.nb = int(self.band.numel())

    def sample(self, g, n):
        import torch
        h = n // 2                                            # 64k points, 32k surface, 32k uniform
        ib = self.band[torch.randint(self.nb, (h,), device=self.dev, generator=g)]
        iu = torch.randint(self.N, (n - h,), device=self.dev, generator=g)
        return torch.cat([ib, iu])


def train(params, data, Bm, steps, lr, batch, quant, cosine, seed, log_every=250):
    import torch
    import torch.nn.functional as F
    opt = torch.optim.Adam(params, lr=lr, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps) if cosine else None
    g = torch.Generator(device=data.dev); g.manual_seed(seed)
    acc = torch.zeros((), device=data.dev); curve = []
    for t in range(steps):
        idx = data.sample(g, batch)
        y = data.m[idx].float()
        p = [fake_quant(x) for x in params] if quant else params
        loss = F.binary_cross_entropy_with_logits(mlp(feats(coords_of(idx, data.shape), Bm), p), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if sched is not None:
            sched.step()
        acc += loss.detach()
        if (t + 1) % log_every == 0:
            curve.append(round(acc.item() / log_every, 6)); acc.zero_()
    return curve


def quantize(params):
    import torch
    ints, deltas = [], []
    with torch.no_grad():
        for t in params:
            d = delta_of(t)
            ints.append(torch.clamp(torch.round(t / d), -QMAX, QMAX).to(torch.int32).cpu().numpy())
            deltas.append(np.float16(d.item()))
    return ints, deltas


def append_jsonl(path, rec):
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX); fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush(); fcntl.flock(fh, fcntl.LOCK_UN)


def done_uids(arm):
    f = arm / "bytes.jsonl"
    if not f.is_file():
        return set()
    return {r["uid"] for r in map(json.loads, open(f)) if "error" not in r}


def claim(arm, uid):
    """Atom claims a job (O_CREAT | O_EXCL): returns False if already claimed by another process. Records claimant PID, card number, and timestamp."""
    d = arm / "claims"; d.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(d / uid, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()} {os.environ.get('CUDA_VISIBLE_DEVICES', '?')} {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
    os.close(fd)
    return True


def run_case_fp32(uid, w, sigma, arm, a, dev):
    """§82.42.55: Run only the floating-point training stage (identical to the first half of run_case line by line), store fp32 weights and original decoding mask; no QAT, no quantization, no entropy coding, no KC."""
    import torch
    t0 = time.monotonic()
    d = np.load(BANK / f"{uid}.npz"); mk = load_mask(d); shape = mk.shape; widths = [w] * 4
    rec = dict(uid=uid, ds=uid.split("__")[0], w=w, sigma=sigma, shape=list(shape), gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "?"),
               mode="fp32_only", steps=a.steps, seed=a.seed)
    data = CaseData(mk, dev); Bm = fourier(sigma, dev)
    params = init_params(widths, a.seed, dev)
    n_params = int(sum(p.numel() for p in params))
    rec.update(n_params=n_params, n_scalars=n_params, side_scalars=3, n_band=data.nb, fg_frac=round(float(mk.mean()), 6))
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t1 = time.monotonic()
    curve = train(params, data, Bm, a.steps, a.lr, a.batch, quant=False, cosine=True, seed=a.seed + 1)
    torch.cuda.synchronize(); t2 = time.monotonic()
    P_end = reconstruct([p.detach() for p in params], sigma, shape, dev)       # Reconstruction in memory at training end (KC not performed)
    for sub in ("weights_fp32", "masks", "logs"):
        (arm / sub).mkdir(parents=True, exist_ok=True)
    wp = arm / "weights_fp32" / f"{uid}.pt"
    torch.save(dict(params=[p.detach().cpu() for p in params], widths=list(widths), sigma=float(sigma), shape=[int(x) for x in shape],
                    n_freq=N_FREQ, fourier_seed=FOURIER_SEED, seed=a.seed, steps=a.steps), wp)
    z = torch.load(wp, map_location="cpu")                                     # The decoder only reads this file
    w_ok = len(z["params"]) == len(params) and all(t.dtype == torch.float32 and torch.equal(t, p.detach().cpu()) for t, p in zip(z["params"], params))
    P = reconstruct([t.to(dev) for t in z["params"]], z["sigma"], tuple(z["shape"]), dev)
    mask_ok = bool(P.shape == mk.shape and np.array_equal(P, P_end))
    tmp = arm / "masks" / f".{uid}.{os.getpid()}.tmp.npz"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, bits=np.packbits(P.ravel()), shape=np.array(P.shape))
    tmp.replace(arm / "masks" / f"{uid}.npz")
    t3 = time.monotonic()
    rec.update(bytes=4 * n_params + 2 * 3, bytes_kind="Name: fp32 weights 4 × n_params + array shape 3 × uint16; uncompressed, unentropy encoded",
               ok=bool(w_ok and mask_ok), weights_ok=bool(w_ok), mask_ok=mask_ok,
               dice=round(dice(P, mk), 6), dice_kc_diag=round(dice(keep(P), mk), 6), fg_pred=int(P.sum()), fg_ref=int(mk.sum()),
               loss_first=curve[0], loss_last=curve[-1], prep_sec=round(t1 - t0, 2), train_sec=round(t2 - t1, 2),
               decode_sec=round(t3 - t2, 2), total_sec=round(time.monotonic() - t0, 2),
               peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), torch=torch.__version__, finished=time.strftime("%F %T"))
    (arm / "logs" / f"{uid}.json").write_text(json.dumps(dict(rec, curve=curve, log_every=250), ensure_ascii=False))
    return rec


def run_case(uid, w, sigma, arm, a, dev):
    import torch
    if getattr(a, "fp32_only", False):                                         # Optional switch; default False; original flow unchanged
        return run_case_fp32(uid, w, sigma, arm, a, dev)
    t0 = time.monotonic()
    d = np.load(BANK / f"{uid}.npz"); mk = load_mask(d); shape = mk.shape; widths = [w] * 4
    rec = dict(uid=uid, ds=uid.split("__")[0], w=w, sigma=sigma, shape=list(shape), gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "?"))
    data = CaseData(mk, dev); Bm = fourier(sigma, dev)
    params = init_params(widths, a.seed, dev)
    n_params = int(sum(p.numel() for p in params))
    rec.update(n_params=n_params, n_scalars=n_params, n_band=data.nb, fg_frac=round(float(mk.mean()), 6))
    torch.cuda.synchronize(); t1 = time.monotonic()
    curve = train(params, data, Bm, a.steps, a.lr, a.batch, quant=False, cosine=True, seed=a.seed + 1)
    torch.cuda.synchronize(); t2 = time.monotonic()
    P_float = keep(reconstruct([p.detach() for p in params], sigma, shape, dev))
    curve_q = train(params, data, Bm, a.qat_steps, a.qat_lr, a.batch, quant=True, cosine=False, seed=a.seed + 2)
    torch.cuda.synchronize(); t3 = time.monotonic()
    ints, deltas = quantize(params)
    buf, info = encode_stream(shape, sigma, widths, ints, deltas)
    for sub in ("streams", "masks", "logs"):
        (arm / sub).mkdir(parents=True, exist_ok=True)
    sp = arm / "streams" / f"{uid}.bin"; sp.write_bytes(buf)
    P_enc_raw = reconstruct(dequant(ints, deltas, dev), sigma, shape, dev); P_enc = keep(P_enc_raw)
    t4 = time.monotonic()
    buf2 = sp.read_bytes()                                                   # Decoder reads only the bitstream file
    P_dec, ints_dec, P_dec_raw = decode_stream(buf2, dev)
    t5 = time.monotonic()
    ints_ok = len(ints_dec) == len(ints) and all(np.array_equal(x, y) for x, y in zip(ints, ints_dec))
    mask_ok = bool(np.array_equal(P_dec, P_enc)) and bool(np.array_equal(P_dec_raw, P_enc_raw))
    np.savez(arm / "masks" / f"{uid}.npz", bits=np.packbits(P_dec.ravel()), shape=np.array(P_dec.shape))
    rec.update(bytes=len(buf2), ok=bool(ints_ok and mask_ok), ints_ok=bool(ints_ok), mask_ok=mask_ok,
               header_bytes=info["header_bytes"], payload_bytes=info["payload_bytes"], ideal_payload_bytes=info["ideal_payload_bytes"],
               dice=round(dice(P_dec, mk), 6), dice_prekeep=round(dice(P_dec_raw, mk), 6), dice_float=round(dice(P_float, mk), 6),
               loss_first=curve[0], loss_last=curve[-1], loss_qat_last=curve_q[-1],
               prep_sec=round(t1 - t0, 2), train_sec=round(t2 - t1, 2), qat_sec=round(t3 - t2, 2),
               encode_sec=round(t4 - t3, 2), decode_sec=round(t5 - t4, 2), total_sec=round(time.monotonic() - t0, 2))
    (arm / "logs" / f"{uid}.json").write_text(json.dumps(dict(rec, curve=curve, curve_qat=curve_q, log_every=250,
                                                              scales=info["scales"], deltas=info["deltas"]), ensure_ascii=False))
    return rec


def encode_main(a):
    import torch
    torch.set_num_threads(a.threads); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    sigmas = [float(json.load(open(a.choice))["sigma"])] if a.sigmas == "choice" else [float(s) for s in a.sigmas.split(",")]
    jobs = [(u, w, s) for s in sigmas for w in a.widths for u in resolve_uids(a.uids)]
    k, n = (int(x) for x in a.shard.split("/"))
    jobs = jobs[k::n]
    print(f"shard {k}/{n}: {len(jobs)} an assignment (σ = {sigmas}{', Assign dynamically upon claim' if a.claim else ''})", flush=True)
    for uid, w, s in jobs:
        arm = Path(a.arm_template.format(w=w, sigma=f"{s:g}")); arm.mkdir(parents=True, exist_ok=True)
        if uid in done_uids(arm):
            continue
        if a.claim and not claim(arm, uid):
            continue
        for attempt in range(a.oom_retries + 1):          # Restart entire case when shared GPU memory is occupied (same seed, results bit-by-bit identical to single run)
            oom = False
            try:
                rec = run_case(uid, w, s, arm, a, dev)
            except torch.cuda.OutOfMemoryError as ex:
                import traceback; traceback.print_exc()
                rec = dict(uid=uid, ds=uid.split("__")[0], w=w, sigma=s, ok=False, error=repr(ex)[:300]); oom = True
            except Exception as ex:
                import traceback; traceback.print_exc()
                rec = dict(uid=uid, ds=uid.split("__")[0], w=w, sigma=s, ok=False, error=repr(ex)[:300])
            if not oom or attempt == a.oom_retries:
                break
            torch.cuda.empty_cache()
            print(f"{uid} w={w}: GPU out of memory, {a.oom_wait:g} s before retrying the entire case (attempt {attempt + 1} )", flush=True); time.sleep(a.oom_wait)
        if attempt:
            rec["oom_retries"] = attempt
        append_jsonl(arm / "bytes.jsonl", rec)
        print(json.dumps({k_: rec.get(k_) for k_ in ("uid", "w", "sigma", "bytes", "ok", "dice", "dice_float", "dice_kc_diag", "loss_first", "loss_last", "train_sec", "total_sec", "error")},
                         ensure_ascii=False), flush=True)


def choose_main(a):
    tr = train20(); rows = {}
    grid = tuple(float(s) for s in a.grid.split(","))
    for s in grid:
        arm = Path(a.select_template.format(w=32, sigma=f"{s:g}"))
        recs = {r["uid"]: r for r in map(json.loads, open(arm / "bytes.jsonl")) if "error" not in r}
        miss = [u for u in tr if u not in recs]
        if miss:
            raise SystemExit(f"σ = {s:g} missing {len(miss)} cases: {miss[:3]}")
        dl = [recs[u]["dice"] for u in tr]
        rows[f"{s:g}"] = dict(median_dice=float(np.median(dl)), mean_dice=float(np.mean(dl)),
                              median_bytes=float(np.median([recs[u]["bytes"] for u in tr])),
                              n_ok=int(sum(recs[u]["ok"] for u in tr)), n=len(tr))
    best = max(grid, key=lambda s: (rows[f"{s:g}"]["median_dice"], -s))     # Take the smaller σ in parallel
    out = dict(sigma=best, rule="Train first 20 cases (uids(’Train’) first 2 cases per dataset after sorting datasets alphabetically) , w = 32, "
                                "Reconstruction of complete pipeline (15000 steps + QAT 2000 steps + quantization + decoding + keep_components) with median Dice taken as maximum; Val is not involved",
               grid=list(grid), per_sigma=rows, uids=tr, arms={f"{s:g}": a.select_template.format(w=32, sigma=f"{s:g}") for s in grid},
               decided_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


def redecode_main(a):
    import torch
    torch.set_num_threads(a.threads); torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda"); gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "x")
    k, n = (int(x) for x in a.shard.split("/"))
    for arm in a.arm_dir:
        out = arm / f"redecode_gpu{gpu}.jsonl"
        seen = {r["uid"] for r in map(json.loads, open(out))} if out.is_file() else set()
        bf = arm / "bytes.jsonl"                                  # Only verify cases with successful coding (ok); all old arm entries under §82.41 are ok, behavior unchanged
        okset = {r["uid"] for r in map(json.loads, open(bf)) if r.get("ok")} if bf.is_file() else None
        for sp in sorted(p for p in (arm / "streams").glob("*.bin") if okset is None or p.stem in okset)[k::n]:
            uid = sp.stem; t0 = time.monotonic()
            if uid in seen:
                continue
            z = np.load(arm / "masks" / f"{uid}.npz"); shape = tuple(int(x) for x in z["shape"])
            ref = np.unpackbits(z["bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)
            for attempt in range(a.oom_retries + 1):
                try:
                    P, _, _ = decode_stream(sp.read_bytes(), dev)
                    break
                except torch.cuda.OutOfMemoryError:
                    if attempt == a.oom_retries:
                        raise
                torch.cuda.empty_cache(); print(f"{uid}: GPU out of memory, {a.oom_wait:g} Redecode after second", flush=True); time.sleep(a.oom_wait)
            rec = dict(uid=uid, same=bool(np.array_equal(P, ref)), n_diff=int((P != ref).sum()), bytes=sp.stat().st_size,
                       gpu=gpu, sec=round(time.monotonic() - t0, 2))
            append_jsonl(out, rec); print(json.dumps(dict(rec, arm=arm.name)), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("--uids", required=True, help="dev42 | train20 | comma-separated uid")
    e.add_argument("--widths", type=int, nargs="+", required=True)
    e.add_argument("--sigmas", required=True, help="comma-separated σ, or choice (read outputs/baselines/inr_choice.json)")
    e.add_argument("--arm-template", required=True, help="such as outputs/baselines/inr_w{w}; may contain {sigma}")
    e.add_argument("--shard", default="0/1")
    e.add_argument("--steps", type=int, default=15000); e.add_argument("--qat-steps", type=int, default=2000)
    e.add_argument("--batch", type=int, default=65536)
    e.add_argument("--lr", type=float, default=1e-3); e.add_argument("--qat-lr", type=float, default=1e-4)
    e.add_argument("--seed", type=int, default=0); e.add_argument("--threads", type=int, default=4)
    e.add_argument("--choice", type=Path, default=CHOICE, help="File containing selected σ values for --sigmas choice")
    e.add_argument("--claim", action="store_true", help="Claim task by <arm>/claims/<uid> atom (multi-process same task table, dynamic allocation)")
    e.add_argument("--oom-retries", type=int, default=0, help="Number of times to rerun the entire case when GPU memory is insufficient (default 0: same as §82.41, directly record error)")
    e.add_argument("--oom-wait", type=float, default=60.0, help="How many seconds to wait after out-of-memory before retrying")
    e.add_argument("--fp32-only", action="store_true",
                   help="§82.42.55: Run only floating-point training stage, store fp32 weights and original-decoded mask; no QAT, no quantization, no entropy coding, no keep_components (default off)")
    c = sub.add_parser("choose")
    c.add_argument("--select-template", default=str(OUT / "inr_select/sigma{sigma}/inr_w{w}"))
    c.add_argument("--grid", default=",".join(f"{s:g}" for s in GRID), help="comma-separated σ-grid (default §82.41’s 4,8,16)")
    c.add_argument("--out", type=Path, default=CHOICE)
    r = sub.add_parser("redecode")
    r.add_argument("--arm-dir", type=Path, nargs="+", required=True); r.add_argument("--threads", type=int, default=4)
    r.add_argument("--shard", default="0/1")
    r.add_argument("--oom-retries", type=int, default=0); r.add_argument("--oom-wait", type=float, default=60.0)
    a = ap.parse_args()
    {"encode": encode_main, "choose": choose_main, "redecode": redecode_main}[a.cmd](a)


if __name__ == "__main__":
    main()
