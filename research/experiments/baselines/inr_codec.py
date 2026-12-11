#!/usr/bin/env python3
"""§82.41 实验 4(a)：逐例 INR 编解码器基线（COIN / TrIND 式）。每例独立过拟合一个坐标 MLP，不共享任何网络。

编码（每例）：
  坐标    裁剪框内体素中心按轴归一化到 [−1,1]³：x_k = (2 i_k + 1) / n_k − 1
  输入    固定随机 Fourier 特征 γ(x) = [sin 2πBx, cos 2πBx]，B = σ·B0，B0 ∈ R^{64×3} ~ N(0,1)，
          种子 FOURIER_SEED 固定、编解码两端相同、不进码流；σ ∈ {4, 8, 16} 只用 Train 前 20 例（w = 32）选
  网络    MLP 128 → w → w → w → w → 1（4 个隐藏层，SiLU），输出 1 个占据 logit
  训练    每步 64k 点 = 32k 表层（|有符号 EDT| < 2 体素的体素中心）+ 32k 裁剪框内均匀抽的体素中心；
          BCE；Adam lr 1e-3 余弦退火到 0，15000 步
  量化    逐张量（权重、偏置分开）Δ = max|θ| / 127，Δ 取 float16（与头部所存一致）；整数 ∈ [−127, 127]；
          STE 量化感知微调 2000 步（Adam lr 1e-4，常数）
  熵编码  逐张量零均值离散 Laplace，尺度按极大似然拟合（entropy_model.fit_scale）后取 float16；
          constriction QuantizedLaplace(−127, 127) 区间编码，全部张量一条码流；解码核对整数逐位相同
  码流    头部 51 B = 裁剪尺寸 3×uint16（6 B）+ σ 编号 uint8 + 4 个隐藏层宽度 uint8 + 10 个张量的 (Δ, 尺度) 各 float16；
          其后是区间编码器输出的 uint32 字。字节 = 码流文件大小（含头部）
解码：只读码流文件 → 整数 → 反量化 → 全部体素中心上算 logit > 0 → keep_components（与本方法相同的连通分量保留）。
ok = 解码出的整数与编码端逐位相同 且 解码端重建与编码端最终重建逐位相同。

表层带：|有符号 EDT| < 2 体素 ⟺ 该体素的 26 邻域里有另一类体素（体素中心间距离的平方是整数，< 4 只有 1、2、3），
所以用 3×3×3 膨胀 / 腐蚀在 GPU 上算（阵列外不算任何一类，与 scipy EDT 只看阵列内一致）。

子命令：
  encode    训练 + 量化 + 编码 + 从码流文件解码核对 + 存重建；--shard k/n 把作业表分给多个进程
  choose    σ 选择：Train 前 20 例、w = 32、网格内各 σ 的最终重建 Dice 中位，取最大 → inr_choice.json
  redecode  在新进程（可换卡）里只凭码流文件重新解码一臂的全部病例，与已存重建逐位比较 → redecode_gpu<卡号>.jsonl

§82.42.2（B3a 扩到 Val 704 例）只加了可选参数，缺省行为与 §82.41 的运行逐位相同：
  encode --uids val704（Val 全部 704 例）；--choice 指定 σ 选择文件（缺省 inr_choice.json）；
         --claim：多个进程同跑一张作业表，按 <臂>/claims/<uid> 原子建文件认领作业（动态分配，替代静态 --shard）；
         每例记录另加 n_scalars（= n_params，每例自由标量数）；
         --oom-retries N（缺省 0）：共卡显存被占满时等 --oom-wait 秒后整例重跑（同一种子，结果不变），记 oom_retries。
  choose --grid 1,2,4（缺省 4,8,16）、--out（缺省 inr_choice.json）；判据不变。
  redecode --shard k/n；已在本卡输出文件里的病例跳过；只核对 bytes.jsonl 里 ok 的病例；--oom-retries 同上。
σ 编号表 SIGMAS（码流头部）不变，旧码流照常可解。

§82.42.55（2026-10-14，对比方法收尾，「全部方法按 fp32、按参数个数比较」）只加了一个可选开关，缺省行为不变：
  encode --fp32-only：只跑原来的浮点训练段（同 --steps 15000、同 seed、同 σ、同初始化与采样随机流），
         **不做**量化感知微调、不量化、不熵编码、不做 keep_components；
         存 fp32 权重 <臂>/weights_fp32/<uid>.pt（params 列表 + widths / sigma / shape），解码端只读该文件 → 全部体素中心 logit > 0
         → 原样掩膜 <臂>/masks/<uid>.npz（压缩 npz，bits / shape 约定同上）。
         ok = 权重写盘读回逐张量相同 且 只凭该文件解码的掩膜与训练结束时内存中的重建逐体素相同。
         每例记录：n_scalars = 网络参数个数，side_scalars = 3（阵列形状），bytes = 4 × n_params + 2 × 3（名义，未压缩）；
         dice = 原样掩膜对参照；dice_kc_diag = 同一掩膜做 keep_components 后的 Dice（只作诊断：应与原运行的 dice_float 逐例相同，
         那是同一浮点段 + KC 的读数）。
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

GRID = (4.0, 8.0, 16.0)          # §82.41 预登记的 σ 网格（choose 的缺省网格）
SIGMAS = GRID + (2.0, 1.0)       # 头部 σ 编号表（固定，不可改序：已有码流按它解码）；§82.42.2 的网格 {1, 2, 4} 用 choose --grid 给
N_FREQ = 64                    # 64 对 sin / cos → 输入 128 维
FOURIER_SEED = 20261001         # 频率矩阵的种子：编解码两端共享的常数，不进码流
QMAX = 127
CHUNK = 1 << 20                 # 全体素求值的分块（编解码两端相同）
HDR = struct.Struct("<3HB4B")   # 裁剪尺寸 3×uint16 + σ 编号 + 4 个隐藏层宽度 = 11 B
TEN = struct.Struct("<ee")      # 每个张量 (Δ, Laplace 尺度) 各 float16 = 4 B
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
    if spec == "val704":                                      # §82.42.2：Val 全部（splits_v2 的数据集顺序）
        return [u for _, u in uids("Val")]
    return [u for u in spec.split(",") if u]


# ---------------------------------------------------------------- 网络与坐标（编解码两端共用）

def fourier(sigma, dev):
    import torch
    B0 = np.random.default_rng(FOURIER_SEED).standard_normal((N_FREQ, 3))
    return torch.from_numpy((2.0 * math.pi * float(sigma) * B0).astype(np.float32)).to(dev)


def coords_of(idx, shape):
    """展平体素下标 → 归一化坐标 (n, 3)，按轴 (2i+1)/n − 1。"""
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
    """params：[W1, b1, …, W5, b5]（扁平）。"""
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
        lin = torch.nn.Linear(dims[i], dims[i + 1])           # PyTorch 缺省初始化
        ps += [lin.weight.detach().clone().to(dev).requires_grad_(True), lin.bias.detach().clone().to(dev).requires_grad_(True)]
    return ps


def delta_of(t):
    """Δ = max|θ| / 127，取 float16（以 float32 张量返回，值恰为一个 float16）。"""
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
    """全部体素中心上算 logit > 0 → bool 体（未做连通分量保留）。"""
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


# ---------------------------------------------------------------- 熵编码与码流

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
    """只凭码流字节解码：头部 → 张量形状 → 区间解码整数 → 反量化 → 全体素求值 → keep_components。"""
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


# ---------------------------------------------------------------- 训练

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
        h = n // 2                                            # 64k 点里 32k 表层、32k 均匀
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
    """原子认领一个作业（O_CREAT | O_EXCL）：已被别的进程认领则返回 False。文件内容记认领者 PID、卡号与时间。"""
    d = arm / "claims"; d.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(d / uid, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()} {os.environ.get('CUDA_VISIBLE_DEVICES', '?')} {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
    os.close(fd)
    return True


def run_case_fp32(uid, w, sigma, arm, a, dev):
    """§82.42.55：只跑浮点训练段（与 run_case 的前半段逐行相同），存 fp32 权重与原样解码的掩膜；不 QAT、不量化、不熵编码、不 KC。"""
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
    P_end = reconstruct([p.detach() for p in params], sigma, shape, dev)       # 训练结束时内存中的重建（未做 KC）
    for sub in ("weights_fp32", "masks", "logs"):
        (arm / sub).mkdir(parents=True, exist_ok=True)
    wp = arm / "weights_fp32" / f"{uid}.pt"
    torch.save(dict(params=[p.detach().cpu() for p in params], widths=list(widths), sigma=float(sigma), shape=[int(x) for x in shape],
                    n_freq=N_FREQ, fourier_seed=FOURIER_SEED, seed=a.seed, steps=a.steps), wp)
    z = torch.load(wp, map_location="cpu")                                     # 解码端只读这个文件
    w_ok = len(z["params"]) == len(params) and all(t.dtype == torch.float32 and torch.equal(t, p.detach().cpu()) for t, p in zip(z["params"], params))
    P = reconstruct([t.to(dev) for t in z["params"]], z["sigma"], tuple(z["shape"]), dev)
    mask_ok = bool(P.shape == mk.shape and np.array_equal(P, P_end))
    tmp = arm / "masks" / f".{uid}.{os.getpid()}.tmp.npz"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, bits=np.packbits(P.ravel()), shape=np.array(P.shape))
    tmp.replace(arm / "masks" / f"{uid}.npz")
    t3 = time.monotonic()
    rec.update(bytes=4 * n_params + 2 * 3, bytes_kind="名义：fp32 权重 4 × n_params + 阵列形状 3 × uint16；未压缩、未熵编码",
               ok=bool(w_ok and mask_ok), weights_ok=bool(w_ok), mask_ok=mask_ok,
               dice=round(dice(P, mk), 6), dice_kc_diag=round(dice(keep(P), mk), 6), fg_pred=int(P.sum()), fg_ref=int(mk.sum()),
               loss_first=curve[0], loss_last=curve[-1], prep_sec=round(t1 - t0, 2), train_sec=round(t2 - t1, 2),
               decode_sec=round(t3 - t2, 2), total_sec=round(time.monotonic() - t0, 2),
               peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), torch=torch.__version__, finished=time.strftime("%F %T"))
    (arm / "logs" / f"{uid}.json").write_text(json.dumps(dict(rec, curve=curve, log_every=250), ensure_ascii=False))
    return rec


def run_case(uid, w, sigma, arm, a, dev):
    import torch
    if getattr(a, "fp32_only", False):                                         # §82.42.55 可选开关；缺省 False，以下原流程不变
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
    buf2 = sp.read_bytes()                                                   # 解码端只读码流文件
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
    print(f"shard {k}/{n}：{len(jobs)} 个作业（σ = {sigmas}{'，按认领动态分配' if a.claim else ''}）", flush=True)
    for uid, w, s in jobs:
        arm = Path(a.arm_template.format(w=w, sigma=f"{s:g}")); arm.mkdir(parents=True, exist_ok=True)
        if uid in done_uids(arm):
            continue
        if a.claim and not claim(arm, uid):
            continue
        for attempt in range(a.oom_retries + 1):          # 共卡显存被别人占满时整例重跑（种子相同，结果与一次跑通逐位相同）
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
            print(f"{uid} w={w}：显存不足，{a.oom_wait:g} 秒后整例重跑（第 {attempt + 1} 次）", flush=True); time.sleep(a.oom_wait)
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
            raise SystemExit(f"σ = {s:g} 缺 {len(miss)} 例：{miss[:3]}")
        dl = [recs[u]["dice"] for u in tr]
        rows[f"{s:g}"] = dict(median_dice=float(np.median(dl)), mean_dice=float(np.mean(dl)),
                              median_bytes=float(np.median([recs[u]["bytes"] for u in tr])),
                              n_ok=int(sum(recs[u]["ok"] for u in tr)), n=len(tr))
    best = max(grid, key=lambda s: (rows[f"{s:g}"]["median_dice"], -s))     # 并列取较小的 σ
    out = dict(sigma=best, rule="Train 前 20 例（uids('Train') 每数据集前 2 例按数据集字母序展开后的前 20 例）、w = 32、"
                                "完整流程（15000 步 + QAT 2000 步 + 量化 + 解码 + keep_components）的重建 Dice 中位取最大；Val 不参与",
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
        bf = arm / "bytes.jsonl"                                  # 只核对编码成功（ok）的病例；§82.41 的旧臂全部 ok，行为不变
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
                torch.cuda.empty_cache(); print(f"{uid}：显存不足，{a.oom_wait:g} 秒后重解码", flush=True); time.sleep(a.oom_wait)
            rec = dict(uid=uid, same=bool(np.array_equal(P, ref)), n_diff=int((P != ref).sum()), bytes=sp.stat().st_size,
                       gpu=gpu, sec=round(time.monotonic() - t0, 2))
            append_jsonl(out, rec); print(json.dumps(dict(rec, arm=arm.name)), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("--uids", required=True, help="dev42 | train20 | 逗号分隔的 uid")
    e.add_argument("--widths", type=int, nargs="+", required=True)
    e.add_argument("--sigmas", required=True, help="逗号分隔的 σ，或 choice（读 outputs/baselines/inr_choice.json）")
    e.add_argument("--arm-template", required=True, help="如 outputs/baselines/inr_w{w}；可含 {sigma}")
    e.add_argument("--shard", default="0/1")
    e.add_argument("--steps", type=int, default=15000); e.add_argument("--qat-steps", type=int, default=2000)
    e.add_argument("--batch", type=int, default=65536)
    e.add_argument("--lr", type=float, default=1e-3); e.add_argument("--qat-lr", type=float, default=1e-4)
    e.add_argument("--seed", type=int, default=0); e.add_argument("--threads", type=int, default=4)
    e.add_argument("--choice", type=Path, default=CHOICE, help="--sigmas choice 时读的 σ 选择文件")
    e.add_argument("--claim", action="store_true", help="按 <臂>/claims/<uid> 原子认领作业（多进程同一作业表、动态分配）")
    e.add_argument("--oom-retries", type=int, default=0, help="显存不足时整例重跑的次数（缺省 0：与 §82.41 相同，直接记报错）")
    e.add_argument("--oom-wait", type=float, default=60.0, help="显存不足后等待多少秒再重跑")
    e.add_argument("--fp32-only", action="store_true",
                   help="§82.42.55：只跑浮点训练段，存 fp32 权重与原样解码的掩膜；不 QAT、不量化、不熵编码、不做 keep_components（缺省关）")
    c = sub.add_parser("choose")
    c.add_argument("--select-template", default=str(OUT / "inr_select/sigma{sigma}/inr_w{w}"))
    c.add_argument("--grid", default=",".join(f"{s:g}" for s in GRID), help="逗号分隔的 σ 网格（缺省 §82.41 的 4,8,16）")
    c.add_argument("--out", type=Path, default=CHOICE)
    r = sub.add_parser("redecode")
    r.add_argument("--arm-dir", type=Path, nargs="+", required=True); r.add_argument("--threads", type=int, default=4)
    r.add_argument("--shard", default="0/1")
    r.add_argument("--oom-retries", type=int, default=0); r.add_argument("--oom-wait", type=float, default=60.0)
    a = ap.parse_args()
    {"encode": encode_main, "choose": choose_main, "redecode": redecode_main}[a.cmd](a)


if __name__ == "__main__":
    main()
