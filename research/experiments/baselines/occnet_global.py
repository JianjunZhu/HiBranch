#!/usr/bin/env python3
"""§82.42.25 B8：OccNet 式 occupancy 全局潜码基线（每棵树一个全局潜码 + 共享 occupancy 解码器，BCE 监督）。

是 experiments/baselines/deepsdf_global.py（B4，§82.42.9）的表示变体——解码器、数据管线、训练 / TTO
协议全部同一，唯一变量是表示与损失：SDF 回归换成 occupancy BCE（logits → sigmoid；标签 occ = (y < 0)，
内 1 外 0；三类监督点等权 + 潜码先验）。三档 D = 64 / 256 / 1024 → 256 / 1,024 / 4,096 B（fp32），
与 DeepSDF 臂 z64/z256/z1024 同字节点，图 4 直接叠加对比。

监督（与 DeepSDF 臂同点集；全框缓存直接复用 outputs/baselines/deepsdf/box，不重算）
  薄壳    库主文件 P / y_mesh（|EDT-SDF| < 2 体素的体素中心）：BCE(logits, (y_mesh < 0))，内 1 外 0。
  离表面  库旁路 <uid>.far.npz（锚点支撑区内 |EDT-SDF| ≥ 2 体素）：同上；无此类点该项记 0（乘 cnt>0 掩码）。
  全框    deepsdf/box/<uid>.npz：裁剪框内 |EDT-SDF| ≥ 2 体素的体素中心均匀抽 N_BOX 个，同上。
  先验    LAM_CODE · mean_d(z²)                                                                         （LAM_CODE = 1e-3）
  每步每棵树抽 薄壳 8192 + 离表面 2048 + 全框 2048 个点；训练时每例最多用库中 30000 个薄壳点与 12000 个
  离表面点、全框 20000 个全用（--keep-band / --keep-far，同 DeepSDF 臂）；TTO 用该例全部点。
  OccNet 原文的 0.5 软表面标签不做：薄壳点在 ±2 体素带内，硬标签由 EDT-SDF 符号给出（预登记 §82.42.25）。

坐标与输出（同 DeepSDF 臂）
  坐标  物理 mm，库的约定：体素中心 = 裁剪框内下标 × 间距。每例按裁剪框归一化：
          c = (crop_shape − 1) ⊙ spacing / 2，s = max((crop_shape − 1) ⊙ spacing) / 2，x̃ = (x − c) / s。
  输出  网络输出 o 是 logits；occ = sigmoid(o)，提取阈值 0.5 ⟺ o > 0。每例表示 = D 个 fp32 = 4·D 字节。

主配置（三档只差 D）：GlobalDecoder relu 宽 512 × 8 个隐藏层（同 DeepSDF 臂），150000 步 × 每步 16 棵树
（按温度抽样），解码器 Adam lr 5e-4、潜码 SparseAdam lr 1e-3，均余弦退火到 0；潜码初值 N(0, 1/D)；seed 0；
fp32 + TF32；--micro 2（梯度累积，只为省显存）；只取最后一步的检查点（不在 Val 上挑）。

子命令
  prep   为 Train / Val（或 --uids）确认全框监督点缓存（本臂复用 deepsdf/box，已存在即跳过）。
  train  自解码训练（只用 Train；--limit N 为小批量：按数据集轮转取前 N 例）。解码器 Adam + 余弦退火；
          潜码 nn.Embedding(sparse) + SparseAdam + 余弦退火。可从 last.pt 续训。
  fit    冻结解码器，在 --uids（val = Val 全部 704 例）上逐例拟合潜码：OccNet 官方 generate.py 口径——
          初值 N(0, 0.01²)、Adam lr 1e-3、共 800 步、第 400 步起 lr × 0.1、损失与训练同式（含潜码先验）；
          潜码存 codes/<uid>.npy（fp32），再只凭存下的潜码在全部体素中心上求 o，取 o > 0 →
          keep_components（同本方法）→ masks/<uid>.npz；bytes.jsonl 记录每例 Dice 与耗时（同 DeepSDF 臂）。
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/mixed")); sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
from common import BANK, uids, load_mask, dataset_weights                  # noqa: E402

OUT = ROOT / "outputs/baselines"
WORK = OUT / "occnet"                      # 检查点、日志（outputs/ 不入 git）
BOXDIR = OUT / "deepsdf" / "box"           # 全框监督点复用 DeepSDF 臂缓存（§82.42.9 prep 生成，同一点集）
N_BOX = 20000
LAM_CODE = 1e-3                            # 潜码先验（同 §82.42.9）
SETS = ("band", "far", "box")
TERMS = ("band", "far", "box")             # 损失各项（记录用）
CHUNK = 1 << 19                            # 全体素求值的分块（点数）


def seed_of(tag, uid):
    return int(hashlib.sha1(f"{tag}:{uid}".encode()).hexdigest()[:8], 16)


def frame(shape, sp):
    """裁剪框归一化：c = (shape − 1)⊙sp / 2，s = max((shape − 1)⊙sp) / 2（mm）。"""
    ext = (np.asarray(shape, np.float64) - 1.0) * np.asarray(sp, np.float64)
    return ext / 2.0, float(ext.max() / 2.0)


def train_ids(limit=0):
    ids = uids("Train")
    if not limit:
        return [u for _, u in ids]
    by = {}
    for ds, u in ids:
        by.setdefault(ds, []).append(u)
    out, k = [], 0
    while len(out) < limit:                                    # 按数据集（字母序）轮转：各取第 k 例，直到够数
        for ds in sorted(by):
            if k < len(by[ds]) and len(out) < limit:
                out.append(by[ds][k])
        k += 1
    return out


def resolve_uids(spec):
    if spec == "val":
        return [u for _, u in uids("Val")]
    if spec.startswith("val_first:"):                         # 每个数据集前 n 例
        n = int(spec.split(":")[1]); ids = uids("Val")
        return [x[1] for ds in sorted({d for d, _ in ids}) for x in [y for y in ids if y[0] == ds][:n]]
    if spec.startswith("file:"):
        return [l.strip() for l in open(spec[5:]) if l.strip()]
    return [u for u in spec.split(",") if u]


def assert_not_test(ids):
    """Test 冻结前不读：任何 Test 病例进入本脚本即报错（同 §82.42.9）。"""
    test = {u for _, u in uids("Test")}
    bad = [u for u in ids if u in test]
    if bad:
        raise SystemExit(f"拒绝处理 Test 病例 {len(bad)} 例：{bad[:3]}")


def append_jsonl(path, rec):
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX); fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush(); fcntl.flock(fh, fcntl.LOCK_UN)


# ---------------------------------------------------------------- prep：全框离表面监督点（复用 DeepSDF 臂缓存）

def prep_main(a):
    """本臂不生成新缓存：全框监督点同 DeepSDF 臂（同一体素中心点集），只核对缓存齐不齐。"""
    BOXDIR.mkdir(parents=True, exist_ok=True)
    ids = resolve_uids(a.uids) if a.uids else [u for _, u in uids("Train") + uids("Val")]
    assert_not_test(ids)
    missing = [u for u in ids if not (BOXDIR / f"{u}.npz").is_file()]
    print(f"全框缓存核对：{len(ids)} 例，缺 {len(missing)}（复用 outputs/baselines/deepsdf/box；"
          f"缺的请用 deepsdf_global.py prep 生成）", flush=True)


# ---------------------------------------------------------------- 数据：逐例读入 → 全部常驻 GPU

def load_case(uid, keep_band=0, keep_far=0):
    """keep_band / keep_far > 0：每例最多用 N 个薄壳 / 离表面点（训练取 30000 / 12000）。"""
    d = np.load(BANK / f"{uid}.npz"); sp = d["spacing"].astype(np.float64)
    shape = tuple(int(x) for x in d["crop_shape"]); c, s = frame(shape, sp); vox = float(np.mean(sp))
    nrm = lambda P: ((np.asarray(P, np.float64) - c) / s).astype(np.float32)
    yb = d["y_mesh"].astype(np.float32); bad = ~np.isfinite(yb)
    if bad.any():                                                          # 同 DeepSDF 臂的回退（y_mesh 非有限时用 EDT-SDF）
        yb = np.where(bad, d["y"].astype(np.float32), yb)
    f = np.load(BANK / f"{uid}.far.npz"); x = np.load(BOXDIR / f"{uid}.npz")
    kb = keep_band or len(yb)                                            # 库的薄壳点本身是随机次序，取前 N 即随机子集
    fi = np.arange(len(f["y"]))
    if keep_far and len(fi) > keep_far:                                  # 离表面点按体素下标排好序，须随机取子集
        fi = np.sort(np.random.default_rng(seed_of("occnet-far", uid)).choice(len(fi), keep_far, replace=False))
    return dict(uid=uid, ds=uid.split("__")[0], vox=vox, s=s, c=c, sp=sp, shape=shape, n_bad_ymesh=int(bad[:kb].sum()),
                band=(nrm(d["P"][:kb]), yb[:kb]), far=(nrm(f["P"][fi]), f["y"][fi].astype(np.float32)),
                box=(nrm(x["P"]), x["y"].astype(np.float32)))


class Pack:
    """一组病例的监督点常驻 GPU：每类点一条拼接数组 + 逐例偏移与个数（同 DeepSDF 臂）。"""

    def __init__(self, cases, dev):
        import torch
        self.n = len(cases); self.dev = dev
        T = lambda v, dt=torch.float32: torch.as_tensor(np.asarray(v), dtype=dt, device=dev)
        self.vox = T([c["vox"] for c in cases]); self.s = T([c["s"] for c in cases])
        self.X, self.Y, self.off, self.cnt, self.top = {}, {}, {}, {}, {}
        for k in SETS:
            cnt = np.array([len(c[k][1]) for c in cases], np.int64)
            off = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64)
            X = np.concatenate([c[k][0] for c in cases]) if cnt.sum() else np.zeros((1, 3), np.float32)
            Y = np.concatenate([c[k][1] for c in cases]) if cnt.sum() else np.zeros(1, np.float32)
            self.X[k] = T(X); self.Y[k] = T(Y); self.off[k] = T(off, torch.int64); self.cnt[k] = T(cnt, torch.int64)
            self.top[k] = max(len(Y) - 1, 0)

    def nbytes(self):
        return int(sum(self.X[k].numel() * 4 + self.Y[k].numel() * 4 for k in SETS))

    def sample(self, tid, n, gen):
        """tid (T,)（int64 张量）→ {类: (坐标 (T, n_k, 3), 目标 (T, n_k), 该树有无此类点 (T,))}。"""
        import torch
        out = {}
        for k in SETS:
            cnt = self.cnt[k][tid]
            if isinstance(gen, list):
                u = torch.stack([torch.rand(n[k], device=self.dev, generator=g) for g in gen])
            else:
                u = torch.rand(len(tid), n[k], device=self.dev, generator=gen)
            j = self.off[k][tid][:, None] + torch.minimum((u * cnt[:, None]).long(), (cnt - 1).clamp(min=0)[:, None])
            j = j.clamp(0, self.top[k])
            out[k] = (self.X[k][j], self.Y[k][j], (cnt > 0).float())
        return out


# ---------------------------------------------------------------- 前向与损失

def phi_norm(net, D, z, X):
    """z (T, D)，X (T, n, 3) → 归一化单位 logits (T, n)。第一层拆成 z 部分（逐树）与 x̃ 部分（逐点）。"""
    import torch
    lin0 = net.net[0]
    h = torch.relu(X @ lin0.weight[:, D:].T + (z @ lin0.weight[:, :D].T + lin0.bias)[:, None, :])
    return net.net[2:](h).squeeze(-1)


def check_split_forward(net, D, dev):
    """拆分前向与 GlobalDecoder.forward(cat[z, x̃]) 的数值核对（fp32，关 TF32 比较；同 §82.42.9）。"""
    import torch
    g = torch.Generator(device=dev).manual_seed(123)
    z = torch.randn(3, D, device=dev, generator=g); X = torch.rand(3, 257, 3, device=dev, generator=g) * 2 - 1
    tf = torch.backends.cuda.matmul.allow_tf32; torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        a = phi_norm(net, D, z, X)
        b = net(z[:, None, :].expand(-1, X.shape[1], -1).reshape(-1, D), X.reshape(-1, 3)).view(3, -1)
    torch.backends.cuda.matmul.allow_tf32 = tf
    err = float((a - b).abs().max()); scale = float(b.abs().max()) + 1e-12
    if not err <= 1e-5 * max(scale, 1.0):
        raise RuntimeError(f"拆分前向与 GlobalDecoder.forward 不一致：max|差| = {err:.3e}（量级 {scale:.3e}）")
    return err


def tree_losses(net, D, z, smp):
    """→ 逐树各项 BCE 损失 (T,) 的字典（三类点等权；先验另算）。标签 occ = (y < 0)：内 1 外 0。"""
    import torch
    ns = [smp[k][0].shape[1] for k in SETS]
    o = phi_norm(net, D, z, torch.cat([smp[k][0] for k in SETS], 1))     # logits
    P = dict(zip(SETS, torch.split(o, ns, 1)))
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    L = {k: bce(P[k], (smp[k][1] < 0).float(), reduction="none").mean(1) * smp[k][2] for k in SETS}
    return L


# ---------------------------------------------------------------- train

def train_main(a):
    import torch
    from deepsdf_baseline import GlobalDecoder
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    D = a.dim; n = dict(band=a.pts, far=a.far_pts, box=a.box_pts)
    ids = train_ids(a.limit)
    t0 = time.monotonic()
    with Pool(a.workers) as p:
        cases = p.starmap(load_case, [(u, a.keep_band, a.keep_far) for u in ids], chunksize=8)
    pack = Pack(cases, dev)
    by = {}
    for i, c in enumerate(cases):
        by.setdefault(c["ds"], []).append(i)
    ks, pw = dataset_weights({k: len(v) for k, v in by.items()}, a.temp)
    meta = dict(n_trees=len(cases), n_points={k: int(pack.cnt[k].sum()) for k in SETS},
                n_no_far=int((pack.cnt["far"] == 0).sum()), n_bad_ymesh=int(sum(c["n_bad_ymesh"] for c in cases)),
                ds_weights={k: round(float(w), 5) for k, w in zip(ks, pw)}, gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "?"),
                load_sec=round(time.monotonic() - t0, 1), pack_gb=round(pack.nbytes() / 2 ** 30, 2))
    del cases
    print(f"载入 Train {meta['n_trees']} 棵，{meta['load_sec']}s；点数 {meta['n_points']}；无离表面点 {meta['n_no_far']} 棵；"
          f"y_mesh 非有限 {meta['n_bad_ymesh']} 个；GPU 数据 {meta['pack_gb']} GB（CUDA_VISIBLE_DEVICES={meta['gpu']}）", flush=True)

    assert a.ckpt_every % a.log_every == 0, "ckpt_every 须是 log_every 的整数倍（存检查点前先核对损失有限）"
    torch.manual_seed(a.seed)
    net = GlobalDecoder(D, a.hidden, a.layers, "relu").to(dev)
    codes = torch.nn.Embedding(len(ids), D, sparse=True).to(dev)
    with torch.no_grad():
        codes.weight.normal_(0.0, 1.0 / math.sqrt(D))                       # DeepSDF 缺省 CodeInitStdDev = 1 → std = 1/√D
    err = check_split_forward(net, D, dev)
    print(f"解码器 {net.n_params():,} 参数（D={D}、宽 {a.hidden}、{a.layers} 个隐藏层、ReLU）；拆分前向核对 max|差| = {err:.2e}", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    opt_c = torch.optim.SparseAdam(codes.parameters(), lr=a.lr_code)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps); sch_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, a.steps)
    g = torch.Generator(device=dev).manual_seed(a.seed)

    # 逐树抽样概率 = p(数据集) / 该数据集例数：与「先按温度抽数据集、再在其中均匀抽树」同分布，整个抽样在 GPU 上
    p_tree = np.zeros(len(ids), np.float64)
    for k, w in zip(ks, pw):
        p_tree[by[k]] = w / len(by[k])
    p_tree = torch.as_tensor(p_tree, dtype=torch.float32, device=dev)
    start, hist_f = 1, out / "history.jsonl"
    if (out / "last.pt").is_file() and not a.fresh:                          # 续训（卡住 / 崩溃后的阶梯处置）
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        assert ck["train_ids"] == ids and ck["dim"] == D, "续训的病例表或维数与检查点不一致"
        net.load_state_dict(ck["net"]); codes.weight.data.copy_(ck["codes"].to(dev))
        opt.load_state_dict(ck["opt"]); opt_c.load_state_dict(ck["opt_c"]); sch.load_state_dict(ck["sch"]); sch_c.load_state_dict(ck["sch_c"])
        g.set_state(ck["g_state"].cpu())
        start = ck["step"] + 1
        print(f"从 last.pt 续训：step {ck['step']}", flush=True)
    cfg = dict(dim=D, hidden=a.hidden, layers=a.layers, arch="relu", n_params=net.n_params(), steps=a.steps,
               trees_per_step=a.trees_per_step, micro=a.micro, pts=n, lr=a.lr, lr_code=a.lr_code, sched="cosine (decoder & codes)",
               code_init_std=1.0 / math.sqrt(D), lam_code=LAM_CODE, loss="BCE(logits, occ=(y<0)); band/far/box 等权",
               n_box=N_BOX, box_cache=str(BOXDIR), keep_band=a.keep_band, keep_far=a.keep_far, temp=a.temp, seed=a.seed, limit=a.limit,
               tf32=True, frame="c = (crop_shape-1)*spacing/2, s = max((crop_shape-1)*spacing)/2; x~ = (x-c)/s; occ = sigmoid(o)")
    (out / "config.json").write_text(json.dumps(dict(cfg, meta=meta, script=str(Path(__file__).resolve())), indent=1, ensure_ascii=False))

    def save(step, dst):
        ck = dict(net=net.state_dict(), codes=codes.weight.detach().cpu(), opt=opt.state_dict(), opt_c=opt_c.state_dict(),
                  sch=sch.state_dict(), sch_c=sch_c.state_dict(), g_state=g.get_state(),
                  step=step, dim=D, hidden=a.hidden, layers=a.layers, arch="relu", train_ids=ids, cfg=cfg)
        tmp = dst.with_suffix(f".{os.getpid()}.tmp"); torch.save(ck, tmp); tmp.replace(dst)

    zero = lambda: {k: torch.zeros((), device=dev) for k in TERMS + ("prior", "loss")}
    acc = zero(); na = 0; tl = time.monotonic(); t_train = time.monotonic()
    for st in range(start, a.steps + 1):
        T = a.trees_per_step
        tid = torch.multinomial(p_tree, T, replacement=True, generator=g)
        smp = pack.sample(tid, n, g)                                       # 先为整步抽好点，再按树分块前向（与不分块同一组点）
        opt.zero_grad(set_to_none=True); opt_c.zero_grad(set_to_none=True)
        for c in torch.arange(T).chunk(a.micro):                             # 梯度累积：只省激活显存，数学同整批（损失是逐树平均）
            sl = slice(int(c[0]), int(c[-1]) + 1)
            z = codes(tid[sl])
            L = tree_losses(net, D, z, {k: (v[0][sl], v[1][sl], v[2][sl]) for k, v in smp.items()})
            prior = LAM_CODE * z.pow(2).mean(1)
            per = sum(L.values()) + prior
            (per.sum() / T).backward()
            with torch.no_grad():                                            # 累计留在 GPU 上，只在记录时同步
                for k in TERMS:
                    acc[k] += L[k].sum() / T
                acc["prior"] += prior.sum() / T; acc["loss"] += per.sum() / T
        opt.step(); opt_c.step(); sch.step(); sch_c.step(); na += 1
        if st % a.log_every == 0 or st == a.steps:
            torch.cuda.synchronize(dev)
            rec = dict(step=st, **{k: round(float(v) / na, 5) for k, v in acc.items()}, lr=sch.get_last_lr()[0],
                       ms_per_step=round(1000 * (time.monotonic() - tl) / na, 1),
                       mem_gb=round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2),
                       code_rms=round(float(codes.weight.detach().pow(2).mean().sqrt()), 4), wall_sec=round(time.monotonic() - t_train, 1))
            append_jsonl(hist_f, rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)
            if not np.isfinite(rec["loss"]):                                  # 不存非有限状态：停下，按阶梯从 last.pt 续训
                raise RuntimeError(f"非有限损失（step {st - na + 1}–{st} 之间）")
            acc = zero(); na = 0; tl = time.monotonic()
        if st % a.ckpt_every == 0 or st == a.steps:
            save(st, out / "last.pt")
            if st % a.keep_every == 0 or st == a.steps:
                save(st, out / f"ckpt_{st:07d}.pt")
    save(a.steps, out / "final.pt")
    print(f"训练结束：{a.steps} 步，本次运行 {time.monotonic()-t_train:.0f}s → {out/'final.pt'}", flush=True)


# ---------------------------------------------------------------- fit：Val 逐例拟合潜码 + 全体素解码

def decode_grid(net, D, code, shape, sp, dev):
    """只凭潜码在全部体素中心上求 logits o，取 occ > 0.5 ⟺ o > 0，返回 bool 体（未做连通分量保留）。"""
    import torch
    c, s = frame(shape, sp); Dz, Hy, Wx = shape; N = int(np.prod(shape))
    lin0 = net.net[0]
    with torch.no_grad():
        zt = torch.as_tensor(code, dtype=torch.float32, device=dev)
        hz = zt @ lin0.weight[:, :D].T + lin0.bias; Wxyz = lin0.weight[:, D:]
        spt = torch.as_tensor(sp, dtype=torch.float32, device=dev); ct = torch.as_tensor(c, dtype=torch.float32, device=dev)
        out = torch.empty(N, dtype=torch.bool, device=dev)
        for st in range(0, N, CHUNK):
            idx = torch.arange(st, min(st + CHUNK, N), device=dev, dtype=torch.int64)
            i = idx // (Hy * Wx); r = idx - i * (Hy * Wx); j = r // Wx; k = r - j * Wx
            X = (torch.stack([i, j, k], 1).float() * spt - ct) / s
            h = torch.relu(X @ Wxyz.T + hz)
            out[st:st + len(idx)] = net.net[2:](h).squeeze(-1) > 0
    return out.view(*shape).cpu().numpy()


def post_one(args):
    """CPU：raw → keep_components → 存掩膜，算与库掩膜的 Dice（诊断；同 DeepSDF 臂）。"""
    uid, bits, shape, arm, rec = args
    try:
        from tree_reconstruct import keep_components
        t0 = time.monotonic()
        raw = np.unpackbits(bits)[: int(np.prod(shape))].reshape(shape).astype(bool)
        P = keep_components(raw) if raw.any() else raw
        L = load_mask(np.load(BANK / f"{uid}.npz"))
        assert L.shape == P.shape, (L.shape, P.shape)
        dice = lambda A: 2.0 * int(np.logical_and(A, L).sum()) / max(int(A.sum()) + int(L.sum()), 1)
        tmp = Path(arm) / "masks" / f"{uid}.{os.getpid()}.tmp.npz"
        np.savez(tmp, bits=np.packbits(P.ravel()), shape=np.array(P.shape)); tmp.replace(Path(arm) / "masks" / f"{uid}.npz")
        rec.update(ok=True, dice=round(dice(P), 6), dice_prekeep=round(dice(raw), 6), n_fg=int(P.sum()), n_fg_raw=int(raw.sum()),
                   n_fg_ref=int(L.sum()), post_sec=round(time.monotonic() - t0, 2))
    except Exception as ex:                                                   # 记下来，不静默丢
        rec.update(ok=False, error=repr(ex)[:300])
    return rec


def fit_main(a):
    pool = Pool(a.post_workers)                                               # 先 fork 工作进程（CPU 后处理），再初始化 CUDA
    import torch
    from deepsdf_baseline import GlobalDecoder
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    D = int(ck["dim"]); net = GlobalDecoder(D, ck["hidden"], ck["layers"], ck["arch"]).to(dev)
    net.load_state_dict(ck["net"]); net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    check_split_forward(net, D, dev)
    arm = Path(a.arm_dir)
    for sub in ("masks", "codes", "logs"):
        (arm / sub).mkdir(parents=True, exist_ok=True)
    n = dict(band=a.pts, far=a.far_pts, box=a.box_pts)
    ids = resolve_uids(a.uids)
    assert not any(u in set(ck["train_ids"]) for u in ids), "fit 的病例与训练集重叠"
    assert_not_test(ids)
    k_, n_ = (int(x) for x in a.shard.split("/"))
    ids = ids[k_::n_]
    done = {json.loads(l)["uid"] for l in open(arm / "bytes.jsonl") if json.loads(l).get("ok")} if (arm / "bytes.jsonl").is_file() else set()
    ids = [u for u in ids if u not in done]
    print(f"[fit] {arm.name}：D={D}，检查点 {a.ckpt}（step {ck['step']}），本分片 {k_}/{n_} 待做 {len(ids)} 例；"
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}", flush=True)
    meta = dict(ckpt=str(a.ckpt), ckpt_step=int(ck["step"]), dim=D, n_params=int(net.n_params()), tto_steps=a.tto_steps, tto_lr=a.tto_lr,
                tto_decay="lr x 0.1 from step tto_steps//2 (OccNet generate.py)", tto_init_std=a.tto_init_std, lam_code=LAM_CODE,
                loss="BCE(logits, occ=(y<0)); band/far/box 等权", pts=n, batch=a.batch, micro=a.micro)
    (arm / f"fit_config_{k_}of{n_}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    pend = []

    def flush(block=False):
        nonlocal pend
        keep = []
        for r in pend:
            if block or r.ready():
                rec = r.get(); append_jsonl(arm / "bytes.jsonl", rec)
                print(json.dumps({x: rec.get(x) for x in ("uid", "dice", "dice_prekeep", "tto_last", "tto_sec", "decode_sec")}, ensure_ascii=False), flush=True)
            else:
                keep.append(r)
        pend = keep

    for b0 in range(0, len(ids), a.batch):
        bid = ids[b0:b0 + a.batch]; t0 = time.monotonic()
        cases = pool.map(load_case, bid)
        t_load = time.monotonic() - t0
        pack = Pack(cases, dev); B = len(bid); tid = torch.arange(B, device=dev)
        z0 = torch.stack([torch.randn(D, generator=torch.Generator().manual_seed(seed_of("occnet-tto-init", u))) for u in bid]) * a.tto_init_std
        z = z0.to(dev).requires_grad_(True)
        opt = torch.optim.Adam([z], lr=a.tto_lr)
        gens = [torch.Generator(device=dev).manual_seed(seed_of("occnet-tto", u)) for u in bid]
        curves = [[] for _ in bid]; t1 = time.monotonic()
        for it in range(a.tto_steps):
            for gr in opt.param_groups:
                gr["lr"] = a.tto_lr * (0.1 if it >= a.tto_steps // 2 else 1.0)
            smp = pack.sample(tid, n, gens)
            opt.zero_grad(set_to_none=True); pers, Ls = [], []
            for c in torch.arange(B).chunk(a.micro):                     # 按树分块前向 / 反向（损失是逐树之和：与不分块同一数学）
                sl = slice(int(c[0]), int(c[-1]) + 1)
                L = tree_losses(net, D, z[sl], {k: (v[0][sl], v[1][sl], v[2][sl]) for k, v in smp.items()})
                per = sum(L.values()) + LAM_CODE * z[sl].pow(2).mean(1)
                per.sum().backward(); pers.append(per.detach()); Ls.append({k: L[k].detach() for k in TERMS})
            opt.step()
            if it % 50 == 0 or it == a.tto_steps - 1:
                pv = torch.cat(pers).cpu().numpy(); comp = {k: torch.cat([x[k] for x in Ls]).cpu().numpy() for k in TERMS}
                for i in range(B):
                    curves[i].append(dict(it=it, loss=round(float(pv[i]), 5), **{k: round(float(comp[k][i]), 5) for k in TERMS}))
        torch.cuda.synchronize(dev); t_tto = time.monotonic() - t1
        Z = z.detach(); last = [c[-1] for c in curves]
        del pack
        for i, (u, c) in enumerate(zip(bid, cases)):
            np.save(arm / "codes" / f"{u}.npy", Z[i].cpu().numpy().astype(np.float32))
        for i, (u, c) in enumerate(zip(bid, cases)):
            t2 = time.monotonic()
            code = np.load(arm / "codes" / f"{u}.npy")                       # 只凭存下的 fp32 潜码解码
            raw = decode_grid(net, D, code, c["shape"], c["sp"], dev)
            t_dec = time.monotonic() - t2
            rec = dict(uid=u, ds=c["ds"], n_scalars=D, bytes=4 * D, ckpt_step=int(ck["step"]),
                       tto_first=(curves[i][0]["loss"] if curves[i] else None), tto_last=(last[i]["loss"] if last[i] else None),
                       tto_last_terms=last[i], code_norm=round(float(np.linalg.norm(code)), 4),
                       load_sec=round(t_load / len(bid), 2), tto_sec=round(t_tto / len(bid), 2), tto_batch=len(bid),
                       decode_sec=round(t_dec, 2), n_vox=int(np.prod(c["shape"])), gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "?"))
            if curves[i]:
                (arm / "logs" / f"{u}.json").write_text(json.dumps(dict(uid=u, curve=curves[i]), ensure_ascii=False))
            pend.append(pool.apply_async(post_one, ((u, np.packbits(raw.ravel()), c["shape"], str(arm), rec),)))
        flush(block=len(pend) > 4 * a.post_workers)
    flush(block=True); pool.close(); pool.join()
    print("[fit] 完成", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--uids", default="", help="缺省 Train + Val 全部（只核对缓存，不生成）")
    t = sub.add_parser("train")
    t.add_argument("--out", required=True); t.add_argument("--dim", type=int, required=True)
    t.add_argument("--hidden", type=int, default=512); t.add_argument("--layers", type=int, default=8)
    t.add_argument("--steps", type=int, default=200000); t.add_argument("--trees-per-step", type=int, default=16)
    t.add_argument("--pts", type=int, default=8192); t.add_argument("--far-pts", type=int, default=2048)
    t.add_argument("--box-pts", type=int, default=2048)
    t.add_argument("--lr", type=float, default=5e-4); t.add_argument("--lr-code", type=float, default=1e-3)
    t.add_argument("--temp", type=float, default=0.5); t.add_argument("--limit", type=int, default=0)
    t.add_argument("--keep-band", type=int, default=0, help="每例最多用前 N 个薄壳点（0 = 全部；同 DeepSDF 臂为 30000）")
    t.add_argument("--keep-far", type=int, default=0, help="每例最多用前 N 个离表面点（0 = 全部；同 DeepSDF 臂为 12000）")
    t.add_argument("--log-every", type=int, default=500); t.add_argument("--ckpt-every", type=int, default=5000)
    t.add_argument("--keep-every", type=int, default=50000)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--device", default="cuda:0")
    t.add_argument("--micro", type=int, default=1, help="每步按树分成几块做梯度累积（只省显存）")
    t.add_argument("--threads", type=int, default=4); t.add_argument("--workers", type=int, default=32)
    t.add_argument("--fresh", action="store_true", help="忽略 last.pt 从头训")
    f = sub.add_parser("fit")
    f.add_argument("--ckpt", required=True); f.add_argument("--arm-dir", required=True)
    f.add_argument("--uids", default="val", help="val | val_first:n | file:<路径> | 逗号分隔 uid")
    f.add_argument("--shard", default="0/1"); f.add_argument("--batch", type=int, default=32)
    f.add_argument("--tto-steps", type=int, default=800); f.add_argument("--tto-lr", type=float, default=1e-3)
    f.add_argument("--tto-init-std", type=float, default=0.01)
    f.add_argument("--pts", type=int, default=8192); f.add_argument("--far-pts", type=int, default=2048)
    f.add_argument("--box-pts", type=int, default=2048)
    f.add_argument("--post-workers", type=int, default=8)
    f.add_argument("--micro", type=int, default=1, help="TTO 每步按树分几块做前向 / 反向（只省显存）")
    f.add_argument("--device", default="cuda:0"); f.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    {"prep": prep_main, "train": train_main, "fit": fit_main}[a.cmd](a)


if __name__ == "__main__":
    main()
