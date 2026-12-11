#!/usr/bin/env python3
"""§82.42.50 对比方法 COIN（Dupont 等，arXiv:2103.03123v2）：官方代码 third_party/coin @ a21e507（MIT）在混合库三维二值掩膜上的适配器。

每例独立拟合一个 SIREN（官方 siren.py 原样导入，不改一行），不共享任何网络；表示 = 网络全部参数（存盘位宽 16 位，同官方半精度）。
档位只用论文附录 A / 官方 README 的五档（num_layers × layer_size）：L5W20、L5W30、L10W28、L10W40、L13W49。

照官方保留的行为（出处见实验日志 §82.42.50 追加记录 1）：
  网络    Siren(dim_in, dim_hidden=W, dim_out, num_layers=L, final_activation=Identity, w0_initial=30, w0=30)：
          L 个「线性 + sin(30·)」层后接 1 个线性输出层；初始化为 siren.py 自带的（首层 U(±1/dim_in)，其余 U(±sqrt(6/dim_in)/30)，偏置同区间）
  优化    torch.optim.Adam(parameters, lr=2e-4)（其余缺省）、50,000 次迭代、MSELoss、学习率不变、无正则
  取哪步  training.py 的规则逐行照抄：每步用「本步更新前的预测」算 psnr = −10·log10(MSE)（官方 get_clamped_psnr 在训练里实际只把
          目标取整，对预测不截断，所以这个量与训练损失一一对应）；psnr 超过此前全部步的最大值、且 i > num_iters / 2 时，
          把「本步更新后的权重」拷进 best_model；best_model 的初值是初始权重（后半程从未刷新最大值时输出的就是初始权重，照官方）
  存盘    训练用 fp32；best_model 转半精度（.half()）后在 GPU 上以半精度坐标求值，作为最终重建（官方报的 hp 行）

与官方 main.py / training.py / util.py 的差别（只有这些；编号同预登记的四项适配，其后是实现层面的差别）：
  1. 输入 2 维 → 3 维。坐标：体素下标 i_k ∈ {0..n_k−1} 逐轴映到 [−1, 1]：x_k = 2·(i_k / (n_k − 1) − 0.5)，运算顺序同官方
     util.to_coordinates_and_features。【注意】官方代码对两个轴都除以 (img.shape[1] − 1)（即只按高度归一化），Kodak 横幅图的宽轴实际落在
     [−1, 2.0]，与论文附录 A「坐标归一化到 [−1, 1]」不一致；这里按论文文字与预登记第 1 项（各轴线性映到 [−1, 1]）执行，不复现这个只对
     二维图像宽高比有意义的代码细节。定义域 = 库中预处理后掩膜的整个阵列（与 B3a 相同的阵列）。
  2. 输出 3 通道 → 1 通道；回归目标 = 掩膜值 {0, 1}（float32）；损失 MSE；解码 = 全部体素中心上半精度输出 > 0.5。不做任何连通域处理。
  3. 批：--batch 0 = 全批（官方）。体素数超过 TRAIN_CHUNK 时分块累积梯度（每块损失 = 块内平方误差和 / 全部体素数，数学上与全批相同）。
     --batch N > 0 =【对论文设定的偏离，仅当预登记第 3 项的预算条件成立时启用】每步在全部体素上有放回地均匀随机抽 N 个（同一损失的无偏估计），
     迭代数不变；体素数 ≤ N 的病例仍用全批。选步见 4b。
  4. 没有图像 PSNR：训练里的选步量本来就是 −10·log10(训练 MSE)，原样可算；全批模式逐步照官方，未改。
     4b.【随偏离 3 而来的第二处偏离，小批量后定，见追加记录 2】抽样模式下选步所用的 MSE 不取该步那批点上的（有抽样噪声：前半程碰巧
     很低的一步会使后半程永远刷不新最大值，官方规则下输出就成了初始权重——小批量 5 次拟合里出现 4 次），而是每 SELECT_EVERY = 1,000 步
     在全部体素上算一次训练 MSE（即官方本来的量，只是时间上抽稀）；「对全程记最大、只在后半程拷贝、初值为初始权重」三点照官方不变。
  5. 随机种子：官方缺省 random.randint(1, 1e6)（不固定），整个数据集一个进程设一次。这里每次拟合前 torch.manual_seed(seed) +
     torch.cuda.manual_seed_all(seed)（缺省 0），结果与作业顺序、进程划分无关；同一档各病例的初始权重相同。
     官方用 set_default_tensor_type('torch.cuda.FloatTensor') 在 GPU 上初始化，这里在 CPU 上初始化再搬到 GPU（分布相同，具体随机数不同）。
  6. torch 版本：官方 1.7.0，这里 a6000 的 vesseltok 环境 torch 2.5.1（Adam 缺省走 foreach 实现，数学相同）。
  7. 不用 tqdm、不逐步存日志（官方每步记 loss / psnr）；这里每 LOG_EVERY 步记一次损失，另记选中的步号与刷新次数。
  8. 另存：weights/<uid>.pt = 半精度 state_dict + 阵列形状（解码只读这个文件）；weights_fp32/<uid>.pt = 官方的 best_model（fp32，
     对应官方 best_model_{i}.pt）+ 最后一步权重 + 优化器状态（便于以后续训 / 诊断）。
  9. 解码分块求值（DECODE_CHUNK，编解码两端相同）；坐标先按 fp32 算好再转半精度（同官方 coordinates.half()）。

每例每档输出（--arm-template，如 <out>/coin_{tier}）：
  masks/<uid>.npz        bits = np.packbits(掩膜.ravel())、shape（与库中掩膜同形状、C 序）；未做连通域处理
  weights/<uid>.pt       见上
  bytes.jsonl            uid、ds、tier、n_scalars（网络参数个数）、side_scalars = 3（阵列形状）、bytes = 2 × (n_scalars) + 2 × 3、ok 及诊断
  logs/<uid>.json        损失曲线等
ok = 拟合完成、无 NaN；半精度权重写盘后读回逐张量相同；只凭该文件另建网络解码出的掩膜与拟合结束时的半精度重建逐体素相同。

路径由环境变量给出（本机与 a6000 共用同一份脚本）：
  COIN_BANK 混合库（缺省 data/mixed_bank_v1）、COIN_SPLITS 划分文件、COIN_REPO 官方仓库、COIN_OUT 输出根目录。
名单只从划分文件的 Train / Val 取；任何 uid 若在 Test 名单里即退出。先设 CUDA_VISIBLE_DEVICES 再运行（脚本在 import torch 前检查）。

子命令：fit（拟合 + 解码 + 核对 + 落盘）、time（只量每步耗时，不落任何结果）。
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

# 论文附录 A / 官方 README：python main.py -fd --num_layers L --layer_size W
TIERS = OrderedDict([("L5W20", (5, 20)), ("L5W30", (5, 30)), ("L10W28", (10, 28)), ("L10W40", (10, 40)), ("L13W49", (13, 49))])
NUM_ITERS = 50000      # main.py --num_iters 缺省（论文附录 A：50k iterations）
LR = 2e-4              # main.py --learning_rate 缺省（论文附录 A）
W0 = 30.0              # main.py --w0 缺省
W0_INITIAL = 30.0      # main.py --w0_initial 缺省
SEED = 0               # 官方不固定种子；这里固定（差别 5）
TRAIN_CHUNK = 1 << 21  # 全批分块累积梯度的块（约 210 万点；L13W49 每点约 5 kB 激活 → 约 11 GB）
DECODE_CHUNK = 1 << 20 # 解码分块（编解码两端相同）
LOG_EVERY = 100
SELECT_EVERY = 1000    # 抽样模式：每隔多少步在全部体素上算一次训练 MSE 用于选步（差别 4b）；全批模式不用，逐步照官方
PROGRESS_EVERY = 5000
SIDE_SCALARS = 3       # 阵列形状 3 个数（uint16）


# ---------------------------------------------------------------- 数据入口（与 experiments/mixed/common.py、inr_codec.train20 同式）

def _splits():
    return json.load(open(SPLITS))["datasets"]


def uids(split):
    if split not in ("Train", "Val"):
        raise SystemExit(f"拒绝读取划分 {split!r}：只用 Train / Val（Test 不读）")
    return [(ds, f"{ds}__{c.replace('/', '~')}") for ds, e in _splits().items() for c in e[split]]


def train20():
    ids = uids("Train")
    return [x[1] for ds in sorted({d for d, _ in ids}) for x in [y for y in ids if y[0] == ds][:2]][:20]


def assert_not_test(ids):
    test = {f"{ds}__{c.replace('/', '~')}" for ds, e in _splits().items() for c in e["Test"]}
    bad = [u for u in ids if u in test]
    if bad:
        raise SystemExit(f"拒绝处理 Test 病例 {len(bad)} 例：{bad[:3]}")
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


# ---------------------------------------------------------------- 官方网络与坐标

def official_siren():
    spec = importlib.util.spec_from_file_location("coin_siren", REPO / "siren.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.Siren


def make_model(Siren, L, W):
    import torch
    # 官方 main.py 第 59–67 行，dim_in 2 → 3、dim_out 3 → 1
    return Siren(dim_in=3, dim_hidden=W, dim_out=1, num_layers=L, final_activation=torch.nn.Identity(),
                 w0_initial=W0_INITIAL, w0=W0)


class Grid:
    """展平体素下标 → 归一化坐标。官方 util.to_coordinates_and_features：coordinates / (n − 1) − 0.5，再 *= 2（fp32）。"""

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


# ---------------------------------------------------------------- 拟合（官方 training.Trainer 的循环）

def full_mse(model, grid, target):
    """当前权重在全部体素上的训练 MSE（fp32，不求梯度，分块）。只在抽样模式的选步里用（差别 4b）。"""
    import torch
    sse = torch.zeros((), device=grid.dev, dtype=torch.float64)
    with torch.no_grad():
        for s in range(0, grid.N, TRAIN_CHUNK):
            idx = torch.arange(s, min(s + TRAIN_CHUNK, grid.N), device=grid.dev)
            sse += (model(grid.coords(idx))[:, 0] - target[idx].float()).pow(2).sum(dtype=torch.float64)
    return (sse / grid.N).float()


def fit(model, grid, target, num_iters, batch, seed, log_every=LOG_EVERY, tag=None, select_every=SELECT_EVERY):
    """target：展平的 bool 张量（GPU）。batch = 0 全批；> 0 且 < N 时每步有放回均匀抽 batch 个下标（差别 3）。"""
    import torch
    dev = grid.dev; N = grid.N
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)                 # training.py 第 18 行
    loss_func = torch.nn.MSELoss()                                          # training.py 第 21 行
    best_vals = {"psnr": 0.0, "loss": 1e8}                                  # training.py 第 22 行
    best_model = OrderedDict((k, v.detach().clone()) for k, v in model.state_dict().items())   # 第 25 行：初值 = 初始权重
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
        else:                                                               # 全批、分块累积梯度（数学上同全批）
            loss = torch.zeros((), device=dev)
            for s in range(0, N, TRAIN_CHUNK):
                idx = torch.arange(s, min(s + TRAIN_CHUNK, N), device=dev)
                predicted = model(grid.coords(idx))
                part = (predicted - target[idx].float().unsqueeze(1)).pow(2).sum() / N
                part.backward()
                loss = loss + part.detach()
        optimizer.step()
        # 官方：psnr = get_clamped_psnr(predicted, features) = 20·log10(1) − 10·log10(mean((predicted − features)²))
        lv = loss.item()
        psnr = 20. * np.log10(1.) - 10. * loss.detach().log10().item()
        if not math.isfinite(lv):
            nan = True
            break
        if sampled:
            # 差别 4b：抽样时单步那批点上的 MSE 有抽样噪声，前半程某一步碰巧很低就会让后半程永远刷不新最大值（官方规则下输出 = 初始权重）。
            # 所以选步所用的量换回官方本来的量——全部体素上的训练 MSE——只是不能每步算，改为每 select_every 步算一次（本步更新后的权重）；
            # 其余照官方：对全程记最大 psnr，只在 i > num_iters / 2 时拷贝，best_model 初值 = 初始权重。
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
        if tag and (i % PROGRESS_EVERY == 0 or time.monotonic() - t_print > 600):   # 只为监察看日志是否在走（官方用 tqdm）
            t_print = time.monotonic()
            print(f"  {tag} iter {i} loss {lv:.6f} {time.strftime('%T')}", flush=True)
    return dict(best_model=best_model, best_vals=best_vals, best_iter=best_iter, n_best=n_best, curve=curve, nan=nan, sel_curve=sel_curve,
                sampled=bool(sampled), optimizer=optimizer, last_iter=i)


def decode(Siren, sd, L, W, shape, dev, half=True):
    """全部体素中心上求值 > 0.5 → bool 体（不做连通域处理）。half：模型与坐标都转半精度（官方 main.py 第 102–103 行）。"""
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
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)          # main.py 第 35–36 行（差别 5）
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
    hp = OrderedDict((k, v.half().cpu()) for k, v in best.items())          # main.py 第 102 行 func_rep.half()
    wpath = arm / "weights" / f"{uid}.pt"
    torch.save(dict(state_dict=hp, num_layers=L, layer_size=W, shape=list(shape)), wpath)
    P_end = decode(Siren, OrderedDict((k, v.half()) for k, v in best.items()), L, W, shape, dev, half=True)   # 拟合结束时的半精度重建
    z = torch.load(wpath, map_location="cpu")                               # 解码端只读存盘文件
    same_w = all(z["state_dict"][k].dtype == torch.float16 and torch.equal(z["state_dict"][k], hp[k]) for k in hp)
    P = decode(Siren, z["state_dict"], z["num_layers"], z["layer_size"], tuple(z["shape"]), dev, half=True)
    mask_ok = bool(P.shape == mk.shape and np.array_equal(P, P_end))
    np.savez(arm / "masks" / f"{uid}.npz", bits=np.packbits(P.ravel()), shape=np.array(P.shape))
    P_fp = decode(Siren, best, L, W, shape, dev, half=False)                # 诊断：fp32 的 best_model（官方 fp 行）
    P_last = decode(Siren, last, L, W, shape, dev, half=False)              # 诊断：最后一步（fp32）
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
        todo = [todo[i] for i in np.random.RandomState(0).permutation(len(todo))]   # 各数据集交错；独立随机数对象
    if a.sort_size:                                                        # 体素少的病例先做（只读 crop_shape）
        todo = sorted(todo, key=lambda u: int(np.prod(np.load(BANK / f"{u}.npz")["crop_shape"])))
    k, n = (int(x) for x in a.shard.split("/")); todo = todo[k::n]
    arms = {t: Path(a.arm_template.format(tier=t)) for t in a.tiers}
    for arm in arms.values():
        arm.mkdir(parents=True, exist_ok=True)
    print(f"pid {os.getpid()} gpu {os.environ.get('CUDA_VISIBLE_DEVICES')}：{len(todo)} 例 × {a.tiers}，batch = {a.batch}（0 = 全批），"
          f"num_iters = {a.num_iters}，torch {torch.__version__}", flush=True)
    jobs = [(u, t) for t in a.tiers for u in todo] if a.order == "tier" else [(u, t) for u in todo for t in a.tiers]
    for uid, t in jobs:
        if a.deadline and time.time() > a.deadline:
            print(f"DEADLINE 已过（{time.strftime('%F %T')}），不再开始新的拟合", flush=True)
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
                        torch.cuda.empty_cache(); print(f"OOM {uid} {t}，{a.oom_wait} 秒后整例重跑（第 {attempt + 1} 次）", flush=True)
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
    """只量每步耗时：每个 (例, 档, batch) 跑 warm + n 步官方循环，报每步秒数；不落任何结果。"""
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
    f.add_argument("--uids", required=True, help="val704 | train20 | 逗号分隔的 uid")
    f.add_argument("--tiers", nargs="+", default=list(TIERS), choices=list(TIERS))
    f.add_argument("--arm-template", default=str(OUT / "coin_{tier}"))
    f.add_argument("--batch", type=int, default=0, help="0 = 全批（官方）；N > 0 = 每步均匀随机抽 N 个体素（对论文设定的偏离）")
    f.add_argument("--num-iters", type=int, default=NUM_ITERS)
    f.add_argument("--seed", type=int, default=SEED)
    f.add_argument("--select-every", type=int, default=SELECT_EVERY, help="抽样模式下每隔多少步在全部体素上算训练 MSE 选步（全批模式无效）")
    f.add_argument("--claim", default="", help="给出名字则按 <臂>/<名字>/<uid> 原子认领作业（多进程动态分活）；进程中途退出后换个名字重跑即补上")
    f.add_argument("--shard", default="0/1"); f.add_argument("--shuffle", action="store_true")
    f.add_argument("--order", default="case", choices=["case", "tier"], help="case：逐例做完各档；tier：按 --tiers 的顺序一档做完全部病例再做下一档")
    f.add_argument("--threads", type=int, default=2)
    f.add_argument("--sort-size", action="store_true", help="病例按体素数从小到大排")
    f.add_argument("--deadline", type=float, default=0, help="Unix 时间；过了之后不再开始新的拟合（在拟合中的做完）。0 = 不设")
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
