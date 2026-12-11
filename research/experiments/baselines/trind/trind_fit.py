#!/usr/bin/env python3
"""§82.42.2 B3b：TrIND 逐树拟合（官方 Stage 1，third_party/trind @ 25651a3，MIT）在混合库上的适配器。

每例独立拟合一个 ResnetFC 占据场（官方 src/models.py 原样导入），不共享任何网络；表示 = 网络全部 fp32 参数。
三档（盘点报告第 4.2 节）：L1D32（n_blocks 1、d_hidden 32，2,273 个参数）、L1D64（8,641）、L5D128（官方缺省，165,761）。

与官方 stage1.py / src/utils.select_sampling_method_online 的差别（只有这些，其余逐行照抄并在代码处标注）：
  1. 输入：库中预处理后掩膜（common.load_mask），补 1 圈 0 → 0.5 等值面 marching cubes（skimage，spacing = 体素间距，mm）
     → 三角网格，只在内存里用、不存盘。官方输入是一个 watertight 网格文件（作者的网格化脚本没有发布）。
  2. 内外标签：主口径 --labels mesh = 官方 mesh.contains（射线奇偶，对上面那个网格），未改。
     预登记允许的改动「直接查掩膜」（--labels mask：归一化点 → mm → 最近体素中心 → 掩膜值，裁剪框外记为外）
     只在小批量里作对照：2 例上官方标签不差（Dice 83.2 / 91.0 对 77.7 / 89.7），且有 embree 时每次拟合只多约 10 秒，
     改动的两条理由（省时、与评估口径一致）都不足以抵过「不改官方代码」，所以主跑未启用。
  3. 去掉 Stage 1 训练用不到的 volume_points（官方算了 trimesh.sample.volume_mesh + contains 并返回，但训练不用）。
     只少消耗随机数，训练点的分布不变。
  4. 不导出每 500 步的 128³ 预览网格（官方只为可视化，不影响权重）。
  5. 官方每棵树一个进程、导入时设种子 1997；这里一个进程拟合多棵树，所以每次拟合前按同样方式重设种子
     （random / numpy / torch / cuda 全设 1997），结果与「每棵树一个新进程」同分布、同初始化。
     注意：官方 Stage 1 本身不可逐位复现——作者环境的 trimesh 3.23.5 里 mesh.sample(n) 用 default_rng(None)
     （操作系统熵），不受 np.random.seed 控制；mesh.contains 对正反射线判定不一致的点还会用全局随机数换方向重判。
     这里照原样保留（不给 mesh.sample 加种子），同一例两次运行的结果会不同（见汇总里的「复跑差异」）。
  6. 归一化中心与尺度另存（官方不存盘，解码时必须有；记为每例 4 个边信息标量，不计入「标量数」）。
  7. 解码：参照网格的全部体素中心 → 归一化坐标 → 直接查询 INR，sigmoid > 0.5（≡ logit > 0）；
     只在官方提面的范围 [-1, 1]³ 内取值，范围外记为外（官方 extract_mesh_from_mlp 只在 linspace(-1, 1, N)³ 上取值）。
     然后 tree_reconstruct.keep_components（与本方法相同的连通分量保留）。不走官方的 128³ 提面（整树 300 mm 时一格约 2.3 mm）。
  8. 采样数组每次重采样后搬到 GPU 一次（官方每步都从 CPU 拷贝同一批点，数值相同）。
照官方保留的行为：ResnetFC(d_in=3, d_out=1)、ReLU、无位置编码；Adam lr 1e-3；sigmoid 输出上的 MSE；6000 步全批；
首次采样 nsample = 10000，之后每 500 步重采样且官方写死 10000；近表面（σ = 0.01 / 0.02 / 0.03，归一化单位）与
均匀点 16 : 1，内外各取一半；**输出取官方存盘的最后一个快照**（i = 5500 时，即 5501 次更新；官方只在 i % 500 == 0 时
torch.save），第 6000 步的模型只算 Dice 作诊断。

每例每档输出（--arm-template 给出的目录，如 outputs/baselines/trind_{tier}）：
  masks/<uid>.npz    bits = np.packbits(掩膜.ravel())、shape（与库中掩膜同形状、C 序）
  weights/<uid>.pth  官方格式的 state_dict（快照）+ 归一化中心 / 尺度；解码只读这个文件
  bytes.jsonl        uid、ds、tier、n_scalars（网络参数个数）、bytes = 4 × n_scalars、ok 及诊断字段
  logs/<uid>.json    损失曲线（每 10 步，同官方打印频率）、每次重采样的内外点数
ok = 拟合完成；快照写盘后重新读回、逐张量与内存中逐位相同；只凭该文件解码出与参照同形状的掩膜。
须在 conda 环境 trind（python 3.8、torch 1.12.0+cu113）中运行。
"""
import argparse, fcntl, importlib.util, json, os, random, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TRIND = ROOT / "third_party/trind"
sys.path.insert(0, str(ROOT / "experiments/mixed")); sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
from common import BANK, load_mask, uids                                   # noqa: E402
from tree_reconstruct import keep_components                               # noqa: E402

TIERS = {"L1D32": (1, 32), "L1D64": (1, 64), "L5D128": (5, 128), "L1D48": (1, 48),   # L1D48：§82.42.23 图 4 字节范围对齐新档
         "L5D54": (5, 54)}   # L5D54：§82.42.55 用户决定，改造变体（参数 29,971，与本方法最高档 ① 相当）；其余设定与各档完全相同
SEED = 1997            # 官方 stage1.py：pl.seed_everything(1997)、np.random.seed(1997)、torch.cuda.manual_seed(_all)(1997)
EPOCHS = 6000          # 官方 --epochs 缺省
NSAMPLE = 10000        # 官方 --nsample 缺省；重采样时官方写死 10000
LR = 1e-3              # 官方 --lr 缺省
EVERY = 500            # 官方：i % 500 == 0 时重采样并存盘
CHUNK = 1 << 18        # 解码分块（26 万点；L5D128 激活约 0.13 GB/层，控制显存）
SIDE_SCALARS = 4       # 归一化中心 3 + 尺度 1（边信息，不计入标量数）


def official_models():
    spec = importlib.util.spec_from_file_location("trind_models", TRIND / "src/models.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def seed_like_official(seed=SEED):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)       # = pl.seed_everything(1997)
    torch.cuda.manual_seed_all(seed); torch.cuda.manual_seed(seed)
    os.environ["PL_GLOBAL_SEED"] = str(seed)


# ---------------------------------------------------------------- 掩膜 → 网格、归一化、内外标签

def mask_mesh(mk, sp):
    """补 1 圈 0 → 0.5 等值面（体素中心 i 在 i·sp 处，单位 mm）。"""
    import trimesh
    from skimage.measure import marching_cubes
    v, f, _, _ = marching_cubes(np.pad(mk, 1).astype(np.float32), level=0.5, spacing=tuple(float(s) for s in sp),
                                allow_degenerate=False)
    v = v - np.asarray(sp, np.float64)[None]                               # 去掉补边的偏移
    return trimesh.Trimesh(v, f, process=False)


def normalise(mesh):
    """官方：mesh.vertices -= bounding_box.centroid；*= 2 / max(bounding_box.extents)。"""
    import trimesh
    length = float(max(mesh.bounding_box.extents)); center = np.asarray(mesh.bounding_box.centroid, np.float64)
    scale = 2.0 / length
    return trimesh.Trimesh((np.asarray(mesh.vertices) - center) * scale, mesh.faces, process=False), center, scale


def mask_labels(mk, sp, center, scale):
    """（--labels mask，对照用）归一化点 → mm → 最近体素中心 → 掩膜值；框外为外。"""
    shape = np.asarray(mk.shape); sp = np.asarray(sp, np.float64)

    def f(p):
        idx = np.rint((np.asarray(p, np.float64) / scale + center) / sp).astype(np.int64)
        ok = np.all((idx >= 0) & (idx < shape), axis=1)
        out = np.zeros(len(idx), bool); ii = idx[ok]
        out[ok] = mk[ii[:, 0], ii[:, 1], ii[:, 2]]
        return out
    return f


def trilinear_labels(mk, sp, center, scale):
    """（--labels tri，对照用）掩膜三线性插值 ≥ 0.5：体素中心上与掩膜逐个相同，体素之间是 0.5 等值面
    （marching cubes 网格近似的正是这个面），但不经射线法。框外记为 0。"""
    shape = np.asarray(mk.shape); sp = np.asarray(sp, np.float64)
    m8 = mk.astype(np.uint8)

    def f(p):
        x = (np.asarray(p, np.float64) / scale + center) / sp
        i0 = np.floor(x).astype(np.int64); fr = x - i0
        val = np.zeros(len(x))
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    idx = i0 + np.array([dz, dy, dx])
                    ok = np.all((idx >= 0) & (idx < shape), axis=1)
                    w = (fr[:, 0] if dz else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1]) * (fr[:, 2] if dx else 1 - fr[:, 2])
                    v = np.zeros(len(x)); ii = idx[ok]
                    v[ok] = m8[ii[:, 0], ii[:, 1], ii[:, 2]]
                    val += w * v
        return val >= 0.5
    return f


def sample_online(mesh, label_fn, num_sample_inout=10000):
    """官方 select_sampling_method_online（is_train=True）逐行照抄；改动处标【】。"""
    def _subsample(points, labels, num):
        idx = np.random.randint(0, len(points), num)
        return points[idx], labels[idx]

    def _shuffle(sample_points, inside):
        index = list(range(len(sample_points)))
        np.random.shuffle(index)
        return sample_points[index], inside[index]

    nsurf = 4 * num_sample_inout
    surf = mesh.sample(nsurf)
    surface_points = surf + np.random.normal(scale=0.01, size=surf.shape)
    surface_points1 = surf + np.random.normal(scale=0.03, size=surf.shape)
    surface_points2 = surf + np.random.normal(scale=0.02, size=surf.shape)
    surface_inside = label_fn(surface_points)                              # 主口径 label_fn = mesh.contains（官方）
    surface_inside1 = label_fn(surface_points1)
    surface_inside2 = label_fn(surface_points2)
    # 【改动 3】官方此处 volume_points = trimesh.sample.volume_mesh(mesh, nsurf) 及其 contains / _subsample，训练不用，删去
    random_points = np.random.rand(*surf.shape) * 2 - 1
    random_inside = label_fn(random_points)                                # 同上
    sample_points = np.concatenate((surface_points, surface_points1, surface_points2), axis=0)
    sample_inside = np.concatenate((surface_inside, surface_inside1, surface_inside2), axis=0)
    k = 4                                                                  # 官方：sampling ratio k = 16 : 1
    sample_points, sample_label = _subsample(sample_points, sample_inside, k * num_sample_inout)
    random_points, random_label = _subsample(random_points, random_inside, num_sample_inout // k)
    sample_points = np.concatenate([sample_points, random_points], 0)
    inside = np.concatenate([sample_label, random_label], 0)
    sample_points, inside = _shuffle(sample_points, inside)
    inside_points = sample_points[inside >= 0.5]
    outside_points = sample_points[inside < 0.5]
    nin = inside_points.shape[0]
    inside_points = inside_points[: num_sample_inout // 2] if nin > num_sample_inout // 2 else inside_points
    outside_points = (outside_points[: num_sample_inout // 2] if nin > num_sample_inout // 2
                      else outside_points[: (num_sample_inout - nin)])
    samples = np.concatenate([inside_points, outside_points], 0).T
    labels = np.concatenate([np.ones((1, inside_points.shape[0])), np.zeros((1, outside_points.shape[0]))], 1)
    st = dict(n_in_pool=int(nin), n_in=int(inside_points.shape[0]), n_out=int(outside_points.shape[0]),
              frac_in_surface=round(float(sample_inside.mean()), 4), frac_in_uniform=round(float(random_inside.mean()), 5))
    return samples.astype(np.float32), labels.astype(np.float32), st


# ---------------------------------------------------------------- 拟合（官方 overfit 的循环）

def fit(M, mesh_n, label_fn, L, D, dev, epochs=EPOCHS, seed=SEED, foreach=False):
    import torch
    seed_like_official(seed)                                               # 【改动 5】
    model = M.ResnetFC(d_in=3, d_out=1, n_blocks=L, d_hidden=D).to(dev)
    # 官方作者环境 torch 1.12.0 的 Adam 缺省 foreach=None → 逐张量实现；--adam-foreach 只作对照（数学相同、浮点舍入不同）
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, foreach=foreach)
    s, l, st = sample_online(mesh_n, label_fn, num_sample_inout=NSAMPLE)
    pts = torch.from_numpy(s)[None].to(dev).transpose(2, 1); gt = torch.from_numpy(l)[None].to(dev).transpose(1, 2)
    stats, losses, snap, snap_i = [st], [], None, None
    for i in range(epochs):
        optimizer.zero_grad()
        pred = model(pts).sigmoid().squeeze(-1)
        loss = torch.nn.functional.mse_loss(pred, gt.squeeze(-1))
        loss.backward()
        optimizer.step()
        if i % 10 == 0:                                                    # 官方每 10 步打印一次损失
            losses.append(loss.detach())
        if i % EVERY == 0:
            # 【改动 4】官方此处导出 128³ 预览网格（只为可视化）
            s, l, st = sample_online(mesh_n, label_fn, 10000)              # 官方写死 10000
            pts = torch.from_numpy(s)[None].to(dev).transpose(2, 1); gt = torch.from_numpy(l)[None].to(dev).transpose(1, 2)
            stats.append(st)
            snap = {k: v.detach().clone() for k, v in model.state_dict().items()}   # = 官方 torch.save 的时刻
            snap_i = i
    final = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return snap, snap_i, final, torch.stack(losses).cpu().numpy().tolist(), stats


def decode(M, sd, L, D, shape, sp, center, scale, dev):
    """【改动 7】体素中心 → 归一化坐标 → logit > 0，且只在 [-1, 1]³ 内；返回 bool 体（未做连通分量保留）。"""
    import torch
    model = M.ResnetFC(d_in=3, d_out=1, n_blocks=L, d_hidden=D).to(dev); model.load_state_dict(sd); model.eval()
    D_, H, W = shape; N = int(np.prod(shape))
    spt = torch.tensor(np.asarray(sp, np.float64), device=dev); ct = torch.tensor(center, dtype=torch.float64, device=dev)
    out = torch.empty(N, dtype=torch.bool, device=dev)
    with torch.no_grad():
        for s0 in range(0, N, CHUNK):
            idx = torch.arange(s0, min(s0 + CHUNK, N), device=dev, dtype=torch.int64)
            z = torch.div(idx, H * W, rounding_mode="floor"); r = idx - z * (H * W); y = torch.div(r, W, rounding_mode="floor"); x = r - y * W
            p = ((torch.stack([z, y, x], 1).double() * spt - ct) * scale).float()
            out[s0:s0 + len(idx)] = (model(p)[:, 0] > 0) & (p.abs() <= 1.0).all(1)
    return out.view(*shape).cpu().numpy()


def keep(P):
    return keep_components(P) if P.any() else P


def dice(P, Lm):
    s = int(P.sum()) + int(Lm.sum())
    return 2.0 * int(np.logical_and(P, Lm).sum()) / s if s else 1.0


def append_jsonl(path, rec):
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX); fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush(); fcntl.flock(fh, fcntl.LOCK_UN)


def done_uids(arm):
    f = arm / "bytes.jsonl"
    return {r["uid"] for r in map(json.loads, open(f)) if r.get("ok")} if f.is_file() else set()


def run_tier(M, uid, ds, mk, sp, mesh_n, center, scale, label_fn, tier, arm, a, dev, mesh_info):
    import torch
    L, D = TIERS[tier]; t0 = time.monotonic()
    for sub in ("masks", "weights", "logs"):
        (arm / sub).mkdir(parents=True, exist_ok=True)
    snap, snap_i, final, losses, stats = fit(M, mesh_n, label_fn, L, D, dev, epochs=a.epochs, seed=a.seed, foreach=a.adam_foreach)
    torch.cuda.synchronize(); t1 = time.monotonic()
    wpath = arm / "weights" / f"{uid}.pth"
    torch.save(dict(state_dict={k: v.cpu() for k, v in snap.items()}, center=center.tolist(), scale=float(scale), n_blocks=L,
                    d_hidden=D, shape=list(mk.shape), spacing=[float(x) for x in sp], snapshot_iter=snap_i), wpath)
    z = torch.load(wpath, map_location="cpu")                              # 解码只读文件
    same = all(torch.equal(z["state_dict"][k], snap[k].cpu()) for k in snap)
    P_raw = decode(M, z["state_dict"], z["n_blocks"], z["d_hidden"], tuple(z["shape"]), z["spacing"], np.asarray(z["center"]), z["scale"], dev)
    t2 = time.monotonic()
    P = keep(P_raw); t3 = time.monotonic()
    np.savez(arm / "masks" / f"{uid}.npz", bits=np.packbits(P.ravel()), shape=np.array(P.shape))
    P6 = keep(decode(M, final, L, D, mk.shape, sp, center, scale, dev))   # 诊断：第 6000 步（官方存盘之后又更新了 499 次）
    n_par = int(sum(v.numel() for v in snap.values()))
    rec = dict(uid=uid, ds=ds, tier=tier, n_blocks=L, d_hidden=D, n_scalars=n_par, bytes=4 * n_par,
               ok=bool(same and P.shape == mk.shape), side_scalars=SIDE_SCALARS, labels=a.labels, snapshot_iter=snap_i,
               seed=a.seed, adam_foreach=bool(a.adam_foreach),
               dice=round(dice(P, mk), 6), dice_prekeep=round(dice(P_raw, mk), 6), dice_final6000=round(dice(P6, mk), 6),
               fg_ref=int(mk.sum()), fg_pred=int(P.sum()), fg_pred_prekeep=int(P_raw.sum()),
               loss_first=round(losses[0], 6), loss_last=round(losses[-1], 6),
               n_in_min=min(s["n_in"] for s in stats), frac_in_uniform_mean=round(float(np.mean([s["frac_in_uniform"] for s in stats])), 5),
               center=[round(float(x), 4) for x in center], scale=float(scale), shape=list(mk.shape), **mesh_info,
               fit_sec=round(t1 - t0, 2), decode_sec=round(t2 - t1, 2), keep_sec=round(t3 - t2, 2), total_sec=round(time.monotonic() - t0, 2),
               gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "?"), host_pid=os.getpid())
    (arm / "logs" / f"{uid}.json").write_text(json.dumps(dict(rec, loss_every10=[round(x, 6) for x in losses], resample_stats=stats), ensure_ascii=False))
    torch.cuda.empty_cache()                                               # 共用卡：解码用过的缓存块还给驱动，平时只占上下文 + 小网络
    return rec


def resolve_uids(spec):
    if spec == "val":
        return [u for _, u in uids("Val")]
    if spec.startswith("@"):                                               # §82.42.85：@文件，每行一个 uid（生成对比的 Train 拟合清单）
        return [ln.strip() for ln in open(spec[1:]) if ln.strip()]
    return [u for u in spec.split(",") if u]


def claim(claim_dir, uid):
    """多进程动态分活：原子地建 claim_dir/<uid>，建成功才做（进程中途退出的例留在 claim 里，换新 claim 目录重跑即补上）。"""
    if claim_dir is None:
        return True
    try:
        fd = os.open(str(claim_dir / uid), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()} {os.environ.get('CUDA_VISIBLE_DEVICES', '?')} {time.strftime('%F %T')}\n".encode()); os.close(fd)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uids", required=True, help="val | 逗号分隔的 uid | @文件（每行一个 uid）")
    ap.add_argument("--tiers", nargs="+", default=list(TIERS), choices=list(TIERS))
    ap.add_argument("--arm-template", default=str(ROOT / "outputs/baselines/trind_{tier}"))
    ap.add_argument("--labels", default="mesh", choices=["mask", "mesh", "tri"],
                    help="mesh = 官方 mesh.contains；mask = 直接查掩膜（最近体素，预登记允许的改动）；tri = 掩膜三线性插值 ≥ 0.5（对照）")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--claim-dir", type=Path, default=None, help="给出则多进程按病例动态分活（与 --shard 二选一）")
    ap.add_argument("--shuffle", action="store_true", help="病例顺序按固定种子 0 打乱（各数据集交错，便于中途看部分结果）")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--oom-retries", type=int, default=20, help="CUDA 显存不足时整例重试的次数")
    ap.add_argument("--oom-wait", type=int, default=90, help="每次重试前等待的秒数")
    ap.add_argument("--seed", type=int, default=SEED, help="缺省 1997 = 官方；其他值只作种子敏感性诊断")
    ap.add_argument("--adam-foreach", action="store_true", help="Adam 用 foreach 实现（只作对照；缺省与作者环境相同的逐张量实现）")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    dev = torch.device("cuda"); M = official_models()
    k, n = (int(x) for x in a.shard.split("/"))
    todo = resolve_uids(a.uids)
    if a.shuffle:
        todo = [todo[i] for i in np.random.RandomState(0).permutation(len(todo))]   # 独立的随机数对象，不碰全局种子
    todo = todo[k::n]
    if a.claim_dir is not None:
        a.claim_dir.mkdir(parents=True, exist_ok=True)
    arms = {t: Path(a.arm_template.format(tier=t)) for t in a.tiers}
    for arm in arms.values():
        arm.mkdir(parents=True, exist_ok=True)
    print(f"shard {k}/{n}：{len(todo)} 例 × {len(a.tiers)} 档，labels = {a.labels}", flush=True)
    for uid in todo:
        need = [t for t in a.tiers if uid not in done_uids(arms[t])]
        if not need or not claim(a.claim_dir, uid):
            continue
        ds = uid.split("__")[0]
        try:
            t0 = time.monotonic()
            d = np.load(BANK / f"{uid}.npz"); mk = load_mask(d); sp = d["spacing"].astype(np.float64)
            mesh = mask_mesh(mk, sp); mesh_n, center, scale = normalise(mesh)
            label_fn = {"mask": lambda: mask_labels(mk, sp, center, scale), "tri": lambda: trilinear_labels(mk, sp, center, scale),
                        "mesh": lambda: mesh_n.contains}[a.labels]()
            mesh_info = dict(mesh_faces=int(len(mesh.faces)), mesh_watertight=bool(mesh.is_watertight),
                             mesh_area_mm2=round(float(mesh.area), 1), length_mm=round(2.0 / scale, 3),
                             mesh_sec=round(time.monotonic() - t0, 2))
        except Exception as ex:
            import traceback; traceback.print_exc()
            for t in need:
                append_jsonl(arms[t] / "bytes.jsonl", dict(uid=uid, ds=ds, tier=t, ok=False, error=("prep: " + repr(ex))[:300]))
            continue
        for t in need:
            for attempt in range(a.oom_retries + 1):
                try:
                    rec = run_tier(M, uid, ds, mk, sp, mesh_n, center, scale, label_fn, t, arms[t], a, dev, mesh_info)
                    rec["oom_retries"] = attempt
                    break
                except RuntimeError as ex:
                    if "out of memory" in str(ex) and attempt < a.oom_retries:   # 共用卡上别人占满显存：等一会儿整例重来（fit 开头重设种子，结果不变）
                        print(f"OOM {uid} {t}，{a.oom_wait} 秒后重试（第 {attempt + 1} 次）", flush=True)
                        torch.cuda.empty_cache(); time.sleep(a.oom_wait); continue
                    import traceback; traceback.print_exc()
                    rec = dict(uid=uid, ds=ds, tier=t, ok=False, error=repr(ex)[:300]); break
                except Exception as ex:
                    import traceback; traceback.print_exc()
                    rec = dict(uid=uid, ds=ds, tier=t, ok=False, error=repr(ex)[:300]); break
            append_jsonl(arms[t] / "bytes.jsonl", rec)
            print(json.dumps({kk: rec.get(kk) for kk in ("uid", "tier", "ok", "dice", "dice_prekeep", "dice_final6000", "loss_first", "loss_last",
                                                         "n_in_min", "mesh_faces", "mesh_sec", "fit_sec", "decode_sec", "keep_sec", "total_sec", "error")},
                             ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
