#!/usr/bin/env python3
"""E3 × DeepSDF 官方版：只从观测部分拟合潜码 → 解码完整形状 → 掩膜（EXPERIMENT_LOG §82.42.156 预登记）。

  冻结官方臂（deepsdf_official，z = 256，第 2,000 轮 latest.pth）不重训。
  样本：主协议 = §82.42.156 追加 A2（official_t_samples）：官方留出例取点分布在观测网格上生成，H⁺ 内丢弃，到 H 比到观测表面近的
    外部点只作论文 §6.3 的自由空间铰链。原预登记的 make_samples（D_obs 内 ±η 点对 + 体素中心）与追加 A1（+ 铰链）在完整观测核对中
    退化成大团，作负结果保留（函数留在本文件，不再用于主臂）。
  坐标系：完整真值网格的官方归一化（ds_decode.official_norm 同式；论文要求规范坐标系）。
  拟合：官方 reconstruct.py 的 reconstruct()，参数取其 __main__ 原值（800 步、N(0, 0.01²)、截断 0.1、8,000 点、lr 5e-3、l2reg）。
  解码：ds_decode.py 同式（原裁剪框全部体素中心 → 归一化 → decode_sdf → SDF < 0），不做连通域处理。
用法（nnunet_v4；先设 CUDA_VISIBLE_DEVICES）：
  python e3_ad_deepsdf.py run --split sel_ref [--only cid,...] [--workers-tag w0]   多进程各自起一个，按 claims 认领
  python e3_ad_deepsdf.py normcheck                                              Val 若干例核对重算的官方归一化与冻结臂 codes 一致
"""
import argparse, importlib.util, json, os, random, sys, time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "third_party/DeepSDF"
sys.path.insert(0, str(ROOT / "experiments/repr")); sys.path.insert(0, str(ROOT / "experiments/baselines/official")); sys.path.insert(0, str(DS))
import e3_ad_common as A                                                      # noqa: E402
from off_common import mask_to_mesh, voxel_centers_mm                         # noqa: E402

EXP = ROOT / "outputs/baselines/deepsdf_official/resume_pack_e2000"
SPECS = EXP / "config/specs.json"
CKPT = EXP / "state/ModelParameters/latest.pth"
if os.environ.get("HIBRANCH_DEEPSDF_EXP"):
    EXP = Path(os.environ["HIBRANCH_DEEPSDF_EXP"]).resolve()
    SPECS, CKPT = EXP / "specs.json", EXP / "ModelParameters/latest.pth"
N_SURF = 62_500; N_VOL = 125_000; N_DENSE = 2_000_000; CHUNK = 1 << 20
N_FREE = 250_000                                                               # 自由空间点位置 = 官方 PreprocessMesh -t 的分布（§82.42.156 追加 A1）
ITERS, STAT, CLAMP, NUM_SAMPLES, LR, L2REG = 800, 0.01, 0.1, 8000, 5e-3, True   # 官方 reconstruct.py __main__ 原值


def official_norm_from_verts(v):
    """BoundingCubeNormalization(fitToUnitSphere, buffer 1.03) 同式（ds_decode.official_norm，fp32）。"""
    v = np.asarray(v, np.float32)
    c = ((v.max(0) + v.min(0)) / np.float32(2.0)).astype(np.float32)
    s = np.float32(np.linalg.norm(v - c, axis=1).max().astype(np.float32) * np.float32(1.03))
    return c, s


def area_sample(v, f, n, rng):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(b - a, c - a); area = 0.5 * np.linalg.norm(cr, axis=1)
    fi = rng.choice(len(f), n, p=area / area.sum())
    r1 = np.sqrt(rng.random(n)); r2 = rng.random(n)
    p = (1 - r1)[:, None] * a[fi] + (r1 * (1 - r2))[:, None] * b[fi] + (r1 * r2)[:, None] * c[fi]
    nrm = cr[fi] / np.maximum(np.linalg.norm(cr[fi], axis=1, keepdims=True), 1e-12)
    return p, nrm


def make_samples(case, cid):
    """返回官方格式 [pos(N,4), neg(M,4)]（未归一化 mm）与诊断。"""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(A.seed_of(cid)); O, Hd, Dobs, sp = case["O"], case["Hd"], case["Dobs"], case["sp"]
    v, f = mask_to_mesh(O, sp)
    eta = 0.5 * float(sp.min())
    p, n = area_sample(v, f, N_SURF, rng)
    keep = ~A.in_mask(Hd, p, sp)
    p, n = p[keep], n[keep]
    sa = np.concatenate([np.c_[p + eta * n, np.full(len(p), eta)], np.c_[p - eta * n, np.full(len(p), -eta)]])
    idx = np.flatnonzero(Dobs.ravel())
    if len(idx) > N_VOL:
        idx = np.sort(rng.choice(idx, N_VOL, replace=False))
    ijk = np.stack(np.unravel_index(idx, Dobs.shape), 1)
    q = ijk * sp[None]
    dense, _ = area_sample(v, f, N_DENSE, rng)
    d, _ = cKDTree(dense).query(q, workers=2)
    sgn = np.where(O.ravel()[idx], -1.0, 1.0)
    sb = np.c_[q, sgn * d]
    allp = np.concatenate([sa, sb])
    pos = allp[allp[:, 3] >= 0]; neg = allp[allp[:, 3] < 0]
    diag = dict(n_surf_kept=int(keep.sum()), n_surf_drop_H=int((~keep).sum()), n_vol=int(len(idx)), n_Dobs=int(Dobs.sum()),
                n_pos=int(len(pos)), n_neg=int(len(neg)), eta_mm=eta, n_faces=int(len(f)))
    return pos, neg, diag


def free_space(case, cid, v, f, cc, ss):
    """§82.42.156 追加 A1：论文 §6.3 的自由空间观测。位置按官方 PreprocessMesh -t 的分布在观测网格上生成（归一化坐标：
    45/50 为表面点加 N(0, 0.05) 与 N(0, 0.0005) 扰动各半，5/50 为 [-1, 1]³ 均匀；共 250,000），丢掉落在 O⁺（已由 SDF 样本覆盖）
    与 H⁺（缺失区，不给任何监督）里的点；其余只作「不在内部」的铰链约束（f < 0 时 |f|），不给距离值。返回 mm 坐标。"""
    rng = np.random.default_rng(A.seed_of(cid) + 1)
    n_near = int(45 * N_FREE / 50) // 2; n_uni = N_FREE - 2 * n_near
    s1 = (area_sample(v, f, n_near, rng)[0] - cc) / ss; s2 = (area_sample(v, f, n_near, rng)[0] - cc) / ss
    q = np.concatenate([s1 + rng.normal(0, np.sqrt(0.05), s1.shape), s2 + rng.normal(0, np.sqrt(0.0005), s2.shape), rng.uniform(-1, 1, (n_uni, 3))])
    qm = q * float(ss) + cc.astype(np.float64)
    drop_O = A.in_mask(case["Od"], qm, case["sp"]); drop_H = A.in_mask(case["Hd"], qm, case["sp"]) & ~drop_O
    keep = ~(drop_O | drop_H)
    return qm[keep], dict(n_free=int(keep.sum()), n_free_drop_Oplus=int(drop_O.sum()), n_free_drop_H=int(drop_H.sum()))


def reconstruct_fs(decoder, num_iterations, latent_size, test_sdf, free_xyz, stat, clamp_dist, num_samples=30000, lr=5e-4, l2reg=False):
    """官方 reconstruct.py::reconstruct 逐行照抄，只加论文 §6.3 的自由空间项（每步另取 num_samples 个自由空间点，
    损失 += mean(|clamp(f)| · [f < 0])）。其余（学习率日程、初值、取样、截断、L2 正则）与官方完全相同。"""
    import torch, deep_sdf

    def adjust_learning_rate(initial_lr, optimizer, num_iterations, decreased_by, adjust_lr_every):
        lr = initial_lr * ((1 / decreased_by) ** (num_iterations // adjust_lr_every))
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

    decreased_by = 10
    adjust_lr_every = int(num_iterations / 2)
    latent = torch.ones(1, latent_size).normal_(mean=0, std=stat).cuda()
    latent.requires_grad = True
    optimizer = torch.optim.Adam([latent], lr=lr)
    loss_num = 0
    loss_l1 = torch.nn.L1Loss()
    nfree = free_xyz.shape[0]
    for e in range(num_iterations):
        decoder.eval()
        sdf_data = deep_sdf.data.unpack_sdf_samples_from_ram(test_sdf, num_samples).cuda()
        xyz = sdf_data[:, 0:3]
        sdf_gt = sdf_data[:, 3].unsqueeze(1)
        sdf_gt = torch.clamp(sdf_gt, -clamp_dist, clamp_dist)
        adjust_learning_rate(lr, optimizer, e, decreased_by, adjust_lr_every)
        optimizer.zero_grad()
        latent_inputs = latent.expand(num_samples, -1)
        inputs = torch.cat([latent_inputs, xyz], 1).cuda()
        pred_sdf = decoder(inputs)
        if e == 0:
            pred_sdf = decoder(inputs)
        pred_sdf = torch.clamp(pred_sdf, -clamp_dist, clamp_dist)
        loss = loss_l1(pred_sdf, sdf_gt)
        if nfree:                                                                          # 论文自由空间项（新增；无铰链点时即官方原式）
            fx = free_xyz[torch.randint(0, nfree, (num_samples,))].cuda()
            pf = torch.clamp(decoder(torch.cat([latent.expand(num_samples, -1), fx], 1)), -clamp_dist, clamp_dist)
            loss = loss + torch.mean(torch.relu(-pf))
        if l2reg:
            loss += 1e-4 * torch.mean(latent.pow(2))
        loss.backward()
        optimizer.step()
        loss_num = loss.cpu().data.numpy()
    return loss_num, latent


def official_t_samples(case, cid, cc, ss):
    """§82.42.156 追加 A2（主协议）：官方留出例数据的取点分布（PreprocessMesh -t：112,500 个面积均匀表面点，每点各加 N(0, 0.05) 与
    N(0, 0.0005) 扰动一次〔归一化坐标〕，另 25,000 个 [-1, 1]³ 均匀点；共 250,000），在观测网格上生成，SDF = 到观测网格的有符号距离
    （网格上 2,000,000 个面积均匀点的最近邻；符号 = 所在体素属于 O）。缺失区处理（不对 H 作任何断言）：
      落在 H⁺ 内 → 丢弃；在 O 内且到 H 比到观测表面近（最近表面可能是截断面）→ 丢弃；
      在 O 外且到 H 比到观测表面近（距离值会把 H 也说成空）→ 只作论文的自由空间铰链（不在内部），不给距离值。
    H 为空时与官方留出例拟合完全相同（等级 3 核对：完整观测下复现冻结臂同例水平）。返回 pos、neg（mm + SDF mm）与铰链点（mm）。"""
    from scipy.spatial import cKDTree
    O, Hd, H, sp = case["O"], case["Hd"], case["H"], case["sp"]; rng = np.random.default_rng(A.seed_of(cid))
    v, f = mask_to_mesh(O, sp)
    n_near = 112_500; n_uni = 250_000 - 2 * n_near                                    # 官方 -t：45/50 近表面（两种扰动各一次）+ 5/50 均匀
    s = (area_sample(v, f, n_near, rng)[0] - cc) / ss
    q = np.concatenate([s + rng.normal(0, np.sqrt(0.05), s.shape), s + rng.normal(0, np.sqrt(0.0005), s.shape), rng.uniform(-1, 1, (n_uni, 3))])
    qm = q * float(ss) + cc.astype(np.float64)
    dense, _ = area_sample(v, f, N_DENSE, rng)
    d, _ = cKDTree(dense).query(qm, workers=2)
    ins = A.in_mask(O, qm, sp); sdf = np.where(ins, -d, d)
    if H.any():
        dH, _ = cKDTree(np.argwhere(H) * sp[None]).query(qm, workers=2)
    else:
        dH = np.full(len(qm), np.inf)
    inHd = A.in_mask(Hd, qm, sp)
    drop = inHd | (ins & (dH < d))
    hinge = (~drop) & (~ins) & (dH < d)
    lab = (~drop) & (~hinge)
    allp = np.c_[qm[lab], sdf[lab]]
    pos = allp[allp[:, 3] >= 0]; neg = allp[allp[:, 3] < 0]
    diag = dict(n_total=int(len(qm)), n_drop_Hplus=int(inHd.sum()), n_drop_inside_nearH=int((drop & ~inHd).sum()), n_hinge=int(hinge.sum()),
                n_pos=int(len(pos)), n_neg=int(len(neg)), n_faces=int(len(f)))
    return pos, neg, qm[hinge], diag


def load_decoder():
    import torch
    import deep_sdf.workspace as ws
    specs = json.load(open(SPECS))
    arch = __import__("networks." + specs["NetworkArch"], fromlist=["Decoder"])
    dec = torch.nn.DataParallel(arch.Decoder(specs["CodeLength"], **specs["NetworkSpecs"]))
    st = torch.load(CKPT, map_location="cpu")
    dec.load_state_dict(st["model_state_dict"])
    return dec.module.cuda(), int(st["epoch"]), int(specs["CodeLength"])


def official_reconstruct():
    spec = importlib.util.spec_from_file_location("ds_reconstruct", DS / "reconstruct.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.reconstruct


def one(split, c, dec, epoch, D, recon):
    import torch, deep_sdf
    cid, uid = c["cid"], c["uid"]; t0 = time.monotonic(); seed = A.seed_of(cid)
    case = A.load_case(split, cid)
    L, spL = A.full_mask(uid); assert L.shape == case["shape"] and np.allclose(spL, case["sp"])
    vL, _ = mask_to_mesh(L, spL); cc, ss = official_norm_from_verts(vL)
    pos, neg, fr, diag = official_t_samples(case, cid, cc, ss); t1 = time.monotonic()
    to_t = lambda a: torch.from_numpy(np.c_[(a[:, :3] - cc[None].astype(np.float64)) / float(ss), a[:, 3] / float(ss)].astype(np.float32))
    data = [to_t(pos), to_t(neg)]
    random.seed(seed); np.random.seed(seed % (2 ** 32)); torch.manual_seed(seed)
    data[0] = data[0][torch.randperm(data[0].shape[0])]; data[1] = data[1][torch.randperm(data[1].shape[0])]   # 同官方 __main__
    frt = torch.from_numpy(((fr - cc[None].astype(np.float64)) / float(ss)).astype(np.float32))
    err, lat = reconstruct_fs(dec, ITERS, D, data, frt, STAT, CLAMP, num_samples=NUM_SAMPLES, lr=LR, l2reg=L2REG)
    t2 = time.monotonic()
    z = lat.detach().reshape(-1).cpu().numpy().astype(np.float32)
    cd = OUT_ARM(split) / "codes"; cd.mkdir(parents=True, exist_ok=True)
    np.savez(cd / f"{cid}.npz", z=z, center=cc, scale=np.float32(ss))
    dec.eval(); sh = case["shape"]; sp = case["sp"]; n = int(np.prod(sh)); out = np.zeros(n, bool)
    latc = torch.from_numpy(z).cuda()[None]
    with torch.no_grad():
        for lo in range(0, n, CHUNK):
            hi = min(lo + CHUNK, n)
            q = torch.from_numpy(((voxel_centers_mm(sh, sp, lo, hi) - cc.astype(np.float64)) / float(ss)).astype(np.float32)).cuda()
            out[lo:hi] = (deep_sdf.utils.decode_sdf(dec, latc, q).squeeze(1) < 0).cpu().numpy()
    P = out.reshape(sh)
    A.save_mask(OUT_ARM(split) / "masks" / f"{cid}_k0.npz", P)
    O = case["O"]
    rec = dict(cid=cid, uid=uid, an=c["an"], tier=c["tier"], ok=True, loss=float(err), z_norm=float(np.linalg.norm(z)), ckpt_epoch=epoch,
               center=[float(x) for x in cc], scale=float(ss), seed=seed, vox_P=int(P.sum()), vox_O=int(O.sum()),
               dice_vs_O=round(2.0 * float((P & O).sum()) / max(1, int(P.sum() + O.sum())), 5), t_prep=round(t1 - t0, 1),
               t_fit=round(t2 - t1, 1), t_dec=round(time.monotonic() - t2, 1), **diag)
    return rec


def OUT_ARM(split):
    return A.OUT / "runs" / split / "deepsdf"


def cmd_run(a):
    import torch
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") != "", "先设 CUDA_VISIBLE_DEVICES"
    dec, epoch, D = load_decoder(); recon = official_reconstruct()
    arm = OUT_ARM(a.split); arm.mkdir(parents=True, exist_ok=True)
    done = set()
    if (arm / "meta.jsonl").exists():
        done = {json.loads(l)["cid"] for l in open(arm / "meta.jsonl") if json.loads(l).get("ok")}
    for c in A.cases(a.split, a.only):
        if c["cid"] in done or not A.claim(arm / "claims", c["cid"]):
            continue
        try:
            rec = one(a.split, c, dec, epoch, D, recon)
        except Exception as e:                                                  # noqa: BLE001
            import traceback
            rec = dict(cid=c["cid"], ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1200:])
        rec["pid"] = os.getpid()
        A.append_jsonl(arm / "meta.jsonl", rec)
        print(json.dumps({k: rec.get(k) for k in ("cid", "ok", "loss", "z_norm", "dice_vs_O", "n_pos", "n_neg", "t_prep", "t_fit", "t_dec", "error")},
                         ensure_ascii=False), flush=True)


def cmd_normcheck(a):
    """Val 前 n 例（按 cases 顺序取不同 uid）：重算的官方归一化与冻结臂 codes/<uid>.npz 对比。"""
    seen = []; base = ROOT / "outputs/baselines/deepsdf_official/codes"
    for c in A.cases("val"):
        if c["uid"] in seen:
            continue
        seen.append(c["uid"])
        L, sp = A.full_mask(c["uid"]); v, _ = mask_to_mesh(L, sp); cc, ss = official_norm_from_verts(v)
        r = np.load(base / f"{c['uid']}.npz")
        print(c["uid"][:40], "Δc", np.abs(cc - r["center"]).max(), "Δs/s", abs(float(ss) - float(r["scale"])) / float(r["scale"]), flush=True)
        if len(seen) >= a.n:
            break


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "normcheck"]); ap.add_argument("--split", default="sel_ref", choices=list(A.SPLITS))
    ap.add_argument("--only", default=""); ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    cwd = os.getcwd(); os.chdir(DS)                                             # 官方包按仓库目录导入
    try:
        (cmd_run if a.cmd == "run" else cmd_normcheck)(a)
    finally:
        os.chdir(cwd)


if __name__ == "__main__":
    main()
