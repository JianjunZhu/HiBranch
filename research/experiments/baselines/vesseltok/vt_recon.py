#!/usr/bin/env python3
"""B1 VesselTok 重建（EXPERIMENT_LOG §82.42.2）：训练好的模型 → Val 每例 → 库参照网格上的掩膜，两种半径口径各一份。

每例流程（模型、编码、解码都调其原函数；只有坐标映射与后处理在本脚本里）：
  1. 输入：vt_prep.py 导出的 <主干>.vtp，经其 `load_scaled_vtp` 归一化（中心 = 中心线包围盒中心，尺度 = 最大半边长）。
  2. 编码：其 `model.encode`，主口径照其推理代码（train_val.inference → create_chunked_prediction_grid）：FPS 随机起点、
     潜码取**后验采样** encoder_dict['x']；为可复现，每例编码前 torch.manual_seed(42 + crc32(uid) % 10⁶)（其推理只在开头设一次 42）。
     --latent mean 为敏感性口径（FPS 固定起点 + 后验均值）：小批量检查点上实测均值潜码在两种网格上 logit 全 < 0、
     采样潜码才在参照前景上给出正 logit，故「均值对它不更差」不成立，不作主口径。
     潜码 512 × 4 个 fp32 原样写成码流文件 streams/<uid>.bin（8192 B）。
  3. 解码：**从码流文件读回**潜码，其 `model.decode` 在库裁剪网格的每个体素中心（体素 i 的中心在 i·spacing mm，
     映射到其归一化坐标）上求 logit；logit > 0 为内（其阈值，train_val.py:47）。
  4. 两种半径口径（PLAN 第 3.1 节「真实半径」与「论文的伪半径」）：
       realr   ：上一步的占据直接作掩膜。模型按路径 B 在真实管腔上训练，半径是它学到的真实管腔半径；解码时不给任何真值半径。
       pseudor ：论文的表示是「中心线 + 固定伪半径 0.016（归一化单位）」。取 realr 掩膜的骨架（skimage Lee，同其
                 extract_surface 的骨架化）作为 VesselTok 重建出的中心线，按伪半径 r = 0.016 × 尺度（mm）膨胀
                 （体素中心到骨架体素中心的物理距离 ≤ r）。
     两种口径都再做 keep_components（与本方法、逐例 INR 相同的连通分量保留；阈值为模块常数）。
     --save-nokc 时另存 realr 不做 KC 的一份（「原始」行，盘点报告第 7.3 节）。
  --ref-pseudor：另存参照臂「输入中心线直接按伪半径膨胀」（不经 VesselTok，即伪半径口径能达到的上限），
     距离按线段精确算（线段上 ≤ 0.05 mm 步长取点的 KD 树）。

输出（每臂一个目录，eval_masks.py 的约定）：
  outputs/baselines/vesseltok_<档名>_<口径>/masks/<uid>.npz   bits = np.packbits(掩膜.ravel())，shape
  outputs/baselines/vesseltok_<档名>_<口径>/bytes.jsonl       uid、ds、标量数 = 令牌数 × 令牌维数 = 2048、bytes = 4 × 标量数、ok，及诊断量
大小口径：只数潜码（2048 个 fp32 = 8192 B，任务书定义）；归一化另需 4 个浮点（中心 3 + 尺度 1），单列 n_norm_scalars / bytes_with_norm。
--model-type（§82.42.59 容量档，2026-10-15）：上面写的 512 × 4 / 2048 / 8192 是缺省 l4 的值；其他档按 512 × latent_dim 计。
须在 conda 环境 vesseltok 中运行。
"""
from __future__ import annotations

import argparse, json, os, sys, time, traceback
from pathlib import Path

ROOT = Path(os.environ.get("ARBOR_ROOT", Path(__file__).resolve().parents[3])).resolve()   # 缺省值不变
VT = ROOT / "third_party" / "vessel_tok"
DATA = Path(os.environ.get("VT_DATA", ROOT / "data/vesseltok_mix")).resolve()
PSEUDO_R = 0.016               # 其 occupancy_radius（configs/base_config.yaml），论文的固定伪半径


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True, help="训练运行名（runs/<arm>/）")
    p.add_argument("--tier", required=True, help="输出档名：outputs/baselines/vesseltok_<tier>_<口径>")
    p.add_argument("--ckpt", default="best_model.pth")
    p.add_argument("--uids-file", type=Path, default=DATA / "lists/val704.txt")
    p.add_argument("--shard", type=int, default=0); p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--radius-channel", action="store_true")
    p.add_argument("--save-nokc", action="store_true")
    p.add_argument("--paper", action="store_true",
                   help="§82.42.38 整改二（--target paper 训练的模型）：模型按「中心线 + 固定伪半径 0.016」的管训练，其解码占据 "
                        "(logit > 0) 本身就是伪半径管。主行 vesseltok_<tier>_pseudor = 占据原样、不做 keep_components；"
                        "做 KC 的另存 vesseltok_<tier>_pseudor_kc（附表；§82.42.44 及其撤回条）；不产出 realr。--save-skel 另存副口径 "
                        "_pseudor_skel（原样占据的 Lee 骨架按 0.016 × 尺度再膨胀，不做 KC）与 _pseudor_skel_kc（KC → 骨架膨胀 → KC）。"
                        "--ref-pseudor 的参照臂写到 vesseltok_ref_inputcl_pseudor_nokc（输入中心线伪半径管，不做 KC；论文口径真值）")
    p.add_argument("--save-skel", action="store_true", help="只在 --paper 下有效，见上")
    p.add_argument("--ref-pseudor", action="store_true", help="同时写参照臂 vesseltok_ref_inputcl_pseudor")
    p.add_argument("--only-ref", action="store_true", help="只写参照臂（不载模型、不用 GPU）")
    p.add_argument("--chunk", type=int, default=1 << 19)
    p.add_argument("--latent", choices=["sample", "mean"], default="sample",
                   help="sample：其推理口径（FPS 随机起点 + 后验采样，逐例固定种子）；mean：FPS 固定起点 + 后验均值（敏感性）")
    p.add_argument("--out-root", type=Path, default=ROOT / "outputs/baselines")
    p.add_argument("--model-type", default="kl_d256_m512_l4", choices=[f"kl_d256_m512_l{c}" for c in (1, 2, 4, 8, 16)],
                   help="§82.42.59 容量档：其仓库自带的 kl_d256_m512_l{1,2,4,8,16}（只差 latent_dim）；缺省 l4 = 原行为。"
                        "潜码形状 512 × latent_dim，n_scalars = 512 × latent_dim，码流 4 × n_scalars 字节")
    return p.parse_args()


A = parse()
TOK, TDIM = 512, int(A.model_type.rsplit("_l", 1)[1])          # 令牌数、令牌维数（缺省 512 × 4）
NSC = TOK * TDIM
# 其模块 import 时读 sys.argv 的 dotlist：只给模型构造与推理有关的项，路径指向本项目
sys.argv = [sys.argv[0], f"im_configs.model.model_type={A.model_type}", "im_configs.training.model_name=vessel_tok",
            "im_configs.training.is_baseline=false", "im_configs.wandb.wandb_mode=disabled",
            f"setup.ALL_CENTERLINES_PATH={DATA / 'centerlines'}"]
sys.path.insert(0, str(VT))
sys.path.insert(0, str(ROOT / "experiments/mixed"))
sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                                                  # noqa: E402
from scipy import ndimage as ndi                                                    # noqa: E402
from common import BANK, load_mask                                                  # noqa: E402
from build_bank import ANATOMY                                                      # noqa: E402
from tree_reconstruct import keep_components                                        # noqa: E402

STEMS = json.loads((DATA / "lists/stems.json").read_text())


def keep(m):
    return keep_components(m) if m.any() else m


def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else 2.0 * int((a & b).sum()) / s


def bbox(m, pad, shape):
    nz = np.argwhere(m)
    lo = np.maximum(nz.min(0) - pad, 0); hi = np.minimum(nz.max(0) + pad + 1, shape)
    return tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))


def dilate_skeleton(m, sp, r):
    """m 的 Lee 骨架按物理半径 r（mm）膨胀：体素中心到最近骨架体素中心的距离 ≤ r。"""
    from skimage.morphology import skeletonize
    out = np.zeros_like(m)
    if not m.any():
        return out, 0
    sl = bbox(m, 1, m.shape)
    sk = skeletonize(m[sl]).astype(bool)
    if not sk.any():
        return out, 0
    full = np.zeros_like(m); full[sl] = sk
    pad = np.ceil(r / sp).astype(int) + 2
    sl2 = bbox(full, pad, m.shape)
    dist = ndi.distance_transform_edt(~full[sl2], sampling=sp)
    out[sl2] = dist <= r
    return out, int(sk.sum())


def tube_from_graph(C, E, sp, shape, r):
    """输入中心线（线段图）按半径 r（mm）膨胀：体素中心到线段的距离 ≤ r（线段上 ≤ 0.05 mm 步长取点近似，误差 ≤ 0.025 mm）。"""
    from scipy.spatial import cKDTree
    P0, P1 = C[E[:, 0]], C[E[:, 1]]
    L = np.linalg.norm(P1 - P0, axis=1)
    n = np.maximum(np.ceil(L / 0.05).astype(int), 1)
    pts = np.concatenate([P0[i] + np.linspace(0, 1, n[i] + 1)[:, None] * (P1[i] - P0[i]) for i in range(len(E))])
    lo = np.maximum(np.floor((pts.min(0) - r) / sp).astype(int) - 1, 0)
    hi = np.minimum(np.ceil((pts.max(0) + r) / sp).astype(int) + 2, shape)
    out = np.zeros(shape, bool)
    seed = np.zeros(shape, bool)
    ij = np.clip(np.rint(pts / sp).astype(int), 0, np.asarray(shape) - 1)
    seed[ij[:, 0], ij[:, 1], ij[:, 2]] = True
    sl = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    cand = ndi.distance_transform_edt(~seed[sl], sampling=sp) <= r + float(np.linalg.norm(sp))   # 候选（宽松）
    idx = np.argwhere(cand) + lo
    tree = cKDTree(pts)
    d, _ = tree.query(idx * sp, k=1, workers=4)
    inside = idx[d <= r]
    out[inside[:, 0], inside[:, 1], inside[:, 2]] = True
    return out


def write_mask(arm_dir, uid, m):
    (arm_dir / "masks").mkdir(parents=True, exist_ok=True)
    tmp = arm_dir / "masks" / f".{uid}.tmp.npz"
    with open(tmp, "wb") as fh:
        np.savez(fh, bits=np.packbits(m.ravel()), shape=np.asarray(m.shape, np.int64))
    tmp.replace(arm_dir / "masks" / f"{uid}.npz")


def append(path, rec):
    with open(path, "a") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    import pyvista as pv
    uids = [l.strip() for l in open(A.uids_file) if l.strip()][A.shard::A.n_shards]
    out = lambda conv: A.out_root / f"vesseltok_{A.tier}_{conv}"
    ref_dir = A.out_root / ("vesseltok_ref_inputcl_pseudor_nokc" if A.paper else "vesseltok_ref_inputcl_pseudor")
    kc = (lambda m: m) if A.paper else keep                      # --paper：参照臂（伪半径管真值）不做连通分量保留
    if A.paper:
        assert not A.save_nokc and not A.radius_channel
        arms = [] if A.only_ref else ["pseudor", "pseudor_kc"] + (["pseudor_skel", "pseudor_skel_kc"] if A.save_skel else [])
    else:
        assert not A.save_skel
        arms = [] if A.only_ref else ["realr", "pseudor"] + (["realr_nokc"] if A.save_nokc else [])
    for c in arms:
        out(c).mkdir(parents=True, exist_ok=True)
    if A.ref_pseudor or A.only_ref:
        ref_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if arms and (out("pseudor") / "bytes.jsonl").is_file():
        done = {json.loads(l)["uid"] for l in open(out("pseudor") / "bytes.jsonl") if "error" not in json.loads(l)}
    if A.only_ref and (ref_dir / "bytes.jsonl").is_file():
        done = {json.loads(l)["uid"] for l in open(ref_dir / "bytes.jsonl") if "error" not in json.loads(l)}

    model = dev = None
    if not A.only_ref:
        import torch
        from environment_setup import load_config
        from implicit_fn_attempt.im_training import train_val as TV            # 导入即设 TF32（同其推理）
        from implicit_fn_attempt.im_dataset.sampling_utils import load_scaled_vtp
        cfg = load_config()
        from implicit_fn_attempt.im_models import vessel_tok as VTM
        import vt_fast
        print("运行时等价替换：", vt_fast.install(VTM), flush=True)                # 与训练同一套核（批量 FPS、SDPA）
        dev = torch.device("cuda")
        if A.radius_channel:
            import vt_model_r
            model = vt_model_r.build(cfg)
        else:
            model = TV.create_im_model(cfg)
        ck_dir = DATA / "runs" / A.arm / f"ckpt/occupancy/{A.model_type}_vessel_tok/mixbank/no_aug"
        ck = torch.load(ck_dir / A.ckpt, map_location="cpu", weights_only=False)
        res = model.load_state_dict(ck["model_state_dict"], strict=True)
        assert model.proj.in_features == TDIM and model.num_latents == TOK, (A.model_type, model.proj.in_features)
        assert not res.missing_keys and not res.unexpected_keys, res          # §40.9.1：宽容加载 = 静默降级
        model.to(dev).eval()
        meta = dict(ckpt=str(ck_dir / A.ckpt), epoch=int(ck.get("epoch", -1)), best_cl_dice=float(ck.get("best_cl_dice", -1)))
        print(f"载入 {meta}", flush=True)

    for n, uid in enumerate(uids, 1):
        if uid in done:
            continue
        t0 = time.monotonic()
        base = dict(uid=uid, ds=uid.split("__")[0], anatomy=ANATOMY[uid.split("__")[0]])
        try:
            d = np.load(BANK / f"{uid}.npz"); sp = d["spacing"].astype(np.float64); L = load_mask(d)
            shape = L.shape
            vtp = DATA / "centerlines" / f"{STEMS[uid]}.vtp"
            raw = pv.read(str(vtp)); P = np.asarray(raw.points, np.float64)
            b = np.asarray(raw.bounds, np.float64)
            ctr = np.array([(b[1] + b[0]) / 2, (b[3] + b[2]) / 2, (b[5] + b[4]) / 2])
            scale = float(max(b[1] - b[0], b[3] - b[2], b[5] - b[4]) / 2.0)
            r_pseudo = PSEUDO_R * scale
            vox = np.argwhere(L).astype(np.float64) * sp
            out_cube = float((np.abs((vox - ctr) / scale) > 1.0).any(1).mean())
            info = dict(n_points_in=int(len(P)), n_anchor=int(len(d["R"])), scale_mm=round(scale, 4),
                        r_pseudo_mm=round(r_pseudo, 4), frac_ref_outside_cube=round(out_cube, 5),
                        n_ref=int(L.sum()), shape=list(shape))
            if A.ref_pseudor or A.only_ref:
                lines = np.asarray(raw.lines).reshape(-1, 3)[:, 1:]
                tube = kc(tube_from_graph(P, lines, sp, shape, r_pseudo))
                write_mask(ref_dir, uid, tube)
                append(ref_dir / "bytes.jsonl", dict(base, n_scalars=None, bytes=None, ok=True, dice=round(dice(tube, L), 6),
                                                     note="参照：输入中心线按伪半径膨胀，不经 VesselTok" + ("；不做 KC" if A.paper else ""), **info))
            if A.only_ref:
                print(f"[{n}/{len(uids)}] {uid} ref {time.monotonic()-t0:.1f}s", flush=True)
                continue
            import torch
            mesh = load_scaled_vtp(str(vtp))
            pc = torch.as_tensor(np.asarray(mesh.points), dtype=torch.float32)
            if A.radius_channel:
                pc = torch.cat([pc, torch.as_tensor(np.asarray(raw.point_data["radius"], np.float64) / scale,
                                                    dtype=torch.float32)[:, None]], 1)
            pc = pc[None].to(dev)
            mask0 = torch.zeros(pc.shape[:2], dtype=torch.bool, device=dev)
            import zlib
            seed = 42 + zlib.crc32(uid.encode()) % 1_000_000
            torch.manual_seed(seed)
            with torch.inference_mode():
                if A.latent == "sample":                                       # 其推理口径
                    enc = model.encode(pc, mask=mask0, deterministic_fps=False)
                    z = enc["x"].float().cpu().numpy()                          # (1, 512, 4)
                else:
                    enc = model.encode(pc, mask=mask0, deterministic_fps=True)
                    z = enc["mean"].float().cpu().numpy()
            assert z.shape == (1, TOK, TDIM), z.shape
            sdir = out("pseudor" if A.paper else "realr") / "streams"; sdir.mkdir(exist_ok=True)
            blob = z.astype("<f4").tobytes(); (sdir / f"{uid}.bin").write_bytes(blob)
            back = np.frombuffer((sdir / f"{uid}.bin").read_bytes(), dtype="<f4").reshape(1, TOK, TDIM)
            ok_stream = len(blob) == 4 * NSC and np.array_equal(back, z)
            t1 = time.monotonic()
            # 解码：从码流文件读回的潜码，在库裁剪网格全部体素中心上求 logit
            zt = torch.as_tensor(back.copy(), device=dev)
            ny, nz = shape[1], shape[2]; N = int(np.prod(shape))
            logit = np.empty(N, np.float32)
            with torch.inference_mode():
                for s in range(0, N, A.chunk):
                    e = min(N, s + A.chunk)
                    f = torch.arange(s, e, device=dev, dtype=torch.int64)
                    ijk = torch.stack([f // (ny * nz), (f // nz) % ny, f % nz], 1).double()
                    q = ((ijk * torch.as_tensor(sp, device=dev) - torch.as_tensor(ctr, device=dev)) / scale).float()
                    logit[s:e] = model.decode(zt, q[None], None)["field_out"].squeeze(-1)[0].float().cpu().numpy()
            t2 = time.monotonic()
            occ = (logit > 0).reshape(shape)
            if A.paper:   # 模型输出即伪半径管。主行 = 原样占据、不做 KC（§82.42.44 撤回条）；做 KC 的另存 _kc 臂作附表
                occ_kc = keep(occ)
                t3 = time.monotonic()
                common = dict(base, n_tokens=TOK, token_dim=TDIM, n_scalars=NSC, bytes=4 * NSC, n_norm_scalars=4,
                              bytes_with_norm=4 * NSC + 16, ok=bool(ok_stream), latent=A.latent, seed=seed,
                              stream=f"streams/{uid}.bin", **info, logit_pos_frac=round(float((logit > 0).mean()), 6),
                              logit_nan=int(np.isnan(logit).sum()), enc_sec=round(t1 - t0, 2), dec_sec=round(t2 - t1, 2))
                write_mask(out("pseudor_kc"), uid, occ_kc)
                append(out("pseudor_kc") / "bytes.jsonl", dict(common, conv="pseudor_kc", kc=True, n_pred=int(occ_kc.sum()),
                                                               dice=round(dice(occ_kc, L), 6),
                                                               note="模型解码占据 → keep_components（附表口径）"))
                msg = f"[{n}/{len(uids)}] {uid} Dice(对真实掩膜) pseudor {dice(occ, L):.3f}（KC 后 {dice(occ_kc, L):.3f}）"
                if A.save_skel:                                                # 副口径：原 pseudor 做法（骨架按伪半径再膨胀）
                    sk_pre, _ = dilate_skeleton(occ_kc, sp, r_pseudo)
                    sk_kc = keep(sk_pre)                                       # 与现有 pseudor 臂同一流程：KC → 骨架膨胀 → KC
                    write_mask(out("pseudor_skel_kc"), uid, sk_kc)
                    append(out("pseudor_skel_kc") / "bytes.jsonl", dict(common, conv="pseudor_skel_kc", kc=True,
                                                                        n_pred=int(sk_kc.sum()), dice=round(dice(sk_kc, L), 6),
                                                                        note="KC → Lee 骨架按伪半径再膨胀 → KC（同现有 pseudor 臂流程）"))
                    sk_raw, n_skel = dilate_skeleton(occ, sp, r_pseudo)
                    write_mask(out("pseudor_skel"), uid, sk_raw)
                    append(out("pseudor_skel") / "bytes.jsonl", dict(common, conv="pseudor_skel", kc=False, n_pred=int(sk_raw.sum()),
                                                                     n_skel=n_skel, dice=round(dice(sk_raw, L), 6),
                                                                     note="原样占据的 Lee 骨架按伪半径再膨胀，全程不做 KC（副口径）"))
                    msg += f" skel {dice(sk_raw, L):.3f}"
                write_mask(out("pseudor"), uid, occ)                           # 主行最后写（续跑以它的 bytes.jsonl 为准）
                append(out("pseudor") / "bytes.jsonl", dict(common, conv="pseudor", kc=False, n_pred=int(occ.sum()),
                                                            dice=round(dice(occ, L), 6), dice_kc=round(dice(occ_kc, L), 6),
                                                            note="模型（伪半径管监督）解码占据，原样，不做 KC（主行）"))
                print(msg + f" r伪 {r_pseudo:.2f}mm 编 {t1-t0:.1f}s 解 {t2-t1:.1f}s 后 {time.monotonic()-t3:.1f}s", flush=True)
                continue
            rr = keep(occ)
            ps_raw, n_skel = dilate_skeleton(rr, sp, r_pseudo)
            ps = keep(ps_raw)
            t3 = time.monotonic()
            common = dict(base, n_tokens=TOK, token_dim=TDIM, n_scalars=NSC, bytes=4 * NSC, n_norm_scalars=4, bytes_with_norm=4 * NSC + 16,
                          ok=bool(ok_stream), latent=A.latent, seed=seed,
                          encoding=("摊销编码器一次前向：其推理口径（FPS 随机起点 + 后验采样，逐例固定种子），fp32 原样存储"
                                    if A.latent == "sample" else "摊销编码器一次前向：FPS 固定起点 + 后验均值（敏感性），fp32 原样存储"),
                          stream=f"streams/{uid}.bin", **info, logit_pos_frac=round(float((logit > 0).mean()), 6),
                          logit_nan=int(np.isnan(logit).sum()), enc_sec=round(t1 - t0, 2), dec_sec=round(t2 - t1, 2),
                          post_sec=round(t3 - t2, 2))
            write_mask(out("realr"), uid, rr)
            append(out("realr") / "bytes.jsonl", dict(common, conv="realr", n_pred=int(rr.sum()),
                                                      dice=round(dice(rr, L), 6), dice_prekeep=round(dice(occ, L), 6)))
            if A.save_nokc:
                write_mask(out("realr_nokc"), uid, occ)
                append(out("realr_nokc") / "bytes.jsonl", dict(common, conv="realr_nokc", n_pred=int(occ.sum()),
                                                               dice=round(dice(occ, L), 6)))
            write_mask(out("pseudor"), uid, ps)
            append(out("pseudor") / "bytes.jsonl", dict(common, conv="pseudor", n_pred=int(ps.sum()), n_skel=n_skel,
                                                        dice=round(dice(ps, L), 6), dice_prekeep=round(dice(ps_raw, L), 6)))
            print(f"[{n}/{len(uids)}] {uid} Dice realr {dice(rr, L):.3f}（KC 前 {dice(occ, L):.3f}） pseudor {dice(ps, L):.3f} "
                  f"r伪 {r_pseudo:.2f}mm 编 {t1-t0:.1f}s 解 {t2-t1:.1f}s 后 {t3-t2:.1f}s", flush=True)
        except Exception as exc:                                                # noqa: BLE001
            for c in (arms or ["ref"]):
                tgt = ref_dir if c == "ref" else out(c)
                append(tgt / "bytes.jsonl", dict(base, ok=False, error=repr(exc)[:300], tb=traceback.format_exc()[-1500:]))
            print(f"[{n}/{len(uids)}] {uid} FAILED {exc!r}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
