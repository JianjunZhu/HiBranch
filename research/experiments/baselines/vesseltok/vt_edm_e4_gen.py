#!/usr/bin/env python3
"""E4 外部基线「VesselTok EDM + 拒绝采样」的额外候选 m ≥ 1（EXPERIMENT_LOG E4-VT 预登记节）。由 vt_edm_gen.py 逐行复制，只改 3 处：
  (1) 加 --m（≥ 1）；(2) 潜码种子 sha1(vt-edm-x, 解剖, s, i, m)、供体 sha1(vt-donor, 解剖, s, i, m)（m = 0 即原 vt_edm_gen 的样本，不重出）；
  (3) 记录加 m 字段。其余（官方模型 / 采样器 / 解码 / 阈值 / 供体约定 / 出掩膜）逐字相同，不加任何有助精度的改动。
原说明：
VesselTok EDM（论文步数版 paper5166）按 §82.42.88 统一约定出样：官方条件采样 → 冻结自编码器在供体网格体素中心解码占据 → 掩膜。
（EXPERIMENT_LOG「VesselTok EDM 收尾：读前记录与自动驱动」节。不改 third_party/vessel_tok 任何文件。）

模型与采样全部走官方函数（经 vt_edm.py 的同一套运行时适配：7 类类别表、冻结 main_paper 自编码器 sha256 核对、vt_fast 等价替换）：
  - 载入：其 load_diffusion_model_and_optimizer（strict）；官方 Stage 2a 无 EMA，检查点只有 model_state_dict，原样用。
  - 采样：其 EDMPrecond.sample(cond_dict={"category": 类别号}, batch_seeds=…, node_sampler=None, cond_on="category")
    = 官方 edm_sampler（Heun 18 步、σ ∈ [0.002, 80]、ρ 7、S_churn 0），类别条件即其类别嵌入，无 classifier-free 引导（官方无）。
    每个样本一个 torch.Generator（官方 StackedRandomGenerator），**种子值**按本项目外部基线约定 sha1(vt-edm-x, 解剖, s, i)
    （官方 inference 用 0..N−1；只换种子值，使 Train s = 100 / Val s = 200 两条独立流，不影响分布）。
    批大小只影响速度（每样本独立生成器；批内前向逐样本独立）。
  - 解码：其 ae.decode(潜码, 坐标, mask=None)["field_out"]，logit > 0 为内（同官方 run_chunked_inference / save_marching_cubes_mesh
    的阈值与 latent_mask = None），不经 256³ 网格，直接在供体体素中心查询（同 vt_recon.py --paper 重建口径的解码方式，
    即 VesselTok 早期重建档位 vesseltok_<档>_pseudor 主行：占据原样、不做连通分量保留）。
  - 供体（§82.42.88 第 1 条）：该解剖 G1 训练名单（split.json "train"，3,561 例的该解剖部分）里按 sha1(vt-donor, 解剖, s, i) 抽 1 例。
    供体归一化 = 其官方 load_scaled_vtp 的口径（中心 = 供体中心线 .vtp 包围盒中心，尺度 = 最大半边长，mm），供体体素间距取混合库。
    查询区域 = 官方解码立方体 [-1, 1]³ 映回 mm：中心 ± 尺度；体素 i 的中心在 i·spacing mm（库裁剪网格约定，同 vt_recon）。
  - 存盘网格 = 前景包围盒外扩 8 体素（同 OccNet / TrIND / 本方法），grid_lo 为供体体素坐标系下标；前景空 → mask_vox 0，按无效计、不补采。
记录字段同 onu_gen.py（供 gen_eval.validity_pre / Ctx.add）：n_anchor 记 1、tube_ext_mm = 掩膜包围盒、finite = 潜码有限。
输出 <out>/samples_s<shard>.jsonl、<out>/u_sample/masks/<sid>.npz、<out>/z/<sid>.npy（512 × 4 潜码）。

用法（vesseltok 环境；VT_DATA=data/vesseltok_mix ARBOR_BANK=data/mixed_bank_v1）：
  python vt_edm_gen.py --gpu 0 --arm paper5166 --ckpt diff_model_epoch_5166.pth --stage tau --s 100 --out DIR --counts '{"airway":179,...}' --shard 0
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", required=True); ap.add_argument("--arm", required=True); ap.add_argument("--ckpt", required=True)
ap.add_argument("--stage", default="tau", choices=["tau", "val"]); ap.add_argument("--s", type=int, default=100)
ap.add_argument("--out", type=Path, required=True); ap.add_argument("--counts", required=True, help="JSON {解剖: 样本数}")
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--batch", type=int, default=64, help="EDM 采样批（只影响速度）")
ap.add_argument("--chunk", type=int, default=1 << 18, help="每次解码的查询点数（只影响速度与显存）")
ap.add_argument("--mem-frac", type=float, default=0.0, help=">0 时 torch.cuda.set_per_process_memory_fraction（小批量限显存用）")
ap.add_argument("--expect-epoch", type=int, default=-1, help="≥0 时核对检查点 epoch")
ap.add_argument("--m", type=int, required=True, help="候选序号（≥ 1；m = 0 为原 vt_edm_gen 样本）")
G = ap.parse_args()
assert G.m >= 1, G.m
G.out = G.out.resolve()                                                 # vt_edm 模块级会 chdir 到 third_party/vessel_tok，须先转绝对路径

HERE = Path(__file__).resolve().parent
BANK = Path(os.environ.get("ARBOR_BANK", HERE.parents[2] / "data/mixed_bank_v1")).resolve()
sys.argv = [str(HERE / "vt_edm.py"), "sample", "--gpu", str(G.gpu), "--arm", G.arm, "--ckpt", G.ckpt]
sys.path.insert(0, str(HERE))
import vt_edm as VE                                                     # noqa: E402  模块级：设 CUDA_VISIBLE_DEVICES、7 类、载配置
import numpy as np                                                      # noqa: E402
import torch                                                            # noqa: E402
import pyvista as pv                                                    # noqa: E402

RDT = VE.RDT; AN_ORDER = VE.AN_ORDER; MARGIN = 8


def seed_of(*parts):
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def save_mask(path, P, **extra):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape), **extra); tmp.replace(path)


def donor_norm(uid):
    raw = pv.read(str(VE.DATA / "centerlines" / f"{VE.STEMS[uid]}.vtp")); b = np.asarray(raw.bounds, np.float64)
    ctr = np.array([(b[1] + b[0]) / 2, (b[3] + b[2]) / 2, (b[5] + b[4]) / 2])
    return ctr, float(max(b[1] - b[0], b[3] - b[2], b[5] - b[4]) / 2.0)


@torch.inference_mode()
def main():
    counts = json.loads(G.counts)
    VE.check_gpu(); VE.install()
    if G.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(G.mem_frac, 0)
    RDT.set_reproducible_seed(42)
    dev = torch.device("cuda"); cfg = VE.cfg
    ae, im_ckpt_dir, _ = VE.setup_ae_checked(cfg, dev)
    model, _ = RDT.create_diff_model_and_optim(cfg=cfg, device=dev, create_optim=False)
    ep = RDT.load_diffusion_model_and_optimizer(cfg=cfg, model=model, optimizer=None, loss_scaler=None, resume_ckpt_name=G.ckpt,
                                                im_ckpt_dir=im_ckpt_dir) - 1
    ck_path = Path(RDT.get_diffusion_checkpoint_dir(cfg=cfg, im_ckpt_dir=im_ckpt_dir)) / G.ckpt
    if G.expect_epoch >= 0:
        assert ep == G.expect_epoch, (ep, G.expect_epoch)
    model.to(dev).eval(); ae.eval()
    print(f"[载入] {ck_path} epoch {ep}；类别 {dict(VE.ES.category_id_to_name)}", flush=True)
    split = json.loads(VE.SPLIT.read_text())
    (G.out / "u_sample" / "masks").mkdir(parents=True, exist_ok=True); (G.out / "z").mkdir(exist_ok=True)
    logf = G.out / f"samples_s{G.shard:02d}.jsonl"
    done = {json.loads(l)["sid"] for l in open(logf)} if logf.exists() else set()
    for an, n in counts.items():
        cid = AN_ORDER.index(an); train = split["train"][an]
        todo = [i for i in range(n) if f"{G.stage}_{an}_t1_{i:04d}" not in done]
        print(f"{an}（类别 {cid}）：{n} 个，待做 {len(todo)}；供体池 {len(train)}", flush=True)
        for b0 in range(0, len(todo), G.batch):
            ids = todo[b0:b0 + G.batch]; t0 = time.monotonic()
            seeds = torch.tensor([seed_of("vt-edm-x", an, G.s, i, G.m) for i in ids], dtype=torch.int64, device=dev)
            Z, lmask = model.sample(cond_dict={"category": torch.full((len(ids),), cid, dtype=torch.long, device=dev)},
                                    node_sampler=None, batch_seeds=seeds, cond_on="category")
            assert lmask is None
            t_s = (time.monotonic() - t0) / len(ids)
            for k, i in enumerate(ids):
                t1 = time.monotonic(); sid = f"{G.stage}_{an}_t1_{i:04d}"
                donor = train[int(np.random.default_rng(seed_of("vt-donor", an, G.s, i, G.m)).integers(len(train)))]
                ctr, scale = donor_norm(donor)
                sp = np.load(BANK / f"{donor}.npz")["spacing"].astype(np.float64)
                z = Z[k:k + 1].float(); fin = bool(torch.isfinite(z).all())
                np.save(G.out / "z" / f"{sid}.npy", z[0].cpu().numpy().astype(np.float32))
                rec = dict(sid=sid, an=an, uid=None, donor=donor, s=G.s, i=i, m=G.m, stage=G.stage, seed_x=seed_of("vt-edm-x", an, G.s, i, G.m),
                           generator="vesseltok_edm_official", ckpt=str(ck_path), ckpt_epoch=ep, threshold="logit>0", spacing=sp.tolist(),
                           donor_center_mm=ctr.round(4).tolist(), donor_scale_mm=round(scale, 4), finite=fin, n_anchor=1,
                           z_absmax=float(z.abs().max()) if fin else None, t_sample_per=round(t_s, 3))
                nzv = np.zeros((0, 3), np.int64)
                if fin:
                    ilo = np.floor((ctr - scale) / sp).astype(np.int64); ihi = np.ceil((ctr + scale) / sp).astype(np.int64)
                    shp = tuple(int(x) for x in (ihi - ilo + 1)); N = int(np.prod(shp)); occ = torch.zeros(N, dtype=torch.bool, device=dev)
                    ilo_t = torch.as_tensor(ilo, dtype=torch.float64, device=dev); sp_t = torch.as_tensor(sp, dtype=torch.float64, device=dev)
                    c_t = torch.as_tensor(ctr, dtype=torch.float64, device=dev); s1, s2 = shp[1] * shp[2], shp[2]
                    for lo in range(0, N, G.chunk):
                        hi = min(lo + G.chunk, N); idx = torch.arange(lo, hi, dtype=torch.int64, device=dev)
                        ijk = torch.stack([idx // s1, (idx % s1) // s2, idx % s2], 1).to(torch.float64)
                        q = (((ijk + ilo_t[None]) * sp_t[None] - c_t[None]) / scale).float()[None]
                        occ[lo:hi] = ae.decode(z, q, None)["field_out"].squeeze(-1)[0] > 0
                    P = occ.view(shp).cpu().numpy(); nzv = np.argwhere(P); rec["query_shape"] = list(shp)
                if len(nzv):
                    a0 = np.maximum(nzv.min(0) - MARGIN, 0); a1 = nzv.max(0) + 1 + MARGIN
                    Q = np.zeros(tuple(int(x) for x in (a1 - a0)), bool)
                    b1 = np.minimum(a1, P.shape)
                    Q[tuple(slice(0, int(b1[d] - a0[d])) for d in range(3))] = P[tuple(slice(int(a0[d]), int(b1[d])) for d in range(3))]
                    ext = ((nzv.max(0) - nzv.min(0) + 1) * sp).tolist(); grid_lo = (ilo + a0).tolist()
                    save_mask(G.out / "u_sample" / "masks" / f"{sid}.npz", Q, spacing=sp, donor=donor, grid_lo=np.asarray(grid_lo, np.int64))
                    rec.update(grid_lo=grid_lo, grid_shape=list(Q.shape), mask_vox={"u_sample": int(P.sum())}, mask_ext_mm=ext,
                               mask_ext_mm_by={"u_sample": ext}, tube_ext_mm=ext)
                else:
                    rec.update(grid_lo=None, grid_shape=None, mask_vox={"u_sample": 0}, mask_ext_mm=[0.0, 0.0, 0.0],
                               mask_ext_mm_by={"u_sample": [0.0, 0.0, 0.0]}, tube_ext_mm=[0.0, 0.0, 0.0], empty=True)
                rec["t_decode"] = round(time.monotonic() - t1, 2); rec["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                with open(logf, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(sid, donor, rec["mask_vox"]["u_sample"], rec.get("query_shape"), rec["t_decode"], rec["peak_gib"], flush=True)
    print("GEN_DONE", flush=True)


if __name__ == "__main__":
    main()
