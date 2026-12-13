#!/usr/bin/env python3
"""§82.42.85 / §82.42.88 TrIND 全量采样 + 供体约定出掩膜（A100，conda trind；只读 Train）。

约定（EXPERIMENT_LOG §82.42.88，四家外部基线统一；协调者 10-26 转达）：
  - 每解剖样本数 = sel_ref 的该解剖例数（outputs/repr/g1/split.json），样本名 tau_<解剖>_t1_<i:04d>，种子 s = 100。
  - DDIM 起点噪声 x_T ~ N(0, I)（165,761 维），按 sha1(trind-xT, 解剖, s, i) 定种子（CPU torch.Generator），x_T 与生成权重 x_0 都落盘；
    之后照官方 ddim_sample_loop（η 0、clip_denoised False、全部 1000 步）去噪。
  - 供体：该解剖 Stage 2 实际训练的清单（stage2/<解剖>/uids.txt，= 3,561 例清单的该解剖部分，去掉 exclude.txt）里按
    sha1(trind-donor, 解剖, s, i) 定种子抽 1 例，供体编号落盘。
  - 坐标：TrIND Stage 1 对供体的同一归一化（trind_fit.py：供体掩膜补 1 圈 0 → 0.5 等值面网格（mm，体素中心 i 在 i·间距处）→
    官方 normalise：减包围盒中心 c、乘 2 / 最长边；c、scale 即供体 weights/<uid>.pth 里存的 center / scale）反推：
    供体体素坐标系里体素中心 x = i·间距（mm）→ p = (x − c)·scale → 生成的 INR（官方 generate_mlp_from_weights）→ sigmoid > 0.5
    （官方提面阈值；≡ logit > 0）为前景。查询区域 = 官方提面的 [-1, 1]³ 映回 mm（c ± 1/scale），区域外记为外（同重建 decode）。
    不先在 [-1, 1]³ 粗网格出掩膜再缩放；不做连通分量处理。
  - 存盘网格 = 前景包围盒外扩 8 体素（同本方法 / OccNet；外扩部分超出查询区域时补 0，不截断），grid_lo = 网格原点在供体体素坐标系的下标。
    前景为空或权重非有限 → mask_vox 0（按缺失 / 无效计，不补采，§82.42.88 第 5 条）。
  - 记录字段同 OccNet（§82.42.86 执行记录 2）：TrIND 没有锚点 / 管腔几何，n_anchor 记 1、tube_ext_mm 记为掩膜包围盒（mm），
    finite = 生成权重全部有限；即 V1 = 权重有限，V3 只按掩膜包围盒 ≤ 1.5 × Train 最大值判（对 V1 / V3 字段语义的适配）。
输出 <out>/samples_s<shard>.jsonl、<out>/u_sample/masks/<sid>.npz（bits / shape / spacing / donor / grid_lo）、<out>/x0/<sid>.npy、<out>/xT/<sid>.npy。
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trind_stage2 as S2                                                    # noqa: E402（官方模块经它导入）
import torch                                                                 # noqa: E402

MARGIN = 8; CHUNK = 1 << 20


def seed_of(*parts):
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def save_mask(path, P, **extra):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape), **extra); tmp.replace(path)


@torch.no_grad()
def query(mlp, center, scale, sp):
    half = 1.0 / scale
    ilo = np.floor((center - half) / sp).astype(np.int64); ihi = np.ceil((center + half) / sp).astype(np.int64)
    shp = tuple(int(x) for x in (ihi - ilo + 1)); N = int(np.prod(shp))
    occ = torch.empty(N, dtype=torch.bool, device="cuda")
    spt = torch.tensor(sp, dtype=torch.float64, device="cuda"); ct = torch.tensor(center, dtype=torch.float64, device="cuda")
    lo_t = torch.tensor(ilo, dtype=torch.int64, device="cuda"); H, W = shp[1], shp[2]
    for s0 in range(0, N, CHUNK):
        idx = torch.arange(s0, min(s0 + CHUNK, N), device="cuda", dtype=torch.int64)
        z = torch.div(idx, H * W, rounding_mode="floor"); r = idx - z * (H * W); y = torch.div(r, W, rounding_mode="floor"); x = r - y * W
        p = (((torch.stack([z, y, x], 1) + lo_t).double() * spt - ct) * scale).float()
        occ[s0:s0 + len(idx)] = (mlp(p)[:, 0] > 0) & (p.abs() <= 1.0).all(1)
    return occ.view(*shp).cpu().numpy(), ilo, shp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anat", required=True); ap.add_argument("--run", required=True, type=Path); ap.add_argument("--ckpt", default="final.ckpt")
    ap.add_argument("--out", required=True, type=Path); ap.add_argument("--s", type=int, default=100); ap.add_argument("--n", type=int, default=0, help="0 = sel_ref 例数")
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--bank", type=Path, default=Path(os.environ.get("ARBOR_BANK", "data/mixed_bank_v1")))
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--test", action="store_true", help="只用于链路核对：不要求训满 6000 epoch")
    ap.add_argument("--stage", default="tau", choices=["tau", "val", "test"] if os.environ.get("HIBRANCH_FROZEN_GENERATION") == "trind" else ["tau", "val"], help="样本名前缀（10-28 §82.42.127 加：val = Val 一次，须同时给 --n = Val 该解剖例数；缺省 tau 行为不变）")
    ap.add_argument("--stage1", type=Path, help="Override the stage-one directory after moving a run")
    a = ap.parse_args()
    an = a.anat; run = a.run
    assert a.stage == "tau" or a.n > 0, "--stage val 须显式给 --n（Val 该解剖例数）"
    n = a.n or len(json.loads((S2.ROOT / "outputs/repr/g1/split.json").read_text())["sel_ref"][an])
    done_f = run / "done.json" if (run / "done.json").exists() else run / "done_resume.json"
    done = json.loads(done_f.read_text()); assert a.test or int(done["epoch"]) == 6000, done          # 只用训完的最终模型
    diffuser, meta, args, gstep, ep = S2.load_diffuser(run, run / a.ckpt)
    assert meta["anat"] == an
    st1 = a.stage1 or Path(meta["stage1"]); donors = [l.strip() for l in (run / "uids.txt").read_text().splitlines() if l.strip()]   # 10-27 修：uid 可含空格，不能按空白切
    for sub in ("u_sample/masks", "x0", "xT"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    logf = a.out / f"samples_s{a.shard:02d}.jsonl"
    have = {json.loads(l)["sid"] for l in open(logf)} if logf.exists() else set()
    todo = [i for i in range(n) if f"{a.stage}_{an}_t1_{i:04d}" not in have]
    D = diffuser.image_size[1]; mk = S2.mlp_kwargs_of(args)
    print(f"{an}：{n} 个样本，待做 {len(todo)}；ckpt {run / a.ckpt}（epoch {ep}、step {gstep}）；供体池 {len(donors)} 例", flush=True)
    for b0 in range(0, len(todo), a.batch):
        ids = todo[b0:b0 + a.batch]; t0 = time.monotonic()
        xT = torch.stack([torch.randn(D, generator=torch.Generator().manual_seed(seed_of("trind-xT", an, a.s, i))) for i in ids])
        X = diffuser.diff.ddim_sample_loop(diffuser.model, (len(ids), D), noise=xT.cuda()).float().cpu() / args.normalization_factor
        t_s = (time.monotonic() - t0) / len(ids)
        for k, i in enumerate(ids):
            t1 = time.monotonic(); sid = f"{a.stage}_{an}_t1_{i:04d}"
            donor = donors[int(np.random.default_rng(seed_of("trind-donor", an, a.s, i)).integers(len(donors)))]
            w = torch.load(st1 / "weights" / f"{donor}.pth", map_location="cpu"); center = np.asarray(w["center"], np.float64); scale = float(w["scale"])
            sp = np.load(a.bank / f"{donor}.npz")["spacing"].astype(np.float64)
            np.save(a.out / "x0" / f"{sid}.npy", X[k].numpy()); np.save(a.out / "xT" / f"{sid}.npy", xT[k].numpy())
            fin = bool(torch.isfinite(X[k]).all())
            rec = dict(sid=sid, an=an, uid=None, donor=donor, s=a.s, i=i, stage=a.stage, seed_xT=seed_of("trind-xT", an, a.s, i), generator="trind_official",
                       ckpt=str(run / a.ckpt), ckpt_epoch=ep, ckpt_step=gstep, threshold="sigmoid>0.5", spacing=sp.tolist(),
                       donor_center_mm=center.round(4).tolist(), donor_scale=scale, donor_length_mm=round(2.0 / scale, 3), finite=fin, n_anchor=1,
                       w_absmax=float(X[k].abs().max()) if fin else None, t_sample_per=round(t_s, 3))
            nz = np.zeros((0, 3), np.int64)
            if fin:
                mlp = S2.generate_mlp_from_weights(X[k], mk).cuda().eval()
                P, ilo, shp = query(mlp, center, scale, sp); nz = np.argwhere(P); rec["query_shape"] = list(shp)
            if len(nz):
                m0 = nz.min(0); m1 = nz.max(0) + 1
                Q = np.zeros(tuple(int(x) for x in (m1 - m0 + 2 * MARGIN)), bool)
                Q[MARGIN:MARGIN + int(m1[0] - m0[0]), MARGIN:MARGIN + int(m1[1] - m0[1]), MARGIN:MARGIN + int(m1[2] - m0[2])] = \
                    P[m0[0]:m1[0], m0[1]:m1[1], m0[2]:m1[2]]
                ext = ((m1 - m0) * sp).tolist(); grid_lo = (ilo + m0 - MARGIN).tolist()
                save_mask(a.out / "u_sample" / "masks" / f"{sid}.npz", Q, spacing=sp, donor=donor, grid_lo=np.asarray(grid_lo, np.int64))
                rec.update(grid_lo=grid_lo, grid_shape=list(Q.shape), mask_vox={"u_sample": int(P.sum())}, mask_ext_mm=ext,
                           mask_ext_mm_by={"u_sample": ext}, tube_ext_mm=ext)
            else:
                rec.update(grid_lo=None, grid_shape=None, mask_vox={"u_sample": 0}, mask_ext_mm=[0.0, 0.0, 0.0],
                           mask_ext_mm_by={"u_sample": [0.0, 0.0, 0.0]}, tube_ext_mm=[0.0, 0.0, 0.0], empty=True)
            rec["t_decode"] = round(time.monotonic() - t1, 2)
            with open(logf, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(sid, donor, rec["mask_vox"]["u_sample"], rec["t_decode"], flush=True)
    print("GEN_DONE", an, flush=True)


if __name__ == "__main__":
    main()
