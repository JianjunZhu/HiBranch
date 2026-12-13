#!/usr/bin/env python3
"""§82.42.86 / §82.42.88 OccNet 无条件生成：全量采样 + 供体约定出掩膜（使用官方环境）。

约定（EXPERIMENT_LOG §82.42.88，用户 2026-10-26 同意）：
  - 每解剖样本数 = sel_ref 的该解剖例数（--counts），样本名 tau_<解剖>_t1_<i:04d>（与本方法 Train 读数同口径），种子 s = 100。
  - z ~ N(0, I)（= 官方 p0_z），按 (解剖, s, i) 定种子（sha1），z 随样本落盘。
  - 供体：该解剖 G1 训练集名单（3,561 例清单的该解剖部分，data/<解剖>/train.lst）里按 (解剖, s, i) 定种子抽 1 例，供体编号落盘。
  - 放回体素：供体的官方归一化参数 loc / scale（points.npz；包围盒中心、最长边 mm）与供体体素间距（混合库）。查询区域 =
    官方生成用的立方体（边长 1 + padding 0.1，同 Generator3D）映回 mm：loc ± 0.55·scale，在供体体素坐标系里按供体间距取体素中心；
    体素中心 (mm) → (x − loc) / scale → 官方 model.decode(p, z, c=空) 的占据概率 ≥ cfg.test.threshold（0.2，官方生成阈值）为前景
    （同 B8 官方臂 on_decode.py 的口径；不走 MISE 128³ 网格；不做任何连通域处理）。
  - 存盘网格 = 前景包围盒外扩 8 体素（同本方法「样本自身支撑包围盒外扩 8 体素」），grid_lo = 该网格原点在供体体素坐标系里的下标。
    不裁到供体原网格（供体 crop 的短轴可能比样本窄，裁掉会截断样本）。前景为空 → 记 mask_vox 0（按缺失 / 无效计，不补采）。
输出 <out>/samples_s<shard>.jsonl（逐样本记录，字段供 gen_eval.validity_pre / Ctx.add 使用）、<out>/u_sample/masks/<sid>.npz、<out>/z/<sid>.npy。
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

UPSTREAM = Path(os.environ.get("HIBRANCH_OFFICIAL_ROOT", Path(__file__).resolve().parents[3] / "third_party")).resolve() / "occupancy_networks"
sys.path.insert(0, str(UPSTREAM))

MARGIN = 8; PAD = 0.1


def seed_of(*parts):
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def save_mask(path, P, **extra):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape), **extra); tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cfg-dir", default=str(UPSTREAM / "configs/arbor_uncond")); ap.add_argument("--model-file", default="model.pt")
    ap.add_argument("--counts", required=True, help='JSON {解剖: 样本数}'); ap.add_argument("--s", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--bank", type=Path, default=Path(os.environ.get("ARBOR_BANK", Path(__file__).resolve().parents[3] / "work/mixed_bank_v1")))
    ap.add_argument("--chunk", type=int, default=1_000_000, help="每次送进解码器的点数（只影响速度，不影响结果）"); ap.add_argument("--cfg-prefix", default="")
    ap.add_argument("--shard", type=int, default=0, help="记录文件 samples_s<shard>.jsonl（各解剖分进程并行时各写各的）")
    ap.add_argument("--expect-it", default="", help='JSON {解剖: 终点迭代数}；给了就核对 model.pt 的 it = 迭代数 − 1')
    ap.add_argument("--stage", default="tau", choices=["tau", "val", "test"] if os.environ.get("HIBRANCH_FROZEN_GENERATION") == "occnet" else ["tau", "val"], help="样本名前缀（10-28 §82.42.127 加：val = Val 一次，样本名 val_<解剖>_t1_<i>；缺省 tau 行为不变）"); a = ap.parse_args()
    from im2mesh import config
    from im2mesh.checkpoints import CheckpointIO
    counts = json.loads(a.counts); expect = json.loads(a.expect_it) if a.expect_it else {}
    (a.out / "u_sample" / "masks").mkdir(parents=True, exist_ok=True); (a.out / "z").mkdir(exist_ok=True); device = torch.device("cuda")
    logf = a.out / f"samples_s{a.shard:02d}.jsonl"; done = {json.loads(l)["sid"] for l in open(logf)} if logf.exists() else set()
    for an, n in counts.items():
        cfg = config.load_config(f"{a.cfg_dir}/{a.cfg_prefix}{an}.yaml", str(UPSTREAM / "configs/default.yaml"))
        assert cfg["data"]["input_type"] is None and cfg["model"]["c_dim"] == 0 and cfg["generation"]["use_sampling"] and cfg["data"]["classes"] == [an]
        model = config.get_model(cfg, device=device, dataset=None)
        scal = CheckpointIO(cfg["training"]["out_dir"], model=model).load(a.model_file); model.eval(); it = int(scal.get("it", -1))
        if an in expect:
            assert it == int(expect[an]) - 1, (an, it, expect[an])
        thr = float(cfg["test"]["threshold"]); ZD = int(cfg["model"]["z_dim"]); data_dir = Path(cfg["data"]["path"]) / an
        train = [l for l in (data_dir / "train.lst").read_text().split("\n") if l]
        for i in range(n):
            sid = f"{a.stage}_{an}_t1_{i:04d}"
            if sid in done:
                continue
            t0 = time.monotonic()
            z = torch.randn(1, ZD, generator=torch.Generator().manual_seed(seed_of("onu-z", an, a.s, i))).to(device)
            donor = train[int(np.random.default_rng(seed_of("onu-donor", an, a.s, i)).integers(len(train)))]
            pts = np.load(data_dir / donor / "points.npz"); loc = pts["loc"].astype(np.float64); scale = float(pts["scale"])
            sp = np.load(a.bank / f"{donor}.npz")["spacing"].astype(np.float64)
            half = 0.5 * (1 + PAD) * scale
            ilo = np.floor((loc - half) / sp).astype(np.int64); ihi = np.ceil((loc + half) / sp).astype(np.int64)
            shp = tuple(int(x) for x in (ihi - ilo + 1)); N = int(np.prod(shp)); occ = np.zeros(N, bool)
            # 体素中心坐标在 GPU 上按 float64 算（与原 numpy 写法同式同精度：(ijk + ilo)·sp − loc，÷ scale，再转 float32），
            # 只为在 CPU 满载的机器上提速（2026-10-26 20:2x 改；改前后掩膜逐位核对见 EXPERIMENT_LOG §82.42.86 执行记录 4）。
            ilo_t = torch.as_tensor(ilo, dtype=torch.float64, device=device); sp_t = torch.as_tensor(sp, dtype=torch.float64, device=device)
            loc_t = torch.as_tensor(loc, dtype=torch.float64, device=device); s1, s2 = shp[1] * shp[2], shp[2]
            with torch.no_grad():
                for lo in range(0, N, a.chunk):
                    hi = min(lo + a.chunk, N); idx = torch.arange(lo, hi, dtype=torch.int64, device=device)
                    ijk = torch.stack([idx // s1, (idx % s1) // s2, idx % s2], 1).to(torch.float64)
                    p = (((ijk + ilo_t[None]) * sp_t[None] - loc_t[None]) / scale).to(torch.float32)[None]
                    occ[lo:hi] = (model.decode(p, z, None).probs[0] >= thr).cpu().numpy()
            P = occ.reshape(shp); nz = np.argwhere(P)
            rec = dict(sid=sid, an=an, uid=None, donor=donor, s=a.s, i=i, stage=a.stage, seed_z=seed_of("onu-z", an, a.s, i), generator="occnet_uncond_official",
                       ckpt=str(Path(cfg["training"]["out_dir"]) / a.model_file), ckpt_it=it, threshold=thr, spacing=sp.tolist(),
                       donor_loc_mm=loc.round(3).tolist(), donor_scale_mm=round(scale, 3), query_shape=list(shp), finite=True, n_anchor=1)
            if len(nz):
                a0 = np.maximum(nz.min(0) - MARGIN, 0); a1 = nz.max(0) + 1 + MARGIN
                Q = np.zeros(tuple(int(x) for x in (a1 - a0)), bool)
                b1 = np.minimum(a1, shp); Q[tuple(slice(0, int(b1[k] - a0[k])) for k in range(3))] = P[tuple(slice(int(a0[k]), int(b1[k])) for k in range(3))]
                ext = ((nz.max(0) - nz.min(0) + 1) * sp).tolist(); grid_lo = (ilo + a0).tolist()
                save_mask(a.out / "u_sample" / "masks" / f"{sid}.npz", Q, spacing=sp, donor=donor, grid_lo=np.asarray(grid_lo, np.int64))
                rec.update(grid_lo=grid_lo, grid_shape=list(Q.shape), mask_vox={"u_sample": int(P.sum())}, mask_ext_mm=ext, mask_ext_mm_by={"u_sample": ext},
                           tube_ext_mm=ext)
            else:
                rec.update(grid_lo=None, grid_shape=None, mask_vox={"u_sample": 0}, mask_ext_mm=[0.0, 0.0, 0.0], mask_ext_mm_by={"u_sample": [0.0, 0.0, 0.0]},
                           tube_ext_mm=[0.0, 0.0, 0.0], empty=True)
            np.save(a.out / "z" / f"{sid}.npy", z[0].cpu().numpy().astype(np.float32))
            rec["t_total"] = round(time.monotonic() - t0, 2)
            with open(logf, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(sid, donor, rec["mask_vox"]["u_sample"], rec["t_total"], flush=True)
        del model; torch.cuda.empty_cache()
    print("GEN_DONE", flush=True)


if __name__ == "__main__":
    main()
