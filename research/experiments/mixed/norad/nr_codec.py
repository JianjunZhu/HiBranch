#!/usr/bin/env python3
"""§82.42.53 中心线几何编解码器的训练：照定稿几何编解码器 codec_os2s2/codec_l1e-3 的原配方重训，只去掉对数半径通道。

原配方（run_codec.sh os2s2 → mixed_codec.py，commit b9d9e47，2026-09-27）：--rep os2s2 --steps 300000 --rate-lambda 1e-3 --batch 8 --lr 3e-4
--seed 0 --d-model 256 --layers 4 --groups 6 --group-dim 4 --temp 0.5，AdamW(wd 1e-2) + OneCycle(pct 0.05)，梯度裁剪 1.0，TF32 开。
本脚本的训练循环逐行照 mixed_codec.main（同模型类 MixedCodec、同 wl1 失真、同码长项、同采样与随机数调用顺序），只有以下不同：
  1. 特征只含曲线控制点（nr_common.cl_stats / prepare_cl），输出头 3(d+1) 维；
  2. 训练中不读 Val（原脚本每 eval_every 步在 Val 上算系数 MAE，只用于记录与事后选检查点；本任务取最后一步，Val 只在冻结后读一次）。
     评估在 eval 模式、no_grad 下进行，不消耗训练用的随机数，所以去掉它不改变训练轨迹；
  3. 每 eval_every 步存全可续训状态（模型、优化器、调度器、步数、torch / CUDA / numpy 随机数状态），--resume 从中续训；
  4. 潜码维数 = --groups × --group-dim（N24：6 × 4；N18：6 × 3）。
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/mixed/norad"))
import nr_common as NC  # noqa: E402  （须先于 common，见 nr_common 说明）
from common import uids, load_rep, dataset_weights  # noqa: E402
from order_codec import wl1  # noqa: E402
import mixed_codec as MC  # noqa: E402  （import 时按原样关掉 Transformer fast path）


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=300000); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rate-lambda", type=float, default=1e-3)
    ap.add_argument("--d-model", type=int, default=256); ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--groups", type=int, default=6); ap.add_argument("--group-dim", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=10000, help="存全状态检查点的间隔（不读 Val）")
    ap.add_argument("--datasets", default=""); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rep", default="os2s2", choices=["os2s2"])
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--resume", type=Path, default=None, help="从全状态检查点续训")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(a.device); a.out.mkdir(parents=True, exist_ok=True)
    dss = set(a.datasets.split(",")) if a.datasets else None
    t0 = time.monotonic()
    tr_ids = uids("Train", dss)
    if a.limit:
        tr_ids = [x for ds in sorted({d for d, _ in tr_ids}) for x in [y for y in tr_ids if y[0] == ds][:a.limit]]
    train = [load_rep(u, a.rep) for _, u in tr_ids]
    stats = NC.cl_stats(train)
    NC.prepare_cl(train, stats)
    tr_by = {}
    for r in train:
        tr_by.setdefault(r["ds"], []).append(r)
    ks, pw = dataset_weights({k: len(v) for k, v in tr_by.items()}, a.temp)
    feats = {k: v["feat"] for k, v in stats.items()}
    print(f"载入 Train {len(train)} 棵（不读 Val），{len(tr_by)} 个数据集，{time.monotonic()-t0:.0f}s", flush=True)
    for k, v in stats.items():
        print(f"  {k:10s} 阶 {v['deg']} 特征 {v['feat']}（原 {v['feat_full']}，去掉对数半径 {v['rdeg'] + 1} 维） 中位半径 {v['r_med']:.3f} mm  Train {v['n_tree']}", flush=True)
    print("  采样概率 " + "  ".join(f"{k}:{p:.3f}" for k, p in zip(ks, pw)), flush=True)
    model = MC.MixedCodec(feats, a.d_model, a.layers, G=a.groups, grp=a.group_dim).to(dev)
    print(f"参数 {sum(q.numel() for q in model.parameters())/1e6:.3f}M  潜码 {model.P} 维  λ={a.rate_lambda}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.steps + 1, pct_start=0.05)
    meta = dict(args=vars(a) | {"out": str(a.out), "resume": str(a.resume) if a.resume else None, "norad": True},
                stats={k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()} for k, v in stats.items()},
                anats=model.anats, datasets=sorted(tr_by))
    start = 1
    if a.resume is not None:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
        torch.set_rng_state(ck["rng_torch"]); torch.cuda.set_rng_state(ck["rng_cuda"], dev); np.random.set_state(ck["rng_np"])
        start = int(ck["step"]) + 1
        print(f"从 {a.resume}（step {ck['step']}）续训", flush=True)
    model.train(); tl = time.monotonic()
    for step in range(start, a.steps + 1):
        ds = ks[int(np.random.choice(len(ks), p=pw))]
        pool = tr_by[ds]
        reps = [pool[i] for i in np.random.choice(len(pool), a.batch, replace=len(pool) < a.batch)]
        o = model(reps, dev)
        D = wl1(o["out"], o["x"], o["w"], o["mk"])
        nb = o["mk"].sum().clamp(min=1)
        loss = D + a.rate_lambda * o["bits"] / nb
        if not torch.isfinite(loss):
            raise RuntimeError(f"非有限损失 step {step} ds {ds}")
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
        if step % 500 == 0:
            print(f"  step {step:6d} {ds:15s} D {float(D):.4f} bits/分支 {float(o['bits'])/float(nb):.1f} "
                  f"{(time.monotonic()-tl)/500*1000:.0f} ms/步", flush=True); tl = time.monotonic()
        if step % a.eval_every == 0 or step == a.steps:
            tmp = a.out / f"ckpt_{step:06d}.pt.tmp"
            torch.save({"model": model.state_dict(), "meta": meta, "step": step, "opt": opt.state_dict(), "sch": sch.state_dict(),
                        "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(dev), "rng_np": np.random.get_state()}, tmp)
            tmp.replace(a.out / f"ckpt_{step:06d}.pt")
            print(f"  [存] step {step} → ckpt_{step:06d}.pt", flush=True)
    (a.out / "DONE").write_text(f"{a.steps}\n")
    print(f"训练结束，最后一步 {a.steps}，检查点在 {a.out}", flush=True)


if __name__ == "__main__":
    main()
