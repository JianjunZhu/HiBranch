#!/usr/bin/env python3
"""混合训练的逐分支编解码器（EXPERIMENT_LOG §81.3）。

与 order_codec.OrderCodec（mode=fixed，本框架定稿配置）同构，只改三处：
  1. 输入层 geo_in 与输出头 head 按解剖分开，维度 = 该解剖的 3(d_A+1)+2，各阶精确、不补零不投影；
  2. 每个分支 token 加解剖嵌入（编码器、解码器、树上下文熵模型的地址特征都加），码 P = G×grp 维全解剖共享；
  3. 归一化 μ/σ 按解剖取自该解剖的 Train；失真按该解剖 Train 的中位半径折成「管半径」单位，
     否则主动脉这种粗血管的毫米误差会压过脑动脉。
每步先按温度 p(ds) ∝ n^0.5 抽一个数据集，再从其 Train 抽一批树（同批同解剖，特征宽度一致）。
检查点：每 eval_every 步在全部 Val 上算各数据集系数 MAE（管半径单位）的中位数，取数据集等权平均，
全部落盘；最终检查点由 evaluate.py 在 Val 上按体素 clDice 的数据集等权平均选（§81.3）。
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import os as _os                                                # §82.42.43：缺省关掉 Transformer fast path（CUDA + eval + no_grad 下它与训练时的函数不同，§82.42.42.1）
if _os.environ.get("ARBOR_FASTPATH", "0") != "1":              # ARBOR_FASTPATH=1 复现旧行为（不在此处动开关）
    torch.backends.mha.set_fastpath_enabled(False)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/mixed"))
from common import ANATS, uids, load_rep, dataset_weights          # noqa: E402
from order_codec import precompute, pack, wl1                        # noqa: E402
from tree_codec_net2 import TreeContextPrior, quantise               # noqa: E402
from curve_basis import BERN, design                                 # noqa: E402


class MixedCodec(nn.Module):
    def __init__(self, feats, d=256, layers=4, heads=8, drop=0.1, G=6, grp=4, use_gain=True):
        super().__init__()
        self.anats = sorted(feats); self.P = G * grp; self.use_gain = use_gain
        blk = lambda: nn.TransformerEncoderLayer(d, heads, 4 * d, drop, "gelu", batch_first=True, norm_first=True)
        self.addr = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d))
        self.anat = nn.Embedding(len(self.anats), d)
        self.geo_in = nn.ModuleDict({a: nn.Linear(feats[a], d) for a in self.anats})
        self.enc = nn.TransformerEncoder(blk(), layers)
        self.to_pb = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, self.P))
        self.gain = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.from_pb = nn.Linear(self.P, d)
        self.dec_self = nn.ModuleList([blk() for _ in range(layers)])
        self.head = nn.ModuleDict({a: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, feats[a])) for a in self.anats})
        self.ctx_prior = TreeContextPrior(self.P, d)

    def embed(self, A, a):
        """与 OrderCodec.embed_addr 相同的 10 个拓扑量，再加解剖嵌入。"""
        d, s, ar, sz, i, n = [A[..., k] for k in range(6)]
        e = self.addr(torch.stack(
            [d / 16.0, s / 4.0, ar / 4.0, torch.log1p(sz) / 6.0, i / n.clamp(min=1),
             torch.log1p(n) / 7.0, torch.sin(d), torch.cos(d),
             torch.sin(i / 32.0), torch.cos(i / 32.0)], -1))
        return e + self.anat.weight[self.anats.index(a)]

    def encode(self, x, A, mask, a):
        h = self.enc(self.geo_in[a](x) + self.embed(A, a), src_key_padding_mask=~mask)
        y = self.to_pb(h) * mask[..., None]
        g = self.gain(h).clamp(-4.0, 4.0) if self.use_gain else torch.zeros_like(y[..., :1])
        return y, g

    def quantise(self, y, g, mask):
        return quantise(y * torch.exp(g), self.training) * mask[..., None]

    def decode(self, yq, g, A, mask, a):
        h = self.embed(A, a) + self.from_pb(yq * torch.exp(-g))
        for sa in self.dec_self:
            h = sa(h, src_key_padding_mask=~mask)
        return self.head[a](h)

    def bits(self, yq, A, mask, a):
        return self.ctx_prior.bits(yq, A, self.embed(A, a), mask)

    def forward(self, reps, dev):
        a = reps[0]["anatomy"]
        x, _, A, mk, w = pack(reps, dev)
        y, g = self.encode(x, A, mk, a)
        yq = self.quantise(y, g, mk)
        out = self.decode(yq, g, A, mk, a)
        return dict(x=x, A=A, mk=mk, w=w, yq=yq, g=g, out=out, bits=self.bits(yq, A, mk, a))


def prepare(reps, stats):
    """按解剖归一化；失真权重折成该解剖的「管半径」单位。"""
    for r in reps:
        s = stats[r["anatomy"]]
        precompute(r, s["mu"], s["sd"], r["deg"], r["rdeg"], 1)
        r["_w"] = (r["_w"] / s["r_med"]).astype(np.float32)
    return reps


def anatomy_stats(train):
    by = {}
    t32 = np.linspace(0.0, 1.0, 32)
    for a in sorted({r["anatomy"] for r in train}):
        rs = [r for r in train if r["anatomy"] == a]
        fe = np.vstack([np.concatenate([r["curve"], r["rprof"]], 1) for r in rs])
        rbar = np.concatenate([np.exp(np.clip(design(t32, r["rdeg"], BERN) @ r["rprof"].T, -6, 6)).mean(0) for r in rs])
        by[a] = dict(mu=fe.mean(0), sd=fe.std(0) + 1e-6, feat=int(fe.shape[1]), r_med=float(np.median(rbar)),
                     deg=int(rs[0]["deg"]), n_tree=len(rs))
    return by


@torch.no_grad()
def evaluate(model, val_by_ds, dev):
    """各数据集：逐树系数 MAE（管半径单位）的中位数与每树比特中位数。"""
    was = model.training; model.eval(); res = {}
    for ds, reps in val_by_ds.items():
        mae, bits = [], []
        for r in reps:
            o = model([r], dev)
            e = ((o["out"] - o["x"]) * o["w"]).abs()[o["mk"]]
            mae.append(float(e.mean())); bits.append(float(o["bits"]))
        res[ds] = dict(mae=float(np.median(mae)), bytes=float(np.median(bits)) / 8.0, n=len(reps))
    model.train(was)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=60000); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rate-lambda", type=float, default=1e-2,
                    help="失真以管半径计；网格 {1e-3,3e-3,1e-2,3e-2} 与选取规则见 EXPERIMENT_LOG §81.6")
    ap.add_argument("--d-model", type=int, default=256); ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--groups", type=int, default=6); ap.add_argument("--group-dim", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--datasets", default="", help="逗号分隔，只用这些数据集（小批量检查用）")
    ap.add_argument("--limit", type=int, default=0, help="每个数据集最多取几例（小批量检查用）")
    ap.add_argument("--rep", default="v1", choices=["v1", "os2", "os2s", "os2s2"], help="表征版本（§81.13 / §81.14）；随检查点 meta 落盘")
    ap.add_argument("--device", default="cuda:4")
    ap.add_argument("--threads", type=int, default=4,
                    help="PyTorch CPU 线程数；缺省全核会在多人共用的机器上空转拖慢每一步（实测读出 334 ms/步）")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(a.device); a.out.mkdir(parents=True, exist_ok=True)
    dss = set(a.datasets.split(",")) if a.datasets else None
    t0 = time.monotonic()
    tr_ids, va_ids = uids("Train", dss), uids("Val", dss)
    if a.limit:
        lim = lambda L: [x for ds in sorted({d for d, _ in L}) for x in [y for y in L if y[0] == ds][:a.limit]]
        tr_ids, va_ids = lim(tr_ids), lim(va_ids)
    train = [load_rep(u, a.rep) for _, u in tr_ids]; val = [load_rep(u, a.rep) for _, u in va_ids]
    stats = anatomy_stats(train)
    prepare(train, stats); prepare(val, stats)
    tr_by, va_by = {}, {}
    for r in train:
        tr_by.setdefault(r["ds"], []).append(r)
    for r in val:
        va_by.setdefault(r["ds"], []).append(r)
    ks, pw = dataset_weights({k: len(v) for k, v in tr_by.items()}, a.temp)
    feats = {k: v["feat"] for k, v in stats.items()}
    print(f"载入 Train {len(train)} / Val {len(val)} 棵，{len(tr_by)} 个数据集，{time.monotonic()-t0:.0f}s", flush=True)
    for k, v in stats.items():
        print(f"  {k:10s} 阶 {v['deg']} 特征 {v['feat']} 中位半径 {v['r_med']:.3f} mm  Train {v['n_tree']}", flush=True)
    print("  采样概率 " + "  ".join(f"{k}:{p:.3f}" for k, p in zip(ks, pw)), flush=True)
    model = MixedCodec(feats, a.d_model, a.layers, G=a.groups, grp=a.group_dim).to(dev)
    print(f"参数 {sum(q.numel() for q in model.parameters())/1e6:.2f}M  λ={a.rate_lambda}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.steps + 1, pct_start=0.05)
    hist, best = [], (float("inf"), -1)
    meta = dict(args=vars(a) | {"out": str(a.out)}, stats={k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv)
                                                                   for kk, vv in v.items()} for k, v in stats.items()},
                anats=model.anats, datasets=sorted(tr_by))
    model.train(); tl = time.monotonic()
    for step in range(1, a.steps + 1):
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
            res = evaluate(model, va_by, dev)
            J = float(np.mean([v["mae"] for v in res.values()]))
            torch.save({"model": model.state_dict(), "meta": meta, "step": step, "val": res}, a.out / f"ckpt_{step:06d}.pt")
            star = ""
            if J < best[0]:
                best = (J, step); star = " *"
            hist.append(dict(step=step, J=J, val=res))
            (a.out / "history.json").write_text(json.dumps(hist, indent=1))
            print(f"  [Val] step {step} 等权平均 MAE {J:.4f} 管半径{star} | " +
                  " ".join(f"{k}:{v['mae']:.3f}/{v['bytes']:.0f}B" for k, v in sorted(res.items())), flush=True)
    print(f"训练结束，MAE 最优 step {best[1]}（J={best[0]:.4f}），全部检查点在 {a.out}", flush=True)


if __name__ == "__main__":
    main()
