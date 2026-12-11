#!/usr/bin/env python3
"""E3 × IF-Net 训练（EXPERIMENT_LOG E3-IF-Net 预登记节）。按官方 third_party/ifnet/train.py + models/training.py 逐行复刻训练循环，
只把数据来源换成本项目的训练对（ifn_data.py 生成）。

官方设定（未改）：ShapeNetPoints；Adam lr 1e-4、betas (0.9, 0.999)、eps 1e-8、weight decay 0；损失 = BCE-with-logits 对 50,000 个点求和、对批平均；
  每个形状的 50,000 点 = 两个 σ 的预采样各 np.random.randint 有放回抽 25,000（sample_distribution 0.5 / 0.5）；
  每个 epoch 开始时先存检查点、再在验证集上算 15 个批的平均损失（验证迭代器跨 epoch 持续），刷新 val_min；然后过一遍训练集（shuffle）。
  检查点 = 模型 + 优化器 + epoch（官方字段），另存 numpy / torch 随机数状态（便于续训，不影响训练）。
  选检查点：验证损失最小的 epoch（官方 val_min=<epoch>.npy；论文「trained until the validation minimum was reached」）。
适配：数据（见 ifn_data.py）；停止规则见 --max_epochs / --patience（预登记）；DataLoader 不放回 shuffle 与官方相同。
解释器 nnunet_v4；CUDA_VISIBLE_DEVICES 由调用方设。
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/baselines/ifnet"))
import ifn_common as IC                                                              # noqa: E402
import torch                                                                         # noqa: E402
from torch.nn import functional as F                                                 # noqa: E402


class PairSet(torch.utils.data.Dataset):
    def __init__(self, mode, limit=0):
        sp = json.loads((IC.DATA / "split.json").read_text()); keep = set(sp[mode])
        recs = {}
        for l in open(IC.DATA / "pairs.jsonl"):
            r = json.loads(l)
            if "error" in r or not r.get("feasible") or r["uid"] not in keep or not Path(r["path"]).exists():
                continue
            if not (IC.DATA / "targets" / f"{r['uid']}.npz").exists():
                continue
            recs[r["path"]] = r
        self.items = sorted(recs.values(), key=lambda r: r["path"])
        if limit:
            self.items = self.items[:limit]
        self.num = np.rint(np.array(IC.DIST) * IC.N_SUB).astype(np.uint32)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        occ = np.unpackbits(np.load(r["path"])["occ"])[: IC.RES ** 3].reshape((IC.RES,) * 3)
        t = np.load(IC.DATA / "targets" / f"{r['uid']}.npz"); pts = []; oc = []
        for k, sig in enumerate(IC.SIGMAS):
            P = t[f"points_{sig}"]; O = np.unpackbits(t[f"occ_{sig}"])[: len(P)]
            j = np.random.randint(0, len(P), self.num[k]); pts.append(P[j]); oc.append(O[j])
        pts = np.concatenate(pts); oc = np.concatenate(oc)
        return dict(grid_coords=IC.grid_coords(pts).astype(np.float32), occupancies=oc.astype(np.float32), inputs=occ.astype(np.float32))


def wif(worker_id):                                                                 # 官方 worker_init_fn
    np.random.seed(int.from_bytes(os.urandom(4), byteorder="big") + worker_id)


def loader(ds, bs, nw, shuffle=True):
    return torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=nw, shuffle=shuffle, worker_init_fn=wif, pin_memory=True, persistent_workers=False)


def compute_loss(net, batch, dev):
    p = batch["grid_coords"].to(dev, non_blocking=True); occ = batch["occupancies"].to(dev, non_blocking=True); x = batch["inputs"].to(dev, non_blocking=True)
    logits = net(p, x)
    return F.binary_cross_entropy_with_logits(logits, occ, reduction="none").sum(-1).mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="main"); ap.add_argument("--batch_size", type=int, default=30); ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--max_epochs", type=int, default=1500); ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="小批量：只用前 N 对"); ap.add_argument("--max_steps", type=int, default=0, help="小批量：每 epoch 最多步数")
    a = ap.parse_args()
    dev = torch.device("cuda"); net = IC.load_net(); opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    E = IC.DATA / "exp" / a.exp; ck = E / "checkpoints"; ck.mkdir(parents=True, exist_ok=True)
    log = IC.OUT / "train" / a.exp; log.mkdir(parents=True, exist_ok=True)
    tr = PairSet("train", a.limit); va = PairSet("val", a.limit // 4 if a.limit else 0)
    (log / "config.json").write_text(json.dumps(dict(vars(a), n_train=len(tr), n_val=len(va), sigmas=IC.SIGMAS, dist=IC.DIST, n_sub=IC.N_SUB, res=IC.RES,
                                                    torch=torch.__version__, ckpt_dir=str(ck), start=time.strftime("%F %T")), indent=1))
    print("train pairs", len(tr), "val pairs", len(va), flush=True)
    start = 0; val_min = None; val_min_ep = None; hist = []
    cks = sorted(ck.glob("checkpoint_epoch_*.tar"), key=lambda p: int(p.stem.split("_")[-1]))
    if cks:
        c = torch.load(cks[-1], map_location=dev, weights_only=False); net.load_state_dict(c["model_state_dict"]); opt.load_state_dict(c["optimizer_state_dict"])
        start = c["epoch"]; val_min = c.get("val_min"); val_min_ep = c.get("val_min_epoch"); hist = c.get("hist", [])
        print("resumed from", cks[-1], flush=True)
    vit = None
    for ep in range(start, a.max_epochs):
        t0 = time.time()
        # —— 官方顺序：先存检查点，再算验证损失
        p = ck / f"checkpoint_epoch_{ep}.tar"
        if not p.exists():
            torch.save(dict(epoch=ep, model_state_dict=net.state_dict(), optimizer_state_dict=opt.state_dict(), val_min=val_min, val_min_epoch=val_min_ep, hist=hist,
                            np_rng=np.random.get_state(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), p)
        net.eval(); s = 0.0
        for _ in range(15):
            try:
                vb = next(vit)
            except (StopIteration, TypeError):
                vit = iter(loader(va, a.batch_size, min(a.workers, 8))); vb = next(vit)
            with torch.no_grad():                                                    # 官方未关梯度；结果相同，只省显存
                s += compute_loss(net, vb, dev).item()
        vl = s / 15
        if val_min is None or vl < val_min:
            val_min, val_min_ep = vl, ep
            for q in E.glob("val_min=*"):
                q.unlink()
            np.save(E / f"val_min={ep}", [ep, vl])
        # —— 训练一遍
        net.train(); tl = []; ts = time.time()
        for i, b in enumerate(loader(tr, a.batch_size, a.workers)):
            opt.zero_grad(); loss = compute_loss(net, b, dev); loss.backward(); opt.step(); tl.append(loss.item())
            if not np.isfinite(tl[-1]):
                print("NaN/Inf loss at epoch", ep, "step", i, flush=True); sys.exit(3)
            if i % 200 == 0:
                print(f"ep {ep} step {i} loss {tl[-1]:.1f} {(time.time() - ts) / (i + 1):.3f}s/step", flush=True)
            if a.max_steps and i + 1 >= a.max_steps:
                break
        rec = dict(epoch=ep, val_loss=vl, train_loss=float(np.mean(tl)), last_loss=tl[-1], steps=len(tl), sec=round(time.time() - t0, 1), val_min=val_min,
                   val_min_epoch=val_min_ep, time=time.strftime("%F %T"), mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
        hist.append(rec); print(json.dumps(rec), flush=True)
        with open(log / "history.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if a.patience and ep - val_min_ep >= a.patience:
            print(f"stop: no new val minimum for {a.patience} epochs (val_min epoch {val_min_ep})", flush=True)
            break
    # 末态也存（可续训）
    torch.save(dict(epoch=ep + 1, model_state_dict=net.state_dict(), optimizer_state_dict=opt.state_dict(), val_min=val_min, val_min_epoch=val_min_ep, hist=hist,
                    np_rng=np.random.get_state(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), ck / f"checkpoint_epoch_{ep + 1}.tar")
    print("done; val_min epoch", val_min_ep, val_min, flush=True)


if __name__ == "__main__":
    main()
