#!/usr/bin/env python3
"""G1.2 拓扑段（EXPERIMENT_LOG §82.42.30.8 改动 1、2）：按层顺序自回归生成根数与各分支的子分支数。

序列同 G1（g1_common）：位置 0 = 超根（它的子分支数 = 根数，1..63），位置 1..nb = 分支（广度优先）。
p(拓扑 | 解剖, 数据集, N) = ∏_i p(子分支数_i | 位置 < i 的子分支数, 条件)；每个位置 64 类（位置 0 屏蔽 0 类）。
token_i = 结构(i)（深度、兄弟序、兄弟总数、根序号的查表；生成位置、父位置、两者之差、待生成数的正弦特征——都由位置 < i 的子分支数确定）
          + 上一个位置的子分支数 + 父分支的子分支数 + 条件（解剖 + 数据集）+ [带 N 的版本] 规模条件；因果自注意力 → 64 类。
规模条件（--use-n）：N 所在桶（对数等宽 16 桶）的嵌入 + 连续特征 [log N、(N − 已分配数)/N、(N − 已生成数)/N、待生成数/N、
          sign·log1p|N − 已分配数|] 的线性映射。训练时 N = 真实分支数；采样时 N 先从 p(N | 数据集) 抽（g12_common.n_prior）。
          采样出的分支数不强制等于 N。似然：log p(N) + log p(拓扑 | N)，N 取这棵树的真实分支数（是「先抽 N 再生成」这一模型的
          边缘似然的一个下界：边缘似然还要对其他 N 求和；对不带 N 的版本则是精确值）。
训练：AdamW、余弦 3e-4 → 3e-5、固定 40,000 步、取最后一步（final.pt）、seed 0；每 2,000 步记 sel_ref 留出似然。
模式：train（缺省）；stats：用 final.pt 按 sel_ref 的（解剖, 数据集）条件采样，报分支数分布与训练集的对比 → <run>/nb_stats.json。
解释器 nnunet_v4。只读 Train。
"""
import argparse, json, math, os, subprocess, sys, time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g1_common as C1                                                               # noqa: E402
import g12_common as C2                                                              # noqa: E402

GPU = C1.pin_gpu() if "torch" not in sys.modules else os.environ.get("CUDA_VISIBLE_DEVICES")   # 被 g12_sample.py import 时卡已绑定
import torch                                                                         # noqa: E402
import torch.nn as nn                                                                # noqa: E402
import torch.nn.functional as F                                                      # noqa: E402
import g1_model as GM                                                                # noqa: E402

AR_N = GM.AR_N


@dataclass
class TCfg:
    d: int = 384; heads: int = 8; layers: int = 8; drop: float = 0.1; n_sin: int = 24; use_n: bool = True
    anats: list = field(default_factory=list); datasets: list = field(default_factory=list); max_depth: int = 256; max_root: int = 16


class Topo(nn.Module):
    def __init__(self, c: TCfg):
        super().__init__()
        self.cfg = c; d = c.d
        self.e_an = nn.Embedding(len(c.anats), d); self.e_ds = nn.Embedding(len(c.datasets) + 1, d)
        self.e_prev = nn.Embedding(AR_N + 1, d); self.e_parc = nn.Embedding(AR_N + 1, d)             # 最后一个下标 = 没有（位置 0）
        self.e_depth = nn.Embedding(c.max_depth, d); self.e_sib = nn.Embedding(AR_N, d); self.e_nsib = nn.Embedding(AR_N, d); self.e_root = nn.Embedding(c.max_root, d)
        self.s_pos = nn.Linear(2 * c.n_sin, d); self.s_ppos = nn.Linear(2 * c.n_sin, d); self.s_dpos = nn.Linear(2 * c.n_sin, d); self.s_pend = nn.Linear(2 * c.n_sin, d)
        if c.use_n:
            self.e_nb = nn.Embedding(C2.NBUCKET, d); self.n_lin = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([GM.Block(d, c.heads, c.drop) for _ in range(c.layers)]); self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, AR_N))

    def token(self, an, ds, N, pos, ppos, depth, sib, nsib, rootid, pend, prev, parc):
        """各量形状相同（(B, T) 或 (B,)）；an、ds、N 为 (B,)（(B, T) 时自动扩）。prev / parc：上一个位置 / 父分支的子分支数（没有 = AR_N）。"""
        c = self.cfg; ex = (lambda v: v[:, None]) if pos.dim() == 2 else (lambda v: v)
        x = self.e_depth(depth.clamp(max=c.max_depth - 1)) + self.e_sib(sib.clamp(max=AR_N - 1)) + self.e_nsib(nsib.clamp(max=AR_N - 1)) \
            + self.e_root(rootid.clamp(max=c.max_root - 1)) + self.s_pos(GM.sincos(pos, c.n_sin)) + self.s_ppos(GM.sincos(ppos, c.n_sin)) \
            + self.s_dpos(GM.sincos(pos - ppos, c.n_sin)) + self.s_pend(GM.sincos(pend, c.n_sin)) + self.e_prev(prev) + self.e_parc(parc) \
            + ex(self.e_an(an) + self.e_ds(ds))
        if c.use_n:
            Nf = ex(N.float().clamp(min=1)); alloc = (pend + pos - 1).clamp(min=0).float(); rem = Nf - alloc
            f = torch.stack([torch.log(Nf) / 8.0 + 0 * rem, rem / Nf, (Nf - pos.float()) / Nf, pend.float() / Nf, torch.sign(rem) * torch.log1p(rem.abs()) / 8.0], -1)
            x = x + ex(self.e_nb(torch.as_tensor(C2.bucket_of(N.cpu().numpy()), device=N.device))) + self.n_lin(f)
        return x

    def logits(self, h, pos):
        lg = self.head(self.norm(h)).float()
        return lg.masked_fill(((pos == 0)[..., None]) & (torch.arange(AR_N, device=lg.device) == 0), float("-inf"))

    def forward(self, b):
        """b：g1_common.collate 的数组（nchild、gpar、depth、sib、rootid、valid、an、ds）→ 每个位置的对数概率 (B, T)（补齐处为 0）。N = 真实分支数。"""
        nchild, gpar, valid = b["nchild"], b["gpar"], b["valid"]; B, T = nchild.shape; dev = nchild.device
        pos = torch.arange(T, device=dev)[None].expand(B, T); N = valid.sum(1) - 1
        pend = (1 + (nchild.cumsum(1) - nchild) - pos).clamp(min=0)
        prev = torch.cat([torch.full((B, 1), AR_N, device=dev), nchild[:, :-1]], 1)
        parc = torch.where(pos == 0, torch.full_like(nchild, AR_N), nchild.gather(1, gpar)); nsib = torch.where(pos == 0, torch.zeros_like(nchild), nchild.gather(1, gpar))
        x = self.token(b["an"], b["ds"], N, pos, gpar, b["depth"], b["sib"], nsib, b["rootid"], pend, prev, parc)
        for blk in self.blocks:
            x = blk(x, causal=True)
        lp = F.log_softmax(self.logits(x, pos), -1).gather(2, nchild[..., None])[..., 0]
        return lp * valid


@torch.no_grad()
def sample(model, an, ds, N, cap, U, tau=1.0, force=None):
    """成批采样拓扑。an、ds、N (B,)；cap (B,)：分支数 > cap 即拒绝；U (B, Tm + 1) 均匀随机数（float64）；force：给定的 nchild (B, T)（核对似然）。
    → dict(nchild (B, T)、nb、status（0 完成 / 1 超上限）、logp（τ = 1 下）、steps)。"""
    c = model.cfg; dev = an.device; B = an.shape[0]; model.eval(); T = U.shape[1]; Tm = T - 1; ar = torch.arange(T, device=dev)[None]
    capi = torch.floor(cap.double()).long().clamp(max=Tm); zero = torch.zeros(B, dtype=torch.long, device=dev); bi = torch.arange(B, device=dev)
    nchild = torch.zeros(B, T, dtype=torch.long, device=dev); gpar = torch.zeros_like(nchild); depth = torch.zeros_like(nchild); sib = torch.zeros_like(nchild)
    rootid = torch.zeros_like(nchild); logp = torch.zeros(B, dtype=torch.float64, device=dev); dead = torch.zeros(B, dtype=torch.bool, device=dev)
    hd = c.d // c.heads; KV = [(torch.zeros(B, c.heads, T, hd, device=dev), torch.zeros(B, c.heads, T, hd, device=dev)) for _ in model.blocks]
    n_alloc = torch.ones(B, dtype=torch.long, device=dev); prev = torch.full_like(zero, AR_N); steps = 0
    for i in range(T):
        active = (i < n_alloc) & ~dead
        if not bool(active.any()):
            break
        steps += 1; posi = torch.full_like(zero, i); pi = gpar[:, i]
        parc = torch.full_like(zero, AR_N) if i == 0 else nchild[bi, pi]; nsib = zero if i == 0 else nchild[bi, pi]
        x = model.token(an, ds, N, posi, pi, depth[:, i], sib[:, i], nsib, rootid[:, i], (n_alloc - i).clamp(min=0), prev, parc)
        for blk, (K, V) in zip(model.blocks, KV):
            kk, vv = blk.kv(x); K[:, :, i] = kk; V[:, :, i] = vv
            x = blk.step(x, K, V, i + 1)
        lg = model.logits(x, posi)
        if force is None:
            ci, l = GM.cat_sample(lg, U[:, i], tau)
        else:
            ci = force[:, i]; l = F.log_softmax(lg.double(), -1).gather(1, ci[:, None])[:, 0]
        ci = torch.where(active, ci, zero); logp += torch.where(active, l, torch.zeros_like(l)); nchild[:, i] = ci; prev = ci
        old = n_alloc; n_alloc = n_alloc + ci; dead |= (n_alloc - 1 > capi) & active
        new = (ar >= old[:, None]) & (ar < n_alloc[:, None]) & ~dead[:, None]
        gpar = torch.where(new, posi[:, None], gpar); sib = torch.where(new, ar - old[:, None], sib)
        depth = torch.where(new, depth[:, i:i + 1] + 1, depth); rootid = torch.where(new, (ar - old[:, None]) if i == 0 else rootid[:, i:i + 1], rootid)
    return dict(nchild=nchild, gpar=gpar, nb=torch.where(dead, torch.zeros_like(n_alloc), n_alloc - 1), status=dead.long(), logp=logp, steps=steps)


def to_dev(b, dev):
    return {k: torch.as_tensor(v, device=dev) for k, v in b.items()}


@torch.no_grad()
def evaluate(model, trees, batches, dev, lpN, lwid):
    """sel_ref 留出似然。→ 每棵树的比特数（拓扑 | N、N 的先验分列）、每分支 nat、逐解剖。"""
    model.eval(); na = len(C1.AN_ORDER); S = np.zeros((na, 4))
    for bt in batches:
        ts = [trees[i] for i in bt]; b = to_dev(C1.collate(ts), dev); lp = model(b).double().sum(1).cpu().numpy()
        for t, l in zip(ts, lp):
            bk = int(C2.bucket_of(t["n"])); S[t["an_idx"]] += [-l, -(lpN[t["ds_idx"], bk] - lwid[bk]), t["n"], 1]
    tot = S.sum(0); ln2 = math.log(2)
    out = dict(topo_bits_per_tree=float(tot[0] / tot[3] / ln2), n_prior_bits_per_tree=float(tot[1] / tot[3] / ln2), topo_nat_per_branch=float(tot[0] / tot[2]),
               n_tree=int(tot[3]), n_branch=int(tot[2]),
               by_anat={an: dict(topo_bits_per_tree=float(S[i, 0] / S[i, 3] / ln2), n_prior_bits_per_tree=float(S[i, 1] / S[i, 3] / ln2),
                                 topo_nat_per_branch=float(S[i, 0] / S[i, 2])) for i, an in enumerate(C1.AN_ORDER) if S[i, 3] > 0})
    model.train()
    return out


def load_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False); m = Topo(TCfg(**ck["cfg"])).to(dev); m.load_state_dict(ck["model"]); m.eval()
    return m, ck


def draw_N(rng, ds_idx, lpN):
    """从 p(N | 数据集) 抽：先桶、再桶内整数均匀。"""
    b = rng.choice(C2.NBUCKET, p=np.exp(lpN[ds_idx])); return int(rng.integers(C2.EDGES[b], C2.EDGES[b + 1]))


def sample_trees(model, jobs, caps, lpN, dev, tau=1.0, seed=0, max_tries=200, chunk=64):
    """jobs：[(an_idx, ds_idx)]；每棵树独立的随机流（seed, 作业序号, 第几次尝试）；超上限整树重抽（N 也重抽）。→ 每个作业 dict(nchild, nb, N, n_reject, logp)。"""
    out = [None] * len(jobs); pend = list(range(len(jobs))); tries = np.zeros(len(jobs), int)
    while pend:
        nxt = []
        for s in range(0, len(pend), chunk):
            idx = pend[s:s + chunk]; cap = np.array([caps[C1.AN_ORDER[jobs[j][0]]] for j in idx]); Tm = int(np.floor(cap.max()))
            rngs = [np.random.default_rng([seed, j, int(tries[j])]) for j in idx]
            Ns = np.array([draw_N(r, jobs[j][1], lpN) for r, j in zip(rngs, idx)]); U = np.stack([r.random(Tm + 1) for r in rngs])
            r = sample(model, torch.as_tensor([jobs[j][0] for j in idx], device=dev), torch.as_tensor([jobs[j][1] for j in idx], device=dev),
                       torch.as_tensor(Ns, device=dev), torch.as_tensor(cap, device=dev), torch.as_tensor(U, device=dev), tau)
            st = r["status"].cpu().numpy(); nb = r["nb"].cpu().numpy(); nc = r["nchild"].cpu().numpy(); lp = r["logp"].cpu().numpy()
            for x, j in enumerate(idx):
                if st[x] == 0:
                    out[j] = dict(nchild=nc[x, :nb[x] + 1].copy(), nb=int(nb[x]), N=int(Ns[x]), n_reject=int(tries[j]), logp=float(lp[x]))
                else:
                    tries[j] += 1
                    if tries[j] >= max_tries:
                        out[j] = dict(nchild=None, nb=0, N=int(Ns[x]), n_reject=int(tries[j]), logp=float("nan"))
                    else:
                        nxt.append(j)
        pend = nxt
    return out


def cmd_stats(a):
    dev = torch.device("cuda:0"); model, ck = load_model(a.run / a.ckpt, dev); tr, ref, ds_names, _ = C2.load_data(a.seed); lpN, _ = C2.n_prior(tr, ds_names)
    caps = {an: v["cap"] for an, v in json.loads((C1.ROOT / "outputs/repr/g0/cap.json").read_text())["by_anat"].items()}
    jobs = [(t["an_idx"], t["ds_idx"]) for t in ref for _ in range(a.reps)]; t0 = time.monotonic()
    res = sample_trees(model, jobs, caps, lpN, dev, a.tau, seed=20261009); q = lambda v: [float(x) for x in np.percentile(v, [10, 25, 50, 75, 90])] if len(v) else None
    out = dict(run=str(a.run), ckpt=a.ckpt, step=int(ck["step"]), use_n=model.cfg.use_n, tau=a.tau, reps=a.reps, by_anat={},
               note="条件 = sel_ref 每棵树的（解剖, 数据集）各 reps 次；N 从 p(N | 数据集) 抽（不带 N 的版本也抽，只是模型不看）；分位数 = p10 / p25 / p50 / p75 / p90。"
                    "W1 = 采样分支数分布与训练集分支数分布的一维 Wasserstein 距离（分支数单位；训练集按 sel_ref 的数据集构成加权）。")
    from scipy.stats import wasserstein_distance
    for ai, an in enumerate(C1.AN_ORDER):
        rs = [r for (x, _), r in zip(jobs, res) if x == ai]; ok = [r for r in rs if r["nchild"] is not None]
        nb = np.array([r["nb"] for r in ok]); Nn = np.array([r["N"] for r in ok]); trn = [t for t in tr if t["an_idx"] == ai]
        dsr = np.array([d for (x, d) in jobs if x == ai]); w = np.array([np.mean(dsr == t["ds_idx"]) / max(1, sum(u["ds_idx"] == t["ds_idx"] for u in trn)) for t in trn])
        tn = np.array([t["n"] for t in trn]); rn = np.array([t["n"] for t in ref if t["an_idx"] == ai]); rej = sum(r["n_reject"] for r in rs)
        out["by_anat"][an] = dict(n_sampled=len(rs), n_failed=len(rs) - len(ok), reject_rate=float(rej / (rej + len(ok))) if ok else None,
                                  nb_q_sampled=q(nb), nb_q_train=q(tn), nb_q_sel_ref=q(rn), nb_mean_sampled=float(nb.mean()), nb_mean_train=float(tn.mean()),
                                  w1_to_train=float(wasserstein_distance(nb, tn, None, w)) if w.sum() > 0 else None, w1_to_sel_ref=float(wasserstein_distance(nb, rn)),
                                  N_q_drawn=q(Nn), abs_nb_minus_N_median=float(np.median(np.abs(nb - Nn))), rel_nb_minus_N_median=float(np.median(np.abs(nb - Nn) / Nn)),
                                  corr_log_nb_log_N=float(np.corrcoef(np.log(nb), np.log(Nn))[0, 1]) if len(nb) > 2 else None,
                                  n_root_median=float(np.median([r["nchild"][0] for r in ok])))
    out["sec"] = round(time.monotonic() - t0, 1); out["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (a.run / ("nb_stats.json" if a.ckpt == "final.pt" else f"nb_stats_{Path(a.ckpt).stem}.json")).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({an: (v["nb_q_sampled"], v["nb_q_train"], round(v["w1_to_train"], 1)) for an, v in out["by_anat"].items()}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", required=True); ap.add_argument("--run", type=Path, required=True); ap.add_argument("--mode", default="train", choices=["train", "stats"])
    ap.add_argument("--no-n", action="store_true", help="不带规模条件的对照版本"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=384); ap.add_argument("--layers", type=int, default=8); ap.add_argument("--drop", type=float, default=0.1); ap.add_argument("--ds-drop", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max-tokens", type=int, default=12000); ap.add_argument("--max-steps", type=int, default=40000); ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=50); ap.add_argument("--limit-per-anat", type=int, default=0); ap.add_argument("--limit-ref-per-anat", type=int, default=0)
    ap.add_argument("--mem-gb", type=float, default=30.0)
    ap.add_argument("--keep-best", action="store_true", help="§82.42.30.9：每次评估留出似然更低就原子落盘 best.pt（按留出似然取检查点）"); ap.add_argument("--ckpt", default="final.pt", help="stats 模式用哪个检查点"); ap.add_argument("--tau", type=float, default=1.0); ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory), 0)
    if a.mode == "stats":
        return cmd_stats(a)
    dev = torch.device("cuda:0"); torch.manual_seed(a.seed); np.random.seed(a.seed); a.run.mkdir(parents=True, exist_ok=True)
    tr, ref, ds_names, _ = C2.load_data(a.seed, a.limit_per_anat, a.limit_ref_per_anat); lpN, lwid = C2.n_prior(tr, ds_names)
    cfg = TCfg(d=a.d, layers=a.layers, drop=a.drop, use_n=not a.no_n, anats=list(C1.AN_ORDER), datasets=ds_names); model = Topo(cfg).to(dev)
    npar = GM.n_params(model); assert npar <= 30_000_000
    dec = [p for n, p in model.named_parameters() if p.ndim >= 2 and not n.startswith("e_")]; nod = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and not n.startswith("e_"))]
    opt = torch.optim.AdamW([dict(params=dec, weight_decay=a.wd), dict(params=nod, weight_decay=0.0)], lr=a.lr, betas=(0.9, 0.95))
    lens = np.array([t["n"] for t in tr]); rb = C1.make_batches(np.array([t["n"] for t in ref]), a.max_tokens)
    commit = subprocess.run(["git", "-C", str(C1.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (a.run / "config.json").write_text(json.dumps(dict(section="EXPERIMENT_LOG §82.42.30.8（G1.2 拓扑段）", cfg=asdict(cfg), args={k: str(v) for k, v in vars(a).items()},
                                                       n_params=npar, n_train=len(tr), n_ref=len(ref), edges=C2.EDGES.tolist(), gpu=GPU, commit=commit, cmd=" ".join(sys.argv),
                                                       n_prior_logp=lpN.tolist(), datasets=ds_names), indent=1, ensure_ascii=False))
    fh = open(a.run / "train_log.jsonl", "a"); log = lambda **kw: (fh.write(json.dumps(kw, ensure_ascii=False) + "\n"), fh.flush())
    log(kind="start", n_params=npar, use_n=cfg.use_n, time=time.strftime("%Y-%m-%d %H:%M:%S"), pid=os.getpid())
    print(f"参数量 {npar:,}；训练 {len(tr)} 棵", flush=True); model.train(); step = 0; epoch = 0; t0 = time.monotonic(); tl = t0; acc = np.zeros(3); ev = None; best = None
    while step < a.max_steps:
        for bt in C1.make_batches(lens, a.max_tokens, np.random.default_rng([a.seed, 1, epoch])):
            ts = [tr[i] for i in bt]; b = to_dev(C1.collate(ts, False, np.random.default_rng([a.seed, 2, step]).random(len(ts)) < a.ds_drop), dev)
            for gq in opt.param_groups:
                gq["lr"] = C2.lr_at(step, a.lr, a.warmup, a.max_steps)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp = model(b)
            ntok = float(b["valid"].sum()); loss = -lp.sum() / ntok
            if not torch.isfinite(loss):
                log(kind="stop", step=step, reason="损失非有限"); raise SystemExit("损失非有限")
            opt.zero_grad(set_to_none=True); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
            acc += [float(loss) * ntok, ntok, 1]
            if step % a.log_every == 0:
                torch.cuda.synchronize(); log(kind="train", step=step, epoch=epoch, nat_per_token=acc[0] / acc[1], tokens_per_step=acc[1] / acc[2], grad_norm=float(gn),
                                              sec_per_step=(time.monotonic() - tl) / acc[2], elapsed=time.monotonic() - t0, mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
                acc[:] = 0; tl = time.monotonic()
            if step % a.eval_every == 0 or step >= a.max_steps:
                ev = evaluate(model, ref, rb, dev, lpN, lwid); log(kind="eval", step=step, elapsed=time.monotonic() - t0, **ev)
                print(f"步 {step} 留出：拓扑 {ev['topo_bits_per_tree']:.1f} bit/树（{ev['topo_nat_per_branch']:.4f} nat/分支），N 先验 {ev['n_prior_bits_per_tree']:.2f} bit/树", flush=True)
                tmp = a.run / "last.pt.tmp"; torch.save(dict(cfg=asdict(cfg), model=model.state_dict(), step=step, eval=ev, n_params=npar), tmp); os.replace(tmp, a.run / "last.pt")
                if a.keep_best and (best is None or ev["topo_nat_per_branch"] < best):
                    best = ev["topo_nat_per_branch"]; tmp = a.run / "best.pt.tmp"
                    torch.save(dict(cfg=asdict(cfg), model=model.state_dict(), step=step, eval=ev, n_params=npar), tmp); os.replace(tmp, a.run / "best.pt"); log(kind="best", step=step, nat_per_branch=best)
                acc[:] = 0; tl = time.monotonic()
            if step >= a.max_steps:
                break
        epoch += 1
    tmp = a.run / "final.pt.tmp"; torch.save(dict(cfg=asdict(cfg), model=model.state_dict(), step=step, eval=ev, n_params=npar), tmp); os.replace(tmp, a.run / "final.pt")
    log(kind="stop", step=step, reason="到达固定步数", elapsed=time.monotonic() - t0); print("结束", flush=True)


if __name__ == "__main__":
    main()
