#!/usr/bin/env python3
"""§82.42.69 第 1c 步（预登记见 EXPERIMENT_LOG §82.42.69「第 1c 步预登记」）：拓扑先验 v2——「叶预算分裂」。

与 v1（g5_topo_prior.py，第 1b 步）的区别（只改预登记写的两处）：
  ① 预算 = 子树叶数 m（不是分支数）。每个结点先做「单子延续」二元决定 u ~ Bernoulli(ρ)：u = 1 → 唯一子结点继承全部 m；
     否则 m = 1 → 叶；m ≥ 2 → k ~ Cat(π) 取 2..min(m, K_max)（m = 2 时 k = 2 确定），m 个叶按兄弟槽位顺序分配：R_1 = m，
     第 j 槽（j < k）m_j − 1 ~ BetaBinomial(free_j, α_j, β_j)，free_j = R_j − (k − j + 1)，最后一槽取余数（每槽 ≥ 1）。
     虚根（深度 0）同一机制：L = 1 时唯一的根确定；否则 u = 1 → 1 个根继承 L 个叶，u = 0 → k ≥ 2 个根分 L 个叶。虚根不可能是叶。
     给定 L 时，兄弟有序的森林 ↔ 决策序列一一对应，log p(树 | L) 为精确值；分支数 N 是生成的结果，不再给定。
  ② 深度 ≤ 2 的结点（虚根、根、第 2 代）的全部事件（u、k、分裂）用一套网络参数（浅层头），深度 ≥ 3 用另一套（深层头）；
     两头结构相同（各一个 MLP，缺省 2 × 128，SiLU），输入相同：
     [log m / 8, 深度 / 16, log m_父 / 8, m / m_父, 单子链长 / 16, log(1 + 单子链长) / 4] + 解剖 one-hot + 数据集 one-hot
     + 深度 one-hot（0–6，≥ 7 一档）+ 分裂事件的 [k / 8, j / 8, (k − j) / 8, log R_j / 8, 1]（其余事件为 0）。
     单子链长 = 紧挨在该结点上方的连续单子边数（根与多子结点的子结点为 0）。虚根 m_父 := L；根的 m_父 = L。
     输出：ρ 的 logit、k = 2..K_max 的 π logits、(log α, log β)（软限幅 ±7）。
总叶数 L：主读数 = G1.2 τ1 同序号样本**实际生成的树**的叶数（序号 / 数据集分层同 v1）；独立版 L ~ p(L | 数据集)（数据集决定解剖）：
  log L 等宽 16 桶（与 G1.2 的 N 先验同一组桶边界 g12_common.EDGES），桶频率 = 训练集（split.json 的 train）经验频率 + 每桶 0.5 伪计数，
  桶内整数均匀——不进采用规则。
采样：分支数不再给定，超过 G1.2 用的上限（outputs/repr/g0/cap.json，该解剖 Train 分支数 p99 × 1.5）即整树拒绝重抽（主读数 L 不变；
  独立版连 L 一起重抽，同 G1.2 的做法），至多 200 次；记 n_reject。每棵树每次尝试一条独立随机流 default_rng([seed, 解剖序号, i, 尝试号])，
  预抽 3 × (上限 + 1) 个均匀数：位置 p 的 u 用第 0 段 [p]、k 用第 1 段 [p]，决定位置 c 的子结点叶预算的分裂用第 2 段 [c]。
其余同 v1：训练集 = split.json 的 train（不含 sel_ref）；Adam、事件级小批量、余弦学习率；按 sel_ref 的精确 bit / 树（给定 L）早停；τ = 1；
  评估 = v1 的 cmd_eval（g5_topo_stats 的 L1 全套 + g5_topo_asym 的不对称读数 + 采用规则；结果里的 TP 臂即本模型）。
子命令：fit / sample（--variant primary | standalone）/ eval / diag。只读 Train，不读 Val / Test。解释器 nnunet_v4；缺省 CPU。
"""
import argparse, copy, glob, json, math, os, random, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g5_topo_prior as V1                                                           # 先绑卡 / 强制 CPU，再 import torch（在 V1 里）
import g1_common as C1                                                               # noqa: E402
import g12_common as C2                                                              # noqa: E402（只用 EDGES / bucket_of / NBUCKET）
import torch                                                                         # noqa: E402
import torch.nn as nn                                                                # noqa: E402
import torch.nn.functional as F                                                      # noqa: E402

ROOT = C1.ROOT
OUT2 = ROOT / "outputs/gen5/topo_prior_v2"
CAPF = ROOT / "outputs/repr/g0/cap.json"
DEP_OH = 8                                                                           # 深度 one-hot：0–6，≥ 7 一档
SHALLOW = 2                                                                          # 深度 ≤ 2 → 浅层头
COLS = ("tree", "typ", "m", "depth", "mpar", "chain", "ai", "di", "kn", "j", "R", "free", "kallow", "y")
LN2 = V1.LN2; LOGA_MAX = V1.LOGA_MAX


# ------------------------------------------------------------------------------------------------
# 真实树 → 事件（typ 0 = u（单子延续），1 = k（≥ 2），2 = 分裂）
# ------------------------------------------------------------------------------------------------
def tree_struct2(nchild):
    """→ (gpar, start, depth, 叶数, 单子链长)。叶数[0] = L；单子链长[0] = 0。"""
    nc = np.asarray(nchild, np.int64); gp, start, depth, _ = V1.tree_struct(nc); N = len(nc) - 1; md = int(depth.max())
    lo = np.searchsorted(depth, np.arange(md + 2), "left")                           # 广度优先：同深度的位置连续，depth 不减
    leaf = np.zeros(N + 1, np.int64); leaf[1:] = nc[1:] == 0
    for d in range(md, 0, -1):
        s = slice(lo[d], lo[d + 1]); np.add.at(leaf, gp[s], leaf[s])
    ch = np.zeros(N + 1, np.int64)
    for d in range(1, md + 1):
        s = slice(lo[d], lo[d + 1]); par = gp[s]; ch[s] = np.where((par > 0) & (nc[par] == 1), ch[par] + 1, 0)
    return gp, start, depth, leaf, ch


def tree_events2(nchild, ai, di, kmax, tree=0):
    nc = np.asarray(nchild, np.int64); N = len(nc) - 1
    gp, start, depth, leaf, ch = tree_struct2(nc); L = int(leaf[0])
    mpar = np.empty(N + 1, np.int64); mpar[0] = L; mpar[1:] = leaf[gp[1:]]
    assert (leaf[1:][nc[1:] == 0] == 1).all() and (leaf[1:][nc[1:] >= 1] >= nc[1:][nc[1:] >= 1]).all()
    pu = np.arange(N + 1) if L >= 2 else np.arange(1, N + 1)                       # u 事件：全部分支；虚根在 L ≥ 2 时
    if L == 1:
        assert nc[0] == 1
    pk = np.nonzero((nc >= 2) & (leaf >= 3))[0]; kal = np.minimum(leaf[pk], kmax)
    assert (nc[pk] <= kal).all(), "子数超出允许范围"
    c = np.arange(1, N + 1); q = gp[c]; j = c - start[q] + 1; k = nc[q]
    Lx = np.zeros(N + 2, np.int64); Lx[2:] = np.cumsum(leaf[1:])                    # Lx[c] = Σ_{1 ≤ i < c} 叶数[i]
    R = leaf[q] - (Lx[c] - Lx[start[q]]); free = R - (k - j + 1); y = leaf[c] - 1
    multi = k >= 2
    assert (leaf[c][k == 1] == leaf[q][k == 1]).all(), "单子结点的子结点叶数 ≠ 父"
    last = multi & (j == k); assert (leaf[c][last] == R[last]).all(), "最后一槽 ≠ 余数"
    assert (y[multi & (j < k) & (free == 0)] == 0).all()
    s = multi & (j < k) & (free >= 1); assert (y[s] >= 0).all() and (y[s] <= free[s]).all()
    nu, nk, ns = len(pu), len(pk), int(s.sum()); n = nu + nk + ns; ev = {key: np.zeros(n, np.int64) for key in COLS}
    ev["tree"][:] = tree; ev["ai"][:] = ai; ev["di"][:] = di; ev["typ"][nu:nu + nk] = 1; ev["typ"][nu + nk:] = 2
    for sl, pp in ((slice(0, nu), pu), (slice(nu, nu + nk), pk), (slice(nu + nk, n), q[s])):
        ev["m"][sl] = leaf[pp]; ev["depth"][sl] = depth[pp]; ev["mpar"][sl] = mpar[pp]; ev["chain"][sl] = ch[pp]
    ev["y"][:nu] = nc[pu] == 1
    ev["kallow"][nu:nu + nk] = kal; ev["y"][nu:nu + nk] = nc[pk]
    sl = slice(nu + nk, n); ev["kn"][sl] = k[s]; ev["j"][sl] = j[s]; ev["R"][sl] = R[s]; ev["free"][sl] = free[s]; ev["y"][sl] = y[s]
    return ev


def build_events2(trees, kmax, ds_names):
    evs = [tree_events2(t["nchild"], t["ai"], ds_names.index(t["ds"]), kmax, i) for i, t in enumerate(trees)]
    return {key: np.concatenate([e[key] for e in evs]) for key in COLS}


def n_leaves(nchild):
    return int((np.asarray(nchild)[1:] == 0).sum())


# ------------------------------------------------------------------------------------------------
# 模型
# ------------------------------------------------------------------------------------------------
def mlp(din, width, depth, dout):
    L, d = [], din
    for _ in range(depth):
        L += [nn.Linear(d, width), nn.SiLU()]; d = width
    return nn.Sequential(*L, nn.Linear(d, dout))


class PriorV2(nn.Module):
    def __init__(self, n_an, n_ds, kmax, width=128, depth=2):
        super().__init__()
        self.n_an, self.n_ds, self.kmax = n_an, n_ds, kmax; din = 6 + n_an + n_ds + DEP_OH + 5; self.dout = 1 + (kmax - 1) + 2
        self.sh = mlp(din, width, depth, self.dout); self.dp = mlp(din, width, depth, self.dout)

    def forward(self, x, deep):
        h = x.new_zeros(len(x), self.dout); i_s = torch.nonzero(~deep, as_tuple=True)[0]; i_d = torch.nonzero(deep, as_tuple=True)[0]
        if len(i_s):
            h = h.index_put((i_s,), self.sh(x[i_s]))
        if len(i_d):
            h = h.index_put((i_d,), self.dp(x[i_d]))
        K = self.kmax
        return h[:, 0], h[:, 1:K], LOGA_MAX * torch.tanh(h[:, K] / LOGA_MAX), LOGA_MAX * torch.tanh(h[:, K + 1] / LOGA_MAX)


def featurize2(c, n_an, n_ds, dtype):
    f = lambda key: c[key].to(dtype)
    m, mp, chn, sp = f("m"), f("mpar"), f("chain"), (c["typ"] == 2).to(dtype)
    kn, j, R = f("kn"), f("j"), f("R").clamp(min=1)
    num = torch.stack([torch.log(m) / 8, f("depth") / 16, torch.log(mp) / 8, m / mp, chn / 16, torch.log1p(chn) / 4], -1)
    spf = torch.stack([kn / 8, j / 8, (kn - j) / 8, torch.log(R) / 8, torch.ones_like(m)], -1) * sp[:, None]
    doh = F.one_hot(c["depth"].clamp(max=DEP_OH - 1), DEP_OH).to(dtype)
    return torch.cat([num, F.one_hot(c["ai"], n_an).to(dtype), F.one_hot(c["di"], n_ds).to(dtype), doh, spf], -1)


def model_out(model, c):
    dtype = next(model.parameters()).dtype
    return model(featurize2(c, model.n_an, model.n_ds, dtype), c["depth"] > SHALLOW)


def event_logp2(model, c):
    """事件列 → 每个事件的对数概率（nat，float64）。"""
    rho, pil, la, lb = model_out(model, c); typ, y = c["typ"], c["y"]; K = model.kmax
    two = torch.full_like(y, 2); zero = torch.zeros_like(y)
    r = rho.double(); lp_u = torch.where(y == 1, F.logsigmoid(r), F.logsigmoid(-r))
    kal = torch.where(typ == 1, c["kallow"], two); ar = torch.arange(2, K + 1, device=pil.device)
    lsm = torch.log_softmax(pil.double().masked_fill(ar[None] > kal[:, None], float("-inf")), -1)
    lp_k = lsm.gather(1, (torch.where(typ == 1, y, two) - 2)[:, None])[:, 0]
    lp_s = V1.lbb(torch.where(typ == 2, y, zero).double(), torch.where(typ == 2, c["free"], zero).double(), la.double().exp(), lb.double().exp())
    return torch.where(typ == 0, lp_u, torch.where(typ == 1, lp_k, lp_s))


@torch.no_grad()
def tree_bits2(model64, ev, n_tree, dev, chunk=200_000):
    m = len(ev["typ"])
    lp = np.concatenate([event_logp2(model64, V1.to_t(ev, slice(s, s + chunk), dev)).cpu().numpy() for s in range(0, m, chunk)]) if m else np.zeros(0)
    return -np.bincount(ev["tree"], weights=lp, minlength=n_tree) / LN2


def make_model2(cfg):
    return PriorV2(cfg["n_an"], cfg["n_ds"], cfg["kmax"], cfg["width"], cfg["depth"])


def load_ckpt2(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False); m = make_model2(ck["cfg"]); m.load_state_dict(ck["model"])
    return m.double().to(dev).eval(), ck


def l_prior(trees, ds_names):
    """p(L 桶 | 数据集)：训练集经验频率 + 每桶 0.5 伪计数（与 G1.2 的 N 先验同法）→ (log p 表 (n_ds + 1, NBUCKET)，log 桶宽 (NBUCKET,))；行 0 = 全体。"""
    cnt = np.full((len(ds_names) + 1, C2.NBUCKET), 0.5)
    for t in trees:
        b = int(C2.bucket_of(n_leaves(t["nchild"]))); cnt[ds_names.index(t["ds"]) + 1, b] += 1; cnt[0, b] += 1
    return np.log(cnt / cnt.sum(1, keepdims=True)), np.log(np.diff(C2.EDGES).astype(np.float64))


def bits_L(L, di, lpL, lwid):
    b = int(C2.bucket_of(L)); return float(-(lpL[di + 1, b] - lwid[b]) / LN2)


# ------------------------------------------------------------------------------------------------
# fit
# ------------------------------------------------------------------------------------------------
def cmd_fit(a):
    t_start = time.time(); dev = torch.device("cuda:0" if V1.GPU is not None else "cpu"); torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    full = V1.load_trees("train"); kmax = int(max(int(t["nchild"].max()) for t in full)); ds_names = sorted({t["ds"] for t in full})
    lpL, lwid = l_prior(full, ds_names)
    tr = V1.first_per_anat(full, a.limit_per_anat); ref = V1.first_per_anat(V1.load_trees("sel_ref"), a.limit_per_anat)
    assert not {t["uid"] for t in tr} & {t["uid"] for t in ref} and {t["ds"] for t in ref} <= set(ds_names)
    ev_tr = build_events2(tr, kmax, ds_names); ev_ref = build_events2(ref, kmax, ds_names); n_ev = len(ev_tr["typ"])
    cnt = lambda ev, t: int((ev["typ"] == t).sum()); shal = lambda ev: int((ev["depth"] <= SHALLOW).sum())
    print(f"训练树 {len(tr)}（事件 {n_ev}：u {cnt(ev_tr, 0)} / k {cnt(ev_tr, 1)} / 分裂 {cnt(ev_tr, 2)}；浅层头 {shal(ev_tr)}）；sel_ref {len(ref)} 棵（事件 {len(ev_ref['typ'])}）；"
          f"K_max = {kmax}；建表 {time.time() - t_start:.1f}s", flush=True)
    cfg = dict(n_an=len(C1.AN_ORDER), n_ds=len(ds_names), kmax=kmax, width=a.width, depth=a.depth, loga_max=LOGA_MAX, dep_oh=DEP_OH, shallow_max_depth=SHALLOW)
    torch.manual_seed(a.seed); random.seed(a.seed); model = make_model2(cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr); rng = np.random.default_rng([a.seed, 1])
    spe = math.ceil(n_ev / a.batch); total = a.max_epochs * spe; st = dict(epoch=0, step=0, best=None, best_epoch=0, bad=0, done=False)
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False); assert ck["cfg"] == cfg
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); st = ck["state"]
        rng.bit_generator.state = ck["rng_np"]; torch.set_rng_state(ck["rng_torch"]); random.setstate(ck["rng_py"])
        print(f"续训：从第 {st['epoch']} 轮（步 {st['step']}）接着跑", flush=True)
    npar = sum(p.numel() for p in model.parameters())
    if not (out / "config.json").exists() or not a.resume:
        (out / "config.json").write_text(json.dumps(dict(
            section="EXPERIMENT_LOG §82.42.69 第 1c 步（叶预算分裂拓扑先验 v2）", cfg=cfg, n_params=npar, ds_names=ds_names, an_order=list(C1.AN_ORDER),
            args={k: str(v) for k, v in vars(a).items()}, n_train_tree=len(tr), n_train_event=n_ev, n_train_event_u=cnt(ev_tr, 0), n_train_event_k=cnt(ev_tr, 1),
            n_train_event_split=cnt(ev_tr, 2), n_train_event_shallow=shal(ev_tr), n_ref_tree=len(ref), n_ref_event=int(len(ev_ref["typ"])), steps_per_epoch=spe,
            L_prior=dict(edges=C2.EDGES.tolist(), logp=lpL.tolist(), rule="训练集经验频率 + 每桶 0.5 伪计数；行 0 = 全体，行 i = 数据集 ds_names[i − 1]；桶内整数均匀"),
            bank=str(V1.BANK), split=str(C1.SPLIT), commit=V1.commit_hash(), cmd=" ".join(sys.argv), device=str(dev), gpu=V1.GPU,
            time=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1, ensure_ascii=False))
    fh = open(out / "train_log.jsonl", "a"); log = lambda **kw: (fh.write(json.dumps(kw, ensure_ascii=False) + "\n"), fh.flush())
    log(kind="start", pid=os.getpid(), time=time.strftime("%Y-%m-%d %H:%M:%S"), n_params=npar, resume_epoch=st["epoch"], device=str(dev))
    Ttr = {k: torch.as_tensor(v, device=dev) for k, v in ev_tr.items() if k != "tree"}
    ia = {an: np.array([i for i, t in enumerate(ref) if t["an"] == an]) for an in C1.AN_ORDER}
    extra = dict(lpL=lpL, lwid=lwid, ds_names=ds_names, an_order=list(C1.AN_ORDER))
    while not st["done"] and st["epoch"] < a.max_epochs:
        model.train(); perm = torch.as_tensor(rng.permutation(n_ev), device=dev); acc = 0.0; t0 = time.time()
        for s in range(0, n_ev, a.batch):
            idx = perm[s:s + a.batch]; c = {k: v[idx] for k, v in Ttr.items()}
            lr = a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + math.cos(math.pi * min(1.0, st["step"] / total)))
            for g in opt.param_groups:
                g["lr"] = lr
            loss = -event_logp2(model, c).mean()
            if not torch.isfinite(loss):
                log(kind="stop", step=st["step"], reason="损失非有限"); raise SystemExit("损失非有限")
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); st["step"] += 1; acc += float(loss) * len(idx)
        st["epoch"] += 1; t_ep = time.time() - t0
        m64 = copy.deepcopy(model).double().eval(); bits = tree_bits2(m64, ev_ref, len(ref), dev); mb = float(bits.mean())
        by = {an: round(float(bits[ia[an]].mean()), 2) for an in C1.AN_ORDER if len(ia[an])}
        if st["best"] is None or mb < st["best"] - 1e-9:
            st.update(best=mb, best_epoch=st["epoch"], bad=0)
            V1.atomic_save(dict(cfg=cfg, model=model.state_dict(), epoch=st["epoch"], step=st["step"], sel_ref_bits_per_tree=mb, **extra), out / "best.pt")
        else:
            st["bad"] += 1
        if st["bad"] >= a.patience:
            st["done"] = True
        V1.atomic_save(dict(cfg=cfg, model=model.state_dict(), opt=opt.state_dict(), state=st, rng_np=rng.bit_generator.state, rng_torch=torch.get_rng_state(),
                            rng_py=random.getstate(), args=vars(a), **extra), out / "last.pt")
        log(kind="epoch", epoch=st["epoch"], step=st["step"], lr=lr, train_nat_per_event=acc / n_ev, sel_ref_bits_per_tree=mb, sel_ref_by_anat=by,
            best=st["best"], best_epoch=st["best_epoch"], bad=st["bad"], sec_epoch=round(t_ep, 2), elapsed=round(time.time() - t_start, 1))
        print(f"轮 {st['epoch']:3d} 步 {st['step']:6d} lr {lr:.2e} 训练 {acc / n_ev:.4f} nat/事件  sel_ref {mb:.2f} bit/树（最优 {st['best']:.2f} @ {st['best_epoch']}）"
              f"  {t_ep:.1f}s", flush=True)
    log(kind="stop", reason="早停" if st["done"] else "到达最大轮数", epoch=st["epoch"], best_epoch=st["best_epoch"], best=st["best"],
        elapsed=round(time.time() - t_start, 1))
    write_bits2(out, ref, ev_ref, dev, ds_names, lpL, lwid)
    print(f"结束：最优轮 {st['best_epoch']}，sel_ref {st['best']:.2f} bit/树（给定 L），用时 {time.time() - t_start:.0f}s", flush=True)


def write_bits2(out, ref, ev_ref, dev, ds_names, lpL, lwid):
    m64, ck = load_ckpt2(out / "best.pt", dev); bt = tree_bits2(m64, ev_ref, len(ref), dev)
    rows = {}
    for t, b in zip(ref, bt):
        L = n_leaves(t["nchild"]); bl = bits_L(L, ds_names.index(t["ds"]), lpL, lwid)
        rows[t["uid"]] = dict(an=t["an"], ds=t["ds"], nb=t["N"], L=L, bits_topo_given_L=float(b), bits_L=bl, bits_total=float(b) + bl)
    g12 = json.loads(V1.G12BITS.read_text())["rows"] if V1.G12BITS.exists() else {}
    agg = lambda v, nb: dict(mean=float(np.mean(v)), median=float(np.median(v)), per_branch=float(np.sum(v) / np.sum(nb)))

    def block(us):
        nb = np.array([rows[u]["nb"] for u in us]); d = dict(n_tree=len(us))
        for k in ("bits_topo_given_L", "bits_L", "bits_total"):
            d["v2_" + k] = agg(np.array([rows[u][k] for u in us]), nb)
        if all(u in g12 for u in us):
            gt = np.array([g12[u]["bits_topo"] for u in us]); gn = np.array([g12[u]["bits_N"] for u in us]); vt = np.array([rows[u]["bits_total"] for u in us])
            d["G12_bits_topo_given_N"] = agg(gt, nb); d["G12_bits_N"] = agg(gn, nb); d["G12_bits_total"] = agg(gt + gn, nb)
            d["paired_total_v2_minus_G12"] = dict(mean=float(np.mean(vt - gt - gn)), median=float(np.median(vt - gt - gn)), frac_v2_lower=float(np.mean(vt < gt + gn)))
        return d
    by = {an: block([u for u, r in rows.items() if r["an"] == an]) for an in C1.AN_ORDER if any(r["an"] == an for r in rows.values())}
    res = dict(note="sel_ref 逐树负对数似然，bit / 树。v2_bits_topo_given_L = −log2 p(兄弟有序森林 | 解剖, 数据集, L)，L = 真实叶数，精确值"
                    "（分支数 N 不给定、是模型生成的一部分）；v2_bits_L = 独立版的 −log2 p(L | 数据集)（log L 桶 + 桶内均匀）；v2_bits_total = 两者之和 = −log2 p(树 | 数据集)，精确值。"
                    "G12_bits_topo_given_N = G1.2 的 −log2 p_AR(子数序列 | 解剖, 数据集, N)（N = 真实分支数，自回归不强制 Σ 子数 = N）；G12_bits_N = −log2 p(N | 数据集)；"
                    "G12_bits_total = 两者之和（对 G1.2 自身的码长是上界一侧）。给定 L 与给定 N 的条件不同，只有 total 一栏是同口径（都 = 整棵树的码长）。"
                    "两个检查点都按 sel_ref 似然选；似然不作选择依据（预登记）。per_branch = 总 bit ÷ 总分支数。",
               ckpt=str(out / "best.pt"), ckpt_sha256=V1.sha256(out / "best.pt"), best_epoch=int(ck["epoch"]), all=block(list(rows)), by_anat=by, rows=rows,
               time=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "bits_sel_ref.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    d = res["all"]
    print("sel_ref bit / 树：v2 给定 L %.2f，L 先验 %.2f，合计 %.2f" % (d["v2_bits_topo_given_L"]["mean"], d["v2_bits_L"]["mean"], d["v2_bits_total"]["mean"])
          + ("｜G1.2 给定 N %.2f，N 先验 %.2f，合计 %.2f" % (d["G12_bits_topo_given_N"]["mean"], d["G12_bits_N"]["mean"], d["G12_bits_total"]["mean"]) if "G12_bits_total" in d else ""))
    for an, d in by.items():
        print(f"  {an:10s} n={d['n_tree']:3d} v2 {d['v2_bits_topo_given_L']['mean']:.1f} + {d['v2_bits_L']['mean']:.1f} = {d['v2_bits_total']['mean']:.1f}"
              + (f" | G1.2 {d['G12_bits_topo_given_N']['mean']:.1f} + {d['G12_bits_N']['mean']:.1f} = {d['G12_bits_total']['mean']:.1f}" if "G12_bits_total" in d else ""), flush=True)


# ------------------------------------------------------------------------------------------------
# sample
# ------------------------------------------------------------------------------------------------
@torch.no_grad()
def sample_once(model, jobs, tries, seed, caps, lpL, lwid):
    """一次尝试：jobs = [dict(ai, di, i, an, L 或 None)] → 每个作业 dict 或 None（超上限）。逐层成批（跨树）。"""
    dev = next(model.parameters()).device; K = model.kmax; T = len(jobs)
    cap = np.array([int(math.floor(caps[j["an"]])) for j in jobs], np.int64); rngs = [np.random.default_rng([seed, j["ai"], j["i"], int(t)]) for j, t in zip(jobs, tries)]
    Ls = np.zeros(T, np.int64); bL = np.zeros(T)
    for x, (j, r) in enumerate(zip(jobs, rngs)):
        if j.get("L") is not None:
            Ls[x] = j["L"]
        else:
            b = int(r.choice(C2.NBUCKET, p=np.exp(lpL[j["di"] + 1]))); Ls[x] = int(r.integers(C2.EDGES[b], C2.EDGES[b + 1])); bL[x] = bits_L(int(Ls[x]), j["di"], lpL, lwid)
    W = cap + 1; uoff = np.concatenate([[0], np.cumsum(3 * W)]); Uf = np.concatenate([r.random(3 * w) for r, w in zip(rngs, W)])
    off = np.concatenate([[0], np.cumsum(W)]); ncf = np.zeros(off[-1], np.int64); gpf = np.zeros(off[-1], np.int64)
    AI = np.array([j["ai"] for j in jobs], np.int64); DI = np.array([j["di"] for j in jobs], np.int64)
    logp = np.zeros(T); alive = np.ones(T, bool); nxt = np.ones(T, np.int64)
    t = np.arange(T); p = np.zeros(T, np.int64); m = Ls.copy(); dep = np.zeros(T, np.int64); mpar = Ls.copy(); chn = np.zeros(T, np.int64)

    def run(r, typ=0, kn=None, j=None, R=None):
        z = np.zeros(len(r), np.int64)
        c = dict(typ=np.full(len(r), typ, np.int64), m=m[r], depth=dep[r], mpar=mpar[r], chain=chn[r], ai=AI[t[r]], di=DI[t[r]],
                 kn=z if kn is None else kn, j=z if j is None else j, R=z if R is None else R)
        return model_out(model, {k: torch.as_tensor(v, device=dev) for k, v in c.items()})

    while len(t):
        n_ = len(t); k = np.zeros(n_, np.int64); vr = p == 0
        ev = np.nonzero(~(vr & (m == 1)))[0]; u = np.zeros(n_, np.int64); u[vr & (m == 1)] = 1      # 虚根 L = 1：唯一的根确定
        if len(ev):
            rho, pil, _, _ = run(ev); lq = F.logsigmoid(rho.double()).cpu().numpy(); lr_ = F.logsigmoid(-rho.double()).cpu().numpy()
            uu = (Uf[uoff[t[ev]] + p[ev]] < np.exp(lq)).astype(np.int64); u[ev] = uu; np.add.at(logp, t[ev], np.where(uu == 1, lq, lr_))
        k[u == 1] = 1                                                                  # 延续（含 L = 1 的虚根）：唯一子结点
        if len(ev):
            s3 = np.nonzero((uu == 0) & (m[ev] >= 3))[0]
            if len(s3):
                kal = np.minimum(m[ev][s3], K); ar = torch.arange(2, K + 1, device=dev)
                lsm = torch.log_softmax(pil[s3].double().masked_fill(ar[None] > torch.as_tensor(kal, device=dev)[:, None], float("-inf")), -1).cpu().numpy()
                cdf = np.cumsum(np.exp(lsm), 1); rr = ev[s3]; uk = Uf[uoff[t[rr]] + W[t[rr]] + p[rr]]
                kk = np.minimum(2 + (cdf < uk[:, None]).sum(1), kal); k[rr] = kk; np.add.at(logp, t[rr], lsm[np.arange(len(rr)), kk - 2])
        k[(u == 0) & (m == 2)] = 2                                                     # m = 2、不延续 → 两个叶，确定
        ncf[off[t] + p] = k
        ck = np.cumsum(k) - k; first = np.r_[True, t[1:] != t[:-1]]; base = np.maximum.accumulate(np.where(first, ck, 0))
        fc = nxt[t] + ck - base; np.add.at(nxt, t, k)
        dead = nxt - 1 > cap; newly = dead & alive; alive &= ~dead
        keep = alive[t]
        if newly.any():                                                                # 超上限的树：本层起丢掉
            t, p, m, dep, mpar, chn, k, u, fc = t[keep], p[keep], m[keep], dep[keep], mpar[keep], chn[keep], k[keep], u[keep], fc[keep]
            n_ = len(t)
            if not n_:
                break
        R = m.copy(); kmx = int(k.max()) if n_ else 0; M = np.zeros((n_, max(kmx, 1)), np.int64)
        for j in range(1, kmx):                                                        # 多子结点的分裂（叶预算）
            act = k > j; free = R - (k - j + 1)
            M[act & (free == 0), j - 1] = 1
            dr = np.nonzero(act & (free >= 1))[0]
            if len(dr):
                _, _, la, lb = run(dr, 2, k[dr], np.full(len(dr), j, np.int64), R[dr])
                us = Uf[uoff[t[dr]] + 2 * W[t[dr]] + fc[dr] + j - 1]
                x, lpx = V1.bb_sample(free[dr], np.exp(la.double().cpu().numpy()), np.exp(lb.double().cpu().numpy()), us)
                M[dr, j - 1] = x + 1; np.add.at(logp, t[dr], lpx)
            R[act] -= M[act, j - 1]
        h = np.nonzero(k >= 2)[0]; M[h, k[h] - 1] = R[h]
        h1 = np.nonzero(k == 1)[0]; M[h1, 0] = m[h1]                                   # 单子：继承全部叶
        rep = np.repeat(np.arange(n_), k); slot = np.arange(len(rep)) - np.repeat(np.cumsum(k) - k, k)
        cm = M[rep, slot]; assert (cm >= 1).all()
        ct, cp = t[rep], fc[rep] + slot; gpf[off[ct] + cp] = p[rep]
        cch = np.where((k[rep] == 1) & (p[rep] > 0), chn[rep] + 1, 0)                 # 单子链长：根与多子结点的子结点为 0
        t, p, m, dep, mpar, chn = ct, cp, cm, dep[rep] + 1, m[rep], cch
    out = []
    for x in range(T):
        if not alive[x]:
            out.append(None); continue
        N = int(nxt[x] - 1); nc = ncf[off[x]:off[x] + N + 1].copy(); gp = gpf[off[x]:off[x] + N + 1].copy()
        out.append(dict(nchild=nc, gpar=gp, N=N, L=int(Ls[x]), logp=float(logp[x]), bits_L=float(bL[x])))
    return out


def sample_all(model, jobs, seed, caps, lpL, lwid, max_tries=200):
    res = [None] * len(jobs); tries = np.zeros(len(jobs), np.int64); pend = list(range(len(jobs)))
    while pend:
        got = sample_once(model, [jobs[j] for j in pend], [tries[j] for j in pend], seed, caps, lpL, lwid); nxt = []
        for j, r in zip(pend, got):
            if r is not None:
                r["n_reject"] = int(tries[j]); res[j] = r
            else:
                tries[j] += 1
                if tries[j] >= max_tries:
                    res[j] = dict(error=f"连续 {max_tries} 次超过分支数上限", n_reject=int(tries[j]))
                else:
                    nxt.append(j)
        pend = nxt
    return res


def cmd_sample(a):
    import g0_common as G
    t_start = time.time(); dev = torch.device("cuda:0" if V1.GPU is not None else "cpu"); torch.set_num_threads(a.threads)
    model, ck = load_ckpt2(a.ckpt, dev); ds_names = ck["ds_names"]; lpL, lwid = ck["lpL"], ck["lwid"]
    caps = {an: v["cap"] for an, v in json.loads(CAPF.read_text())["by_anat"].items()}
    sym = Path(a.out) / "symbols"; sym.mkdir(parents=True, exist_ok=True); jobs, skipped = [], []
    for ai, an in enumerate(C1.AN_ORDER):
        dl = [d for d, c in G.strata(an, "sel_ref") for _ in range(c)]
        for i, ds in enumerate(dl[:a.limit] if a.limit else dl):
            f = V1.G12T1 / f"tau_{an}_t1_{i:04d}.npz"
            if not f.exists():
                skipped.append(dict(an=an, i=i, why="缺 G1.2 文件")); continue
            z = np.load(f)
            if "error" in z.files:
                skipped.append(dict(an=an, i=i, why=str(z["error"]))); continue
            jb = dict(an=an, ai=ai, i=i, ds=ds, di=ds_names.index(ds), src=str(f), N_g12=len(z["nchild"]) - 1, L_g12=n_leaves(z["nchild"]))
            jb["L"] = jb["L_g12"] if a.variant == "primary" else None
            jobs.append(jb)
    print(f"作业 {len(jobs)}（{a.variant}），跳过 {len(skipped)}", flush=True)
    t0 = time.time(); res = sample_all(model, jobs, a.seed, caps, lpL, lwid, a.max_tries); t_samp = time.time() - t0
    ok = [(jb, r) for jb, r in zip(jobs, res) if "error" not in r]; failed = [dict(an=jb["an"], i=jb["i"], n_reject=r["n_reject"]) for jb, r in zip(jobs, res) if "error" in r]
    kmax = model.kmax; trees = []
    for jb, r in ok:                                                                   # 核对：Σ 子数 = N、gpar 合规、叶数 = L、可换回码流编号
        nc = r["nchild"]; assert int(nc.sum()) == r["N"] and len(nc) == r["N"] + 1 and nc[0] >= 1 and r["N"] <= caps[jb["an"]]
        assert np.array_equal(r["gpar"][1:], np.repeat(np.arange(r["N"] + 1), nc)) and n_leaves(nc) == r["L"]
        C1.gen_to_stream(nc); trees.append(dict(nchild=nc, ai=jb["ai"], ds=jb["ds"]))
    ev = build_events2(trees, kmax, ds_names); bt = tree_bits2(model, ev, len(trees), dev); bs = np.array([-r["logp"] / LN2 for _, r in ok])
    dmax = float(np.max(np.abs(bt - bs))) if len(ok) else 0.0; assert dmax < 1e-6, f"采样累计与教师强制的对数概率不一致：{dmax}"
    for (jb, r), b in zip(ok, bt):
        f = sym / f"tau_{jb['an']}_tp_{jb['i']:04d}.npz"; tmp = Path(str(f)[:-4] + ".tmp.npz")
        np.savez_compressed(tmp, nchild=r["nchild"].astype(np.int16), gpar=r["gpar"].astype(np.int32), N=np.array(r["N"]), L=np.array(r["L"]),
                            logp_topo=np.array(-b), bits_topo=np.array(b), logp_unit=np.array("bit"), bits_L=np.array(r["bits_L"]), n_reject=np.array(r["n_reject"]),
                            an=np.array(jb["an"]), ds=np.array(jb["ds"]), seed=np.array([a.seed, jb["ai"], jb["i"], r["n_reject"]]), variant=np.array(a.variant),
                            L_src=np.array(jb["src"] if a.variant == "primary" else "p(L | 数据集)"))
        os.replace(tmp, f)
    for x in failed:                                                                   # 失败的序号也落盘（同 G1.2：error 字段），评估时跳过
        f = sym / f"tau_{x['an']}_tp_{x['i']:04d}.npz"; tmp = Path(str(f)[:-4] + ".tmp.npz")
        np.savez(tmp, error=np.array("连续 %d 次超过分支数上限" % a.max_tries), n_reject=np.array(x["n_reject"])); os.replace(tmp, f)
    by = {}
    for an in C1.AN_ORDER:
        rs = [(jb, r) for jb, r in zip(jobs, res) if jb["an"] == an]
        if rs:
            g = [(jb, r) for jb, r in rs if "error" not in r]; rej = sum(r["n_reject"] for _, r in rs)
            by[an] = dict(n=len(rs), n_failed=len(rs) - len(g), n_reject_total=int(rej), reject_rate=float(rej / (rej + len(g))) if g else None,
                          L_median=float(np.median([r["L"] for _, r in g])) if g else None, N_median=float(np.median([r["N"] for _, r in g])) if g else None,
                          N_g12_median=float(np.median([jb["N_g12"] for jb, _ in rs])), N_rel_diff_median=float(np.median([abs(r["N"] - jb["N_g12"]) / max(1, jb["N_g12"]) for jb, r in g])) if g else None)
    meta = dict(section="EXPERIMENT_LOG §82.42.69 第 1c 步", variant=a.variant, ckpt=str(a.ckpt), ckpt_sha256=V1.sha256(a.ckpt), ckpt_epoch=int(ck["epoch"]), seed=a.seed, tau=1.0,
                L_source=("G1.2 τ1 同序号样本实际生成的树的叶数（" + str(V1.G12T1) + "）") if a.variant == "primary" else "p(L | 数据集)（log L 桶 + 桶内均匀，训练集频率）",
                ds_rule="g0_common.strata(an, 'sel_ref') 展开（= g12_sample.py 的作业表）", cap=str(CAPF), max_tries=a.max_tries, n_jobs=len(jobs), n_failed=len(failed),
                failed=failed, skipped=skipped, by_anat=by, max_abs_bits_diff_sample_vs_teacher=dmax, sec_sample=round(t_samp, 2), sec_total=round(time.time() - t_start, 2),
                cmd=" ".join(sys.argv), commit=V1.commit_hash(), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    (Path(a.out) / "sampler.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("skipped", "failed")}, ensure_ascii=False, indent=1), flush=True)


# ------------------------------------------------------------------------------------------------
# eval（复用 v1 的 cmd_eval：TP 臂 = 本模型）+ 追加读数
# ------------------------------------------------------------------------------------------------
def cmd_eval(a):
    V1.cmd_eval(argparse.Namespace(sym=a.sym, out=a.out, gpu=None))
    r = json.loads(Path(a.out).read_text())
    r["_meta"]["arm_TP"] = f"拓扑先验 v2（叶预算分裂，§82.42.69 第 1c 步），{a.variant} 版；符号 {a.sym}"
    if a.variant != "primary":
        r["_adopt"]["verdict_not_applicable"] = r["_adopt"].pop("verdict"); r["_adopt"]["note"] = "独立版（L ~ p(L | 数据集)）按预登记不进采用规则，上面的规则计算仅供参考"
    summ = {}
    for an in C1.AN_ORDER:
        summ[an] = {arm: dict(L1_1NNA=r[an][arm]["L1_1NNA"]["acc"] if "L1_1NNA" in r[an][arm] else None, unary_pct=r[an][arm]["nch_pct"][1],
                              depth1_share=r["_asym"]["by_anat"][an][arm]["bydepth"].get("1"), depth2_share=r["_asym"]["by_anat"][an][arm]["bydepth"].get("2"),
                              main_share=r["_asym"]["by_anat"][an][arm]["main_share"], N_median=r[an][arm]["N"][1])
                     for arm in ("real", "real2", "G12_t1", "TP")}
    r["_v2_summary"] = dict(note="unary_pct = 子数为 1 的结点占比（%）；depth1_share / depth2_share = g5_topo_asym 逐代最大子树占比（第 1 / 2 代，按树平均取中位）；"
                                 "main_share = 主分叉大子树占比 p10 / p50 / p90；TP = v2", by_anat=summ)
    Path(a.out).write_text(json.dumps(r, indent=1, ensure_ascii=False))
    print(f"\n{'解剖':10s} 单子 %（真实｜G1.2 τ1｜v2）   第 1 代占比（真实｜G1.2｜v2）   主分叉中位（真实｜G1.2｜v2）")
    for an, d in summ.items():
        print(f"{an:10s} {d['real']['unary_pct']:5.2f}｜{d['G12_t1']['unary_pct']:5.2f}｜{d['TP']['unary_pct']:5.2f}     "
              f"{d['real']['depth1_share']}｜{d['G12_t1']['depth1_share']}｜{d['TP']['depth1_share']}     "
              f"{d['real']['main_share'][1]}｜{d['G12_t1']['main_share'][1]}｜{d['TP']['main_share'][1]}")


# ------------------------------------------------------------------------------------------------
# diag（描述性，只读 best.pt 与样本）
# ------------------------------------------------------------------------------------------------
@torch.no_grad()
def cmd_diag(a):
    """① u 的校准：真实 sel_ref 的 u 事件上，模型 P(u = 1) 均值 vs 实测（按 m = 1 / m ≥ 2 分开）；单子结点占比 真实 vs v2 样本。
    ② k 的校准（k = 2、3）。③ 二分裂（k = 2）给定真实上下文时，模型预测的「大子树叶数占比」期望 vs 实测，按深度 / 叶预算分档（单位 = 叶）。"""
    from scipy.special import gammaln
    dev = torch.device("cpu"); torch.set_num_threads(16); model, ck = load_ckpt2(a.ckpt, dev); ds_names = ck["ds_names"]; K = model.kmax
    ref = V1.load_trees("sel_ref"); ev = build_events2(ref, K, ds_names); an_of = np.array([t["ai"] for t in ref])[ev["tree"]]
    rho, pil, la, lb = model_out(model, V1.to_t(ev, slice(None), dev))
    Pu = torch.sigmoid(rho.double()).numpy(); kal = torch.as_tensor(np.where(ev["typ"] == 1, ev["kallow"], 2))
    Pk = torch.softmax(pil.double().masked_fill(torch.arange(2, K + 1)[None] > kal[:, None], float("-inf")), -1).numpy()
    A, Bb = np.exp(la.double().numpy()), np.exp(lb.double().numpy())
    s = np.nonzero((ev["typ"] == 2) & (ev["kn"] == 2))[0]; fr = ev["free"][s]; Mm = ev["R"][s]
    L_ = fr + 1; off = np.cumsum(L_) - L_; seg = np.repeat(np.arange(len(s)), L_); x = (np.arange(int(L_.sum())) - np.repeat(off, L_)).astype(np.float64)
    f, a_, b_ = fr[seg].astype(np.float64), A[s][seg], Bb[s][seg]
    lp = gammaln(f + 1) - gammaln(x + 1) - gammaln(f - x + 1) + gammaln(x + a_) + gammaln(f - x + b_) - gammaln(f + a_ + b_) - gammaln(a_) - gammaln(b_) + gammaln(a_ + b_)
    Md = Mm[seg].astype(np.float64); sh = np.maximum(x + 1, Md - x - 1) / Md; e_model = np.add.reduceat(np.exp(lp) * sh, off)
    m1 = ev["y"][s] + 1; obs = np.maximum(m1, Mm - m1) / Mm; dep = ev["depth"][s]; mm = ev["m"][s]; ans = an_of[s]
    dbin = lambda d: "1" if d == 1 else "2" if d == 2 else "3" if d == 3 else "4–6" if d <= 6 else "≥7"
    zbin = lambda n: "3–9" if n < 10 else "10–49" if n < 50 else "50–199" if n < 200 else "≥200"
    out = dict(note=cmd_diag.__doc__, ckpt=str(a.ckpt), by_anat={})
    for ai, an in enumerate(C1.AN_ORDER):
        d = {}
        rows = {}
        for arm, trees in (("real", [t["nchild"] for t in ref if t["an"] == an]),
                           ("v2", [np.load(f)["nchild"].astype(np.int64) for f in sorted(glob.glob(str(Path(a.sym) / f"tau_{an}_tp_*.npz"))) if "error" not in np.load(f).files])):
            n1 = tot = n1leaf = 0
            for nc in trees:
                _, _, _, leaf, _ = tree_struct2(nc); k = nc[1:]; n1 += int((k == 1).sum()); n1leaf += int(((k == 1) & (leaf[1:] == 1)).sum()); tot += len(k)
            rows[arm] = dict(n_tree=len(trees), unary_pct=round(100 * n1 / tot, 2), unary_with_1leaf_pct=round(100 * n1leaf / tot, 2))
        d["unary"] = rows
        mu = (ev["typ"] == 0) & (an_of == ai)
        d["u_calib"] = {nm: dict(model=round(float(Pu[mu & cond].mean()), 4), real=round(float(ev["y"][mu & cond].mean()), 4), n=int((mu & cond).sum()))
                        for nm, cond in (("m=1", ev["m"] == 1), ("m≥2", ev["m"] >= 2), ("depth≤2", ev["depth"] <= SHALLOW)) if (mu & cond).any()}
        mk = (ev["typ"] == 1) & (an_of == ai)
        d["k_calib"] = {f"k{k}": dict(model=round(float(Pk[mk, k - 2].mean()), 4), real=round(float((ev["y"][mk] == k).mean()), 4)) for k in (2, 3)} if mk.any() else {}
        g = ans == ai
        for name, keyf, keys, src in (("binary_share_by_depth", dbin, ("1", "2", "3", "4–6", "≥7"), dep), ("binary_share_by_leafbudget", zbin, ("3–9", "10–49", "50–199", "≥200"), mm)):
            lab = np.array([keyf(v) for v in src[g]]) if g.any() else np.array([])
            d[name] = {k: dict(n=int((lab == k).sum()), obs=round(float(obs[g][lab == k].mean()), 3), model=round(float(e_model[g][lab == k].mean()), 3))
                       for k in keys if (lab == k).sum() >= 5}
        out["by_anat"][an] = d
        print(f"== {an}  单子 % 真实 {rows['real']['unary_pct']} v2 {rows['v2']['unary_pct']}；u 校准（模型 / 实测）："
              + "  ".join(f"{k} {v['model']}/{v['real']}" for k, v in d["u_calib"].items()) + "；k 校准：" + "  ".join(f"{k} {v['model']}/{v['real']}" for k, v in d["k_calib"].items()))
        print(f"   二分裂大子树叶占比 按深度（实测 / 模型期望）：" + "  ".join(f"{k}: {v['obs']}/{v['model']} (n={v['n']})" for k, v in d["binary_share_by_depth"].items()))
        print(f"   二分裂大子树叶占比 按叶预算（实测 / 模型期望）：" + "  ".join(f"{k}: {v['obs']}/{v['model']} (n={v['n']})" for k, v in d["binary_share_by_leafbudget"].items()))
    out["slot_order_depth1"] = slot_order_depth1()
    out["time"] = time.strftime("%Y-%m-%d %H:%M:%S"); out["cmd"] = " ".join(sys.argv)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))


def slot_order_depth1():
    """④（描述性，只读数据）第 1 代二分裂（深度 1、恰 2 子）的槽位顺序：槽 1 叶占比 f = m_1 / m 的分位数、槽 1 更大的比例、|f − 0.5| < 0.05 的比例；
    再对这些事件拟合**一个**共享的 Beta-Binomial（2 个参数，最大似然），看这一族分布在槽位顺序下能给出的「大子树叶占比」期望 vs 实测。
    用 G1.2 训练集（split.json 的 train，模型实际拟合的数据）与 sel_ref 两份。"""
    from scipy.optimize import minimize
    from scipy.special import gammaln
    def lbbn(x, f, A, B):
        return gammaln(f + 1) - gammaln(x + 1) - gammaln(f - x + 1) + gammaln(x + A) + gammaln(f - x + B) - gammaln(f + A + B) - gammaln(A) - gammaln(B) + gammaln(A + B)
    res = {}
    for part in ("train", "sel_ref"):
        trees = V1.load_trees(part); res[part] = {}
        for an in C1.AN_ORDER:
            m1s, ms = [], []
            for t in (t for t in trees if t["an"] == an):
                nc = t["nchild"]; gp, start, depth, leaf, _ = tree_struct2(nc)
                for p in np.nonzero((depth == 1) & (nc == 2))[0]:
                    m1s.append(int(leaf[start[p]])); ms.append(int(leaf[p]))
            if len(ms) < 10:
                continue
            m1, m = np.array(m1s), np.array(ms); f = m1 / m; x = (m1 - 1).astype(float); fr = (m - 2).astype(float); ok = fr >= 1
            nll = lambda th: -float(lbbn(x[ok], fr[ok], math.exp(th[0]), math.exp(th[1])).sum())
            th = minimize(nll, np.zeros(2), method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000)).x; A, B = math.exp(th[0]), math.exp(th[1])
            ex = []
            for mm, ff in zip(m[ok], fr[ok]):
                xs = np.arange(int(ff) + 1); pm = np.exp(lbbn(xs.astype(float), ff, A, B)); ex.append(float((pm * np.maximum(xs + 1, mm - xs - 1) / mm).sum()))
            res[part][an] = dict(n=int(len(m)), slot1_frac_q=[round(float(np.percentile(f, q)), 3) for q in (10, 25, 50, 75, 90)],
                                 p_slot1_larger=round(float(np.mean(m1 > m - m1)), 3), p_near_half=round(float(np.mean(np.abs(f - 0.5) < 0.05)), 3),
                                 obs_max_share=round(float(np.mean(np.maximum(m1, m - m1)[ok] / m[ok])), 3), single_bb_alpha=round(A, 3), single_bb_beta=round(B, 3),
                                 single_bb_expected_max_share=round(float(np.mean(ex)), 3))
            print(f"   ④ {part:7s} {an:10s} 第 1 代二分裂 n={len(m)} 槽 1 叶占比 p10/25/50/75/90 {res[part][an]['slot1_frac_q']} 槽 1 更大 {res[part][an]['p_slot1_larger']} "
                  f"|f−0.5|<0.05 {res[part][an]['p_near_half']}；单一 BB 最优 α={A:.2f} β={B:.2f} → 期望大占比 {res[part][an]['single_bb_expected_max_share']}（实测 {res[part][an]['obs_max_share']}）")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit"); f.add_argument("--out", default=str(OUT2)); f.add_argument("--limit-per-anat", type=int, default=0)
    f.add_argument("--width", type=int, default=128); f.add_argument("--depth", type=int, default=2); f.add_argument("--batch", type=int, default=8192)
    f.add_argument("--lr", type=float, default=2e-3); f.add_argument("--lr-min", type=float, default=2e-5); f.add_argument("--max-epochs", type=int, default=200)
    f.add_argument("--patience", type=int, default=20); f.add_argument("--seed", type=int, default=0); f.add_argument("--threads", type=int, default=16)
    f.add_argument("--resume", action="store_true"); f.add_argument("--gpu", default=None)
    s = sub.add_parser("sample"); s.add_argument("--ckpt", default=str(OUT2 / "best.pt")); s.add_argument("--variant", default="primary", choices=["primary", "standalone"])
    s.add_argument("--out", default=None); s.add_argument("--limit", type=int, default=0); s.add_argument("--seed", type=int, default=None)
    s.add_argument("--max-tries", type=int, default=200); s.add_argument("--threads", type=int, default=16); s.add_argument("--gpu", default=None)
    e = sub.add_parser("eval"); e.add_argument("--variant", default="primary", choices=["primary", "standalone"]); e.add_argument("--sym", default=None); e.add_argument("--out", default=None)
    e.add_argument("--gpu", default=None)
    d = sub.add_parser("diag"); d.add_argument("--ckpt", default=str(OUT2 / "best.pt")); d.add_argument("--sym", default=str(OUT2 / "gen_tau" / "symbols"))
    d.add_argument("--out", default=str(OUT2 / "diag_train.json"))
    a = ap.parse_args()
    if a.cmd == "sample":
        a.out = a.out or str(OUT2 / ("gen_tau" if a.variant == "primary" else "gen_tau_standalone"))
        a.seed = a.seed if a.seed is not None else (V1.SEED_SAMPLE if a.variant == "primary" else V1.SEED_SAMPLE + 1)
    if a.cmd == "eval":
        a.sym = a.sym or str(OUT2 / ("gen_tau" if a.variant == "primary" else "gen_tau_standalone") / "symbols")
        a.out = a.out or str(OUT2 / ("eval_l1_train.json" if a.variant == "primary" else "eval_l1_train_standalone.json"))
    {"fit": cmd_fit, "sample": cmd_sample, "eval": cmd_eval, "diag": cmd_diag}[a.cmd](a)


if __name__ == "__main__":
    main()
