#!/usr/bin/env python3
"""§82.42.69 第 1b 步（预登记见 EXPERIMENT_LOG §82.42.69「第 1b 步预登记」）：显式拓扑先验——「子树预算分裂」模型。

生成过程（自上而下、广度优先；条件 = 解剖、数据集、总分支数 N）
  虚根（深度 0）要分出 N 个分支。实现上记虚根的预算 n_0 = N + 1，使「待分配的后代数 D = n − 1」对所有结点统一
  （预登记写「虚根的预算 = N」，指它分出去的分支总数 = N）。
  预算 n 的结点：D = n − 1 = 0 → 叶；否则子数 k ~ Cat(π)，只取 1..min(D, K_max)（softmax 在允许范围内重新归一；
  范围只有 {1} 时 k = 1 确定、概率 1）；D 个后代按兄弟槽位顺序分给 k 个子结点：R_1 = D；第 j 槽（j < k）
  m_j − 1 ~ BetaBinomial(free_j, α_j, β_j)，free_j = R_j − (k − j + 1)（剩余数 − 尚待填的槽数，含本槽）；R_{j+1} = R_j − m_j；
  最后一槽取余数 m_k = R_k；free_j = 0 时 m_j = 1 确定。
  给定 N 时，兄弟有序的森林 ↔ 决策序列一一对应，所以 log p(树 | N) = 各决策对数概率之和，是精确值（不是界）。
  K_max = G1.2 训练集（split.json 的 train）里观测到的最大子数（含虚根的根数）。
条件特征：结点 [log n / 8, 深度 / 16, log n_父 / 8, n / n_父] + 解剖 one-hot + 数据集 one-hot；分裂事件另加
  [k / 8, j / 8, (k − j) / 8, log R_j / 8, 1]（子数事件这 5 维为 0）。虚根的 n_父 := n_0；根的 n_父 = n_0。
网络：一个 MLP（缺省 2 × 128，SiLU）→ K_max 个 π logits（k = 1..K_max）与 (log α, log β)（软限幅 ±7）；子数事件用前者，分裂事件用后者。
训练（fit）：训练集 = G1.2 拓扑段的训练集（split.json 的 train；不含 sel_ref）；事件级小批量 Adam（余弦学习率）；每轮在 sel_ref 上算
  精确负对数似然（float64，bit / 树），留最优（best.pt），连续 patience 轮不降即停；可续训状态 last.pt（权重 + 优化器 + 步数 + 随机数）。
  结束时用 best.pt 写 bits_sel_ref.json（逐树 bit，及与 G1.2 的对照）。τ = 1，不调温度。
采样（sample）：sel_ref 每个解剖每个序号 i：N = G1.2 τ = 1 同序号符号文件里的 N（抽 N 那一步的值；含 error 的序号跳过），
  数据集 = 同一作业的分层（g0_common.strata(an, "sel_ref") 展开，与 g12_sample.py 相同）；每棵树独立随机流。
  输出与 G1.2 符号文件同布局：<out>/symbols/tau_<an>_tp_<i>.npz（nchild、gpar、N、logp_topo、bits_topo、n_reject = 0）；
  注意 logp_topo 以 bit 计（log2 p，负数；G1.2 文件里的 logp_topo 是 nat）。
评估（eval）：g5_topo_stats 的 stats / desc / one_nna / js_sig / summarise，参照集与标准化与 g5_topo_stats.main 相同；
  另报 11 个描述量的标准化均差（÷ 该解剖 Train 标准差，即 one_nna 用的 sd）与两样本 KS；按预登记的采用规则给出结论。
只读 Train（bank_R12s_B3/Train、split.json、subsets.json），不读 Val / Test。解释器 nnunet_v4；缺省 CPU（--gpu N 用 GPU）。
用法：
  python experiments/repr/g5_topo_prior.py fit    --out outputs/gen5/topo_prior [--limit-per-anat 20 --max-epochs 3]（后者 = 小批量）
  python experiments/repr/g5_topo_prior.py sample --ckpt outputs/gen5/topo_prior/best.pt --out outputs/gen5/topo_prior/gen_tau
  python experiments/repr/g5_topo_prior.py eval   --sym outputs/gen5/topo_prior/gen_tau/symbols --out outputs/gen5/topo_prior/eval_l1_train.json
"""
import argparse, copy, glob, hashlib, json, math, os, random, subprocess, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g1_common as C1                                                               # noqa: E402

if any(x == "--gpu" or x.startswith("--gpu=") for x in sys.argv):
    GPU = C1.pin_gpu()                                                               # 先绑卡再 import torch
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""; GPU = None
import torch                                                                         # noqa: E402
import torch.nn as nn                                                                # noqa: E402
import torch.nn.functional as F                                                      # noqa: E402

ROOT = C1.ROOT
BANK = ROOT / "outputs/gen4/bank_R12s_B3/Train"
G12T1 = ROOT / "outputs/repr/g1/g12/arm_noro/gen_tau/t1/symbols"                     # G1.2 主臂 τ = 1 的 Train 阶段（sel_ref 分层）符号
G12BITS = ROOT / "outputs/repr/g1/g12/bits_sel_ref.json"
STATS1 = ROOT / "outputs/gen5/topo_stats_train.json"                                 # 第 1 步的落盘结果（G1.2 τ = 1 的分数 = 采用门槛）
OUT = ROOT / "outputs/gen5/topo_prior"
LOGA_MAX = 7.0
SEED_SAMPLE = 20261022
MAIN4 = ("airway", "pulmonary", "coronary", "liver")
LN2 = math.log(2)
COLS = ("tree", "typ", "n", "depth", "npar", "ai", "di", "kn", "j", "R", "free", "kallow", "y")


# ------------------------------------------------------------------------------------------------
# 数据：真实树（生成顺序）→ 决策事件
# ------------------------------------------------------------------------------------------------
def load_trees(part):
    """split.json 的 part（train / sel_ref）→ [dict(uid, an, ai, ds, nchild, gpar, N)]，按 AN_ORDER、再按 split 顺序。"""
    sp = C1.load_split()[part]; out = []
    for ai, an in enumerate(C1.AN_ORDER):
        for u in sp[an]:
            z = np.load(BANK / f"{u}.npz"); assert str(z["anatomy"]) == an
            nc = z["nchild"].astype(np.int64)
            out.append(dict(uid=u, an=an, ai=ai, ds=str(z["ds"]), nchild=nc, gpar=z["gpar"].astype(np.int64), N=len(nc) - 1))
    return out


def first_per_anat(trees, L):
    if not L:
        return trees
    cnt = {}; out = []
    for t in trees:
        if cnt.get(t["an"], 0) < L:
            out.append(t); cnt[t["an"]] = cnt.get(t["an"], 0) + 1
    return out


def tree_struct(nchild):
    """生成顺序的子数（位置 0 = 虚根）→ (gpar, 第一个子结点的位置 start, 深度, 子树大小)。子树大小含自身；虚根 = N + 1。"""
    nc = np.asarray(nchild, np.int64); N = len(nc) - 1
    assert N >= 1 and int(nc.sum()) == N, "子数之和必须等于分支数"
    gp = np.zeros(N + 1, np.int64); gp[1:] = np.repeat(np.arange(N + 1), nc)
    start = 1 + np.cumsum(nc) - nc
    depth = np.zeros(N + 1, np.int64); lev = []; lo, hi = 0, 1
    while True:                                                                      # 广度优先：一层的子结点恰是下一层（连续位置）
        nlo, nhi = int(start[lo]), int(start[hi - 1] + nc[hi - 1])
        if nhi <= nlo:
            break
        depth[nlo:nhi] = depth[lo] + 1; lev.append((nlo, nhi)); lo, hi = nlo, nhi
    assert lev[-1][1] == N + 1
    size = np.ones(N + 1, np.int64)
    for lo, hi in reversed(lev):
        np.add.at(size, gp[lo:hi], size[lo:hi])
    assert size[0] == N + 1
    return gp, start, depth, size


def tree_events(nchild, ai, di, kmax, tree=0):
    """一棵树 → 事件列（int64）。typ 0 = 子数事件（D ≥ 2 的结点；y = k）；typ 1 = 分裂事件（j < k 且 free ≥ 1；y = m_j − 1）。
    确定的决策（D = 1 时 k = 1；free = 0 时 m_j = 1；最后一槽）概率为 1，不产生事件。"""
    nc = np.asarray(nchild, np.int64); N = len(nc) - 1
    gp, start, depth, size = tree_struct(nc)
    D = size - 1; npar = np.empty(N + 1, np.int64); npar[0] = size[0]; npar[1:] = size[gp[1:]]
    p = np.nonzero(D >= 2)[0]; kal = np.minimum(D[p], kmax)
    assert (nc[p] >= 1).all() and (nc[p] <= kal).all(), "子数超出允许范围（K_max 不够）"
    c = np.arange(1, N + 1); q = gp[c]; j = c - start[q] + 1; k = nc[q]
    Sx = np.zeros(N + 2, np.int64); Sx[2:] = np.cumsum(size[1:])                     # Sx[c] = Σ_{1 ≤ i < c} size[i]
    R = D[q] - (Sx[c] - Sx[start[q]]); free = R - (k - j + 1); y = size[c] - 1
    last = j == k
    assert (size[c][last] == R[last]).all(), "最后一槽 ≠ 余数"
    assert (y[(j < k) & (free == 0)] == 0).all()
    s = (j < k) & (free >= 1)
    assert (y[s] >= 0).all() and (y[s] <= free[s]).all()
    npi, ns = len(p), int(s.sum()); ev = {key: np.zeros(npi + ns, np.int64) for key in COLS}
    ev["tree"][:] = tree; ev["typ"][npi:] = 1; ev["ai"][:] = ai; ev["di"][:] = di
    ev["n"][:npi] = size[p]; ev["depth"][:npi] = depth[p]; ev["npar"][:npi] = npar[p]; ev["kallow"][:npi] = kal; ev["y"][:npi] = nc[p]
    qs = q[s]
    ev["n"][npi:] = size[qs]; ev["depth"][npi:] = depth[qs]; ev["npar"][npi:] = npar[qs]; ev["kn"][npi:] = k[s]; ev["j"][npi:] = j[s]
    ev["R"][npi:] = R[s]; ev["free"][npi:] = free[s]; ev["y"][npi:] = y[s]
    return ev


def build_events(trees, kmax, ds_names):
    evs = [tree_events(t["nchild"], t["ai"], ds_names.index(t["ds"]), kmax, i) for i, t in enumerate(trees)]
    return {key: np.concatenate([e[key] for e in evs]) for key in COLS}


# ------------------------------------------------------------------------------------------------
# 模型与精确似然
# ------------------------------------------------------------------------------------------------
class Prior(nn.Module):
    def __init__(self, n_an, n_ds, kmax, width=128, depth=2):
        super().__init__()
        self.n_an, self.n_ds, self.kmax = n_an, n_ds, kmax; L, d = [], 4 + n_an + n_ds + 5
        for _ in range(depth):
            L += [nn.Linear(d, width), nn.SiLU()]; d = width
        self.body = nn.Sequential(*L); self.head = nn.Linear(d, kmax + 2)

    def forward(self, x):
        h = self.head(self.body(x)); K = self.kmax
        return h[:, :K], LOGA_MAX * torch.tanh(h[:, K] / LOGA_MAX), LOGA_MAX * torch.tanh(h[:, K + 1] / LOGA_MAX)


def featurize(c, n_an, n_ds, dtype):
    f = lambda key: c[key].to(dtype)
    n, npar, sp = f("n"), f("npar"), (c["typ"] == 1).to(dtype)
    kn, j, R = f("kn"), f("j"), f("R").clamp(min=1)
    num = torch.stack([torch.log(n) / 8, f("depth") / 16, torch.log(npar) / 8, n / npar], -1)
    spf = torch.stack([kn / 8, j / 8, (kn - j) / 8, torch.log(R) / 8, torch.ones_like(n)], -1) * sp[:, None]
    return torch.cat([num, F.one_hot(c["ai"], n_an).to(dtype), F.one_hot(c["di"], n_ds).to(dtype), spf], -1)


def lbb(x, f, a, b):
    """log BetaBinomial(x; f, a, b)（float64）。"""
    lg = torch.lgamma
    return lg(f + 1) - lg(x + 1) - lg(f - x + 1) + lg(x + a) + lg(f - x + b) - lg(f + a + b) - lg(a) - lg(b) + lg(a + b)


def event_logp(model, c):
    """事件列（torch long）→ 每个事件的对数概率（nat，float64）。"""
    dtype = next(model.parameters()).dtype
    logits, la, lb = model(featurize(c, model.n_an, model.n_ds, dtype))
    pi = c["typ"] == 0; K = model.kmax; one = torch.ones_like(c["y"]); zero = torch.zeros_like(c["y"])
    kal = torch.where(pi, c["kallow"], one); ar = torch.arange(1, K + 1, device=logits.device)
    lsm = torch.log_softmax(logits.double().masked_fill(ar[None] > kal[:, None], float("-inf")), -1)
    lp_pi = lsm.gather(1, (torch.where(pi, c["y"], one) - 1)[:, None])[:, 0]
    lp_bb = lbb(torch.where(pi, zero, c["y"]).double(), torch.where(pi, zero, c["free"]).double(), la.double().exp(), lb.double().exp())
    return torch.where(pi, lp_pi, lp_bb)


def to_t(ev, sl, dev):
    return {k: torch.as_tensor(v[sl], device=dev) for k, v in ev.items() if k != "tree"}


@torch.no_grad()
def tree_bits(model64, ev, n_tree, dev, chunk=200_000):
    """→ 每棵树 −log2 p(树 | 解剖, 数据集, N)（float64 前向）。"""
    m = len(ev["typ"])
    lp = np.concatenate([event_logp(model64, to_t(ev, slice(s, s + chunk), dev)).cpu().numpy() for s in range(0, m, chunk)]) if m else np.zeros(0)
    return -np.bincount(ev["tree"], weights=lp, minlength=n_tree) / LN2


def make_model(cfg):
    return Prior(cfg["n_an"], cfg["n_ds"], cfg["kmax"], cfg["width"], cfg["depth"])


def load_ckpt(path, dev, double=True):
    ck = torch.load(path, map_location="cpu", weights_only=False); m = make_model(ck["cfg"]); m.load_state_dict(ck["model"])
    m = (m.double() if double else m).to(dev).eval()
    return m, ck


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_save(obj, path):
    tmp = Path(str(path) + ".tmp"); torch.save(obj, tmp); os.replace(tmp, path)


def commit_hash():
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------------------------------------
# fit
# ------------------------------------------------------------------------------------------------
def cmd_fit(a):
    t_start = time.time(); dev = torch.device("cuda:0" if GPU is not None else "cpu"); torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    full = load_trees("train"); kmax = int(max(int(t["nchild"].max()) for t in full)); ds_names = sorted({t["ds"] for t in full})
    tr = first_per_anat(full, a.limit_per_anat); ref = first_per_anat(load_trees("sel_ref"), a.limit_per_anat)
    assert not {t["uid"] for t in tr} & {t["uid"] for t in ref} and {t["ds"] for t in ref} <= set(ds_names)
    ev_tr = build_events(tr, kmax, ds_names); ev_ref = build_events(ref, kmax, ds_names); n_ev = len(ev_tr["typ"])
    t_data = time.time() - t_start
    print(f"训练树 {len(tr)}（{sum(t['N'] for t in tr)} 分支，事件 {n_ev}：子数 {int((ev_tr['typ'] == 0).sum())} / 分裂 {int((ev_tr['typ'] == 1).sum())}）；"
          f"sel_ref {len(ref)} 棵（事件 {len(ev_ref['typ'])}）；K_max = {kmax}；数据集 {len(ds_names)}；建表 {t_data:.1f}s", flush=True)
    cfg = dict(n_an=len(C1.AN_ORDER), n_ds=len(ds_names), kmax=kmax, width=a.width, depth=a.depth, loga_max=LOGA_MAX)
    torch.manual_seed(a.seed); random.seed(a.seed); model = make_model(cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr); rng = np.random.default_rng([a.seed, 1])
    spe = math.ceil(n_ev / a.batch); total = a.max_epochs * spe
    st = dict(epoch=0, step=0, best=None, best_epoch=0, bad=0, done=False)
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False); assert ck["cfg"] == cfg
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); st = ck["state"]
        rng.bit_generator.state = ck["rng_np"]; torch.set_rng_state(ck["rng_torch"]); random.setstate(ck["rng_py"])
        print(f"续训：从第 {st['epoch']} 轮（步 {st['step']}）接着跑", flush=True)
    npar = sum(p.numel() for p in model.parameters())
    if not (out / "config.json").exists() or not a.resume:
        (out / "config.json").write_text(json.dumps(dict(
            section="EXPERIMENT_LOG §82.42.69 第 1b 步（子树预算分裂拓扑先验）", cfg=cfg, n_params=npar, ds_names=ds_names, an_order=list(C1.AN_ORDER),
            args={k: str(v) for k, v in vars(a).items()}, n_train_tree=len(tr), n_train_branch=int(sum(t["N"] for t in tr)), n_train_event=n_ev,
            n_train_event_pi=int((ev_tr["typ"] == 0).sum()), n_train_event_split=int((ev_tr["typ"] == 1).sum()), n_ref_tree=len(ref),
            n_ref_event=int(len(ev_ref["typ"])), steps_per_epoch=spe, kmax_rule="G1.2 训练集（split.json 的 train）观测到的最大子数（含根数）",
            bank=str(BANK), split=str(C1.SPLIT), commit=commit_hash(), cmd=" ".join(sys.argv), device=str(dev), gpu=GPU,
            time=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1, ensure_ascii=False))
    fh = open(out / "train_log.jsonl", "a"); log = lambda **kw: (fh.write(json.dumps(kw, ensure_ascii=False) + "\n"), fh.flush())
    log(kind="start", pid=os.getpid(), time=time.strftime("%Y-%m-%d %H:%M:%S"), n_params=npar, resume_epoch=st["epoch"], device=str(dev))
    Ttr = {k: torch.as_tensor(v, device=dev) for k, v in ev_tr.items() if k != "tree"}
    ia = {an: np.array([i for i, t in enumerate(ref) if t["an"] == an]) for an in C1.AN_ORDER}
    while not st["done"] and st["epoch"] < a.max_epochs:
        model.train(); perm = torch.as_tensor(rng.permutation(n_ev), device=dev); acc = 0.0; t0 = time.time()
        for s in range(0, n_ev, a.batch):
            idx = perm[s:s + a.batch]; c = {k: v[idx] for k, v in Ttr.items()}
            lr = a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + math.cos(math.pi * min(1.0, st["step"] / total)))
            for g in opt.param_groups:
                g["lr"] = lr
            loss = -event_logp(model, c).mean()
            if not torch.isfinite(loss):
                log(kind="stop", step=st["step"], reason="损失非有限"); raise SystemExit("损失非有限")
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); st["step"] += 1; acc += float(loss) * len(idx)
        st["epoch"] += 1; t_ep = time.time() - t0
        m64 = copy.deepcopy(model).double().eval(); bits = tree_bits(m64, ev_ref, len(ref), dev); mb = float(bits.mean())
        by = {an: round(float(bits[ia[an]].mean()), 2) for an in C1.AN_ORDER if len(ia[an])}
        if st["best"] is None or mb < st["best"] - 1e-9:
            st.update(best=mb, best_epoch=st["epoch"], bad=0)
            atomic_save(dict(cfg=cfg, model=model.state_dict(), epoch=st["epoch"], step=st["step"], sel_ref_bits_per_tree=mb, ds_names=ds_names,
                             an_order=list(C1.AN_ORDER)), out / "best.pt")
        else:
            st["bad"] += 1
        if st["bad"] >= a.patience:
            st["done"] = True
        atomic_save(dict(cfg=cfg, model=model.state_dict(), opt=opt.state_dict(), state=st, rng_np=rng.bit_generator.state, rng_torch=torch.get_rng_state(),
                         rng_py=random.getstate(), ds_names=ds_names, an_order=list(C1.AN_ORDER), args=vars(a)), out / "last.pt")
        log(kind="epoch", epoch=st["epoch"], step=st["step"], lr=lr, train_nat_per_event=acc / n_ev, sel_ref_bits_per_tree=mb, sel_ref_by_anat=by,
            best=st["best"], best_epoch=st["best_epoch"], bad=st["bad"], sec_epoch=round(t_ep, 2), elapsed=round(time.time() - t_start, 1))
        print(f"轮 {st['epoch']:3d} 步 {st['step']:6d} lr {lr:.2e} 训练 {acc / n_ev:.4f} nat/事件  sel_ref {mb:.2f} bit/树（最优 {st['best']:.2f} @ {st['best_epoch']}）"
              f"  {t_ep:.1f}s", flush=True)
    log(kind="stop", reason="早停" if st["done"] else "到达最大轮数", epoch=st["epoch"], best_epoch=st["best_epoch"], best=st["best"],
        elapsed=round(time.time() - t_start, 1))
    write_bits(out, ref, ev_ref, dev)
    print(f"结束：最优轮 {st['best_epoch']}，sel_ref {st['best']:.2f} bit/树，用时 {time.time() - t_start:.0f}s", flush=True)


def write_bits(out, ref, ev_ref, dev):
    """best.pt（float64）在 sel_ref 上的逐树精确 bit；与 G1.2（bits_sel_ref.json 的 bits_topo）同树对照。"""
    m64, ck = load_ckpt(out / "best.pt", dev); bits = tree_bits(m64, ev_ref, len(ref), dev)
    rows = {t["uid"]: dict(an=t["an"], ds=t["ds"], nb=t["N"], bits_topo=float(b)) for t, b in zip(ref, bits)}
    g12 = json.loads(G12BITS.read_text())["rows"] if G12BITS.exists() else {}
    agg = lambda v, nb: dict(mean=float(np.mean(v)), median=float(np.median(v)), per_branch=float(np.sum(v) / np.sum(nb)))
    by = {}
    for an in C1.AN_ORDER:
        us = [u for u, r in rows.items() if r["an"] == an]
        if not us:
            continue
        nb = np.array([rows[u]["nb"] for u in us]); tp = np.array([rows[u]["bits_topo"] for u in us]); d = dict(n_tree=len(us), TP=agg(tp, nb))
        if all(u in g12 for u in us):
            assert all(g12[u]["nb"] == rows[u]["nb"] for u in us)
            gg = np.array([g12[u]["bits_topo"] for u in us]); d["G12"] = agg(gg, nb)
            d["paired_TP_minus_G12"] = dict(mean=float(np.mean(tp - gg)), median=float(np.median(tp - gg)), frac_TP_lower=float(np.mean(tp < gg)))
        by[an] = d
    allu = list(rows); tp = np.array([rows[u]["bits_topo"] for u in allu]); nb = np.array([rows[u]["nb"] for u in allu])
    tot = dict(n_tree=len(allu), TP=agg(tp, nb))
    if all(u in g12 for u in allu):
        gg = np.array([g12[u]["bits_topo"] for u in allu]); tot["G12"] = agg(gg, nb)
        tot["paired_TP_minus_G12"] = dict(mean=float(np.mean(tp - gg)), median=float(np.median(tp - gg)), frac_TP_lower=float(np.mean(tp < gg)))
    res = dict(note="sel_ref（Train 内留出，G1.2 拓扑段同一份）逐树精确负对数似然，bit / 树。TP（本模型）= −log2 p(兄弟有序森林 | 解剖, 数据集, N)，"
                    "N = 真实分支数；给定 N 时分布归一化在恰好 N 个分支的森林上，精确值。G12 = outputs/repr/g1/g12/bits_sel_ref.json 的 bits_topo："
                    "−log2 p_AR(生成顺序的子数序列 | 解剖, 数据集, N)，教师强制、N = 真实分支数；自回归模型不强制 Σ 子数 = N（概率质量会落到别的大小上），"
                    "检查点 topo_n_es/best.pt 也按 sel_ref 似然选。两者是同一个对象（生成顺序的子数序列）的概率、条件相同（解剖、数据集、N）；"
                    "都不含 log p(N)。似然不作选择依据（预登记）。per_branch = 总 bit ÷ 总分支数。",
               ckpt=str(out / "best.pt"), ckpt_sha256=sha256(out / "best.pt"), best_epoch=int(ck["epoch"]), g12_source=str(G12BITS) if g12 else None,
               all=tot, by_anat=by, rows=rows, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "bits_sel_ref.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("sel_ref bit / 树：TP %.2f" % tot["TP"]["mean"] + ("，G1.2 %.2f" % tot["G12"]["mean"] if "G12" in tot else ""), flush=True)
    for an, d in by.items():
        print(f"  {an:10s} n={d['n_tree']:3d} TP 均值 {d['TP']['mean']:.1f} 中位 {d['TP']['median']:.1f} 每分支 {d['TP']['per_branch']:.4f}"
              + (f" | G1.2 均值 {d['G12']['mean']:.1f} 中位 {d['G12']['median']:.1f} 每分支 {d['G12']['per_branch']:.4f}"
                 f" | 配对差均值 {d['paired_TP_minus_G12']['mean']:+.1f}" if "G12" in d else ""), flush=True)


# ------------------------------------------------------------------------------------------------
# sample
# ------------------------------------------------------------------------------------------------
def bb_sample(free, a, b, u):
    """逆 CDF 抽 BetaBinomial(free, a, b)（float64，按段平铺）。→ (x, log pmf(x))。"""
    from scipy.special import gammaln
    L = free + 1; off = np.cumsum(L) - L; seg = np.repeat(np.arange(len(free)), L); x = np.arange(int(L.sum())) - np.repeat(off, L)
    f, A, B = free[seg].astype(np.float64), a[seg], b[seg]; xf = x.astype(np.float64)
    lp = (gammaln(f + 1) - gammaln(xf + 1) - gammaln(f - xf + 1) + gammaln(xf + A) + gammaln(f - xf + B) - gammaln(f + A + B)
          - gammaln(A) - gammaln(B) + gammaln(A + B))
    cs = np.cumsum(np.exp(lp)); base = np.concatenate([[0.0], cs])[off]; cdf = cs - np.repeat(base, L)
    xs = np.minimum(np.add.reduceat((cdf < u[seg]).astype(np.int64), off), free)
    return xs, lp[off + xs]


@torch.no_grad()
def sample_trees(model, jobs, seed):
    """jobs：[dict(ai, di, N, i)] → (nchild 列表, gpar 列表, logp（nat）)。逐层成批（跨树）；每棵树的均匀数 = default_rng([seed, ai, i])
    预抽 2(N + 1) 个：位置 p 的子数事件用 U[p]，决定位置 c 的子结点预算的分裂事件用 U[N + 1 + c]——与成批方式无关、可复现。"""
    dev = next(model.parameters()).device; K = model.kmax; T = len(jobs)
    Ns = np.array([j["N"] for j in jobs], np.int64); off = np.concatenate([[0], np.cumsum(Ns + 1)]); uoff = 2 * off
    Uf = np.concatenate([np.random.default_rng([seed, j["ai"], j["i"]]).random(2 * (j["N"] + 1)) for j in jobs])
    AI = np.array([j["ai"] for j in jobs], np.int64); DI = np.array([j["di"] for j in jobs], np.int64)
    ncf = np.zeros(off[-1], np.int64); gpf = np.zeros(off[-1], np.int64); logp = np.zeros(T)
    t = np.arange(T); p = np.zeros(T, np.int64); n = Ns + 1; dep = np.zeros(T, np.int64); npar = Ns + 1; nxt = np.ones(T, np.int64)

    def mlp(r, kn=None, j=None, R=None):
        m = len(r); z = np.zeros(m, np.int64)
        c = dict(typ=np.zeros(m, np.int64) if kn is None else np.ones(m, np.int64), n=n[r], depth=dep[r], npar=npar[r], ai=AI[t[r]], di=DI[t[r]],
                 kn=z if kn is None else kn, j=z if j is None else j, R=z if R is None else R)
        return model(featurize({k: torch.as_tensor(v, device=dev) for k, v in c.items()}, model.n_an, model.n_ds, torch.float64))

    while len(t):
        D = n - 1; k = (D >= 1).astype(np.int64); s = np.nonzero(D >= 2)[0]
        if len(s):                                                                   # 子数
            logits, _, _ = mlp(s); kal = np.minimum(D[s], K)
            lg = logits.double().masked_fill(torch.arange(1, K + 1, device=dev)[None] > torch.as_tensor(kal, device=dev)[:, None], float("-inf"))
            lsm = torch.log_softmax(lg, -1).cpu().numpy(); cdf = np.cumsum(np.exp(lsm), 1)
            u = Uf[uoff[t[s]] + p[s]]; kk = np.minimum(1 + (cdf < u[:, None]).sum(1), kal)
            k[s] = kk; np.add.at(logp, t[s], lsm[np.arange(len(s)), kk - 1])
        ncf[off[t] + p] = k
        ck = np.cumsum(k) - k; first = np.r_[True, t[1:] != t[:-1]]; base = np.maximum.accumulate(np.where(first, ck, 0))
        fc = nxt[t] + ck - base; np.add.at(nxt, t, k)                              # 第一个子结点的生成位置
        R = D.copy(); kmx = int(k.max()); M = np.zeros((len(t), max(kmx, 1)), np.int64)
        for j in range(1, kmx):                                                      # 槽位 j = 1..k − 1（最后一槽取余数）
            act = k > j; free = R - (k - j + 1)
            M[act & (free == 0), j - 1] = 1
            dr = np.nonzero(act & (free >= 1))[0]
            if len(dr):
                _, la, lb = mlp(dr, k[dr], np.full(len(dr), j, np.int64), R[dr])
                u = Uf[uoff[t[dr]] + Ns[t[dr]] + 1 + fc[dr] + j - 1]
                x, lpx = bb_sample(free[dr], np.exp(la.double().cpu().numpy()), np.exp(lb.double().cpu().numpy()), u)
                M[dr, j - 1] = x + 1; np.add.at(logp, t[dr], lpx)
            R[act] -= M[act, j - 1]
        h = np.nonzero(k >= 1)[0]; M[h, k[h] - 1] = R[h]
        rep = np.repeat(np.arange(len(t)), k); slot = np.arange(len(rep)) - np.repeat(np.cumsum(k) - k, k)
        cm = M[rep, slot]; assert (cm >= 1).all(), "子结点预算 < 1"
        ct, cp = t[rep], fc[rep] + slot; gpf[off[ct] + cp] = p[rep]
        t, p, n, dep, npar = ct, cp, cm, dep[rep] + 1, n[rep]
    assert (nxt == Ns + 1).all(), "位置没有恰好用完"
    return [ncf[off[i]:off[i + 1]].copy() for i in range(T)], [gpf[off[i]:off[i + 1]].copy() for i in range(T)], logp


def cmd_sample(a):
    import g0_common as G
    t_start = time.time(); dev = torch.device("cuda:0" if GPU is not None else "cpu"); torch.set_num_threads(a.threads)
    model, ck = load_ckpt(a.ckpt, dev); ds_names = ck["ds_names"]; sym = Path(a.out) / "symbols"; sym.mkdir(parents=True, exist_ok=True)
    jobs, skipped = [], []
    for ai, an in enumerate(C1.AN_ORDER):
        dl = [d for d, c in G.strata(an, "sel_ref") for _ in range(c)]
        for i, ds in enumerate(dl[:a.limit] if a.limit else dl):
            f = G12T1 / f"tau_{an}_t1_{i:04d}.npz"
            if not f.exists():
                skipped.append(dict(an=an, i=i, why="缺 G1.2 文件")); continue
            z = np.load(f)
            if "error" in z.files:
                skipped.append(dict(an=an, i=i, why=str(z["error"]))); continue
            jobs.append(dict(an=an, ai=ai, i=i, ds=ds, di=ds_names.index(ds), N=int(z["N"]), nb_g12=len(z["nchild"]) - 1, src=str(f)))
    print(f"作业 {len(jobs)}，跳过 {len(skipped)}", flush=True)
    t0 = time.time(); ncs, gps, logp = sample_trees(model, jobs, a.seed); t_samp = time.time() - t0
    # 核对：Σ 子数 = N、gpar 合规、可换回码流编号；教师强制重算对数概率与采样累计值一致
    kmax = model.kmax; trees = []
    for jb, nc, gp in zip(jobs, ncs, gps):
        assert len(nc) == jb["N"] + 1 and int(nc.sum()) == jb["N"], f"Σ 子数 ≠ N：{jb['an']} {jb['i']}"
        assert np.array_equal(gp[1:], np.repeat(np.arange(jb["N"] + 1), nc)) and nc[0] >= 1
        C1.gen_to_stream(nc); trees.append(dict(nchild=nc, ai=jb["ai"], ds=jb["ds"], N=jb["N"]))
    ev = build_events(trees, kmax, ds_names); bits_tf = tree_bits(model, ev, len(trees), dev); bits_s = -logp / LN2
    dmax = float(np.max(np.abs(bits_tf - bits_s))); assert dmax < 1e-6, f"采样累计与教师强制的对数概率不一致：{dmax}"
    for jb, nc, gp, b in zip(jobs, ncs, gps, bits_tf):
        f = sym / f"tau_{jb['an']}_tp_{jb['i']:04d}.npz"; tmp = Path(str(f)[:-4] + ".tmp.npz")
        np.savez_compressed(tmp, nchild=nc.astype(np.int16), gpar=gp.astype(np.int32), N=np.array(jb["N"]), logp_topo=np.array(-b), bits_topo=np.array(b),
                            logp_unit=np.array("bit"), n_reject=np.array(0), an=np.array(jb["an"]), ds=np.array(jb["ds"]), seed=np.array([a.seed, jb["ai"], jb["i"]]),
                            n_src=np.array(jb["src"]))
        os.replace(tmp, f)
    by = {}
    for an in C1.AN_ORDER:
        js = [x for x, jb in enumerate(jobs) if jb["an"] == an]
        if js:
            by[an] = dict(n=len(js), N_eq_nb_g12=int(sum(jobs[x]["N"] == jobs[x]["nb_g12"] for x in js)), bits_topo_mean=float(np.mean(bits_tf[js])),
                          n_root_median=float(np.median([ncs[x][0] for x in js])))
    meta = dict(section="EXPERIMENT_LOG §82.42.69 第 1b 步", ckpt=str(a.ckpt), ckpt_sha256=sha256(a.ckpt), ckpt_epoch=int(ck["epoch"]), seed=a.seed, tau=1.0,
                n_source="G1.2 τ = 1 同序号符号文件的 N（" + str(G12T1) + "）", ds_rule="g0_common.strata(an, 'sel_ref') 展开（= g12_sample.py 的作业表）",
                n_jobs=len(jobs), skipped=skipped, by_anat=by, max_abs_bits_diff_sample_vs_teacher=dmax, all_sum_nchild_eq_N=True,
                sec_sample=round(t_samp, 2), sec_total=round(time.time() - t_start, 2), cmd=" ".join(sys.argv), commit=commit_hash(),
                time=time.strftime("%Y-%m-%d %H:%M:%S"))
    (Path(a.out) / "sampler.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("skipped",)}, ensure_ascii=False, indent=1), flush=True)


# ------------------------------------------------------------------------------------------------
# eval：L1 全套（口径同 g5_topo_stats.main）
# ------------------------------------------------------------------------------------------------
def cmd_eval(a):
    import g0_common as G
    import g5_topo_stats as TS
    import g5_topo_asym as TA
    from scipy.stats import ks_2samp
    t_start = time.time(); sp = C1.load_split()["sel_ref"]; B = TS.BANK / "Train"; res = {}
    arms = {"G12_t1": lambda an: sorted(glob.glob(str(TS.G12 / "t1" / "symbols" / f"tau_{an}_t1_*.npz"))),
            "TP": lambda an: sorted(glob.glob(str(Path(a.sym) / f"tau_{an}_tp_*.npz")))}
    def sk(Dg, Dr, _sd=None):
        """各描述量：标准化均差 = (生成均值 − 参照均值) ÷ 参照（sel_ref 真实）标准差（ddof 0；与 §82.42.69 第 1 步结果里的快速核对相同，
        复算 G1.2 τ1 气道 / 肺 不对称 +1.32 / +0.97、根 Strahler −0.73 / −0.60）；参照标准差为 0 时记 None。ks = 两样本 KS 统计量。"""
        out = {}
        for f, nm in enumerate(TS.DESC):
            s = float(Dr[:, f].std())
            out[nm] = dict(smd=round(float((Dg[:, f].mean() - Dr[:, f].mean()) / s), 3) if s > 0 else None, ks=round(float(ks_2samp(Dg[:, f], Dr[:, f]).statistic), 3))
        return out
    asym = {}
    for an in C1.AN_ORDER:                                                           # 参照集、抽样与标准化同 g5_topo_stats.main（结果与第 1 步落盘逐字核对）
        ok = lambda u: (B / f"{u}.npz").exists(); P = lambda u: np.load(B / f"{u}.npz")["par"]
        real_u = [u for u in sp[an] if ok(u)]
        sel = set(sp[an]); others = [u for u in G.by_anat("Train")[an] if u not in sel and ok(u)]
        rng = np.random.default_rng(20261022); pick = [others[i] for i in rng.choice(len(others), min(len(real_u), len(others)), replace=False)]
        allr = [TS.stats(P(u)) for u in G.by_anat("Train")[an][:2000] if ok(u)]
        Dall = np.array([TS.desc(r) for r in allr]); mu, sd = Dall.mean(0), Dall.std(0) + 1e-9
        pars = dict(real=[P(u) for u in real_u], real2=[P(u) for u in pick])
        for arm, files in arms.items():
            pars[arm] = []
            for f in files(an):
                z = np.load(f)
                if "error" not in z.files:
                    if arm == "TP":
                        assert int(z["nchild"].astype(np.int64).sum()) == int(z["N"]) == len(z["nchild"]) - 1
                    pars[arm].append(z["gpar"][1:] - 1)                              # gpar：生成顺序的父位置，0 = 虚根
        S = {arm: [TS.stats(p) for p in v] for arm, v in pars.items()}; real = S["real"]; Dref = np.array([TS.desc(r) for r in real])
        res[an] = dict(real=TS.summarise(real))
        for arm in ("real2", "G12_t1", "TP"):
            g = S[arm]; res[an][arm] = TS.summarise(g)
            if g:
                Dg = np.array([TS.desc(r) for r in g])
                res[an][arm].update(L1_1NNA=TS.one_nna(Dg, Dref, mu, sd), JS_sig2=TS.js_sig(g, real), smd_ks=sk(Dg, Dref, sd))
        # 协调者追加（g5_topo_asym 的 topo_feats / agg，只读导入）：主分叉占比、逐代 / 按子树大小的最大子树占比
        asym[an] = {arm: TA.agg([TA.topo_feats(np.asarray(p, np.int64))[0] for p in v]) for arm, v in pars.items() if v}
    res["_asym"] = dict(source="experiments/repr/g5_topo_asym.py 的 topo_feats / agg（未改动）", note=TA.__doc__.split("\n")[1].strip(), by_anat=asym)
    # 与第 1 步落盘结果核对（G1.2 τ = 1、真实对真实应逐字相同）
    s1 = json.loads(STATS1.read_text()); chk = {}
    for an in C1.AN_ORDER:
        for arm, k1 in (("G12_t1", "G12_t1"), ("real2", "real2")):
            chk[f"{an}/{arm}"] = (res[an][arm]["L1_1NNA"] == s1[an][k1]["L1_1NNA"]) and (res[an][arm]["JS_sig2"] == s1[an][k1]["JS_sig2"])
    thr = float(s1["_select"]["score"]["G12_t1"])
    score = {arm: float(np.mean([abs(res[an][arm]["L1_1NNA"]["acc"] - 50) for an in C1.AN_ORDER])) for arm in ("real2", "G12_t1", "TP") if all(res[an][arm] for an in C1.AN_ORDER)}
    n_pass = {arm: int(sum(res[an][arm]["L1_1NNA"]["acc"] <= 60 for an in MAIN4)) for arm in score}
    adopt = bool(n_pass.get("TP", 0) >= 3 and score.get("TP", 1e9) < thr)
    res["_adopt"] = dict(rule="§82.42.69 第 1b 步预登记：主解剖（气道、肺动静脉、冠脉、肝血管）中 ≥ 3 个 L1-1NNA ≤ 60，且 7 解剖 |L1-1NNA − 50| 均值 < "
                              "G1.2 τ = 1 的值（第 1 步落盘 11.73，日志写作 11.7）→ 采用为拓扑层；否则保留 G1.2 τ = 1，本模型记负结果",
                         threshold_G12_t1=thr, score=score, n_main_pass=n_pass, verdict="ADOPT" if adopt else "NOT ADOPT",
                         check_vs_step1=chk, check_all_equal=all(chk.values()))
    res["_meta"] = dict(sym=str(a.sym), cmd=" ".join(sys.argv), commit=commit_hash(), sec=round(time.time() - t_start, 1), time=time.strftime("%Y-%m-%d %H:%M:%S"),
                        note="参照 = Train sel_ref 真实树；L1-1NNA 的标准化 = 该解剖 Train 前 2000 例的均值 / 标准差（同 g5_topo_stats.main）；smd = (生成均值 − 参照均值) ÷ 参照（sel_ref 真实）标准差（ddof 0，同第 1 步结果的快速核对）；"
                             "ks = 两样本 KS 统计量。real2 = Train 中 sel_ref 以外同解剖同数量的真实树（真实对真实）。")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("与第 1 步落盘核对（G1.2 τ1、真实对真实）全部相同：", all(chk.values()), {k: v for k, v in chk.items() if not v})
    print(f"\n{'解剖':10s} {'真实对真实':>18s} {'G1.2 τ1':>18s} {'TP':>18s}   JS(real2/G12/TP)")
    for an in C1.AN_ORDER:
        f = lambda arm: f"{res[an][arm]['L1_1NNA']['acc']:5.1f} [{res[an][arm]['L1_1NNA']['ci95'][0]:4.1f},{res[an][arm]['L1_1NNA']['ci95'][1]:5.1f}]"
        print(f"{an:10s} {f('real2'):>18s} {f('G12_t1'):>18s} {f('TP'):>18s}   {res[an]['real2']['JS_sig2']}/{res[an]['G12_t1']['JS_sig2']}/{res[an]['TP']['JS_sig2']}")
    print("7 解剖 |L1 − 50| 均值：", {k: round(v, 2) for k, v in score.items()}, " 主解剖 ≤ 60 个数：", n_pass, " 门槛 <", round(thr, 4))
    print("结论：", res["_adopt"]["verdict"])
    for an in C1.AN_ORDER:
        print(f"\n== {an} 标准化均差 / KS（真实对真实 | G1.2 τ1 | TP）")
        for nm in TS.DESC:
            print(f"  {nm:16s} " + " | ".join((f"{res[an][arm]['smd_ks'][nm]['smd']:+.2f}" if res[an][arm]['smd_ks'][nm]['smd'] is not None else "  —  ") + f" / {res[an][arm]['smd_ks'][nm]['ks']:.2f}" for arm in ("real2", "G12_t1", "TP")))
        for arm in ("real", "real2", "G12_t1", "TP"):
            s = res[an][arm]
            print(f"  {arm:7s} n={s['n']:3d} N={s['N'][1]:.0f}[{s['N'][0]:.0f},{s['N'][2]:.0f}] 深度={s['max_depth'][1]:.0f}[{s['max_depth'][0]:.0f},{s['max_depth'][2]:.0f}] "
                  f"叶深={s['mean_leaf_depth'][1]:.1f} 根Strahler={s['root_strahler'][1]:.0f}[{s['root_strahler'][0]:.0f},{s['root_strahler'][2]:.0f}] "
                  f"不对称={s['asym_mean'][1]:.3f}[{s['asym_mean'][0]:.3f},{s['asym_mean'][2]:.3f}] 根分裂={s['asym_root'][1]:.2f} 根数={s['n_roots'][1]:.0f} "
                  f"子数%={s['nch_pct']} 签名种类={s['n_distinct_sig2']} 最常见={s['top_sig2'][:2]}")
        for arm, s in asym[an].items():
            print(f"  [不对称] {arm:7s} 主分叉占比 p10/50/90 {s['main_share']}（所在代中位 {s['main_depth']:.0f}）")
            print(f"            逐代 {s['bydepth']}")
            print(f"            按子树大小 {s['bysize']}")


@torch.no_grad()
def cmd_diag(a):
    """描述性诊断（只读已落盘的 best.pt 与样本；不训练、不采样、不改结论）：
    ① 子数 = 1 的结点占比，拆成「预算 2 强制」（子树大小 = 2）与「π 选 1」（子树大小 ≥ 3）：sel_ref 真实 vs 本模型样本；另报偶数大小子树占比。
    ② π 对 k = 1、2、3 的校准：真实 sel_ref 的子数事件（D ≥ 2）上，模型预测概率均值 vs 实测频率。
    ③ 二分裂的离散度：真实 sel_ref 中 k = 2 的分裂事件，给定真实上下文时模型预测的「大子树占比」期望（BB 精确求和）vs 实测，按深度 / 大小分档。"""
    from scipy.special import gammaln
    dev = torch.device("cpu"); torch.set_num_threads(16); model, ck = load_ckpt(a.ckpt, dev); ds_names = ck["ds_names"]; K = model.kmax
    ref = load_trees("sel_ref"); ev = build_events(ref, K, ds_names); an_of = np.array([t["ai"] for t in ref])[ev["tree"]]
    logits, la, lb = model(featurize(to_t(ev, slice(None), dev), model.n_an, model.n_ds, torch.float64))
    pi = ev["typ"] == 0; kal = torch.as_tensor(np.where(pi, ev["kallow"], 1))
    P = torch.softmax(logits.double().masked_fill(torch.arange(1, K + 1)[None] > kal[:, None], float("-inf")), -1).numpy()
    A, Bb = np.exp(la.double().numpy()), np.exp(lb.double().numpy())
    # ③ 二分裂：j = 1、k = 2 → R = D、free = D − 2、m_1 = x + 1；大子树占比 = max(m_1, D − m_1) / D
    s = np.nonzero((ev["typ"] == 1) & (ev["kn"] == 2))[0]; fr = ev["free"][s]; D = ev["R"][s]
    L = fr + 1; off = np.cumsum(L) - L; seg = np.repeat(np.arange(len(s)), L); x = (np.arange(int(L.sum())) - np.repeat(off, L)).astype(np.float64)
    f, a_, b_ = fr[seg].astype(np.float64), A[s][seg], Bb[s][seg]
    lp = gammaln(f + 1) - gammaln(x + 1) - gammaln(f - x + 1) + gammaln(x + a_) + gammaln(f - x + b_) - gammaln(f + a_ + b_) - gammaln(a_) - gammaln(b_) + gammaln(a_ + b_)
    Dd = D[seg].astype(np.float64); sh = np.maximum(x + 1, Dd - x - 1) / Dd
    e_model = np.add.reduceat(np.exp(lp) * sh, off); m1 = ev["y"][s] + 1; obs = np.maximum(m1, D - m1) / D
    dep = ev["depth"][s]; nn_ = ev["n"][s]; ans = an_of[s]
    dbin = lambda d: "1" if d == 1 else "2" if d == 2 else "3" if d == 3 else "4–6" if d <= 6 else "≥7"
    zbin = lambda n: "4–9" if n < 10 else "10–49" if n < 50 else "50–199" if n < 200 else "≥200"
    out = dict(note=cmd_diag.__doc__, ckpt=str(a.ckpt), by_anat={})
    for ai, an in enumerate(C1.AN_ORDER):
        d = {}
        # ①
        rows = {}
        for arm, trees in (("real", [t["nchild"] for t in ref if t["an"] == an]),
                           ("TP", [np.load(f)["nchild"].astype(np.int64) for f in sorted(glob.glob(str(Path(a.sym) / f"tau_{an}_tp_*.npz")))])):
            n1f = n1c = nev = tot = 0
            for nc in trees:
                _, _, _, size = tree_struct(nc); k = nc[1:]; z = size[1:]
                n1f += int(((k == 1) & (z == 2)).sum()); n1c += int(((k == 1) & (z >= 3)).sum()); nev += int((z % 2 == 0).sum()); tot += len(k)
            rows[arm] = dict(n_tree=len(trees), pct_1child_forced_size2=round(100 * n1f / tot, 2), pct_1child_chosen=round(100 * n1c / tot, 2),
                             pct_even_size=round(100 * nev / tot, 2))
        d["one_child"] = rows
        # ②
        m = pi & (an_of == ai)
        d["pi_calib"] = {f"k{k}": dict(model=round(float(P[m, k - 1].mean()), 4), real=round(float((ev["y"][m] == k).mean()), 4)) for k in (1, 2, 3)}
        d["pi_calib"]["n_event"] = int(m.sum())
        # ③
        g = ans == ai
        for name, keyf, keys in (("binary_share_by_depth", dbin, ("1", "2", "3", "4–6", "≥7")), ("binary_share_by_size", zbin, ("4–9", "10–49", "50–199", "≥200"))):
            lab = np.array([keyf(v) for v in (dep if name.endswith("depth") else nn_)[g]]) if g.any() else np.array([])
            d[name] = {k: dict(n=int((lab == k).sum()), obs=round(float(obs[g][lab == k].mean()), 3), model=round(float(e_model[g][lab == k].mean()), 3))
                       for k in keys if (lab == k).sum() >= 5}
        out["by_anat"][an] = d
        print(f"== {an}  子数 1（强制 / 选择）% 真实 {rows['real']['pct_1child_forced_size2']} / {rows['real']['pct_1child_chosen']}  TP {rows['TP']['pct_1child_forced_size2']} / "
              f"{rows['TP']['pct_1child_chosen']}；偶数大小子树 % 真实 {rows['real']['pct_even_size']} TP {rows['TP']['pct_even_size']}")
        print(f"   π 校准（模型 / 实测）：" + "  ".join(f"{k} {v['model']}/{v['real']}" for k, v in d["pi_calib"].items() if k != "n_event"))
        print(f"   二分裂大子树占比 按深度（实测 / 模型期望）：" + "  ".join(f"{k}: {v['obs']}/{v['model']} (n={v['n']})" for k, v in d["binary_share_by_depth"].items()))
        print(f"   二分裂大子树占比 按大小（实测 / 模型期望）：" + "  ".join(f"{k}: {v['obs']}/{v['model']} (n={v['n']})" for k, v in d["binary_share_by_size"].items()))
    out["time"] = time.strftime("%Y-%m-%d %H:%M:%S"); out["cmd"] = " ".join(sys.argv)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit"); f.add_argument("--out", default=str(OUT)); f.add_argument("--limit-per-anat", type=int, default=0)
    f.add_argument("--width", type=int, default=128); f.add_argument("--depth", type=int, default=2); f.add_argument("--batch", type=int, default=8192)
    f.add_argument("--lr", type=float, default=2e-3); f.add_argument("--lr-min", type=float, default=2e-5); f.add_argument("--max-epochs", type=int, default=200)
    f.add_argument("--patience", type=int, default=20); f.add_argument("--seed", type=int, default=0); f.add_argument("--threads", type=int, default=16)
    f.add_argument("--resume", action="store_true"); f.add_argument("--gpu", default=None)
    s = sub.add_parser("sample"); s.add_argument("--ckpt", default=str(OUT / "best.pt")); s.add_argument("--out", default=str(OUT / "gen_tau"))
    s.add_argument("--limit", type=int, default=0, help="每解剖只做前几个序号（小批量）"); s.add_argument("--seed", type=int, default=SEED_SAMPLE)
    s.add_argument("--threads", type=int, default=16); s.add_argument("--gpu", default=None)
    e = sub.add_parser("eval"); e.add_argument("--sym", default=str(OUT / "gen_tau" / "symbols")); e.add_argument("--out", default=str(OUT / "eval_l1_train.json"))
    e.add_argument("--gpu", default=None)
    d = sub.add_parser("diag"); d.add_argument("--ckpt", default=str(OUT / "best.pt")); d.add_argument("--sym", default=str(OUT / "gen_tau" / "symbols"))
    d.add_argument("--out", default=str(OUT / "diag_train.json"))
    a = ap.parse_args()
    {"fit": cmd_fit, "sample": cmd_sample, "eval": cmd_eval, "diag": cmd_diag}[a.cmd](a)


if __name__ == "__main__":
    main()
