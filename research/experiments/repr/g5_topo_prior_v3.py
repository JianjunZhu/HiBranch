#!/usr/bin/env python3
"""§82.42.69 第 1d 步（预登记见 EXPERIMENT_LOG §82.42.69「第 1d 步预登记」）：拓扑先验 v3——分叉类型混合。

与 v2（g5_topo_prior_v2.py，第 1c 步）只差一处：每个「m 个叶分给 k 个槽」的分配事件，先抽分叉类型 c ∈ {A, B} ~ Bernoulli(w)
（预登记称「主分叉 / 侧枝」；两类在模型里不加标签，是可交换的两个成分），再按该类型自己的 (α_c, β_c) 做逐槽 Beta-二项分配；
类型在整次分叉内共享，精确似然对 c 求和：
    p(m_1..m_k | 结点) = w · Π_j BB(m_j − 1; free_j, α_Aj, β_Aj) + (1 − w) · Π_j BB(m_j − 1; free_j, α_Bj, β_Bj)
（free_j = 0 的槽两成分都取概率 1）。w 与两组 (α, β) 由 v2 的浅层 / 深层头输出（输入与 v2 完全相同）：
    w 取该分叉第 1 槽的输入（结点特征 + k、j = 1、k − 1、log m）上的输出——只要某个槽有随机性，第 1 槽一定有（free 沿槽不增，free_1 = m − k）；
    (α_A, β_A, α_B, β_B) 每槽各自输出（软限幅 ±7）。
其余（叶预算、单子延续 u、k 的分类分布、浅深分头、L 的两种取法、超上限拒绝、训练集、早停、τ = 1、评估、诊断）与 v2 相同，
函数从 v2 / v1 导入。训练时小批量按「组」切：u / k 事件各自一组，同一次分叉的各槽事件为一组，保证混合似然在批内完整。
采样：抽到 c 后各槽按该成分抽；对实际结果同时累计两成分的对数概率，结点结束时按 logaddexp(log w + S_A, log(1 − w) + S_B) 记入——
记录的是对 c 求和后的精确对数概率（与教师强制核对）。每棵树每次尝试预抽 4 × (上限 + 1) 个均匀数，第 3 段 [p] 用于位置 p 的分叉类型。
子命令：fit / sample（--variant primary | standalone）/ eval / diag。只读 Train。解释器 nnunet_v4；缺省 CPU。
"""
import argparse, copy, glob, json, math, os, random, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g5_topo_prior_v2 as V2                                                        # 先绑卡 / 强制 CPU（在 V1 里）
V1 = V2.V1
import g1_common as C1                                                               # noqa: E402
import g12_common as C2                                                              # noqa: E402
import torch                                                                         # noqa: E402
import torch.nn as nn                                                                # noqa: E402
import torch.nn.functional as F                                                      # noqa: E402

ROOT = C1.ROOT
OUT3 = ROOT / "outputs/gen5/topo_prior_v3"
LN2 = V1.LN2; LOGA_MAX = V1.LOGA_MAX


def logsig(z):
    return -np.logaddexp(0.0, -z)


def lbb_np(x, f, A, B):
    from scipy.special import gammaln
    x = np.asarray(x, np.float64); f = np.asarray(f, np.float64)
    return gammaln(f + 1) - gammaln(x + 1) - gammaln(f - x + 1) + gammaln(x + A) + gammaln(f - x + B) - gammaln(f + A + B) - gammaln(A) - gammaln(B) + gammaln(A + B)


# ------------------------------------------------------------------------------------------------
# 事件与组
# ------------------------------------------------------------------------------------------------
def add_groups(ev):
    """gid：u / k 事件各自一组；同一次分叉的分裂事件（v2 的事件表里按子结点位置连续、j = 1, 2, …）为一组。"""
    sp = ev["typ"] == 2; first = sp & (ev["j"] == 1); cont = sp & ~first
    i = np.nonzero(cont)[0]
    assert (i > 0).all() and (ev["typ"][i - 1] == 2).all() and (ev["j"][i] == ev["j"][i - 1] + 1).all() and (ev["tree"][i] == ev["tree"][i - 1]).all() \
        and (ev["m"][i] == ev["m"][i - 1]).all() and (ev["kn"][i] == ev["kn"][i - 1]).all(), "分裂事件的组结构不对"
    ev["gid"] = np.cumsum(~cont) - 1
    return ev


def build_events3(trees, kmax, ds_names):
    return add_groups(V2.build_events2(trees, kmax, ds_names))


# ------------------------------------------------------------------------------------------------
# 模型
# ------------------------------------------------------------------------------------------------
class PriorV3(nn.Module):
    def __init__(self, n_an, n_ds, kmax, width=128, depth=2):
        super().__init__()
        self.n_an, self.n_ds, self.kmax = n_an, n_ds, kmax; din = 6 + n_an + n_ds + V2.DEP_OH + 5; self.dout = 1 + (kmax - 1) + 1 + 4
        self.sh = V2.mlp(din, width, depth, self.dout); self.dp = V2.mlp(din, width, depth, self.dout)

    def forward(self, x, deep):
        h = x.new_zeros(len(x), self.dout); i_s = torch.nonzero(~deep, as_tuple=True)[0]; i_d = torch.nonzero(deep, as_tuple=True)[0]
        if len(i_s):
            h = h.index_put((i_s,), self.sh(x[i_s]))
        if len(i_d):
            h = h.index_put((i_d,), self.dp(x[i_d]))
        K = self.kmax; cl = lambda v: LOGA_MAX * torch.tanh(v / LOGA_MAX)
        return h[:, 0], h[:, 1:K], h[:, K], cl(h[:, K + 1]), cl(h[:, K + 2]), cl(h[:, K + 3]), cl(h[:, K + 4])


def model_out3(model, c):
    dtype = next(model.parameters()).dtype
    return model(V2.featurize2(c, model.n_an, model.n_ds, dtype), c["depth"] > V2.SHALLOW)


def event_terms3(model, c):
    """→ (u / k 事件的对数概率（分裂行为 0）、分裂行在成分 A / B 下的 log BB（其余行为 0）、w 的 logit)，float64。"""
    rho, pil, wl, la1, lb1, la2, lb2 = model_out3(model, c); typ, y = c["typ"], c["y"]; K = model.kmax
    two = torch.full_like(y, 2); zero = torch.zeros_like(y)
    r = rho.double(); lp_u = torch.where(y == 1, F.logsigmoid(r), F.logsigmoid(-r))
    kal = torch.where(typ == 1, c["kallow"], two); ar = torch.arange(2, K + 1, device=pil.device)
    lsm = torch.log_softmax(pil.double().masked_fill(ar[None] > kal[:, None], float("-inf")), -1)
    lp_k = lsm.gather(1, (torch.where(typ == 1, y, two) - 2)[:, None])[:, 0]
    lp_node = torch.where(typ == 0, lp_u, torch.where(typ == 1, lp_k, torch.zeros_like(lp_u)))
    sp = typ == 2; x = torch.where(sp, y, zero).double(); f = torch.where(sp, c["free"], zero).double()
    l1 = V1.lbb(x, f, la1.double().exp(), lb1.double().exp()); l2 = V1.lbb(x, f, la2.double().exp(), lb2.double().exp())
    zz = torch.zeros_like(l1)
    return lp_node, torch.where(sp, l1, zz), torch.where(sp, l2, zz), wl.double()


def batch_logp3(model, c, gloc, G):
    """一批完整的组 → 总对数概率（nat，float64）。gloc：批内组号 (n,)，G：组数。"""
    lp_node, l1, l2, wl = event_terms3(model, c); dev = l1.device
    first = (c["typ"] == 2) & (c["j"] == 1); z = torch.zeros(G, dtype=torch.float64, device=dev)
    S1 = z.index_add(0, gloc, l1); S2 = z.index_add(0, gloc, l2)
    W = z.index_add(0, gloc, torch.where(first, wl, torch.zeros_like(wl))); isg = z.index_add(0, gloc, first.double())
    mix = torch.logaddexp(F.logsigmoid(W) + S1, F.logsigmoid(-W) + S2)
    return lp_node.sum() + (mix * isg).sum()


@torch.no_grad()
def tree_bits3(model64, ev, n_tree, dev, chunk=200_000):
    """→ 每棵树 −log2 p(树 | L)（float64；分叉类型已求和）。"""
    m = len(ev["typ"]); parts = [event_terms3(model64, V1.to_t(ev, slice(s, s + chunk), dev)) for s in range(0, m, chunk)]
    lp_node, l1, l2, wl = [np.concatenate([p[i].cpu().numpy() for p in parts]) for i in range(4)]
    gid = ev["gid"]; G = int(gid.max()) + 1; first = (ev["typ"] == 2) & (ev["j"] == 1)
    S1 = np.bincount(gid, l1, G); S2 = np.bincount(gid, l2, G); W = np.zeros(G); W[gid[first]] = wl[first]
    isg = np.zeros(G, bool); isg[gid[first]] = True; gtree = np.zeros(G, np.int64); gtree[gid] = ev["tree"]
    mix = np.logaddexp(logsig(W) + S1, logsig(-W) + S2)
    tot = np.bincount(ev["tree"], lp_node, n_tree) + np.bincount(gtree[isg], mix[isg], n_tree)
    return -tot / LN2


def make_model3(cfg):
    return PriorV3(cfg["n_an"], cfg["n_ds"], cfg["kmax"], cfg["width"], cfg["depth"])


def load_ckpt3(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False); m = make_model3(ck["cfg"]); m.load_state_dict(ck["model"])
    return m.double().to(dev).eval(), ck


def group_batches(gid, batch, rng):
    """把组随机排列后按累计事件数切批（组不被切开）→ [(事件下标, 批内组号, 组数)]。"""
    flag = np.r_[True, gid[1:] != gid[:-1]]; gs = np.nonzero(flag)[0]; gl = np.diff(np.r_[gs, len(gid)])
    perm = rng.permutation(len(gs)); L = gl[perm]; cum = np.cumsum(L); b = (cum - L) // batch; out = []
    edges = np.r_[0, np.nonzero(np.diff(b))[0] + 1, len(perm)]
    for s, e in zip(edges[:-1], edges[1:]):
        g = perm[s:e]; ln = gl[g]; st = gs[g]
        idx = np.repeat(st - np.cumsum(ln) + ln, ln) + np.arange(int(ln.sum())); out.append((idx, np.repeat(np.arange(len(g)), ln), len(g)))
    return out


# ------------------------------------------------------------------------------------------------
# fit
# ------------------------------------------------------------------------------------------------
def cmd_fit(a):
    t_start = time.time(); dev = torch.device("cuda:0" if V1.GPU is not None else "cpu"); torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    full = V1.load_trees("train"); kmax = int(max(int(t["nchild"].max()) for t in full)); ds_names = sorted({t["ds"] for t in full})
    lpL, lwid = V2.l_prior(full, ds_names)
    tr = V1.first_per_anat(full, a.limit_per_anat); ref = V1.first_per_anat(V1.load_trees("sel_ref"), a.limit_per_anat)
    assert not {t["uid"] for t in tr} & {t["uid"] for t in ref} and {t["ds"] for t in ref} <= set(ds_names)
    ev_tr = build_events3(tr, kmax, ds_names); ev_ref = build_events3(ref, kmax, ds_names); n_ev = len(ev_tr["typ"])
    cnt = lambda ev, t: int((ev["typ"] == t).sum()); n_split_grp = int(((ev_tr["typ"] == 2) & (ev_tr["j"] == 1)).sum())
    print(f"训练树 {len(tr)}（事件 {n_ev}：u {cnt(ev_tr, 0)} / k {cnt(ev_tr, 1)} / 分裂 {cnt(ev_tr, 2)}（{n_split_grp} 次分叉）；浅层头 {int((ev_tr['depth'] <= V2.SHALLOW).sum())}）；"
          f"sel_ref {len(ref)} 棵（事件 {len(ev_ref['typ'])}）；K_max = {kmax}；建表 {time.time() - t_start:.1f}s", flush=True)
    cfg = dict(n_an=len(C1.AN_ORDER), n_ds=len(ds_names), kmax=kmax, width=a.width, depth=a.depth, loga_max=LOGA_MAX, dep_oh=V2.DEP_OH,
               shallow_max_depth=V2.SHALLOW, mixture=2)
    torch.manual_seed(a.seed); random.seed(a.seed); model = make_model3(cfg).to(dev)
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
            section="EXPERIMENT_LOG §82.42.69 第 1d 步（分叉类型混合拓扑先验 v3）", cfg=cfg, n_params=npar, ds_names=ds_names, an_order=list(C1.AN_ORDER),
            args={k: str(v) for k, v in vars(a).items()}, n_train_tree=len(tr), n_train_event=n_ev, n_train_event_u=cnt(ev_tr, 0), n_train_event_k=cnt(ev_tr, 1),
            n_train_event_split=cnt(ev_tr, 2), n_train_split_groups=n_split_grp, n_train_event_shallow=int((ev_tr["depth"] <= V2.SHALLOW).sum()), n_ref_tree=len(ref),
            n_ref_event=int(len(ev_ref["typ"])), steps_per_epoch_approx=spe,
            L_prior=dict(edges=C2.EDGES.tolist(), logp=lpL.tolist(), rule="同 v2：训练集经验频率 + 每桶 0.5 伪计数；行 0 = 全体，行 i = 数据集 ds_names[i − 1]；桶内整数均匀"),
            bank=str(V1.BANK), split=str(C1.SPLIT), commit=V1.commit_hash(), cmd=" ".join(sys.argv), device=str(dev), gpu=V1.GPU,
            time=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1, ensure_ascii=False))
    fh = open(out / "train_log.jsonl", "a"); log = lambda **kw: (fh.write(json.dumps(kw, ensure_ascii=False) + "\n"), fh.flush())
    log(kind="start", pid=os.getpid(), time=time.strftime("%Y-%m-%d %H:%M:%S"), n_params=npar, resume_epoch=st["epoch"], device=str(dev))
    Ttr = {k: torch.as_tensor(v, device=dev) for k, v in ev_tr.items() if k not in ("tree", "gid")}
    ia = {an: np.array([i for i, t in enumerate(ref) if t["an"] == an]) for an in C1.AN_ORDER}
    extra = dict(lpL=lpL, lwid=lwid, ds_names=ds_names, an_order=list(C1.AN_ORDER))
    while not st["done"] and st["epoch"] < a.max_epochs:
        model.train(); acc = 0.0; t0 = time.time()
        for idx, gl, G in group_batches(ev_tr["gid"], a.batch, rng):
            it = torch.as_tensor(idx, device=dev); c = {k: v[it] for k, v in Ttr.items()}
            lr = a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + math.cos(math.pi * min(1.0, st["step"] / total)))
            for g in opt.param_groups:
                g["lr"] = lr
            loss = -batch_logp3(model, c, torch.as_tensor(gl, device=dev), G) / len(idx)
            if not torch.isfinite(loss):
                log(kind="stop", step=st["step"], reason="损失非有限"); raise SystemExit("损失非有限")
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); st["step"] += 1; acc += float(loss) * len(idx)
        st["epoch"] += 1; t_ep = time.time() - t0
        m64 = copy.deepcopy(model).double().eval(); bits = tree_bits3(m64, ev_ref, len(ref), dev); mb = float(bits.mean())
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
    write_bits3(out, ref, ev_ref, dev, ds_names, lpL, lwid)
    print(f"结束：最优轮 {st['best_epoch']}，sel_ref {st['best']:.2f} bit/树（给定 L），用时 {time.time() - t_start:.0f}s", flush=True)


def write_bits3(out, ref, ev_ref, dev, ds_names, lpL, lwid):
    m64, ck = load_ckpt3(out / "best.pt", dev); bt = tree_bits3(m64, ev_ref, len(ref), dev)
    rows = {}
    for t, b in zip(ref, bt):
        L = V2.n_leaves(t["nchild"]); bl = V2.bits_L(L, ds_names.index(t["ds"]), lpL, lwid)
        rows[t["uid"]] = dict(an=t["an"], ds=t["ds"], nb=t["N"], L=L, bits_topo_given_L=float(b), bits_L=bl, bits_total=float(b) + bl)
    g12 = json.loads(V1.G12BITS.read_text())["rows"] if V1.G12BITS.exists() else {}
    v2r = json.loads((V2.OUT2 / "bits_sel_ref.json").read_text())["rows"] if (V2.OUT2 / "bits_sel_ref.json").exists() else {}
    agg = lambda v, nb: dict(mean=float(np.mean(v)), median=float(np.median(v)), per_branch=float(np.sum(v) / np.sum(nb)))

    def block(us):
        nb = np.array([rows[u]["nb"] for u in us]); d = dict(n_tree=len(us))
        for k in ("bits_topo_given_L", "bits_L", "bits_total"):
            d["v3_" + k] = agg(np.array([rows[u][k] for u in us]), nb)
        vt = np.array([rows[u]["bits_total"] for u in us])
        if all(u in v2r for u in us):
            d["v2_bits_total"] = agg(np.array([v2r[u]["bits_total"] for u in us]), nb)
        if all(u in g12 for u in us):
            gt = np.array([g12[u]["bits_topo"] for u in us]); gn = np.array([g12[u]["bits_N"] for u in us])
            d["G12_bits_topo_given_N"] = agg(gt, nb); d["G12_bits_N"] = agg(gn, nb); d["G12_bits_total"] = agg(gt + gn, nb)
            d["paired_total_v3_minus_G12"] = dict(mean=float(np.mean(vt - gt - gn)), median=float(np.median(vt - gt - gn)), frac_v3_lower=float(np.mean(vt < gt + gn)))
        return d
    by = {an: block([u for u, r in rows.items() if r["an"] == an]) for an in C1.AN_ORDER if any(r["an"] == an for r in rows.values())}
    res = dict(note="口径同 v2 的 bits_sel_ref.json：v3_bits_topo_given_L = −log2 p(森林 | 解剖, 数据集, L)（分叉类型已求和，精确值）；v3_bits_L = −log2 p(L | 数据集)；"
                    "v3_bits_total = 两者之和（精确的整树码长）；v2_bits_total、G12_bits_total 同口径对照（G12 的是自回归、对其自身码长为上界一侧）。似然不作选择依据。",
               ckpt=str(out / "best.pt"), ckpt_sha256=V1.sha256(out / "best.pt"), best_epoch=int(ck["epoch"]), all=block(list(rows)), by_anat=by, rows=rows,
               time=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "bits_sel_ref.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    d = res["all"]
    print("sel_ref bit / 树：v3 给定 L %.2f + L 先验 %.2f = %.2f" % (d["v3_bits_topo_given_L"]["mean"], d["v3_bits_L"]["mean"], d["v3_bits_total"]["mean"])
          + ("｜v2 合计 %.2f" % d["v2_bits_total"]["mean"] if "v2_bits_total" in d else "") + ("｜G1.2 合计 %.2f" % d["G12_bits_total"]["mean"] if "G12_bits_total" in d else ""))
    for an, d in by.items():
        print(f"  {an:10s} n={d['n_tree']:3d} v3 {d['v3_bits_topo_given_L']['mean']:.1f} + {d['v3_bits_L']['mean']:.1f} = {d['v3_bits_total']['mean']:.1f}"
              + (f" | v2 {d['v2_bits_total']['mean']:.1f}" if "v2_bits_total" in d else "") + (f" | G1.2 {d['G12_bits_total']['mean']:.1f}" if "G12_bits_total" in d else ""), flush=True)


# ------------------------------------------------------------------------------------------------
# sample（结构同 v2.sample_once，只改分裂：先抽类型）
# ------------------------------------------------------------------------------------------------
@torch.no_grad()
def sample_once3(model, jobs, tries, seed, caps, lpL, lwid):
    dev = next(model.parameters()).device; K = model.kmax; T = len(jobs)
    cap = np.array([int(math.floor(caps[j["an"]])) for j in jobs], np.int64); rngs = [np.random.default_rng([seed, j["ai"], j["i"], int(t)]) for j, t in zip(jobs, tries)]
    Ls = np.zeros(T, np.int64); bL = np.zeros(T)
    for x, (j, r) in enumerate(zip(jobs, rngs)):
        if j.get("L") is not None:
            Ls[x] = j["L"]
        else:
            b = int(r.choice(C2.NBUCKET, p=np.exp(lpL[j["di"] + 1]))); Ls[x] = int(r.integers(C2.EDGES[b], C2.EDGES[b + 1])); bL[x] = V2.bits_L(int(Ls[x]), j["di"], lpL, lwid)
    W = cap + 1; uoff = np.concatenate([[0], np.cumsum(4 * W)]); Uf = np.concatenate([r.random(4 * w) for r, w in zip(rngs, W)])
    off = np.concatenate([[0], np.cumsum(W)]); ncf = np.zeros(off[-1], np.int64); gpf = np.zeros(off[-1], np.int64)
    AI = np.array([j["ai"] for j in jobs], np.int64); DI = np.array([j["di"] for j in jobs], np.int64)
    logp = np.zeros(T); alive = np.ones(T, bool); nxt = np.ones(T, np.int64)
    t = np.arange(T); p = np.zeros(T, np.int64); m = Ls.copy(); dep = np.zeros(T, np.int64); mpar = Ls.copy(); chn = np.zeros(T, np.int64)
    n_type = np.zeros(2, np.int64)

    def run(r, typ=0, kn=None, j=None, R=None):
        z = np.zeros(len(r), np.int64)
        c = dict(typ=np.full(len(r), typ, np.int64), m=m[r], depth=dep[r], mpar=mpar[r], chain=chn[r], ai=AI[t[r]], di=DI[t[r]],
                 kn=z if kn is None else kn, j=z if j is None else j, R=z if R is None else R)
        return model_out3(model, {k: torch.as_tensor(v, device=dev) for k, v in c.items()})

    while len(t):
        n_ = len(t); k = np.zeros(n_, np.int64); vr = p == 0
        ev = np.nonzero(~(vr & (m == 1)))[0]; u = np.zeros(n_, np.int64); u[vr & (m == 1)] = 1
        if len(ev):
            o = run(ev); rho, pil = o[0], o[1]
            lq = F.logsigmoid(rho.double()).cpu().numpy(); lr_ = F.logsigmoid(-rho.double()).cpu().numpy()
            uu = (Uf[uoff[t[ev]] + p[ev]] < np.exp(lq)).astype(np.int64); u[ev] = uu; np.add.at(logp, t[ev], np.where(uu == 1, lq, lr_))
        k[u == 1] = 1
        if len(ev):
            s3 = np.nonzero((uu == 0) & (m[ev] >= 3))[0]
            if len(s3):
                kal = np.minimum(m[ev][s3], K); ar = torch.arange(2, K + 1, device=dev)
                lsm = torch.log_softmax(pil[s3].double().masked_fill(ar[None] > torch.as_tensor(kal, device=dev)[:, None], float("-inf")), -1).cpu().numpy()
                cdf = np.cumsum(np.exp(lsm), 1); rr = ev[s3]; uk = Uf[uoff[t[rr]] + W[t[rr]] + p[rr]]
                kk = np.minimum(2 + (cdf < uk[:, None]).sum(1), kal); k[rr] = kk; np.add.at(logp, t[rr], lsm[np.arange(len(rr)), kk - 2])
        k[(u == 0) & (m == 2)] = 2
        ncf[off[t] + p] = k
        ck = np.cumsum(k) - k; first = np.r_[True, t[1:] != t[:-1]]; base = np.maximum.accumulate(np.where(first, ck, 0))
        fc = nxt[t] + ck - base; np.add.at(nxt, t, k)
        dead = nxt - 1 > cap; newly = dead & alive; alive &= ~dead
        keep = alive[t]
        if newly.any():
            t, p, m, dep, mpar, chn, k, u, fc = t[keep], p[keep], m[keep], dep[keep], mpar[keep], chn[keep], k[keep], u[keep], fc[keep]
            n_ = len(t)
            if not n_:
                break
        R = m.copy(); kmx = int(k.max()) if n_ else 0; M = np.zeros((n_, max(kmx, 1)), np.int64)
        comp = np.zeros(n_, np.int64); lwA = np.zeros(n_); lwB = np.zeros(n_); SA = np.zeros(n_); SB = np.zeros(n_); hasg = np.zeros(n_, bool)
        for j in range(1, kmx):
            act = k > j; free = R - (k - j + 1)
            M[act & (free == 0), j - 1] = 1
            dr = np.nonzero(act & (free >= 1))[0]
            if len(dr):
                o = run(dr, 2, k[dr], np.full(len(dr), j, np.int64), R[dr]); wl = o[2].double().cpu().numpy()
                A1, B1, A2, B2 = [np.exp(v.double().cpu().numpy()) for v in o[3:7]]
                if j == 1:                                                             # 分叉类型：每次分叉抽一次（第 1 槽一定在 dr 里）
                    lwA[dr] = logsig(wl); lwB[dr] = logsig(-wl); hasg[dr] = True
                    comp[dr] = (Uf[uoff[t[dr]] + 3 * W[t[dr]] + p[dr]] >= np.exp(lwA[dr])).astype(np.int64)   # 0 = A（概率 w），1 = B
                    np.add.at(n_type, comp[dr], 1)
                else:
                    assert hasg[dr].all()
                cA = comp[dr] == 0
                us = Uf[uoff[t[dr]] + 2 * W[t[dr]] + fc[dr] + j - 1]
                x, _ = V1.bb_sample(free[dr], np.where(cA, A1, A2), np.where(cA, B1, B2), us)
                SA[dr] += lbb_np(x, free[dr], A1, B1); SB[dr] += lbb_np(x, free[dr], A2, B2); M[dr, j - 1] = x + 1
            R[act] -= M[act, j - 1]
        g = np.nonzero(hasg)[0]
        if len(g):
            np.add.at(logp, t[g], np.logaddexp(lwA[g] + SA[g], lwB[g] + SB[g]))         # 对分叉类型求和后的精确对数概率
        h = np.nonzero(k >= 2)[0]; M[h, k[h] - 1] = R[h]
        h1 = np.nonzero(k == 1)[0]; M[h1, 0] = m[h1]
        rep = np.repeat(np.arange(n_), k); slot = np.arange(len(rep)) - np.repeat(np.cumsum(k) - k, k)
        cm = M[rep, slot]; assert (cm >= 1).all()
        ct, cp = t[rep], fc[rep] + slot; gpf[off[ct] + cp] = p[rep]
        cch = np.where((k[rep] == 1) & (p[rep] > 0), chn[rep] + 1, 0)
        t, p, m, dep, mpar, chn = ct, cp, cm, dep[rep] + 1, m[rep], cch
    out = []
    for x in range(T):
        if not alive[x]:
            out.append(None); continue
        N = int(nxt[x] - 1)
        out.append(dict(nchild=ncf[off[x]:off[x] + N + 1].copy(), gpar=gpf[off[x]:off[x] + N + 1].copy(), N=N, L=int(Ls[x]), logp=float(logp[x]), bits_L=float(bL[x])))
    return out, n_type


def sample_all3(model, jobs, seed, caps, lpL, lwid, max_tries=200):
    res = [None] * len(jobs); tries = np.zeros(len(jobs), np.int64); pend = list(range(len(jobs))); ntype = np.zeros(2, np.int64)
    while pend:
        got, nt = sample_once3(model, [jobs[j] for j in pend], [tries[j] for j in pend], seed, caps, lpL, lwid); ntype += nt; nxt = []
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
    return res, ntype


def cmd_sample(a):
    import g0_common as G
    t_start = time.time(); dev = torch.device("cuda:0" if V1.GPU is not None else "cpu"); torch.set_num_threads(a.threads)
    model, ck = load_ckpt3(a.ckpt, dev); ds_names = ck["ds_names"]; lpL, lwid = ck["lpL"], ck["lwid"]
    caps = {an: v["cap"] for an, v in json.loads(V2.CAPF.read_text())["by_anat"].items()}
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
            jb = dict(an=an, ai=ai, i=i, ds=ds, di=ds_names.index(ds), src=str(f), N_g12=len(z["nchild"]) - 1, L_g12=V2.n_leaves(z["nchild"]))
            jb["L"] = jb["L_g12"] if a.variant == "primary" else None
            jobs.append(jb)
    print(f"作业 {len(jobs)}（{a.variant}），跳过 {len(skipped)}", flush=True)
    t0 = time.time(); res, ntype = sample_all3(model, jobs, a.seed, caps, lpL, lwid, a.max_tries); t_samp = time.time() - t0
    ok = [(jb, r) for jb, r in zip(jobs, res) if "error" not in r]; failed = [dict(an=jb["an"], i=jb["i"], n_reject=r["n_reject"]) for jb, r in zip(jobs, res) if "error" in r]
    trees = []
    for jb, r in ok:
        nc = r["nchild"]; assert int(nc.sum()) == r["N"] and len(nc) == r["N"] + 1 and nc[0] >= 1 and r["N"] <= caps[jb["an"]]
        assert np.array_equal(r["gpar"][1:], np.repeat(np.arange(r["N"] + 1), nc)) and V2.n_leaves(nc) == r["L"]
        C1.gen_to_stream(nc); trees.append(dict(nchild=nc, ai=jb["ai"], ds=jb["ds"]))
    ev = build_events3(trees, model.kmax, ds_names); bt = tree_bits3(model, ev, len(trees), dev); bs = np.array([-r["logp"] / LN2 for _, r in ok])
    dmax = float(np.max(np.abs(bt - bs))) if len(ok) else 0.0; assert dmax < 1e-6, f"采样累计与教师强制的对数概率不一致：{dmax}"
    for (jb, r), b in zip(ok, bt):
        f = sym / f"tau_{jb['an']}_tp_{jb['i']:04d}.npz"; tmp = Path(str(f)[:-4] + ".tmp.npz")
        np.savez_compressed(tmp, nchild=r["nchild"].astype(np.int16), gpar=r["gpar"].astype(np.int32), N=np.array(r["N"]), L=np.array(r["L"]),
                            logp_topo=np.array(-b), bits_topo=np.array(b), logp_unit=np.array("bit"), bits_L=np.array(r["bits_L"]), n_reject=np.array(r["n_reject"]),
                            an=np.array(jb["an"]), ds=np.array(jb["ds"]), seed=np.array([a.seed, jb["ai"], jb["i"], r["n_reject"]]), variant=np.array(a.variant),
                            L_src=np.array(jb["src"] if a.variant == "primary" else "p(L | 数据集)"))
        os.replace(tmp, f)
    for x in failed:
        f = sym / f"tau_{x['an']}_tp_{x['i']:04d}.npz"; tmp = Path(str(f)[:-4] + ".tmp.npz")
        np.savez(tmp, error=np.array("连续 %d 次超过分支数上限" % a.max_tries), n_reject=np.array(x["n_reject"])); os.replace(tmp, f)
    by = {}
    for an in C1.AN_ORDER:
        rs = [(jb, r) for jb, r in zip(jobs, res) if jb["an"] == an]
        if rs:
            g = [(jb, r) for jb, r in rs if "error" not in r]; rej = sum(r["n_reject"] for _, r in rs)
            by[an] = dict(n=len(rs), n_failed=len(rs) - len(g), n_reject_total=int(rej), reject_rate=float(rej / (rej + len(g))) if g else None,
                          L_median=float(np.median([r["L"] for _, r in g])) if g else None, N_median=float(np.median([r["N"] for _, r in g])) if g else None,
                          N_g12_median=float(np.median([jb["N_g12"] for jb, _ in rs])))
    meta = dict(section="EXPERIMENT_LOG §82.42.69 第 1d 步", variant=a.variant, ckpt=str(a.ckpt), ckpt_sha256=V1.sha256(a.ckpt), ckpt_epoch=int(ck["epoch"]), seed=a.seed, tau=1.0,
                L_source=("G1.2 τ1 同序号样本实际生成的树的叶数（" + str(V1.G12T1) + "）") if a.variant == "primary" else "p(L | 数据集)（同 v2）",
                ds_rule="g0_common.strata(an, 'sel_ref') 展开（= g12_sample.py 的作业表）", cap=str(V2.CAPF), max_tries=a.max_tries, n_jobs=len(jobs), n_failed=len(failed),
                failed=failed, skipped=skipped, by_anat=by, split_type_draws=dict(A=int(ntype[0]), B=int(ntype[1]), note="含被拒绝的尝试"),
                max_abs_bits_diff_sample_vs_teacher=dmax, sec_sample=round(t_samp, 2), sec_total=round(time.time() - t_start, 2), cmd=" ".join(sys.argv),
                commit=V1.commit_hash(), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    (Path(a.out) / "sampler.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("skipped", "failed")}, ensure_ascii=False, indent=1), flush=True)


# ------------------------------------------------------------------------------------------------
# eval：v2 的 cmd_eval（即 v1 的 L1 全套 + 汇总），结果里的 TP 臂改记为 v3
# ------------------------------------------------------------------------------------------------
def cmd_eval(a):
    V2.cmd_eval(argparse.Namespace(variant=a.variant, sym=a.sym, out=a.out, gpu=None))
    print("（以上各表的 TP 臂、以及汇总表表头里的「v2」一列，都是本次评估的 v3）", flush=True)
    r = json.loads(Path(a.out).read_text())
    r["_meta"]["arm_TP"] = f"拓扑先验 v3（分叉类型混合，§82.42.69 第 1d 步），{a.variant} 版；符号 {a.sym}"
    r["_summary"] = r.pop("_v2_summary"); r["_summary"]["note"] = r["_summary"]["note"].replace("TP = v2", "TP = v3")
    Path(a.out).write_text(json.dumps(r, indent=1, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------
# diag：v2 的 ①–④ 换成 v3 模型 + ⑤ 第 1 代分裂直接拟合两成分 BB 混合的上限核对
# ------------------------------------------------------------------------------------------------
@torch.no_grad()
def cmd_diag(a):
    """① u 的校准与单子占比；② k 的校准；③ 二分裂（k = 2）给定真实上下文时模型（混合）预测的「大子树叶占比」期望 vs 实测，按深度 / 叶预算；
    ④ v2 的槽位顺序数据核对（只读数据，原样复用）；⑤ 第 1 代二分裂直接拟合一个共享的两成分 BB 混合（5 个参数，log α、log β 与模型同样软限幅 ±7，最大似然，多起点），
    看这一族在槽位顺序下给出的期望大占比 vs 实测（与 ④ 的单一 BB 对照）。"""
    from scipy.optimize import minimize
    dev = torch.device("cpu"); torch.set_num_threads(16); model, ck = load_ckpt3(a.ckpt, dev); ds_names = ck["ds_names"]; K = model.kmax
    ref = V1.load_trees("sel_ref"); ev = build_events3(ref, K, ds_names); an_of = np.array([t["ai"] for t in ref])[ev["tree"]]
    rho, pil, wl, la1, lb1, la2, lb2 = model_out3(model, V1.to_t(ev, slice(None), dev))
    Pu = torch.sigmoid(rho.double()).numpy(); kal = torch.as_tensor(np.where(ev["typ"] == 1, ev["kallow"], 2))
    Pk = torch.softmax(pil.double().masked_fill(torch.arange(2, K + 1)[None] > kal[:, None], float("-inf")), -1).numpy()
    w = torch.sigmoid(wl.double()).numpy(); A1, B1, A2, B2 = [np.exp(v.double().numpy()) for v in (la1, lb1, la2, lb2)]
    s = np.nonzero((ev["typ"] == 2) & (ev["kn"] == 2))[0]; fr = ev["free"][s]; Mm = ev["R"][s]                 # k = 2 只有 j = 1 一个槽
    L_ = fr + 1; off = np.cumsum(L_) - L_; seg = np.repeat(np.arange(len(s)), L_); x = (np.arange(int(L_.sum())) - np.repeat(off, L_)).astype(np.float64)
    f = fr[seg].astype(np.float64)
    pm = w[s][seg] * np.exp(lbb_np(x, f, A1[s][seg], B1[s][seg])) + (1 - w[s][seg]) * np.exp(lbb_np(x, f, A2[s][seg], B2[s][seg]))
    Md = Mm[seg].astype(np.float64); e_model = np.add.reduceat(pm * np.maximum(x + 1, Md - x - 1) / Md, off)
    m1 = ev["y"][s] + 1; obs = np.maximum(m1, Mm - m1) / Mm; dep = ev["depth"][s]; mm = ev["m"][s]; ans = an_of[s]
    dbin = lambda d: "1" if d == 1 else "2" if d == 2 else "3" if d == 3 else "4–6" if d <= 6 else "≥7"
    zbin = lambda n: "3–9" if n < 10 else "10–49" if n < 50 else "50–199" if n < 200 else "≥200"
    out = dict(note=cmd_diag.__doc__, ckpt=str(a.ckpt), by_anat={})
    for ai, an in enumerate(C1.AN_ORDER):
        d = {}; rows = {}
        for arm, trees in (("real", [t["nchild"] for t in ref if t["an"] == an]),
                           ("v3", [np.load(f)["nchild"].astype(np.int64) for f in sorted(glob.glob(str(Path(a.sym) / f"tau_{an}_tp_*.npz"))) if "error" not in np.load(f).files])):
            n1 = tot = 0
            for nc in trees:
                kk = nc[1:]; n1 += int((kk == 1).sum()); tot += len(kk)
            rows[arm] = dict(n_tree=len(trees), unary_pct=round(100 * n1 / tot, 2))
        d["unary"] = rows
        mu = (ev["typ"] == 0) & (an_of == ai)
        d["u_calib"] = {nm: dict(model=round(float(Pu[mu & cond].mean()), 4), real=round(float(ev["y"][mu & cond].mean()), 4), n=int((mu & cond).sum()))
                        for nm, cond in (("m=1", ev["m"] == 1), ("m≥2", ev["m"] >= 2), ("depth≤2", ev["depth"] <= V2.SHALLOW)) if (mu & cond).any()}
        mk = (ev["typ"] == 1) & (an_of == ai)
        d["k_calib"] = {f"k{k}": dict(model=round(float(Pk[mk, k - 2].mean()), 4), real=round(float((ev["y"][mk] == k).mean()), 4)) for k in (2, 3)} if mk.any() else {}
        g = ans == ai
        for name, keyf, keys, src in (("binary_share_by_depth", dbin, ("1", "2", "3", "4–6", "≥7"), dep), ("binary_share_by_leafbudget", zbin, ("3–9", "10–49", "50–199", "≥200"), mm)):
            lab = np.array([keyf(v) for v in src[g]]) if g.any() else np.array([])
            d[name] = {kk: dict(n=int((lab == kk).sum()), obs=round(float(obs[g][lab == kk].mean()), 3), model=round(float(e_model[g][lab == kk].mean()), 3))
                       for kk in keys if (lab == kk).sum() >= 5}
        g1 = g & (dep == 1)
        d["depth1_model_w_median"] = round(float(np.median(w[s][g1])), 3) if g1.any() else None
        out["by_anat"][an] = d
        print(f"== {an}  单子 % 真实 {rows['real']['unary_pct']} v3 {rows['v3']['unary_pct']}；u 校准（模型 / 实测）："
              + "  ".join(f"{kk} {v['model']}/{v['real']}" for kk, v in d["u_calib"].items()) + "；k 校准：" + "  ".join(f"{kk} {v['model']}/{v['real']}" for kk, v in d["k_calib"].items()))
        print(f"   二分裂大子树叶占比 按深度（实测 / 模型期望）：" + "  ".join(f"{kk}: {v['obs']}/{v['model']} (n={v['n']})" for kk, v in d["binary_share_by_depth"].items())
              + f"；第 1 代 w 中位 {d['depth1_model_w_median']}")
        print(f"   二分裂大子树叶占比 按叶预算（实测 / 模型期望）：" + "  ".join(f"{kk}: {v['obs']}/{v['model']} (n={v['n']})" for kk, v in d["binary_share_by_leafbudget"].items()))
    out["slot_order_depth1"] = V2.slot_order_depth1()
    # ⑤ 两成分 BB 混合直接拟合（第 1 代二分裂，训练集与 sel_ref）
    res5 = {}
    for part in ("train", "sel_ref"):
        trees = V1.load_trees(part); res5[part] = {}
        for an in C1.AN_ORDER:
            m1s, ms = [], []
            for t in (t for t in trees if t["an"] == an):
                nc = t["nchild"]; gp, start, depth, leaf, _ = V2.tree_struct2(nc)
                for p in np.nonzero((depth == 1) & (nc == 2))[0]:
                    m1s.append(int(leaf[start[p]])); ms.append(int(leaf[p]))
            if len(ms) < 10:
                continue
            m1v, mv = np.array(m1s), np.array(ms); okk = mv - 2 >= 1; xx = (m1v - 1).astype(float)[okk]; ff = (mv - 2).astype(float)[okk]

            ex_ = lambda v: math.exp(LOGA_MAX * math.tanh(v / LOGA_MAX))             # 与模型同一族：log α、log β 软限幅 ±7

            def nll(th):
                lw1, lw2 = logsig(th[0]), logsig(-th[0])
                return -float(np.logaddexp(lw1 + lbb_np(xx, ff, ex_(th[1]), ex_(th[2])), lw2 + lbb_np(xx, ff, ex_(th[3]), ex_(th[4]))).sum())
            starts = [np.zeros(5), np.array([0.0, math.log(20), math.log(25), math.log(0.3), math.log(3)]), np.array([1.0, math.log(5), math.log(5), math.log(0.1), math.log(1)]),
                      np.array([-1.0, math.log(50), math.log(60), math.log(0.5), math.log(10)])]
            best = min((minimize(nll, s0, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-8, maxiter=20000, maxfev=20000)) for s0 in starts), key=lambda r: r.fun)
            th = best.x; ww = 1 / (1 + math.exp(-th[0])); a1, b1, a2, b2 = [ex_(v) for v in th[1:]]
            ex = []
            for mmv, fv in zip(mv[okk], ff):
                xs = np.arange(int(fv) + 1, dtype=np.float64); pmf = ww * np.exp(lbb_np(xs, fv, a1, b1)) + (1 - ww) * np.exp(lbb_np(xs, fv, a2, b2))
                ex.append(float((pmf * np.maximum(xs + 1, mmv - xs - 1) / mmv).sum()))
            res5[part][an] = dict(n=int(okk.sum()), w=round(ww, 3), comp1=[round(a1, 3), round(b1, 3)], comp2=[round(a2, 3), round(b2, 3)],
                                  comp1_mean=round(a1 / (a1 + b1), 3), comp2_mean=round(a2 / (a2 + b2), 3), nll=round(best.fun, 3),
                                  expected_max_share=round(float(np.mean(ex)), 3), obs_max_share=round(float(np.mean(np.maximum(m1v, mv - m1v)[okk] / mv[okk])), 3))
            print(f"   ⑤ {part:7s} {an:10s} 第 1 代二分裂两成分 BB 混合 n={okk.sum()} w={ww:.3f} 成分 1 (α, β)=({a1:.2f}, {b1:.2f}) 均值 {a1 / (a1 + b1):.3f}，"
                  f"成分 2 ({a2:.2f}, {b2:.2f}) 均值 {a2 / (a2 + b2):.3f} → 期望大占比 {res5[part][an]['expected_max_share']}（实测 {res5[part][an]['obs_max_share']}）")
    out["mixture_fit_depth1"] = res5
    out["time"] = time.strftime("%Y-%m-%d %H:%M:%S"); out["cmd"] = " ".join(sys.argv)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit"); f.add_argument("--out", default=str(OUT3)); f.add_argument("--limit-per-anat", type=int, default=0)
    f.add_argument("--width", type=int, default=128); f.add_argument("--depth", type=int, default=2); f.add_argument("--batch", type=int, default=8192)
    f.add_argument("--lr", type=float, default=2e-3); f.add_argument("--lr-min", type=float, default=2e-5); f.add_argument("--max-epochs", type=int, default=200)
    f.add_argument("--patience", type=int, default=20); f.add_argument("--seed", type=int, default=0); f.add_argument("--threads", type=int, default=16)
    f.add_argument("--resume", action="store_true"); f.add_argument("--gpu", default=None)
    s = sub.add_parser("sample"); s.add_argument("--ckpt", default=str(OUT3 / "best.pt")); s.add_argument("--variant", default="primary", choices=["primary", "standalone"])
    s.add_argument("--out", default=None); s.add_argument("--limit", type=int, default=0); s.add_argument("--seed", type=int, default=None)
    s.add_argument("--max-tries", type=int, default=200); s.add_argument("--threads", type=int, default=16); s.add_argument("--gpu", default=None)
    e = sub.add_parser("eval"); e.add_argument("--variant", default="primary", choices=["primary", "standalone"]); e.add_argument("--sym", default=None); e.add_argument("--out", default=None)
    e.add_argument("--gpu", default=None)
    d = sub.add_parser("diag"); d.add_argument("--ckpt", default=str(OUT3 / "best.pt")); d.add_argument("--sym", default=str(OUT3 / "gen_tau" / "symbols"))
    d.add_argument("--out", default=str(OUT3 / "diag_train.json"))
    a = ap.parse_args()
    if a.cmd == "sample":
        a.out = a.out or str(OUT3 / ("gen_tau" if a.variant == "primary" else "gen_tau_standalone"))
        a.seed = a.seed if a.seed is not None else (V1.SEED_SAMPLE if a.variant == "primary" else V1.SEED_SAMPLE + 1)
    if a.cmd == "eval":
        a.sym = a.sym or str(OUT3 / ("gen_tau" if a.variant == "primary" else "gen_tau_standalone") / "symbols")
        a.out = a.out or str(OUT3 / ("eval_l1_train.json" if a.variant == "primary" else "eval_l1_train_standalone.json"))
    {"fit": cmd_fit, "sample": cmd_sample, "eval": cmd_eval, "diag": cmd_diag}[a.cmd](a)


if __name__ == "__main__":
    main()
