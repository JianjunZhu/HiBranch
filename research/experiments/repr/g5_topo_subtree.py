#!/usr/bin/env python3
"""E3 子树补全的拓扑部分：在冻结的拓扑先验 v3（outputs/gen5/topo_prior_v3/best.pt，FREEZE_TOPO_V3.json）下
  (1) 子树叶预算 m 的精确后验 p(m | 观测拓扑, 解剖, 数据集, 截桩非叶)；(2) 在任意起始状态（截桩）下按 m 采样子树（sample_subtree）。
新文件；只 import 冻结的 g5_topo_prior / _v2 / _v3，不改它们（设计稿 §0 第 3 条：采样器只能从虚根开始，故另写）。

v3 的生成过程（自上而下分配叶预算）：每个结点 x 带叶数 m_x；事件 = u（是否单子延续）、k（子数，m ≥ 3 且非单子时）、分裂（各槽叶数，Beta-二项混合，
分叉类型求和）。整树对数概率 = log p(L | 数据集) + Σ_事件。事件 x 的特征只依赖 x 的 m、深度、父结点叶数 mpar、单子链长、解剖、数据集（分裂事件另有 k、j、R）。
(1) 后验：残缺树中截桩 s 是叶；补全后 s 的子树有 m 个叶，于是 L = L_obs − 1 + m，s 的祖先 A（含虚根）的叶数都 + (m − 1)。
    s 子树内的事件（含 s 自身的 u / k / 分裂）对一切 m 个叶的子树求和恰为 1；其外的事件中，只有结点 ∈ (A ∪ A 的子结点) \\ {s} 的事件随 m 变
    （m 或 mpar 变；分裂事件的 R / free / y 随之变，存在与否也可能变）。于是
      log p(m | ·) = log p(L_obs − 1 + m | ds) + Σ_{受影响结点的事件}(m) + log P(截桩非叶 | m) + 常数，
    P(截桩非叶 | m) = 1（m ≥ 2）或 p(u = 1 | 截桩状态, m = 1)（m = 1：单子延续）。枚举 m = 1..M_max（M_max = 分支数上限 − 当前分支数），精确归一化。
    「截桩非叶」：切断点位置作为输入已知（截桩处原有后代），见 EXPERIMENT_LOG E3 预登记。
    核对（check_posterior）：与「整树教师强制、去掉子树内事件」的差在不同 m 之间逐项一致（< 1e-8 nat）。
(2) sample_subtree：sample_once3 的逐层成批写法，起始状态 = (m, 深度, mpar, 单子链长)，虚根改用显式标志（这里恒为 False）；
    m = 1 且要求非叶时根上的 u 强制为 1（其对数概率另记 logp_force，条件样本的对数概率 = logp − logp_force）。
    超过分支数上限（cap − 当前分支数）的样本整棵重抽（同 v3 的拒绝规则，最多 200 次）。
    核对：采样累计的对数概率 = 拼回整树后对子树内事件的教师强制对数概率（断言 < 1e-6）。
拓扑修正臂（E3 §82.42.140）：complete(..., logw={截桩: m → 对数权重})，对每个截桩的后验乘似然比再归一化；缺省 None 与原版逐位相同。
多个截桩：先按截桩顺序逐个条件抽样（未抽到的截桩取叶），再做 2 遍 Gibbs 扫描（每个截桩在其余截桩当前子树给定下重抽 m 与子树），共 3 遍。
解释器 nnunet_v4。import 本模块须早于 import torch（g5_topo_prior 在 import 时按 --gpu 绑卡；没有 --gpu 时隐藏全部 GPU，本模块只用 CPU）。
"""
import json, math, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g5_topo_prior_v3 as V3                                                        # noqa: E402（先绑卡）
V2, V1 = V3.V2, V3.V1
import g1_common as C1                                                               # noqa: E402
import torch                                                                         # noqa: E402
import torch.nn.functional as F                                                      # noqa: E402

ROOT = C1.ROOT
CKPT = ROOT / "outputs/gen5/topo_prior_v3/best.pt"
LN2 = math.log(2)


class Prior:
    def __init__(self, dev="cpu"):
        self.dev = torch.device(dev); self.model, ck = V3.load_ckpt3(CKPT, self.dev); self.model.eval()
        self.ds_names = ck["ds_names"]; self.lpL, self.lwid = ck["lpL"], ck["lwid"]; self.kmax = int(self.model.kmax)
        self.caps = {an: v["cap"] for an, v in json.loads(V2.CAPF.read_text())["by_anat"].items()}
        self.sha = V1.sha256(CKPT)

    def logpL(self, L, di):
        return np.array([-V2.bits_L(int(x), di, self.lpL, self.lwid) * LN2 for x in np.atleast_1d(L)])

    @torch.no_grad()
    def terms(self, c):
        """事件列 dict（numpy int64）→ (lp_node, l1, l2, wl)（float64 numpy）。"""
        t = {k: torch.as_tensor(np.asarray(v, np.int64), device=self.dev) for k, v in c.items()}
        return [x.cpu().numpy() for x in V3.event_terms3(self.model, t)]


# ------------------------------------------------------------------------------------------------
# 结构与拼接
# ------------------------------------------------------------------------------------------------
def struct(nchild):
    gp, start, depth, leaf, ch = V2.tree_struct2(np.asarray(nchild, np.int64))
    return dict(nc=np.asarray(nchild, np.int64), gp=gp, start=start, depth=depth, leaf=leaf, ch=ch, N=len(nchild) - 1)


def merge(nchild_obs, subs):
    """nchild_obs：生成顺序（位置 0 = 虚根）；subs：{截桩生成位置 s: 子树的局部生成顺序 nchild（位置 0 = 截桩自身）}。
    → (整树 nchild, obs_pos (n_obs + 1,)：观测位置 → 整树位置, {s: 局部位置 → 整树位置})。兄弟次序：观测部分不变；新子结点按局部顺序。"""
    nco = np.asarray(nchild_obs, np.int64); n = len(nco) - 1; gpo = np.zeros(n + 1, np.int64); gpo[1:] = np.repeat(np.arange(n + 1), nco)
    par = list(gpo[1:] - 1); ids = {}
    for s, sub in subs.items():
        sub = np.asarray(sub, np.int64); ns = len(sub) - 1
        if ns == 0:
            continue
        gpl = np.repeat(np.arange(ns + 1), sub); loc = np.empty(ns + 1, np.int64); loc[0] = s - 1
        for lp in range(1, ns + 1):
            loc[lp] = len(par); par.append(int(loc[gpl[lp - 1]]))
        ids[s] = loc
    par = np.asarray(par, np.int64); g = C1.stream_to_gen(par); pos = np.empty(len(par), np.int64); pos[g["order"]] = np.arange(1, len(par) + 1)
    obs_pos = np.zeros(n + 1, np.int64); obs_pos[1:] = pos[:n]
    sub_pos = {s: np.r_[obs_pos[s], pos[loc[1:]]] for s, loc in ids.items()}
    for s, sub in subs.items():
        if len(sub) == 1:
            sub_pos[s] = np.array([obs_pos[s]])
    return g["nchild"].astype(np.int64), obs_pos, sub_pos


def subtree_local(nchild, s):
    """整树（生成顺序）中以 s 为根的子树 → 局部生成顺序 nchild（位置 0 = s）与局部 → 整树位置。"""
    st = struct(nchild); nc = st["nc"]; order = [s]; i = 0
    while i < len(order):
        x = order[i]; order += list(range(int(st["start"][x]), int(st["start"][x] + nc[x]))); i += 1
    order = np.asarray(order, np.int64)
    return nc[order].copy(), order


def subtree_nodes(nchild, s):
    return subtree_local(nchild, s)[1]


# ------------------------------------------------------------------------------------------------
# 教师强制（带结点号的事件）
# ------------------------------------------------------------------------------------------------
def events_nodes(nchild, ai, di, kmax):
    """V2.tree_events2 的事件 + 每个事件的决策结点（u / k：该结点；分裂：父结点 q）+ 组号。"""
    ev = V2.tree_events2(nchild, ai, di, kmax); st = struct(nchild); nc, gp, start, leaf = st["nc"], st["gp"], st["start"], st["leaf"]; N = st["N"]; L = int(leaf[0])
    pu = np.arange(N + 1) if L >= 2 else np.arange(1, N + 1); pk = np.nonzero((nc >= 2) & (leaf >= 3))[0]
    c = np.arange(1, N + 1); q = gp[c]; j = c - start[q] + 1; k = nc[q]
    Lx = np.zeros(N + 2, np.int64); Lx[2:] = np.cumsum(leaf[1:]); R = leaf[q] - (Lx[c] - Lx[start[q]]); free = R - (k - j + 1)
    s = (k >= 2) & (j < k) & (free >= 1)
    node = np.concatenate([pu, pk, q[s]]); assert len(node) == len(ev["typ"])
    ev = V3.add_groups(ev)
    return ev, node


def teacher_logp(prior, nchild, ai, di, node_mask=None):
    """→ 对数概率（nat）：node_mask（(N + 1,) bool）为真的决策结点上的事件之和（缺省全部；不含 p(L)）。"""
    ev, node = events_nodes(nchild, ai, di, prior.kmax)
    c = {k: ev[k] for k in ("typ", "m", "depth", "mpar", "chain", "ai", "di", "kn", "j", "R", "free", "kallow", "y")}
    lp_node, l1, l2, wl = prior.terms(c); sel = np.ones(len(node), bool) if node_mask is None else np.asarray(node_mask)[node]
    tot = float(lp_node[sel].sum()); gid = ev["gid"]; G = int(gid.max()) + 1 if len(gid) else 0
    first = (ev["typ"] == 2) & (ev["j"] == 1)
    if G:
        S1 = np.bincount(gid, l1 * sel, G); S2 = np.bincount(gid, l2 * sel, G); W = np.zeros(G); W[gid[first]] = wl[first]
        isg = np.zeros(G, bool); isg[gid[first & sel]] = True
        mix = np.logaddexp(V3.logsig(W) + S1, V3.logsig(-W) + S2); tot += float(mix[isg].sum())
    return tot


# ------------------------------------------------------------------------------------------------
# (1) m 的后验
# ------------------------------------------------------------------------------------------------
def posterior_m(prior, nchild, s, ai, di, an, require_nonleaf=True):
    """nchild：当前整树（截桩 s 为叶）。→ (ms, logpost 归一化, info)。"""
    st = struct(nchild); nc, gp, start, depth, leaf, ch = st["nc"], st["gp"], st["start"], st["depth"], st["leaf"], st["ch"]; N = st["N"]
    assert nc[s] == 0, "截桩须为叶"
    K = prior.kmax; Mmax = int(math.floor(prior.caps[an])) - N
    if Mmax < 1:
        return None, None, dict(reason="已达分支数上限")
    ms = np.arange(1, Mmax + 1); dl = ms - 1; M = len(ms)
    inA = np.zeros(N + 1, bool); x = s
    while x > 0:
        x = gp[x]; inA[x] = True                                                      # 祖先（含虚根 0）
    A = np.nonzero(inA)[0]
    kids = lambda x: np.arange(start[x], start[x] + nc[x])
    U = sorted(set(A.tolist()) | {int(c) for a in A for c in kids(a)}); U = np.array([u for u in U if u != s], np.int64)
    inS = inA.copy(); inS[s] = True                                                  # 叶数随 m 变的结点：祖先 + 截桩自身（截桩的叶数 = m 进入父结点的分裂事件）
    lm = lambda x: leaf[x][None, :] + dl[:, None] * inS[x][None, :]                  # (M, len(x))
    rows = []                                                                        # 每块：dict(列 → (M, r)) 与 mask (M, r)，组号 (r,)
    # u 事件
    mU = lm(U); mpU = np.where(U[None, :] == 0, lm(np.zeros(1, np.int64))[:, :1].repeat(len(U), 1), lm(gp[U]))
    validU = np.where(U[None, :] == 0, mU >= 2, True)
    rows.append(dict(typ=0, m=mU, mpar=mpU, node=U, y=np.broadcast_to((nc[U] == 1).astype(np.int64), mU.shape), valid=validU, kn=0, j=0, R=0, free=0, kallow=0, grp=None))
    # k 事件
    Uk = U[nc[U] >= 2]
    if len(Uk):
        mk = lm(Uk); mpk = np.where(Uk[None, :] == 0, lm(np.zeros(1, np.int64))[:, :1].repeat(len(Uk), 1), lm(gp[Uk]))
        rows.append(dict(typ=1, m=mk, mpar=mpk, node=Uk, y=np.broadcast_to(nc[Uk], mk.shape), valid=mk >= 3, kn=0, j=0, R=0, free=0,
                         kallow=np.minimum(mk, K), grp=None))
    # 分裂事件（受影响结点上的每一槽）
    Q = U[nc[U] >= 2]; qs, cs, js, gq = [], [], [], []
    for gi, q in enumerate(Q):
        cc = kids(q); qs += [q] * len(cc); cs += cc.tolist(); js += list(range(1, len(cc) + 1)); gq += [gi] * len(cc)
    if qs:
        qs, cs, js, gq = (np.asarray(v, np.int64) for v in (qs, cs, js, gq)); kq = nc[qs]
        mq = lm(qs); mpq = np.where(qs[None, :] == 0, lm(np.zeros(1, np.int64))[:, :1].repeat(len(qs), 1), lm(gp[qs]))
        lc = lm(cs); pref = np.zeros_like(lc)
        for gi in range(len(Q)):
            ii = np.nonzero(gq == gi)[0]; pref[:, ii] = np.cumsum(lc[:, ii], 1) - lc[:, ii]
        R = mq - pref; free = R - (kq - js + 1)[None, :]; y = lc - 1
        valid = (js[None, :] < kq[None, :]) & (free >= 1)
        rows.append(dict(typ=2, m=mq, mpar=mpq, node=qs, y=y, valid=valid, kn=np.broadcast_to(kq, mq.shape), j=np.broadcast_to(js, mq.shape), R=R, free=free,
                         kallow=0, grp=gq))
    tot = np.zeros(M)
    for b in rows:
        shp = b["m"].shape; r = shp[1]
        if r == 0:
            continue
        full = lambda v: np.broadcast_to(np.asarray(v, np.int64), shp).reshape(-1)
        node = b["node"]; vd = b["valid"]
        c = dict(typ=full(b["typ"]), m=np.maximum(full(b["m"]), 1), depth=full(depth[node][None, :]), mpar=np.maximum(full(b["mpar"]), 1),
                 chain=full(ch[node][None, :]), ai=full(ai), di=full(di), kn=full(b["kn"]), j=full(b["j"]), R=np.maximum(full(b["R"]), 1),
                 free=np.maximum(full(b["free"]), 0), kallow=np.clip(full(b["kallow"]), 2, K), y=full(b["y"]))
        if b["typ"] == 2:
            c["y"] = np.clip(c["y"], 0, c["free"])
        if b["typ"] == 1:
            c["y"] = np.minimum(c["y"], c["kallow"])
        lp_node, l1, l2, wl = (v.reshape(shp) for v in prior.terms(c))
        if b["typ"] in (0, 1):
            tot += np.where(vd, lp_node, 0.0).sum(1)
        else:
            G = int(b["grp"].max()) + 1; S1 = np.zeros((M, G)); S2 = np.zeros((M, G)); W = np.zeros((M, G)); has = np.zeros((M, G), bool)
            for gi in range(G):
                ii = np.nonzero(b["grp"] == gi)[0]; S1[:, gi] = np.where(vd[:, ii], l1[:, ii], 0).sum(1); S2[:, gi] = np.where(vd[:, ii], l2[:, ii], 0).sum(1)
                W[:, gi] = wl[:, ii[0]]; has[:, gi] = vd[:, ii[0]]                     # 第 1 槽有随机性 ⇔ 该次分叉有分裂事件
                assert not (vd[:, ii].any(1) & ~vd[:, ii[0]]).any(), "有分裂事件却不在第 1 槽"
            mix = np.logaddexp(V3.logsig(W) + S1, V3.logsig(-W) + S2); tot += np.where(has, mix, 0.0).sum(1)
    tot += prior.logpL(leaf[0] + dl, di)
    lforce = 0.0
    if require_nonleaf:                                                              # m = 1：截桩非叶 ⇔ 单子延续 u = 1
        c = dict(typ=[0], m=[1], depth=[depth[s]], mpar=[int(leaf[gp[s]]) if gp[s] > 0 else int(leaf[0])], chain=[ch[s]], ai=[ai], di=[di], kn=[0], j=[0], R=[1],
                 free=[0], kallow=[2], y=[1])
        lforce = float(prior.terms(c)[0][0]); tot[0] += lforce
    lp = tot - np.logaddexp.reduce(tot)
    return ms, lp, dict(Mmax=Mmax, n_aff_nodes=int(len(U)), lforce_m1=lforce, raw=tot)


def check_posterior(prior, nchild, s, ai, di, an, ms_chk=(1, 2, 3, 5, 9)):
    """核对快速后验：Σ_受影响事件(m) 的差 = 整树教师强制（去掉 s 子树内事件）的差（规范子树：m 个叶的毛虫形）。"""
    ms, lp, info = posterior_m(prior, nchild, s, ai, di, an, require_nonleaf=False); raw = info["raw"]; out = []
    for m in ms_chk:
        if m > ms[-1]:
            continue
        sub = caterpillar(m); full, op, sp = merge(nchild, {s: sub}); mask = np.ones(len(full), bool); mask[sp[s]] = False
        L = int(struct(full)["leaf"][0]); out.append((m, teacher_logp(prior, full, ai, di, mask) + float(prior.logpL(L, di)[0]), raw[m - 1]))
    d = [(a - out[0][1]) - (b - out[0][2]) for _, a, b in out]
    return max(abs(x) for x in d), out


def caterpillar(m):
    """m 个叶的局部子树（位置 0 = 根）：m = 1 为单点；否则根有 2 个子（叶 + 内部），逐层延伸。"""
    if m == 1:
        return np.array([0], np.int64)
    nc = []
    rem = m
    while rem >= 2:
        nc.append(2); rem -= 1
    # 广度优先：根 2 子（叶、内部）；内部又 2 子 ……
    out = [2]
    for i in range(m - 2):
        out += [0, 2]
    out += [0, 0]
    return np.asarray(out, np.int64)


# ------------------------------------------------------------------------------------------------
# (2) 任意起始状态的子树采样
# ------------------------------------------------------------------------------------------------
@torch.no_grad()
def sample_once(prior, jobs, tries):
    """jobs：dict(ai, di, m, dep, mpar, chn, cap（新分支数上限）, force（m = 1 时根 u 强制 1）, key（随机数键列表）)。
    → [dict(nchild（局部，位置 0 = 截桩）, N, logp, logp_force) 或 None（超上限）]。结构同 V3.sample_once3（位置 p 的均匀数分段同其规则）。"""
    model = prior.model; dev = prior.dev; K = model.kmax; T = len(jobs)
    cap = np.array([int(j["cap"]) for j in jobs], np.int64); rngs = [np.random.default_rng(list(j["key"]) + [int(t)]) for j, t in zip(jobs, tries)]
    W = cap + 1; uoff = np.concatenate([[0], np.cumsum(4 * W)]); Uf = np.concatenate([r.random(4 * w) for r, w in zip(rngs, W)])
    off = np.concatenate([[0], np.cumsum(W)]); ncf = np.zeros(off[-1], np.int64)
    AI = np.array([j["ai"] for j in jobs], np.int64); DI = np.array([j["di"] for j in jobs], np.int64); FORCE = np.array([bool(j["force"]) for j in jobs])
    logp = np.zeros(T); lforce = np.zeros(T); alive = np.ones(T, bool); nxt = np.ones(T, np.int64)
    t = np.arange(T); p = np.zeros(T, np.int64); m = np.array([j["m"] for j in jobs], np.int64); dep = np.array([j["dep"] for j in jobs], np.int64)
    mpar = np.array([j["mpar"] for j in jobs], np.int64); chn = np.array([j["chn"] for j in jobs], np.int64)

    def run(r, typ=0, kn=None, j=None, R=None):
        z = np.zeros(len(r), np.int64)
        c = dict(typ=np.full(len(r), typ, np.int64), m=m[r], depth=dep[r], mpar=mpar[r], chain=chn[r], ai=AI[t[r]], di=DI[t[r]],
                 kn=z if kn is None else kn, j=z if j is None else j, R=z if R is None else R)
        return V3.model_out3(model, {k: torch.as_tensor(v, device=dev) for k, v in c.items()})

    while len(t):
        n_ = len(t); k = np.zeros(n_, np.int64); ev = np.arange(n_); u = np.zeros(n_, np.int64)       # 显式虚根标志恒假：每个结点都有 u 事件
        o = run(ev); rho, pil = o[0], o[1]
        lq = F.logsigmoid(rho.double()).cpu().numpy(); lr_ = F.logsigmoid(-rho.double()).cpu().numpy()
        uu = (Uf[uoff[t] + p] < np.exp(lq)).astype(np.int64)
        fr = (p == 0) & FORCE[t] & (m == 1)
        uu[fr] = 1; np.add.at(lforce, t[fr], lq[fr])
        u[:] = uu; np.add.at(logp, t, np.where(uu == 1, lq, lr_))
        k[u == 1] = 1
        s3 = np.nonzero((uu == 0) & (m >= 3))[0]
        if len(s3):
            kal = np.minimum(m[s3], K); ar = torch.arange(2, K + 1, device=dev)
            lsm = torch.log_softmax(pil[s3].double().masked_fill(ar[None] > torch.as_tensor(kal, device=dev)[:, None], float("-inf")), -1).cpu().numpy()
            cdf = np.cumsum(np.exp(lsm), 1); uk = Uf[uoff[t[s3]] + W[t[s3]] + p[s3]]
            kk = np.minimum(2 + (cdf < uk[:, None]).sum(1), kal); k[s3] = kk; np.add.at(logp, t[s3], lsm[np.arange(len(s3)), kk - 2])
        k[(u == 0) & (m == 2)] = 2
        ncf[off[t] + p] = k
        ck = np.cumsum(k) - k; first = np.r_[True, t[1:] != t[:-1]]; base = np.maximum.accumulate(np.where(first, ck, 0))
        fc = nxt[t] + ck - base; np.add.at(nxt, t, k)
        dead = nxt - 1 > cap; newly = dead & alive; alive &= ~dead; keep = alive[t]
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
                if j == 1:
                    lwA[dr] = V3.logsig(wl); lwB[dr] = V3.logsig(-wl); hasg[dr] = True
                    comp[dr] = (Uf[uoff[t[dr]] + 3 * W[t[dr]] + p[dr]] >= np.exp(lwA[dr])).astype(np.int64)
                else:
                    assert hasg[dr].all()
                cA = comp[dr] == 0; us = Uf[uoff[t[dr]] + 2 * W[t[dr]] + fc[dr] + j - 1]
                x, _ = V1.bb_sample(free[dr], np.where(cA, A1, A2), np.where(cA, B1, B2), us)
                SA[dr] += V3.lbb_np(x, free[dr], A1, B1); SB[dr] += V3.lbb_np(x, free[dr], A2, B2); M[dr, j - 1] = x + 1
            R[act] -= M[act, j - 1]
        g = np.nonzero(hasg)[0]
        if len(g):
            np.add.at(logp, t[g], np.logaddexp(lwA[g] + SA[g], lwB[g] + SB[g]))
        h = np.nonzero(k >= 2)[0]; M[h, k[h] - 1] = R[h]
        h1 = np.nonzero(k == 1)[0]; M[h1, 0] = m[h1]
        rep = np.repeat(np.arange(n_), k); slot = np.arange(len(rep)) - np.repeat(np.cumsum(k) - k, k)
        cm = M[rep, slot]; assert (cm >= 1).all()
        cch = np.where(k[rep] == 1, chn[rep] + 1, 0)                                # 单子链长：父只有 1 个子时 +1（截桩及以下都不是虚根）
        t, p, m, dep, mpar, chn = t[rep], fc[rep] + slot, cm, dep[rep] + 1, m[rep], cch
    out = []
    for x in range(T):
        if not alive[x]:
            out.append(None); continue
        N = int(nxt[x] - 1); out.append(dict(nchild=ncf[off[x]:off[x] + N + 1].copy(), N=N, logp=float(logp[x]), logp_force=float(lforce[x])))
    return out


def sample_subtrees(prior, jobs, max_tries=200):
    res = [None] * len(jobs); tries = np.zeros(len(jobs), np.int64); pend = list(range(len(jobs)))
    while pend:
        got = sample_once(prior, [jobs[j] for j in pend], [tries[j] for j in pend]); nxt = []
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


def stub_state(nchild, s, m):
    """截桩 s（当前整树中为叶）在子树叶数为 m 时的起始状态（深度、mpar、单子链长）。"""
    st = struct(nchild); gp = st["gp"]; leaf = st["leaf"]
    mpar = int(leaf[gp[s]]) + (m - 1) if gp[s] > 0 else int(leaf[0]) + (m - 1)
    return dict(dep=int(st["depth"][s]), mpar=mpar, chn=int(st["ch"][s]))


# ------------------------------------------------------------------------------------------------
# 多截桩：逐个条件抽样 + Gibbs
# ------------------------------------------------------------------------------------------------
def complete(prior, nchild_obs, stubs, an, ds, key, sweeps=3, verify=False, logw=None):
    """stubs：观测树中截桩的生成位置列表。key：随机数键（列表）。→ dict(nchild 整树, obs_pos, sub_pos, m, logp_sub, logp_force, trace)。"""
    ai = C1.AN_ORDER.index(an); di = prior.ds_names.index(ds); subs = {s: np.array([0], np.int64) for s in stubs}; trace = []; info = {}
    cap = int(math.floor(prior.caps[an])); maxdiff = 0.0; maxpost = 0.0
    for sw in range(sweeps):
        for jj, s in enumerate(stubs):
            subs[s] = np.array([0], np.int64)
            full, op, spos = merge(nchild_obs, subs); sf = int(op[s]); N = len(full) - 1
            if verify and sw == 0 and jj < 2:
                d, _ = check_posterior(prior, full, sf, ai, di, an); maxpost = max(maxpost, d)
            ms, lp, inf = posterior_m(prior, full, sf, ai, di, an)
            if ms is None:
                trace.append(dict(sweep=sw, stub=int(s), m=1, why=inf["reason"])); continue
            if logw is not None and s in logw:                                       # 拓扑修正臂（e3_topo_fix）：乘截桩特征的似然比后重新归一化；logw = None 时逐位不变
                lp = lp + logw[s](ms); lp = lp - np.logaddexp.reduce(lp)
            rng = np.random.default_rng(list(key) + [sw, jj, 7]); m = int(rng.choice(ms, p=np.exp(lp)))
            stt = stub_state(full, sf, m)
            job = dict(ai=ai, di=di, m=m, cap=cap - N, force=True, key=list(key) + [sw, jj], **stt)
            r = sample_subtrees(prior, [job])[0]
            if "error" in r:
                trace.append(dict(sweep=sw, stub=int(s), m=m, error=r["error"])); continue
            subs[s] = r["nchild"]
            if verify:
                full2, op2, sp2 = merge(nchild_obs, subs); mask = np.zeros(len(full2), bool); mask[sp2[s]] = True
                tf = teacher_logp(prior, full2, ai, di, mask); maxdiff = max(maxdiff, abs(tf - r["logp"]))
            info[s] = dict(m=m, logp=r["logp"], logp_force=r["logp_force"], n_new=r["N"], n_reject=r["n_reject"], post_m_mean=float((ms * np.exp(lp)).sum()),
                           post_m_p1=float(np.exp(lp[0])))
            trace.append(dict(sweep=sw, stub=int(s), m=m, n_new=r["N"]))
    full, op, spos = merge(nchild_obs, subs)
    return dict(nchild=full, obs_pos=op, sub_pos=spos, stub_info=info, trace=trace, verify_maxdiff_sample_vs_teacher=maxdiff if verify else None,
                verify_maxdiff_posterior=maxpost if verify else None)
