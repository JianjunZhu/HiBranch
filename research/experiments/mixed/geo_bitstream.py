#!/usr/bin/env python3
"""几何层（中心线树）的真实码流（EXPERIMENT_LOG §82.30）。

此前报的几何字节 = TreeContextPrior 的理想码长 + 补边定长上界（encode_shape.codec_tree）。解码端还要、却没计费或没核对的：
  · 逐分支增益 g：连续值，解码用 yq·exp(−g)（§31 记为未计费边信息）；
  · 拓扑：tree_codec_net2.addresses 的注释写明「拓扑免费给解码端」；根位姿 root_pos / root_frame；
  · 缝合分组 junc：库里存的补边由 branch_graph 按「每个结点星形连接 + 并查集」挑出，与 DFS 生成树不配套——
    Val 602/704 例用「生成树 + 存储补边」还原不出 junc（条数相同，所以旧的定长上界数值不变，但要重挑是哪几条）；
    junc 的分组顺序解码端也推不出，而形状码的分叉码正按这个顺序排列。
本脚本把这些全部放进一条区间编码码流（constriction 0.5.0，queue.RangeEncoder），逐例全字段解码核对：
  头     解剖 Uniform(7)、nb、补边数、裁剪框维度各 Uniform(2^16)、体素间距 3×float32（拆成 6×Uniform(2^16)）
  拓扑   出栈顺序的子分支数序列（与 branch_graph 的栈式遍历同规则；Val 704/704 例还原出同一父指针），
         逐解剖分类分布（Train 计数 + ½ 平滑）
  补边   在「子分支头端 ~ 父分支尾端」（Val 292477/292477 条父子关系都如此）之外、还原 junc 所需的端点对，每端点 Uniform(2nb)
  根位姿 root_pos 3×Uniform(2^21)（1/256 mm）；root_frame = _frame0(t)（库里逐位成立），t 的球面角 2×Uniform(2^16)
  增益   方案见 gains_for；逐分支方案 ĝ = Δ·k，k 用逐解剖离散 Laplace（均值 α·k_父 + c，根另拟合），逐层
  潜码   yq = round(y·exp(ĝ))，TreeContextPrior 的离散高斯；(μ, σ) 用 float64 CPU 副本逐层求，编解码两端同一份计算
解码端由拓扑推出地址 A、由「生成树关系 + 补边」推出规范顺序（按组内最小端点编号排序）的 junc。

子命令
  anatg  Train 全部分支增益的逐解剖中位数（「每解剖一个增益」方案的常数）
  stats  --split Train|Val：逐树跑编解码器，记下增益 g、拓扑与各增益方案的失真（训练目标 wl1、评估口径 MAE，管半径单位）
         与潜码理想码长。
  select 只读 Train 的 stats：按编解码器自己的训练目标 D + λ·比特/分支（λ = 检查点 rate_lambda）选增益方案；
         拟合增益熵模型与子分支数分布，写配置 JSON。
  code   --split Val：按配置逐例编真实码流 + 全字段解码核对，报各部分理想码长与真实总字节。
"""
import argparse, copy, json, math, pickle, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/pylibs"))
sys.path.insert(0, str(ROOT / "experiments/mixed"))
from common import BANK, uids, load_rep, junc_of                     # noqa: E402
from tree_codec_net2 import addresses                                # noqa: E402
from tree_codec import _frame0                                       # noqa: E402
from order_codec import pack, wl1                                    # noqa: E402

AR_N = 64                    # 子分支数支撑 0..63（Val 实测最大 44；超出即报错，不静默截断）
YQ_S = 4095                  # 潜码符号支撑 ±4095（超出即报错）
POS_BITS, POS_SCALE = 21, 256.0
ANG = 1 << 16
TREE_STEP = 1.0 / 64         # 「每树一个增益」的量化步长；g ∈ [−4, 4] → 513 级
G_MAX = 4.0                  # MixedCodec.encode 把 g 截在 [−4, 4]
DELTAS = (1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2)
LN2 = math.log(2.0)


def gains_for(anat_g=None, deltas=DELTAS):
    """增益方案 → 函数 (g, anatomy) ↦ ĝ。cont 是现状（不可传，只作参照）。"""
    out = {"cont": lambda g, an: g}
    for d in deltas:
        out[f"b{round(1 / d)}"] = (lambda dd: lambda g, an: dd * torch.round(g / dd))(d)
    out["tree"] = lambda g, an: torch.full_like(g, TREE_STEP * round(float(g.mean()) / TREE_STEP))
    if anat_g is not None:
        out["anat"] = lambda g, an: torch.full_like(g, float(anat_g[an]))
    return out


def delta_of(name):
    return 1.0 / int(name[1:]) if name.startswith("b") else None


# ------------------------------------------------------------------------------------------------
# 拓扑：出栈顺序的子分支数序列 ↔ 父指针
# ------------------------------------------------------------------------------------------------
def pop_order(par):
    """解码端消费子分支数符号的顺序（branch_graph 的栈式遍历：弹出 b 时其子分支连续编号并按编号升序入栈）。"""
    nb = len(par); kids = [[] for _ in range(nb)]
    for c in range(nb):
        if par[c] >= 0:
            kids[par[c]].append(c)
    roots = [i for i in range(nb) if par[i] < 0]
    seq, st, ri = [], [], 0
    while len(seq) < nb:
        if not st:
            st.append(roots[ri]); ri += 1
        while st:
            b = st.pop(); seq.append(b); st.extend(kids[b])
    return seq


def topo_decode(ar_pop, nb):
    par = np.full(nb, -1, np.int64); nxt, k, st = 0, 0, []
    while nxt < nb:
        if not st:
            st.append(nxt); nxt += 1
        while st:
            b = st.pop(); a = int(ar_pop[k]); k += 1
            if nxt + a > nb:
                raise ValueError("子分支数序列越界")
            ch = list(range(nxt, nxt + a)); nxt += a
            par[ch] = b; st.extend(ch)
    return par


def depth_levels(par):
    nb = len(par); dep = np.zeros(nb, np.int64)
    for c in range(nb):
        if par[c] >= 0:
            dep[c] = dep[par[c]] + 1
    return [np.flatnonzero(dep == d) for d in range(int(dep.max()) + 1)] if nb else []


def addr_matrix(par):
    nb = len(par); ar = np.bincount(par[par >= 0], minlength=nb)
    A = np.zeros((nb, 7), np.float32)
    A[:, :6] = addresses(ar, par)[:nb]; A[:, 6] = par
    return A


# ------------------------------------------------------------------------------------------------
# 缝合分组：生成树关系 + 补边 → junc（规范顺序）
# ------------------------------------------------------------------------------------------------
class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.p[ra] = rb
        return True


def _tree_uf(par):
    uf = UF()
    for c in range(len(par)):
        if par[c] >= 0:
            uf.union(2 * c, 2 * int(par[c]) + 1)          # 子分支头端 ~ 父分支尾端
    return uf


def links_needed(par, junc):
    """junc 在生成树关系之外还需要的端点对（端点编号 2b+e），按组内最小端点星形补齐。"""
    where = {2 * b + e: gi for gi, g in enumerate(junc) for b, e in g}
    for c in range(len(par)):
        if par[c] >= 0 and (where.get(2 * c) is None or where.get(2 * c) != where.get(2 * int(par[c]) + 1)):
            raise ValueError(f"父子关系 {par[c]}→{c} 不是「子头 ~ 父尾」，本码流不覆盖")
    uf = _tree_uf(par); out = []
    for g in junc:
        ks = sorted(2 * b + e for b, e in g)
        for k in ks[1:]:
            if uf.union(ks[0], k):
                out.append((ks[0], k))
    return sorted(out)


def junc_decode(par, links):
    uf = _tree_uf(par)
    for k1, k2 in links:
        uf.union(int(k1), int(k2))
    grp = defaultdict(list)
    for k in list(uf.p):
        grp[uf.find(k)].append(k)
    gs = sorted(sorted(v) for v in grp.values() if len(v) >= 2)
    return [[(k // 2, k % 2) for k in g] for g in gs]


def same_groups(ja, jb):
    return sorted(sorted(map(tuple, g)) for g in ja) == sorted(sorted(map(tuple, g)) for g in jb)


# ------------------------------------------------------------------------------------------------
# 根位姿
# ------------------------------------------------------------------------------------------------
def pose_sym(root_pos, root_frame):
    q = np.round(np.asarray(root_pos, np.float64) * POS_SCALE).astype(np.int64) + (1 << (POS_BITS - 1))
    if (q < 0).any() or (q >= (1 << POS_BITS)).any():
        raise ValueError("root_pos 超出 21 bit 支撑")
    t = np.asarray(root_frame, np.float64)[0]
    th = math.acos(max(-1.0, min(1.0, float(t[2])))); ph = math.atan2(float(t[1]), float(t[0]))
    return [int(x) for x in q] + [int(round(th / math.pi * (ANG - 1))), int(round((ph + math.pi) / (2 * math.pi) * ANG)) % ANG]


def pose_from(s):
    pos = (np.asarray(s[:3], np.float64) - (1 << (POS_BITS - 1))) / POS_SCALE
    th = s[3] / (ANG - 1) * math.pi; ph = s[4] / ANG * 2 * math.pi - math.pi
    t = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
    return pos, _frame0(t)


# ------------------------------------------------------------------------------------------------
# 增益熵模型：离散 Laplace（任意均值）
# ------------------------------------------------------------------------------------------------
def lap_logp(k, mu, b):
    k = np.asarray(k, np.float64); mu = np.asarray(mu, np.float64)

    def cdf(x):
        return np.where(x < 0, 0.5 * np.exp(np.minimum(x, 0.0) / b), 1.0 - 0.5 * np.exp(-np.maximum(x, 0.0) / b))
    return np.log(np.maximum(cdf(k + 0.5 - mu) - cdf(k - 0.5 - mu), 1e-300))


def fit_b(k, mu):
    if len(k) == 0:
        return 1.0
    f = lambda lb: -lap_logp(k, mu, math.exp(lb)).sum()
    lo, hi = math.log(0.02), math.log(500.0); gr = (math.sqrt(5) - 1) / 2
    x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo); f1, f2 = f(x1), f(x2)
    for _ in range(40):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1; x1 = hi - gr * (hi - lo); f1 = f(x1)
        else:
            lo, x1, f1 = x1, x2, f2; x2 = lo + gr * (hi - lo); f2 = f(x2)
    return math.exp((lo + hi) / 2)


def fit_gain_model(ks, kps, roots):
    """同一解剖的全部分支：k、父分支 k（根无）、是否根 → 根：均值 c_r、尺度 b_r；非根：均值 α·k_父 + c、尺度 b（α 网格搜）。"""
    ks = np.asarray(ks, np.float64); kps = np.asarray(kps, np.float64); rt = np.asarray(roots, bool)
    kr = ks[rt]; c_r = float(np.median(kr)) if len(kr) else 0.0; b_r = fit_b(kr, np.full(len(kr), c_r))
    kn, kp = ks[~rt], kps[~rt]; best = None
    for al in np.linspace(0.0, 1.0, 11):
        c = float(np.median(kn - al * kp)); mu = al * kp + c; b = fit_b(kn, mu)
        nll = -lap_logp(kn, mu, b).sum()
        if best is None or nll < best[0]:
            best = (nll, float(al), c, b)
    return dict(c_r=c_r, b_r=b_r, alpha=best[1], c=best[2], b=best[3], n=int(len(ks)))


def gain_means(m, k, par, rows):
    """rows 这些分支（父分支已解）的均值与尺度。"""
    p = par[rows]; rt = p < 0
    mu = np.where(rt, m["c_r"], m["alpha"] * np.where(rt, 0, k[np.maximum(p, 0)]) + m["c"])
    sc = np.where(rt, m["b_r"], m["b"])
    return mu.astype(np.float64), sc.astype(np.float64)


# ------------------------------------------------------------------------------------------------
# 编解码器相关
# ------------------------------------------------------------------------------------------------
class Prior64:
    """TreeContextPrior 与地址嵌入的 float64 CPU 副本：编码端与解码端逐层用同一份计算求 (μ, σ)。"""

    def __init__(self, codec):
        self.net = copy.deepcopy(codec.ctx_prior.net).double().cpu().eval()
        self.root = codec.ctx_prior.root.detach().double().cpu()
        self.addr = copy.deepcopy(codec.addr).double().cpu().eval()
        self.anat = codec.anat.weight.detach().double().cpu()
        self.anats, self.P = list(codec.anats), int(codec.P)

    @torch.no_grad()
    def embed(self, A, an):
        A = torch.as_tensor(np.asarray(A), dtype=torch.float64)
        d, s, ar, sz, i, n = [A[:, k] for k in range(6)]
        e = self.addr(torch.stack([d / 16.0, s / 4.0, ar / 4.0, torch.log1p(sz) / 6.0, i / n.clamp(min=1),
                                   torch.log1p(n) / 7.0, torch.sin(d), torch.cos(d),
                                   torch.sin(i / 32.0), torch.cos(i / 32.0)], -1))
        return e + self.anat[self.anats.index(an)]

    @torch.no_grad()
    def params(self, ctx, emb, root):
        h = self.net(torch.cat([torch.as_tensor(np.asarray(ctx), dtype=torch.float64), emb], -1))
        mu, ls = h.chunk(2, -1); rt = torch.as_tensor(np.asarray(root))[:, None]
        mu = torch.where(rt, self.root[:self.P].expand_as(mu), mu)
        ls = torch.where(rt, self.root[self.P:].expand_as(ls), ls)
        from entropy_model import qparams                                # §82.31.3：参数格点化，两端逐位一致
        return qparams(mu.numpy(), (F.softplus(ls) + 1e-3).numpy())


@torch.no_grad()
def codec_variants(codec, r, dev, gains):
    """一次编码，逐方案「量化增益 → 重算 yq → 解码」；返回 (x, A, mk, w, y, g, {方案: dict})。"""
    an = r["anatomy"]; x, _, A, mk, w = pack([r], dev)
    y, g = codec.encode(x, A, mk, an)
    res = {}
    for name, fn in gains.items():
        gh = fn(g, an)
        yq = torch.round(y * torch.exp(gh)) * mk[..., None]
        out = codec.decode(yq, gh, A, mk, an)
        res[name] = dict(gh=gh, yq=yq, out=out, D=float(wl1(out, x, w, mk)),
                         mae=float(((out - x) * w).abs()[mk].mean()), bits=float(codec.bits(yq, A, mk, an)),
                         yq_max=int(yq.abs().max()) if yq.numel() else 0)
    return x, A, mk, w, y, g, res


def grid_of(uid):
    d = np.load(BANK / f"{uid}.npz")
    return [int(v) for v in d["crop_shape"]], np.asarray(d["spacing"], np.float32)


# ------------------------------------------------------------------------------------------------
# 码流
# ------------------------------------------------------------------------------------------------
P_FLOOR = 2.0 ** -24          # constriction 漏泄量化给每个支撑内符号的最小概率量级；分项理想码长按它截断，与真实码长同口径


def _norm_logp(k, mu, sd):
    from scipy.special import ndtr
    return np.log(np.maximum(ndtr((k + 0.5 - mu) / sd) - ndtr((k - 0.5 - mu) / sd), P_FLOOR))


def encode_tree(cfg, P64, an, par, junc, root_pos, root_frame, grid, gsym, yq, enc=None, skip_latent=False):
    """→ (words, ideal_bits 分项, links)。gsym：逐分支增益符号（int，逐分支方案）/ 每树一个（int）/ None（每解剖一个）。

    enc 给定时写进这个编码器并返回 words=None；skip_latent 时不写潜码（由别的熵模型接着写，§82.35.2）。缺省行为不变。"""
    import constriction
    M = constriction.stream.model; own = enc is None
    enc = constriction.stream.queue.RangeEncoder() if own else enc
    nb = len(par); links = links_needed(par, junc); ib = defaultdict(float)
    U = lambda n: M.Uniform(int(n))

    def put(vals, n, part):
        vals = np.asarray(vals, np.int64).reshape(-1)
        if len(vals):
            if (vals < 0).any() or (vals >= n).any():
                raise ValueError(f"{part} 超出 Uniform({n})")
            enc.encode(vals.astype(np.int32), U(n)); ib[part] += len(vals) * math.log2(n)
    ai = P64.anats.index(an); shp, sp = grid
    put([ai], len(P64.anats), "header"); put([nb], 1 << 16, "header"); put([len(links)], 1 << 16, "header")
    put(shp, 1 << 16, "grid"); sb = np.asarray(sp, np.float32).view(np.uint32).astype(np.int64)
    put(np.stack([sb >> 16, sb & 0xFFFF], 1), 1 << 16, "grid")
    ps = pose_sym(root_pos, root_frame); put(ps[:3], 1 << POS_BITS, "pose"); put(ps[3:], ANG, "pose")
    # 拓扑
    ar = np.bincount(par[par >= 0], minlength=nb); arp = ar[pop_order(par)]
    if (arp >= AR_N).any():
        raise ValueError(f"子分支数 {int(arp.max())} 超出支撑 {AR_N}")
    pr = np.asarray(cfg["arity"][an], np.float64)
    enc.encode(arp.astype(np.int32), M.Categorical(pr, perfect=False)); ib["topo"] += float(-np.log2(pr[arp] / pr.sum()).sum())
    # 补边
    put(np.asarray(links, np.int64).reshape(-1), 2 * nb, "links")
    # 增益
    lv = depth_levels(par); kind = cfg["gain"]["kind"]
    if kind == "branch":
        m = cfg["gain"]["model"][an]; kmax = int(math.ceil(G_MAX / cfg["gain"]["delta"])) + 1
        k = np.asarray(gsym, np.int64)
        if np.abs(k).max() > kmax:
            raise ValueError("增益符号超出支撑")
        Lq = M.QuantizedLaplace(-kmax, kmax)
        for rows in lv:
            mu, sc = gain_means(m, k, par, rows)
            enc.encode(k[rows].astype(np.int32), Lq, mu, sc)
            ib["gain"] += float(-np.maximum(lap_logp(k[rows], mu, sc), math.log(P_FLOOR)).sum() / LN2)
    elif kind == "tree":
        put([int(gsym) + int(round(G_MAX / TREE_STEP))], 2 * int(round(G_MAX / TREE_STEP)) + 1, "gain")
    # 潜码
    yq = np.asarray(yq, np.int64)
    if np.abs(yq).max() > YQ_S:
        raise ValueError(f"潜码符号 {int(np.abs(yq).max())} 超出支撑 ±{YQ_S}")
    if not skip_latent:
        A = addr_matrix(par); emb = P64.embed(A, an); Gq = M.QuantizedGaussian(-YQ_S, YQ_S)
        for rows in lv:
            p = par[rows]; ctx = np.where((p >= 0)[:, None], yq[np.maximum(p, 0)], 0)
            mu, sd = P64.params(ctx, emb[rows], p < 0)
            enc.encode(yq[rows].ravel().astype(np.int32), Gq, mu.ravel(), sd.ravel())
            ib["latent"] += float(-_norm_logp(yq[rows].ravel(), mu.ravel(), sd.ravel()).sum() / LN2)
    return (enc.get_compressed() if own else None), dict(ib), links


def decode_tree(cfg, P64, words, dec=None, skip_latent=False):
    """码流 → 解码端能拿到的全部字段（不读任何编码端信息）。dec 给定时从它接着读；skip_latent 时不读潜码（yq 为 None）。"""
    import constriction
    M = constriction.stream.model; dec = constriction.stream.queue.RangeDecoder(words) if dec is None else dec
    U = lambda n: M.Uniform(int(n))
    get = lambda cnt, n: dec.decode(U(n), int(cnt)).astype(np.int64)
    an = P64.anats[int(get(1, len(P64.anats))[0])]; nb = int(get(1, 1 << 16)[0]); nl = int(get(1, 1 << 16)[0])
    shp = [int(v) for v in get(3, 1 << 16)]; hl = get(6, 1 << 16).reshape(3, 2)
    sp = ((hl[:, 0] << 16) | hl[:, 1]).astype(np.uint32).view(np.float32)
    ps = list(get(3, 1 << POS_BITS)) + list(get(2, ANG)); pos, Fr = pose_from(ps)
    pr = np.asarray(cfg["arity"][an], np.float64)
    arp = dec.decode(M.Categorical(pr, perfect=False), nb).astype(np.int64)
    par = topo_decode(arp, nb)
    lk = get(2 * nl, 2 * nb).reshape(-1, 2); junc = junc_decode(par, lk)
    lv = depth_levels(par); kind = cfg["gain"]["kind"]; k = None
    if kind == "branch":
        m = cfg["gain"]["model"][an]; kmax = int(math.ceil(G_MAX / cfg["gain"]["delta"])) + 1
        Lq = M.QuantizedLaplace(-kmax, kmax); k = np.zeros(nb, np.int64)
        for rows in lv:
            mu, sc = gain_means(m, k, par, rows); k[rows] = dec.decode(Lq, mu, sc)
    elif kind == "tree":
        k = int(get(1, 2 * int(round(G_MAX / TREE_STEP)) + 1)[0]) - int(round(G_MAX / TREE_STEP))
    A = addr_matrix(par); yq = None
    if not skip_latent:
        emb = P64.embed(A, an); Gq = M.QuantizedGaussian(-YQ_S, YQ_S); yq = np.zeros((nb, P64.P), np.int64)
        for rows in lv:
            p = par[rows]; ctx = np.where((p >= 0)[:, None], yq[np.maximum(p, 0)], 0)
            mu, sd = P64.params(ctx, emb[rows], p < 0)
            yq[rows] = dec.decode(Gq, mu.ravel(), sd.ravel()).reshape(len(rows), P64.P)
    return dict(anatomy=an, nb=nb, grid=(shp, sp), root_pos=pos, root_frame=Fr, pose_sym=ps, parent_idx=par,
                links=lk, junc=junc, gsym=k, yq=yq, A=A)


def gain_value(cfg, an, gsym, nb):
    kind = cfg["gain"]["kind"]
    if kind == "branch":
        return cfg["gain"]["delta"] * np.asarray(gsym, np.float64)
    if kind == "tree":
        return np.full(nb, TREE_STEP * float(gsym))
    return np.full(nb, float(cfg["anat_g"][an]))


def gain_symbols(cfg, an, gh):
    """编码端：量化后的 ĝ（torch，(1, nb, 1)）→ 增益符号。"""
    v = gh[0, :, 0].double().cpu().numpy(); kind = cfg["gain"]["kind"]
    if kind == "branch":
        return np.round(v / cfg["gain"]["delta"]).astype(np.int64)
    if kind == "tree":
        return int(round(float(v[0]) / TREE_STEP))
    return None


def gain_fn(cfg):
    kind = cfg["gain"]["kind"]
    if kind == "branch":
        d = cfg["gain"]["delta"]; return lambda g, an: d * torch.round(g / d)
    if kind == "tree":
        return lambda g, an: torch.full_like(g, TREE_STEP * round(float(g.mean()) / TREE_STEP))
    return lambda g, an: torch.full_like(g, float(cfg["anat_g"][an]))


@torch.no_grad()
def honest_geometry(codec, stats, cfg, P64, r, dev):
    """编码端：量化增益 → 码流 → 解码 → 全字段核对 → 解码端的几何。
    返回 (rr：decode_graph_meta 用的 dict，全部取自解码结果；info：字节与核对)。r 须已 prepare。"""
    an = r["anatomy"]; nb = int(r["n_branch"])
    x, A, mk, w, y, g, res = codec_variants(codec, r, dev, {"cont": lambda g, an: g, "q": gain_fn(cfg)})
    q = res["q"]; gs = gain_symbols(cfg, an, q["gh"]); yq = q["yq"][0].round().long().cpu().numpy()
    par = np.asarray(r["parent_idx"], np.int64); junc = junc_of(r); grid = grid_of(r["uid"])
    words, ib, links = encode_tree(cfg, P64, an, par, junc, r["root_pos"], r["root_frame"], grid, gs, yq)
    D = decode_tree(cfg, P64, words)
    ok = dict(topo=bool(np.array_equal(D["parent_idx"], par)), A=bool(np.array_equal(D["A"], A[0].cpu().numpy())),
              junc=same_groups(D["junc"], junc), links=bool(np.array_equal(D["links"], np.asarray(links).reshape(-1, 2))),
              pose=D["pose_sym"] == pose_sym(r["root_pos"], r["root_frame"]),
              grid=D["grid"][0] == grid[0] and bool(np.array_equal(D["grid"][1], grid[1])),
              gain=bool(np.array_equal(np.asarray(D["gsym"]), np.asarray(gs))) if gs is not None else True,
              latent=bool(np.array_equal(D["yq"], yq)), anatomy=D["anatomy"] == an)
    gd = torch.as_tensor(gain_value(cfg, D["anatomy"], D["gsym"], D["nb"]), dtype=torch.float32, device=dev).view(1, -1, 1)
    yd = torch.as_tensor(D["yq"], dtype=torch.float32, device=dev)[None]
    Ad = torch.as_tensor(D["A"], device=dev)[None]; mkd = torch.ones(1, D["nb"], dtype=torch.bool, device=dev)
    out = codec.decode(yd, gd, Ad, mkd, D["anatomy"])
    s = stats[D["anatomy"]]; cd = 3 * (r["deg"] + 1)
    v = out[0].cpu().numpy().astype(np.float64) * s["sd"] + s["mu"]
    rr = dict(curve=v[:, :cd], rprof=v[:, cd:], deg=r["deg"], rdeg=r["rdeg"], basis=r["basis"], root_pos=D["root_pos"],
              root_frame=D["root_frame"], parent_idx=D["parent_idx"], junc=D["junc"], n_branch=D["nb"])
    ideal = sum(ib.values()) / 8.0
    info = dict(bytes=int(words.nbytes), ideal=ideal, parts={k2: v2 / 8.0 for k2, v2 in ib.items()}, ok=all(ok.values()),
                ok_detail=ok, n_links=len(links), n_links_stored=int(np.asarray(r["extra"]).reshape(-1, 4).shape[0]),
                old_estimate=res["cont"]["bits"] / 8.0 + float(r["extra_bits"]) / 8.0,
                D_cont=res["cont"]["D"], D_q=q["D"], mae_cont=res["cont"]["mae"], mae_q=q["mae"],
                bits_cont=res["cont"]["bits"], bits_q=q["bits"], nb=nb)
    info["_sym"] = dict(yq=D["yq"].astype(np.int16), k=np.asarray(D["gsym"] if D["gsym"] is not None else [], np.int16),
                        par=D["parent_idx"].astype(np.int32))           # 解码端拿到的几何整数（形状码上下文熵模型用，§82.31）
    return rr, info


def load_cfg(path, codec):
    cfg = json.loads(Path(path).read_text())
    assert cfg["anats"] == list(codec.anats), "配置里的解剖顺序与编解码器不一致"
    return cfg


# ------------------------------------------------------------------------------------------------
# 子命令
# ------------------------------------------------------------------------------------------------
def _codec(a):
    from evaluate import load_codec
    from mixed_codec import prepare
    dev = torch.device(a.device); torch.backends.cuda.matmul.allow_tf32 = True      # 与 encode_shape.main 同设置
    codec, stats = load_codec(a.codec, dev)
    lam = float(torch.load(a.codec, map_location="cpu", weights_only=False)["meta"]["args"]["rate_lambda"])
    return codec, stats, prepare, dev, lam


def _ids(split, shards, shard):
    ids = [u for _, u in uids(split)]
    return [u for i, u in enumerate(ids) if i % shards == shard]


def cmd_anatg(a):
    """「每解剖一个增益」方案用的常数：Train 全部分支增益的逐解剖中位数（只编码、不解码）。"""
    codec, stats, prepare, dev, lam = _codec(a)
    acc = defaultdict(list)
    for u in _ids("Train", 1, 0):
        r = load_rep(u, codec.rep_version); prepare([r], stats)
        with torch.no_grad():
            x, _, A, mk, w = pack([r], dev); _, g = codec.encode(x, A, mk, r["anatomy"])
        acc[r["anatomy"]].append(g[0, :, 0].cpu().numpy())
    anat_g = {an: float(np.median(np.concatenate(v))) for an, v in acc.items()}
    a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(anat_g, indent=1))
    print("逐解剖增益中位数（Train）", anat_g, flush=True)


def cmd_stats(a):
    codec, stats, prepare, dev, lam = _codec(a)
    anat_g = json.loads(Path(a.anat_g).read_text()) if a.anat_g else None
    extra = tuple(1.0 / int(x) for x in a.extra_deltas.split(",") if x) if a.extra_deltas else ()
    gains = gains_for(anat_g, DELTAS + extra); rows = []; t0 = time.monotonic()      # §82.35.3：粗档可扩增益网格
    for i, u in enumerate(_ids(a.split, a.shards, a.shard)):
        r = load_rep(u, codec.rep_version); prepare([r], stats)
        x, A, mk, w, y, g, res = codec_variants(codec, r, dev, gains)
        rows.append(dict(uid=u, ds=u.split("__")[0], anatomy=r["anatomy"], nb=int(r["n_branch"]),
                         par=np.asarray(r["parent_idx"], np.int32), g=g[0, :, 0].cpu().numpy().astype(np.float32),
                         junc=junc_of(r), extra_bits=float(r["extra_bits"]),
                         v={k: dict(D=v["D"], mae=v["mae"], bits=v["bits"], yq_max=v["yq_max"]) for k, v in res.items()}))
        if i % 200 == 0:
            print(f"  {i} 例 {time.monotonic() - t0:.0f}s", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(rows=rows, lam=lam, anat_g=anat_g, codec=str(a.codec)), open(a.out, "wb"))
    print(f"{a.split} {len(rows)} 例 → {a.out}（{time.monotonic() - t0:.0f}s）")


def _load_stats(paths):
    rows, lam, anat_g, ck = [], None, None, None
    for p in paths:
        d = pickle.load(open(p, "rb")); rows += d["rows"]; lam, anat_g, ck = d["lam"], d["anat_g"], d["codec"]
    return rows, lam, anat_g, ck


def gain_bits_rows(rows, name, models):
    """每树增益理想比特（按该方案的熵模型）。"""
    out = []
    for r in rows:
        if name == "anat":
            out.append(0.0); continue
        if name == "tree":
            out.append(math.log2(2 * round(G_MAX / TREE_STEP) + 1)); continue
        d = delta_of(name); k = np.round(r["g"].astype(np.float64) / d).astype(np.int64); par = r["par"].astype(np.int64)
        m = models[name][r["anatomy"]]; mu, sc = gain_means(m, k, par, np.arange(len(k)))
        out.append(float(-lap_logp(k, mu, sc).sum() / LN2))
    return np.asarray(out)


def fit_gain_models(rows):
    """stats 里算过的每个逐分支方案（名字 b<1/Δ>）各拟合一套逐解剖增益熵模型。"""
    models = {}
    for name in [n for n in rows[0]["v"] if n.startswith("b")]:
        d = delta_of(name); per = defaultdict(lambda: ([], [], []))
        for r in rows:
            k = np.round(r["g"].astype(np.float64) / d).astype(np.int64); par = r["par"].astype(np.int64)
            ks, kps, rts = per[r["anatomy"]]
            ks += list(k); kps += list(np.where(par >= 0, k[np.maximum(par, 0)], 0)); rts += list(par < 0)
        models[name] = {an: fit_gain_model(*v) for an, v in per.items()}
    return models


def J_of(vals_by_ds, how="mean"):
    f = np.mean if how == "mean" else np.median
    return float(np.mean([f(v) for v in vals_by_ds.values()]))


def variant_table(rows, lam, models, title):
    names = [n for n in rows[0]["v"]]; tab = {}
    for n in names:
        gb = gain_bits_rows(rows, n, models) if n != "cont" else np.zeros(len(rows))
        L, Dm, M, by_b, byl = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
        for r, b in zip(rows, gb):
            v = r["v"][n]; ds = r["ds"]
            L[ds].append(v["D"] + lam * (v["bits"] + b) / r["nb"]); Dm[ds].append(v["D"]); M[ds].append(v["mae"])
            by_b[ds].append((v["bits"] + b) / 8.0); byl[ds].append(b / r["nb"])
        tab[n] = dict(L=J_of(L), D=J_of(Dm), mae=J_of(M), bytes=J_of(by_b, "median"), gbits=J_of(byl),
                      yq_max=max(r["v"][n]["yq_max"] for r in rows))
    print(f"{title} {len(rows)} 例，λ = {lam}；数据集等权：RD 代价 L = D + λ·(潜码 + 增益)比特/分支")
    print(f"{'方案':6s} {'L':>9s} {'D':>9s} {'MAE':>8s} {'增益 bit/分支':>12s} {'潜码+增益 B/树':>14s} {'|yq|max':>8s}")
    for n in names:
        t = tab[n]
        print(f"{n:6s} {t['L']:9.5f} {t['D']:9.5f} {t['mae']:8.4f} {t['gbits']:12.2f} {t['bytes']:14.0f} {t['yq_max']:8d}")
    return tab


def cmd_table(a):
    """Val 上各增益方案的同口径表（熵模型取配置里的 Train 拟合；只报告，不选择）。"""
    rows, lam, anat_g, ck = _load_stats(a.stats); cfg = json.loads(Path(a.config).read_text())
    tab = variant_table(rows, lam, cfg["gain_models_all"], a.title)
    if a.json:
        Path(a.json).write_text(json.dumps(tab, indent=1))


def cmd_select(a):
    rows, lam, anat_g, ck = _load_stats(a.stats)
    models = fit_gain_models(rows); names = [n for n in rows[0]["v"]]
    tab = variant_table(rows, lam, models, "Train")
    cand = [n for n in names if n != "cont"]; best = min(cand, key=lambda n: tab[n]["L"])
    kind = "branch" if best.startswith("b") else best
    # 子分支数分布
    cnt = defaultdict(lambda: np.zeros(AR_N))
    for r in rows:
        par = r["par"].astype(np.int64); ar = np.bincount(par[par >= 0], minlength=len(par))
        cnt[r["anatomy"]] += np.bincount(np.minimum(ar, AR_N - 1), minlength=AR_N)[:AR_N]
        assert ar.max() < AR_N, "Train 里有子分支数超出支撑"
    arity = {an: list((c + 0.5) / (c + 0.5).sum()) for an, c in cnt.items()}
    cfg = dict(section="EXPERIMENT_LOG §82.30", codec=ck, stats=[str(p) for p in a.stats], lam=lam, n_train=len(rows),
               anats=sorted(arity), arity=arity, anat_g=anat_g, table=tab,
               gain=dict(kind=kind, name=best, delta=delta_of(best), model=models.get(best)),
               gain_models_all=models)
    a.out.write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    print(f"选定增益方案 {best}（{kind}）→ {a.out}")
    if kind == "branch":
        for an, m in sorted(models[best].items()):
            print(f"  {an:10s} 根 c={m['c_r']:.1f} b={m['b_r']:.2f}；非根 α={m['alpha']:.2f} c={m['c']:.1f} b={m['b']:.2f}（{m['n']} 分支）")


def cmd_code(a):
    codec, stats, prepare, dev, lam = _codec(a)
    cfg = load_cfg(a.config, codec); P64 = Prior64(codec)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["uid"] for l in open(a.out)} if a.out.exists() else set()
    t0 = time.monotonic(); n = 0
    with open(a.out, "a") as fh:
        for u in _ids(a.split, a.shards, a.shard):
            if u in done:
                continue
            try:
                r = load_rep(u, codec.rep_version); prepare([r], stats)
                rr, info = honest_geometry(codec, stats, cfg, P64, r, dev)
                row = dict(uid=u, ds=u.split("__")[0], anatomy=r["anatomy"]) | {k: v for k, v in info.items() if k != "_sym"}
            except Exception as e:
                row = dict(uid=u, error=repr(e)[:300])
            fh.write(json.dumps(row) + "\n"); fh.flush(); n += 1
    print(f"{a.split} 第 {a.shard}/{a.shards} 片 {n} 例（{time.monotonic() - t0:.0f}s）→ {a.out}")


def cmd_summary(a):
    rows = {}
    for p in a.runs:
        for l in open(p):
            r = json.loads(l); rows[r["uid"]] = r
    err = [u for u, r in rows.items() if "error" in r]; ok = [r for r in rows.values() if "error" not in r]
    bad = [r["uid"] for r in ok if not r["ok"]]
    by = defaultdict(list)
    for r in ok:
        by[r["ds"]].append(r)
    med = lambda f: float(np.mean([np.median([f(x) for x in v]) for v in by.values()]))
    J = dict(bytes=med(lambda x: x["bytes"]), ideal=med(lambda x: x["ideal"]), old=med(lambda x: x["old_estimate"]),
             **{f"part_{k}": med(lambda x, k=k: x["parts"].get(k, 0.0)) for k in ("header", "grid", "pose", "topo", "links", "gain", "latent")},
             mae_cont=float(np.mean([np.mean([x["mae_cont"] for x in v]) for v in by.values()])),
             mae_q=float(np.mean([np.mean([x["mae_q"] for x in v]) for v in by.values()])),
             links=med(lambda x: x["n_links"]), links_stored=med(lambda x: x["n_links_stored"]))
    print(f"{len(rows)} 例（{len(by)} 个数据集），出错 {len(err)}，解码核对失败 {len(bad)}")
    print(f"几何真实码流 {J['bytes']:.0f} B/树（理想 {J['ideal']:.0f}；旧口径估计 {J['old']:.0f}）")
    print("  分项理想码长 B/树：" + "  ".join(f"{k[5:]} {J[k]:.1f}" for k in J if k.startswith("part_")))
    print(f"  几何 MAE（管半径）连续增益 {J['mae_cont']:.4f} → 量化增益 {J['mae_q']:.4f}；补边 {J['links']:.1f}（库存 {J['links_stored']:.1f}）条/树")
    for ds in sorted(by):
        v = by[ds]
        print(f"  {ds:16s} n={len(v):3d} 真实 {np.median([x['bytes'] for x in v]):7.0f}  旧估计 {np.median([x['old_estimate'] for x in v]):7.0f}"
              f"  拓扑 {np.median([x['parts'].get('topo', 0) for x in v]):5.0f}  增益 {np.median([x['parts'].get('gain', 0) for x in v]):5.0f}"
              f"  潜码 {np.median([x['parts'].get('latent', 0) for x in v]):6.0f}  补边 {np.median([x['parts'].get('links', 0) for x in v]):5.0f}")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(J=J, n=len(rows), errors=err, decode_fail=bad), indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("anatg", "stats", "code"):
        s = sub.add_parser(name)
        s.add_argument("--codec", type=Path, default=ROOT / "outputs/mixed/codec_os2s2/codec_l1e-3/ckpt_300000.pt")
        s.add_argument("--split", default="Val", choices=["Train", "Val"])
        s.add_argument("--shards", type=int, default=1); s.add_argument("--shard", type=int, default=0)
        s.add_argument("--device", default="cuda:4"); s.add_argument("--out", type=Path, required=True)
        s.add_argument("--threads", type=int, default=4)
        if name == "stats":
            s.add_argument("--anat-g", default=None, help="逐解剖增益中位数 JSON（anatg 子命令在 Train 上算出）；不给则不跑「每解剖一个」方案")
            s.add_argument("--extra-deltas", default="", help="另加的逐分支增益步长的倒数，如 128,256（缺省不加，§82.35.3）")
        elif name == "code":
            s.add_argument("--config", type=Path, required=True)
    s = sub.add_parser("select"); s.add_argument("--stats", type=Path, nargs="+", required=True); s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("summary"); s.add_argument("runs", type=Path, nargs="+"); s.add_argument("--json", type=Path, default=None)
    s = sub.add_parser("table"); s.add_argument("--stats", type=Path, nargs="+", required=True)
    s.add_argument("--config", type=Path, required=True); s.add_argument("--title", default="Val"); s.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    if a.cmd in ("anatg", "stats", "code"):
        torch.set_num_threads(a.threads)
    dict(anatg=cmd_anatg, stats=cmd_stats, select=cmd_select, table=cmd_table, code=cmd_code, summary=cmd_summary)[a.cmd](a)


if __name__ == "__main__":
    main()
