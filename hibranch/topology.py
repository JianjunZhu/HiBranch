"""Class-conditioned topology prior and interface-conditioned subtree sampler.

The original event model uses ordered breadth-first child counts and a virtual
root at position zero. Inputs come from the caller; importing this module opens
no files and does not select a device. See docs/conditioning.md.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .conditioning import merge

ANATOMIES = ["airway", "cerebral", "pulmonary", "coronary", "liver", "aorta", "mesenteric"]
NBUCKET = 16
EDGES = np.unique(np.round(np.geomspace(1, 4097, NBUCKET + 1)).astype(np.int64))
DEP_OH = 8
SHALLOW = 2
LOGA_MAX = 7.0
LN2 = math.log(2)
COLS = ("tree", "typ", "m", "depth", "mpar", "chain", "ai", "di", "kn", "j", "R", "free", "kallow", "y")

def bucket_of(n):
    return np.clip(np.searchsorted(EDGES, np.asarray(n), side="right") - 1, 0, NBUCKET - 1)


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


def lbb(x, f, a, b):
    """log BetaBinomial(x; f, a, b)（float64）。"""
    lg = torch.lgamma
    return lg(f + 1) - lg(x + 1) - lg(f - x + 1) + lg(x + a) + lg(f - x + b) - lg(f + a + b) - lg(a) - lg(b) + lg(a + b)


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


def tree_struct2(nchild):
    """→ (gpar, start, depth, 叶数, 单子链长)。叶数[0] = L；单子链长[0] = 0。"""
    nc = np.asarray(nchild, np.int64); gp, start, depth, _ = tree_struct(nc); N = len(nc) - 1; md = int(depth.max())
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


def bits_L(L, di, lpL, lwid):
    b = int(bucket_of(L)); return float(-(lpL[di + 1, b] - lwid[b]) / LN2)


def featurize2(c, n_an, n_ds, dtype):
    f = lambda key: c[key].to(dtype)
    m, mp, chn, sp = f("m"), f("mpar"), f("chain"), (c["typ"] == 2).to(dtype)
    kn, j, R = f("kn"), f("j"), f("R").clamp(min=1)
    num = torch.stack([torch.log(m) / 8, f("depth") / 16, torch.log(mp) / 8, m / mp, chn / 16, torch.log1p(chn) / 4], -1)
    spf = torch.stack([kn / 8, j / 8, (kn - j) / 8, torch.log(R) / 8, torch.ones_like(m)], -1) * sp[:, None]
    doh = F.one_hot(c["depth"].clamp(max=DEP_OH - 1), DEP_OH).to(dtype)
    return torch.cat([num, F.one_hot(c["ai"], n_an).to(dtype), F.one_hot(c["di"], n_ds).to(dtype), doh, spf], -1)


def mlp(din, width, depth, dout):
    L, d = [], din
    for _ in range(depth):
        L += [nn.Linear(d, width), nn.SiLU()]; d = width
    return nn.Sequential(*L, nn.Linear(d, dout))


def logsig(z):
    return -np.logaddexp(0.0, -z)


def lbb_np(x, f, A, B):
    from scipy.special import gammaln
    x = np.asarray(x, np.float64); f = np.asarray(f, np.float64)
    return gammaln(f + 1) - gammaln(x + 1) - gammaln(f - x + 1) + gammaln(x + A) + gammaln(f - x + B) - gammaln(f + A + B) - gammaln(A) - gammaln(B) + gammaln(A + B)


def add_groups(ev):
    """gid：u / k 事件各自一组；同一次分叉的分裂事件（v2 的事件表里按子结点位置连续、j = 1, 2, …）为一组。"""
    sp = ev["typ"] == 2; first = sp & (ev["j"] == 1); cont = sp & ~first
    i = np.nonzero(cont)[0]
    assert (i > 0).all() and (ev["typ"][i - 1] == 2).all() and (ev["j"][i] == ev["j"][i - 1] + 1).all() and (ev["tree"][i] == ev["tree"][i - 1]).all() \
        and (ev["m"][i] == ev["m"][i - 1]).all() and (ev["kn"][i] == ev["kn"][i - 1]).all(), "分裂事件的组结构不对"
    ev["gid"] = np.cumsum(~cont) - 1
    return ev


class PriorV3(nn.Module):
    def __init__(self, n_an, n_ds, kmax, width=128, depth=2):
        super().__init__()
        self.n_an, self.n_ds, self.kmax = n_an, n_ds, kmax; din = 6 + n_an + n_ds + DEP_OH + 5; self.dout = 1 + (kmax - 1) + 1 + 4
        self.sh = mlp(din, width, depth, self.dout); self.dp = mlp(din, width, depth, self.dout)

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
    return model(featurize2(c, model.n_an, model.n_ds, dtype), c["depth"] > SHALLOW)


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
    l1 = lbb(x, f, la1.double().exp(), lb1.double().exp()); l2 = lbb(x, f, la2.double().exp(), lb2.double().exp())
    zz = torch.zeros_like(l1)
    return lp_node, torch.where(sp, l1, zz), torch.where(sp, l2, zz), wl.double()


@torch.no_grad()
def sample_once3(model, jobs, tries, seed, caps, lpL, lwid):
    dev = next(model.parameters()).device; K = model.kmax; T = len(jobs)
    cap = np.array([int(math.floor(caps[j["an"]])) for j in jobs], np.int64); rngs = [np.random.default_rng([seed, j["ai"], j["i"], int(t)]) for j, t in zip(jobs, tries)]
    Ls = np.zeros(T, np.int64); bL = np.zeros(T)
    for x, (j, r) in enumerate(zip(jobs, rngs)):
        if j.get("L") is not None:
            Ls[x] = j["L"]
        else:
            b = int(r.choice(NBUCKET, p=np.exp(lpL[j["di"] + 1]))); Ls[x] = int(r.integers(EDGES[b], EDGES[b + 1])); bL[x] = bits_L(int(Ls[x]), j["di"], lpL, lwid)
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
                x, _ = bb_sample(free[dr], np.where(cA, A1, A2), np.where(cA, B1, B2), us)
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


def struct(nchild):
    gp, start, depth, leaf, ch = tree_struct2(np.asarray(nchild, np.int64))
    return dict(nc=np.asarray(nchild, np.int64), gp=gp, start=start, depth=depth, leaf=leaf, ch=ch, N=len(nchild) - 1)


def subtree_local(nchild, s):
    """整树（生成顺序）中以 s 为根的子树 → 局部生成顺序 nchild（位置 0 = s）与局部 → 整树位置。"""
    st = struct(nchild); nc = st["nc"]; order = [s]; i = 0
    while i < len(order):
        x = order[i]; order += list(range(int(st["start"][x]), int(st["start"][x] + nc[x]))); i += 1
    order = np.asarray(order, np.int64)
    return nc[order].copy(), order


def events_nodes(nchild, ai, di, kmax):
    """tree_events2 的事件 + 每个事件的决策结点（u / k：该结点；分裂：父结点 q）+ 组号。"""
    ev = tree_events2(nchild, ai, di, kmax); st = struct(nchild); nc, gp, start, leaf = st["nc"], st["gp"], st["start"], st["leaf"]; N = st["N"]; L = int(leaf[0])
    pu = np.arange(N + 1) if L >= 2 else np.arange(1, N + 1); pk = np.nonzero((nc >= 2) & (leaf >= 3))[0]
    c = np.arange(1, N + 1); q = gp[c]; j = c - start[q] + 1; k = nc[q]
    Lx = np.zeros(N + 2, np.int64); Lx[2:] = np.cumsum(leaf[1:]); R = leaf[q] - (Lx[c] - Lx[start[q]]); free = R - (k - j + 1)
    s = (k >= 2) & (j < k) & (free >= 1)
    node = np.concatenate([pu, pk, q[s]]); assert len(node) == len(ev["typ"])
    ev = add_groups(ev)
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
        mix = np.logaddexp(logsig(W) + S1, logsig(-W) + S2); tot += float(mix[isg].sum())
    return tot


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
            mix = np.logaddexp(logsig(W) + S1, logsig(-W) + S2); tot += np.where(has, mix, 0.0).sum(1)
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


@torch.no_grad()
def sample_once(prior, jobs, tries):
    """jobs：dict(ai, di, m, dep, mpar, chn, cap（新分支数上限）, force（m = 1 时根 u 强制 1）, key（随机数键列表）)。
    → [dict(nchild（局部，位置 0 = 截桩）, N, logp, logp_force) 或 None（超上限）]。结构同 sample_once3（位置 p 的均匀数分段同其规则）。"""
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
        return model_out3(model, {k: torch.as_tensor(v, device=dev) for k, v in c.items()})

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
                    lwA[dr] = logsig(wl); lwB[dr] = logsig(-wl); hasg[dr] = True
                    comp[dr] = (Uf[uoff[t[dr]] + 3 * W[t[dr]] + p[dr]] >= np.exp(lwA[dr])).astype(np.int64)
                else:
                    assert hasg[dr].all()
                cA = comp[dr] == 0; us = Uf[uoff[t[dr]] + 2 * W[t[dr]] + fc[dr] + j - 1]
                x, _ = bb_sample(free[dr], np.where(cA, A1, A2), np.where(cA, B1, B2), us)
                SA[dr] += lbb_np(x, free[dr], A1, B1); SB[dr] += lbb_np(x, free[dr], A2, B2); M[dr, j - 1] = x + 1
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


def complete(prior, nchild_obs, stubs, an, ds, key, sweeps=3, verify=False, logw=None):
    """stubs：观测树中截桩的生成位置列表。key：随机数键（列表）。→ dict(nchild 整树, obs_pos, sub_pos, m, logp_sub, logp_force, trace)。"""
    ai = ANATOMIES.index(an); di = prior.ds_names.index(ds); subs = {s: np.array([0], np.int64) for s in stubs}; trace = []; info = {}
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


class Prior:
    """Bind a trained event network to its dataset order and leaf-count statistics."""

    def __init__(self, model, dataset_names, log_bucket_probabilities, log_bucket_widths, branch_caps):
        self.model = model.eval()
        self.dev = next(model.parameters()).device
        self.ds_names = list(dataset_names)
        self.kmax = model.kmax
        self.lpL = np.asarray(log_bucket_probabilities)
        self.lwid = np.asarray(log_bucket_widths)
        self.caps = dict(branch_caps)
        if self.lpL.shape != (len(self.ds_names) + 1, NBUCKET) or self.lwid.shape != (NBUCKET,):
            raise ValueError("Incompatible leaf-count bucket statistics")

    def logpL(self, leaf_counts, dataset_index):
        return np.array([-bits_L(int(n), dataset_index, self.lpL, self.lwid) * LN2
                         for n in np.atleast_1d(leaf_counts)])

    @torch.no_grad()
    def terms(self, events):
        tensors = {key: torch.as_tensor(np.array(value, dtype=np.int64, copy=True), device=self.dev)
                   for key, value in events.items()}
        return [term.cpu().numpy() for term in event_terms3(self.model, tensors)]
