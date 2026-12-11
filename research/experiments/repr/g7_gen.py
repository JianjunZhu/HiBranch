#!/usr/bin/env python3
"""G7（EXPERIMENT_LOG §82.42.90 诊断 → §82.42.91 预登记）：只改采样端的两项修正，包在冻结的 g5_guide.GuideAdapt 外面（不改任何冻结文件；
knobs 缺省时逐运算等同冻结版 g5_guide）。用法：g5_sample.py / g7_ladder.py ... --gen g7_gen --ckpt <D 的 best.pt> --knobs '{...}'。

knobs（另加的键；其余 eta / guide_w / steps / geo_exact 原样传给 g5_guide）：
  guide = "frozen"（缺省，= g5_guide 的罚项）| "geo"（G1：测地口径的互斥罚项，见 penalty_geo）
  g_m（缺省 1.0）、g_kappa（缺省 4.0）、g_npts（缺省 12）：geo 罚项的参数
  geo_anat = [解剖…]（只对这些解剖用 geo 罚项，其余解剖仍用冻结罚项；缺省 = 全部解剖）
  calib = <json 路径>（G2：采样后逐维仿射校准；缺省不校准）

G1 罚项 penalty_geo（每棵树）：P = Σ_{点对 (p ∈ i, q ∈ j), i ≠ j, g(p, q) > κ·(r_i + r_j)} relu(m·(r_i + r_j) − d(p, q))²
  点：每分支三次 Bézier 在 t ∈ [0, 1] 上等距 g_npts 点（全长，含端部；冻结版只取 t ∈ [0.15, 0.85] 的 8 点）；r = s_b；m = 1（管壁相碰；冻结版 0.5）；
  g(p, q) = 沿树中心线的测地距离（不求导）：D_p = 根近端到 p 的沿树弧长，E_l = 最近公共祖先 l 远端的沿树弧长，
  g = D_p + D_q − 2·min(D_p, D_q, E_l)（祖孙关系时自动退化为 |D_q − D_p|）；不同根（无公共祖先）g = ∞。
  弧长用该分支采样点的折线长近似。分叉处天然的相邻（g 小）被 κ 排除，不再按树距整类排除（诊断 §82.42.90：肺的穿插 100 % 是树距 ≥ 3，
  但 76 % 的接触点在分支端部、且多数是 0.5 ≤ d / (r_i + r_j) < 1 的管壁相碰，冻结罚项都看不到）。梯度经 d 与 r 回传；引导步与冻结版相同
  （x̂₀ ← x̂₀ − w·∇P / ‖∇P‖·σ_t）。

G2 校准：x（标准化 token，G4 生成顺序）→ 几何 13 维 y = x·std + mean（= [asinh(z) 12 维, log s_b]）→ 按 (解剖, 桶, 维)
  y' = μ_real + (y − μ_gen)·σ_real / σ_gen → 回到标准化；表面码 u 不动；非根分支 z 第 9–11 维（恒 0、掩码外）不动。
  桶：根分支 = "root"；非根按相对深度 rd = depth / maxdepth（depth：根 = 0）取 min(int(rd·5), 4)。参数 json 由 g7_calib.py 估计（Train，排除 sel_ref 与 B0）。
解释器 nnunet_v4。只读 Train（Val / Test 门由 g5_sample 负责）。
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import torch                                                                         # noqa: E402
import g5_guide as G5G                                                               # noqa: E402
import g4_common as G4                                                               # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NBUCK = 5
GEO = dict(m=1.0, kappa=4.0, npts=12)


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------
# G1：测地口径的互斥罚项
# ------------------------------------------------------------------------------------------------
def _anc_table(gp, T, K):
    """gp (T,) 生成顺序父指针（超根 0 指向自身）→ (T, K) 第 k 代祖先（k = 0 自身）。"""
    A = [torch.arange(T, device=gp.device)]
    for _ in range(K - 1):
        A.append(gp[A[-1]])
    return torch.stack(A, 1)


def penalty_geo(dec, b, x0, mfac=None, npts=None):
    """接口同 g5_guide.penalty：x0 (B, T, D) 标准化 → (P (B,) 可微, n_pairs)。"""
    import g5_torch as GT
    m_, kap, npt = GEO["m"], GEO["kappa"], int(GEO["npts"])
    g = dec(x0, b, mode="jump"); X = GT.inner_points(g["Pl"], npt, (0.0, 1.0)); sb = g["sb"]; br = g["br"]; gp_all = b["gpar"]
    # 方向：令每分支的点从近端（P3）到远端（P0）
    if torch.linalg.vector_norm(X[..., 0, :] - g["Pl"][..., 3, :], dim=-1).sum() > torch.linalg.vector_norm(X[..., -1, :] - g["Pl"][..., 3, :], dim=-1).sum():
        X = X.flip(-2)
    B = x0.shape[0]; out = []; npair = []
    depth_all = GT.gen_depth(gp_all, br)
    for i in range(B):
        n = int(br[i].sum())
        if n < 2:
            out.append(x0.new_zeros(())); npair.append(0); continue
        T = n + 1; dev = x0.device
        Xi = X[i, 1:T].reshape(-1, 3); ri = sb[i, 1:T].repeat_interleave(npt); bi = torch.arange(n, device=dev).repeat_interleave(npt)
        with torch.no_grad():
            gp = gp_all[i, :T]; dep = depth_all[i, :T]
            Xd = X[i, :T].detach(); seg = torch.linalg.vector_norm(Xd[:, 1:] - Xd[:, :-1], dim=-1)          # (T, npt − 1)
            s_loc = torch.cat([torch.zeros(T, 1, dtype=seg.dtype, device=dev), seg.cumsum(1)], 1)             # (T, npt) 分支内弧长（近端起）
            A = s_loc[:, -1].clone(); A[0] = 0.0
            K = int(dep.max()) + 1; AT = _anc_table(gp, T, K)                                               # (T, K)
            E = torch.where(AT > 0, A[AT], torch.zeros_like(A[AT])).sum(1)                                   # E = 自身及祖先（超根除外）弧长和 = 远端的沿树位置
            cum = E - A
            Dpt = (cum[1:, None] + s_loc[1:]).reshape(-1)                                                   # 每点的沿树位置
            Xf = Xi.detach(); rd = ri.detach(); N = len(Xf); col = torch.arange(N, device=dev); ps, qs = [], []
            for s0 in range(0, N, 1024):
                e0 = min(N, s0 + 1024)
                Dm = GT._pdist(Xf[s0:e0], Xf)
                c = (Dm < m_ * (rd[s0:e0, None] + rd[None, :])) & (bi[s0:e0, None] != bi[None, :]) & (col[None, :] > col[s0:e0, None])
                pp, qq = torch.nonzero(c, as_tuple=True); ps.append(pp + s0); qs.append(qq); del Dm, c
            p = torch.cat(ps); q = torch.cat(qs)
            if len(p):
                ba, bb_ = bi[p] + 1, bi[q] + 1                                                              # 生成位置
                da, db = dep[ba], dep[bb_]
                up_a = torch.clamp(da - db, min=0); up_b = torch.clamp(db - da, min=0)
                a2 = AT[ba, up_a]; b2 = AT[bb_, up_b]                                                       # 提到同一深度
                Aa = AT[a2]; Ab = AT[b2]                                                                    # (P, K)
                eq = (Aa == Ab) & (Aa > 0)
                has = eq.any(1); first = torch.argmax(eq.int(), 1); lca = Aa.gather(1, first[:, None])[:, 0]
                El = torch.where(has, E[lca], torch.zeros_like(E[lca]))
                Dp, Dq = Dpt[p], Dpt[q]
                gdist = Dp + Dq - 2 * torch.minimum(torch.minimum(Dp, Dq), El)
                gdist = torch.where(has, gdist, torch.full_like(gdist, float("inf")))
                keep = gdist > kap * (rd[p] + rd[q]); p, q = p[keep], q[keep]
        if len(p) == 0:
            out.append(Xi.sum() * 0.0); npair.append(0); continue
        d = torch.linalg.vector_norm(Xi[p] - Xi[q], dim=-1); h = torch.relu(m_ * (ri[p] + ri[q]) - d)
        out.append((h ** 2).sum()); npair.append(int(len(p)))
    return torch.stack(out), np.asarray(npair)


# ------------------------------------------------------------------------------------------------
# G2：逐维仿射校准
# ------------------------------------------------------------------------------------------------
def buckets_stream(par):
    """码流编号 par → 每分支桶名（"root" 或 "d0".."d4"）。"""
    par = np.asarray(par, np.int64); n = len(par); dep = np.zeros(n, np.int64)
    for i in range(n):
        dep[i] = dep[par[i]] + 1 if par[i] >= 0 else 0
    md = max(int(dep.max()), 1); bk = np.minimum((dep / md * NBUCK).astype(int), NBUCK - 1)
    return np.where(par < 0, "root", np.char.add("d", bk.astype(str)))


def apply_calib(x, it, codec, cal):
    """x (n + 1, D) 标准化（生成顺序）→ 校准后的 x。"""
    x = np.array(x, np.float64, copy=True); ZD = G4.ZD; mean = np.asarray(codec.mean, np.float64)[:ZD + 1]; std = np.asarray(codec.std, np.float64)[:ZD + 1]
    bk = buckets_stream(it["par"]); order = np.asarray(it["order"], np.int64)                     # 生成行 k + 1 ↔ 码流分支 order[k]
    rows = np.arange(1, len(order) + 1); bks = bk[order]; C = cal["params"][it["an"]]
    for name in np.unique(bks):
        if name not in C:
            continue
        r = rows[bks == name]; pr = C[name]; mu_r, sd_r, mu_g, sd_g = (np.asarray(pr[k], np.float64) for k in ("mu_real", "sd_real", "mu_gen", "sd_gen"))
        dims = np.arange(ZD + 1) if name == "root" else np.r_[np.arange(9), ZD]
        y = x[np.ix_(r, dims)] * std[dims] + mean[dims]
        ratio = np.where(sd_g[dims] > 1e-9, sd_r[dims] / np.maximum(sd_g[dims], 1e-9), 1.0)
        y = mu_r[dims] + (y - mu_g[dims]) * ratio
        x[np.ix_(r, dims)] = (y - mean[dims]) / std[dims]
    return x


class G7Adapt:
    uses_pose = True

    def __init__(self, ckpt, dev):
        self.base = G5G.GuideAdapt(ckpt, dev); self.codec = self.base.codec; self.kind = self.base.kind + "_g7"; self.steps = 50
        self.last = {}; self._cal = {}

    def info(self):
        inf = dict(self.base.info()); inf.update(kind=self.kind, g7=dict(module="experiments/repr/g7_gen.py", sha256=_sha(__file__), last=self.last))
        return inf

    def _calib(self, path):
        if path not in self._cal:
            self._cal[path] = json.loads((ROOT / path).read_text())
        return self._cal[path]

    def sample(self, items, seed=None, knobs=None):
        k = dict(knobs or {}); mode = k.pop("guide", "frozen"); cal = k.pop("calib", None); ga = k.pop("geo_anat", None)
        if mode == "geo" and ga is not None:                                         # 只对指定解剖用 geo 罚项，其余解剖 = 冻结罚项（批内须同一解剖）
            ans = {it["an"] for it in items}; assert len(ans) == 1, f"geo_anat 要求批内同一解剖：{ans}"
            mode = "geo" if ans.pop() in ga else "frozen"
        geo = dict(m=float(k.pop("g_m", 1.0)), kappa=float(k.pop("g_kappa", 4.0)), npts=int(k.pop("g_npts", 12)))
        self.last = dict(guide=mode, calib=cal, geo=geo if mode == "geo" else None, calib_sha256=_sha(ROOT / cal) if cal else None)
        orig = G5G.penalty
        if mode == "geo":
            GEO.update(geo); G5G.penalty = penalty_geo
        else:
            assert mode == "frozen", mode
        try:
            out = self.base.sample(items, seed, k); self.steps = self.base.steps
        finally:
            G5G.penalty = orig
        if cal:
            C = self._calib(cal); out = [apply_calib(x, it, self.codec, C) for x, it in zip(out, items)]
        return out

    def bits(self, items, toks):
        return None


def load_generator(ckpt, dev, **kw):
    return G7Adapt(ckpt, dev)
