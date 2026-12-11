#!/usr/bin/env python3
"""G4 第 2 阶段（EXPERIMENT_LOG §82.42.66）共用件：只依赖 numpy / scipy（不 import torch），供 g4_diff / g4_sample / g4_eval 用。

内容
  1. TokCodec：每分支 token x = [z(12), log s_b, u(k)] ↔ 扩散用的标准化连续值；量化格 Δ（每维一个格宽，原值单位）与格在标准化空间里的上下沿。
     压尾（tail = asinh）：z 各维先 asinh 再标准化（§82.42.63 第 0 步：z 重尾）；log s_b、u 只标准化。asinh 单调，所以原值空间的格
     [q − Δ/2, q + Δ/2] 映到标准化空间仍是一个区间，L_0 直接在这个区间上积分——比特数始终是「原值按 Δ 量化后的离散码」的码长，与是否压尾无关。
  2. 码库树 → 扩散输入（生成顺序，位置 0 = 超根），成批补齐；逐元素掩码：位置 > 0 的分支 × （z 第 9–11 维只对根分支有效）。
  3. 几何解码：token → (z, s_b, u) → r12n_common.decode 的控制点 → rr（decode_graph_meta 的输入）→ 锚点 (C, R, owner, t) 与展开网络要的几何量。
     真实病例：根位姿 = 该例的量化位姿（geo_bitstream.pose_from(pose_sym(·))），junc = junc_decode(par, links_needed(par, junc_of(rep)))，与重建码流相同；
     生成病例：同 G0 / G1.x（gen_g0.sample_one）——根位姿、体素间距、deg / rdeg / basis 取「供体」（同数据集随机一例 Train），junc = junc_decode(par, ∅)（不生成补边）。
     网格 = 支撑包围盒（锚点 ± R）外扩 8 体素（gen_g0.GRID_MARGIN，同 G1.x 的 grid_info）；锚点坐标 = 裁剪框 mm（体素下标 × 间距）。
  4. 表面合理性的几何量（g4_eval 用；定义见 surface_feats 的说明）。
"""
import json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/mixed/surf_enc", "experiments/repr", "experiments/data_prep"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))
import nr_common as NC                                                               # noqa: E402（须在 common 之前：ARBOR_BANK）
import r12n_common as RN                                                             # noqa: E402
from common import BANK, load_rep, junc_of, load_mask, anchor_features_canon         # noqa: E402
import g1_common as C1                                                               # noqa: E402
import g4_bank as GB                                                                 # noqa: E402

OUT = ROOT / "outputs/gen4"
ZD, ZROOT, VARIANT = GB.ZD, GB.ZROOT, GB.VARIANT
GRID_MARGIN = 8                                                                      # = gen_g0.GRID_MARGIN
SHAPE0 = ROOT / "outputs/mixed/norad/readout/shape_150000.pt"                         # K（支撑倍数）取自它（重建运行同此）
SB_CKPTS = ROOT / "outputs/mixed/surf_bfinal/train"                                   # <臂>/final.pt、<臂>/shape_joint.pt（§82.42.65 FREEZE_B）
TOPO_CKPT = ROOT / "outputs/repr/g1/g12/topo_n_es/best.pt"                            # G1.2 冻结的拓扑段（FREEZE_G12.json：带 N 早停版第 2,800 步）
TOPO_TAU = 0.5                                                                       # G1.2 主臂冻结的 τ（两段共用）
G12_SYM = ROOT / "outputs/repr/g1/g12/arm_noro"                                       # G1.2 主臂已落盘的拓扑（g13_sample 同源）


# ------------------------------------------------------------------------------------------------
# 1. token 编解码
# ------------------------------------------------------------------------------------------------
class TokCodec:
    """x_raw (…, D) ↔ 标准化值。stats：g4_bank 写的 stats.json；tail：none / asinh；delta：每维格宽（原值单位，None = delta_scale × Train 原值标准差）。"""

    def __init__(self, stats, tail="asinh", delta=None, delta_scale=0.01):
        assert tail in ("none", "asinh"); self.tail = tail; self.k = int(stats["k"]); self.D = ZD + 1 + self.k
        sv = stats["asinh" if tail == "asinh" else "raw"]
        self.mean = np.asarray(sv["mean"], np.float64); self.std = np.asarray(sv["std"], np.float64)
        self.raw_std = np.asarray(stats["raw"]["std"], np.float64)
        self.delta = np.asarray(delta, np.float64) if delta is not None else delta_scale * self.raw_std
        assert self.mean.shape == self.std.shape == self.delta.shape == (self.D,)
        self.geo_dims = np.arange(ZD + 1); self.surf_dims = np.arange(ZD + 1, self.D)

    def to_dict(self):
        return dict(tail=self.tail, k=self.k, D=self.D, mean=self.mean.tolist(), std=self.std.tolist(), raw_std=self.raw_std.tolist(), delta=self.delta.tolist())

    @classmethod
    def from_dict(cls, d):
        o = cls.__new__(cls); o.tail = d["tail"]; o.k = int(d["k"]); o.D = int(d["D"])
        o.mean, o.std, o.raw_std, o.delta = (np.asarray(d[x], np.float64) for x in ("mean", "std", "raw_std", "delta"))
        o.geo_dims = np.arange(ZD + 1); o.surf_dims = np.arange(ZD + 1, o.D)
        return o

    def T(self, x):
        y = np.array(x, np.float64, copy=True)
        if self.tail == "asinh":
            y[..., :ZD] = np.arcsinh(y[..., :ZD])
        return y

    def Tinv(self, y):
        x = np.array(y, np.float64, copy=True)
        if self.tail == "asinh":
            x[..., :ZD] = np.sinh(x[..., :ZD])
        return x

    def fwd(self, x_raw):
        return (self.T(x_raw) - self.mean) / self.std

    def inv(self, x_std):
        return self.Tinv(np.asarray(x_std, np.float64) * self.std + self.mean)

    def quant(self, x_raw):
        return np.round(np.asarray(x_raw, np.float64) / self.delta) * self.delta

    def cell(self, x_raw):
        """原值 → (格中心的标准化值, 格下沿, 格上沿)（都在标准化空间，float64）。"""
        q = self.quant(x_raw); h = 0.5 * self.delta
        return self.fwd(q), self.fwd(q - h), self.fwd(q + h)


def elem_mask(n, droot, D):
    """(n + 1, D) bool：位置 0 全 False；z 第 9–11 维只对根分支为 True。"""
    m = np.ones((n + 1, D), bool); m[0] = False; nr = ~np.asarray(droot, bool); nr[0] = True
    m[np.ix_(nr, list(ZROOT))] = False
    return m


# ------------------------------------------------------------------------------------------------
# 2. 码库树 → 扩散输入
# ------------------------------------------------------------------------------------------------
def prep_tree(t, ds_names):
    """g4_bank.load_tree 的结果 → 扩散用的树 dict（生成顺序数组）。数据集不在名单里的 ds_idx = 0（「不给数据集」）。"""
    an = t["anatomy"]; ds = t["ds"]
    return dict(uid=t["uid"], an=an, ds=ds, an_idx=C1.AN_ORDER.index(an), ds_idx=(ds_names.index(ds) + 1) if ds in ds_names else 0, n=t["n"],
                nchild=t["nchild"].astype(np.int16), gpar=t["gpar"].astype(np.int32), depth=t["depth"].astype(np.int16), sib=t["sib"].astype(np.int16),
                rootid=t["rootid"].astype(np.int16), addr=t["addr"].astype(np.float32), tok=t["tok"].astype(np.float32), droot=t["droot"].astype(bool))


def topo_tree(nchild, an, ds, ds_names, D, uid="s"):
    """生成顺序的子分支数（位置 0 = 根数）→ token 全 0 的树 dict（采样用）+ 码流编号父指针。"""
    import g12_common as C2
    nchild = np.asarray(nchild, np.int64); par, sidx = C1.gen_to_stream(nchild); g = C1.stream_to_gen(par); assert np.array_equal(g["nchild"], nchild)
    n = len(par); droot = np.zeros(n + 1, bool); droot[1:] = g["gpar"][1:] == 0
    t = dict(uid=uid, an=an, ds=ds, an_idx=C1.AN_ORDER.index(an), ds_idx=(ds_names.index(ds) + 1) if ds in ds_names else 0, n=n,
             nchild=g["nchild"].astype(np.int16), gpar=g["gpar"].astype(np.int32), depth=g["depth"].astype(np.int16), sib=g["sib"].astype(np.int16),
             rootid=g["rootid"].astype(np.int16), addr=C2.addr_gen(par).astype(np.float32), tok=np.zeros((n + 1, D), np.float32), droot=droot)
    return t, par, g["order"]


def collate(trees, codec, ds_drop=None, quant=False):
    """→ numpy 数组 dict，补齐到 (B, T)。x0：标准化的连续值（掩码外为 0）；em：逐元素掩码。quant：另给 xq（格中心）、lo / hi（格上下沿），float64。"""
    B = len(trees); T = max(t["n"] for t in trees) + 1; D = codec.D
    out = dict(nchild=np.zeros((B, T), np.int64), gpar=np.zeros((B, T), np.int64), depth=np.zeros((B, T), np.int64), sib=np.zeros((B, T), np.int64),
               rootid=np.zeros((B, T), np.int64), valid=np.zeros((B, T), bool), addr=np.zeros((B, T, 6), np.float32), x0=np.zeros((B, T, D), np.float32),
               em=np.zeros((B, T, D), bool), an=np.array([t["an_idx"] for t in trees], np.int64), ds=np.array([t["ds_idx"] for t in trees], np.int64))
    if ds_drop is not None:
        out["ds"] = np.where(ds_drop, 0, out["ds"])
    if quant:
        out["xq"] = np.zeros((B, T, D)); out["lo"] = np.zeros((B, T, D)); out["hi"] = np.zeros((B, T, D))
    for b, t in enumerate(trees):
        n = t["n"] + 1
        for key in ("nchild", "gpar", "depth", "sib", "rootid", "addr"):
            out[key][b, :n] = t[key]
        out["valid"][b, :n] = True; m = elem_mask(t["n"], t["droot"], D); out["em"][b, :n] = m
        out["x0"][b, :n] = (codec.fwd(t["tok"]) * m).astype(np.float32)
        if quant:
            c, lo, hi = codec.cell(t["tok"]); out["xq"][b, :n] = c * m; out["lo"][b, :n] = lo * m; out["hi"][b, :n] = hi * m
    return out


# ------------------------------------------------------------------------------------------------
# 3. 几何解码
# ------------------------------------------------------------------------------------------------
def gen_to_stream_tok(tok_gen, order):
    """生成顺序的 token (n + 1, D)（行 0 = 超根）→ 码流编号 (n, D)。"""
    n = len(order); out = np.zeros((n, tok_gen.shape[1]), np.float64); out[order] = tok_gen[1:]
    return out


def split_tok(tok, par):
    """码流编号的 token (n, D) → z (n, 12) float32（非根分支第 9–11 列置 0）、s_b (n,) float64（先过 float32，同重建）、u (n, k) float32。"""
    z = np.asarray(tok[:, :ZD], np.float32).copy()
    z[np.ix_(np.asarray(par) >= 0, list(ZROOT))] = 0.0
    sb = np.exp(np.asarray(tok[:, ZD], np.float64)).astype(np.float32).astype(np.float64)
    return z, sb, np.asarray(tok[:, ZD + 1:], np.float32)


def quant_pose(rep):
    from geo_bitstream import pose_sym, pose_from
    return pose_from(pose_sym(rep["root_pos"], rep["root_frame"]))


def build_rr(par, z, sb, anatomy, base_rep, real):
    """r12ns 解码 → decode_graph_meta 的输入 rr。real：base_rep 是本例（junc 用真实补边，同码流）；否则 base_rep 是供体（junc 不含补边）。"""
    from geo_bitstream import links_needed, junc_decode
    par = np.asarray(par, np.int64); n = len(par)
    curve = RN.decode(z, par, sb, anatomy, VARIANT); rp = NC.const_rprof(sb, base_rep["rdeg"], base_rep.get("basis"))
    pos, Fr = quant_pose(base_rep)
    junc = junc_decode(par, links_needed(par, junc_of(base_rep))) if real else junc_decode(par, np.zeros((0, 2), np.int64))
    return dict(curve=curve, rprof=rp, deg=3, rdeg=int(base_rep["rdeg"]), basis=str(base_rep.get("basis")), root_pos=pos, root_frame=Fr,
                parent_idx=par, junc=junc, n_branch=n)


def bern(t, deg=3):
    """= shape_readout.bern（复制，免得 import torch 侧模块）。"""
    t = np.nan_to_num(t, nan=0.0)[:, None]; k = np.arange(deg + 1)[None, :]
    return (np.array([math.comb(deg, j) for j in range(deg + 1)])[None, :] * t ** k * (1 - t) ** (deg - k)).astype(np.float32)


def cap_basis(t, own, n_branch, deg_c=3):
    """= encode_shape.cap_basis（§82.36 可辨识封顶，--deg-cap；复制）。"""
    nanc = np.bincount(own[own >= 0], minlength=n_branch); db = np.minimum(deg_c, nanc - 1).astype(np.int64)
    Bm = np.zeros((len(own), deg_c + 1), np.float32)
    for d in range(deg_c + 1):
        sel = (own >= 0) & (db[np.maximum(own, 0)] == d)
        if sel.any():
            Bm[sel, :d + 1] = bern(t[sel], d)
    return Bm, db


def anchors(rr, K):
    """→ (C (N, 3) 裁剪框 mm, R = K·r, owner, t)。"""
    from graph_rep import decode_graph_meta
    return decode_graph_meta(rr, alpha=1.0, K=K, synth_junc=True)


def expand_inputs(rr, C, R, own, t, sp, K):
    """展开网络（sb_model.Expand）要的输入 dict（numpy），格式同 se_common.enc_inputs；观测张量（ring / axial / ctr，只有编码端 Trunk 用）填 0。"""
    import se_common as SC
    n = int(rr["n_branch"]); own = np.asarray(own, np.int64); jn = own < 0; jid = np.full(len(own), -1, np.int64); jid[jn] = np.arange(int(jn.sum()))
    Bm, db = cap_basis(np.asarray(t), own, n, 3); N = len(C)
    return dict(ring=np.zeros((N, SC.N_RHO, SC.N_TH), np.float16), axial=np.zeros((N, 2, SC.N_RHO), np.float16), ctr=np.zeros(N, np.float16),
                nn=SC.knn(C), F=anchor_features_canon(C, R).astype(np.float32), C=np.asarray(C, np.float32), R=np.asarray(R, np.float32),
                owner=own.astype(np.int32), jid=jid.astype(np.int32), B=Bm, deg_b=db.astype(np.int8), t=np.nan_to_num(np.asarray(t, np.float32), nan=0.0),
                vox=np.float32(np.mean(sp)), sp=np.asarray(sp, np.float32), n_branch=np.int32(n), n_junc=np.int32(int(jn.sum())))


def grid_of(uid):
    d = np.load(BANK / f"{uid}.npz")
    return tuple(int(x) for x in d["crop_shape"]), d["spacing"].astype(np.float64)


def grid_box(C, R, sp):
    """支撑包围盒外扩 GRID_MARGIN 体素 → (lo (3,) 体素下标, shape)。同 g1_sample.grid_info。"""
    lo_mm, hi_mm = (C - R[:, None]).min(0), (C + R[:, None]).max(0)
    lo = np.floor(lo_mm / sp).astype(np.int64) - GRID_MARGIN; hi = np.ceil(hi_mm / sp).astype(np.int64) + 1 + GRID_MARGIN
    return lo, tuple(int(x) for x in (hi - lo))


def to_crop(P, lo, shape):
    """自身网格（原点 = lo 体素）的掩膜 → 裁剪框坐标的掩膜（框外丢弃）。"""
    g = np.argwhere(P) + np.asarray(lo); g = g[np.all((g >= 0) & (g < np.asarray(shape)), axis=1)]
    out = np.zeros(shape, bool); out[tuple(g.T)] = True
    return out


def dice_vs_bank(P, lo, uid):
    """与库中原掩膜的 Dice（裁剪框坐标；自身网格超出裁剪框的部分计入分母）。只是进程内的诊断量；正式重建指标走 eval_masks.py --no-inner-kc。"""
    L = load_mask(np.load(BANK / f"{uid}.npz")); Pc = to_crop(P, lo, L.shape)
    return 2.0 * int((Pc & L).sum()) / max(1, int(P.sum()) + int(L.sum()))


# ------------------------------------------------------------------------------------------------
# 4. 表面合理性的几何量
# ------------------------------------------------------------------------------------------------
SURF_T = (0.15, 0.85)                                                                 # 只用分支内段的锚点（避开分叉处）
SURF_SIGMA = 1.0                                                                     # 抽表面前的高斯平滑（体素）：去掉体素台阶
SURF_MAX_EDGES = 20000                                                               # 每例抽的网格边数上限


def surface_feats(P, sp, lo, C, R, own, t, sb, K, seed):
    """一个掩膜（自身网格，原点 = lo 体素，间距 sp）+ 它的解码锚点 → 表面合理性的逐元素量（不依赖原病例）：
      rho   ：分支内段（t ∈ SURF_T）每个锚点处测得的管半径 ÷ 该分支的 s_b。测得半径 = 掩膜内部 EDT（mm）在锚点处的三线性插值
              （EDT 到最近背景体素中心的距离，比真实半径小约半个体素；真实与生成同一做法，偏差相同）；锚点落在掩膜外为 0。
      cv    ：每个分支（内段锚点 ≥ 3 个）测得半径的变异系数 std / mean（沿中心线的粗细起伏）。
      hole  ：内段锚点里测得半径为 0 的比例（管腔断开 / 缺失），每例一个数。
      rough ：表面法向变化（无量纲）。掩膜 → 高斯平滑（σ = SURF_SIGMA 体素）→ marching cubes（0.5 等值面，mm）→ 每条网格边
              ρ_e = ∠(n_i, n_j) / |v_i − v_j| × r_loc，r_loc = 离边中点最近的锚点的 R / K。理想圆柱面：周向边 ρ = 1、轴向边 0；
              表面起伏、台阶使 ρ 变大。每例至多 SURF_MAX_EDGES 条边（按 seed 随机抽）。
    → dict（各 float32 数组 + hole、n_anchor_inner、n_edge）。"""
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    sp = np.asarray(sp, np.float64); C = np.asarray(C, np.float64); R = np.asarray(R, np.float64); own = np.asarray(own); t = np.asarray(t)
    edt = ndi.distance_transform_edt(P, sampling=sp).astype(np.float32)
    Cg = C - np.asarray(lo) * sp                                                     # 自身网格的 mm
    sel = (own >= 0) & np.isfinite(t) & (t >= SURF_T[0]) & (t <= SURF_T[1])
    rm = ndi.map_coordinates(edt, (Cg[sel] / sp).T, order=1, mode="constant", cval=0.0) if sel.any() else np.zeros(0, np.float32)
    ob = own[sel]; rho = rm / np.asarray(sb, np.float64)[ob]
    cv = []
    for b in np.unique(ob):
        v = rm[ob == b]
        if len(v) >= 3 and v.mean() > 0:
            cv.append(v.std() / v.mean())
    out = dict(rho=rho.astype(np.float32), cv=np.asarray(cv, np.float32), hole=float(np.mean(rm <= 0)) if len(rm) else float("nan"), n_anchor_inner=int(sel.sum()))
    rough = np.zeros(0, np.float32)
    if P.any():
        from skimage.measure import marching_cubes
        f = ndi.gaussian_filter(np.pad(P, 2).astype(np.float32), SURF_SIGMA)
        try:
            V, Fc, Nv, _ = marching_cubes(f, 0.5, spacing=tuple(sp))
        except (ValueError, RuntimeError):
            V = np.zeros((0, 3))
        if len(V):
            V = V - 2 * sp                                                           # 去掉 pad
            E = np.unique(np.sort(np.concatenate([Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]]), 1), axis=0)
            rng = np.random.default_rng(seed)
            if len(E) > SURF_MAX_EDGES:
                E = E[np.sort(rng.choice(len(E), SURF_MAX_EDGES, replace=False))]
            nrm = Nv / np.maximum(np.linalg.norm(Nv, axis=1, keepdims=True), 1e-12)
            ang = np.arccos(np.clip((nrm[E[:, 0]] * nrm[E[:, 1]]).sum(1), -1, 1)); ln = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
            _, j = cKDTree(Cg).query(0.5 * (V[E[:, 0]] + V[E[:, 1]])); rl = R[j] / K
            ok = ln > 1e-9; rough = (ang[ok] / ln[ok] * rl[ok]).astype(np.float32)
    out["rough"] = rough; out["n_edge"] = int(len(rough))
    return out


def w1_pooled(samples_a, samples_b):
    """两组病例各自的样本数组 → 合并分布之间的一维 Wasserstein 距离；每例总权重相同（例内均分）。"""
    from scipy.stats import wasserstein_distance
    def pool(S):
        S = [np.asarray(s, np.float64) for s in S if len(s)]
        if not S:
            return None, None
        return np.concatenate(S), np.concatenate([np.full(len(s), 1.0 / len(s)) for s in S])
    a, wa = pool(samples_a); b, wb = pool(samples_b)
    return None if a is None or b is None else float(wasserstein_distance(a, b, wa, wb))


def jload(p):
    return json.loads(Path(p).read_text())
