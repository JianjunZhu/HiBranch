#!/usr/bin/env python3
"""G5 第 B1 阶段（EXPERIMENT_LOG §82.42.69；设计稿 experiments/repr/g5_DESIGN.md v1 §1.2 / §1.4 / §1.6 / §3）：D / V 两框架共用的 torch 侧部件。

1. R12Decoder（torch，成批，G4 collate 布局：位置 0 = 超根，1..n = 广度优先的分支，补齐到 T）：
     标准化 token x̂0 → 先截到 ±clip（G4 训练集的 clip_of，存于 G4 config 的 xcfg.clip）→ TokCodec 逆变换（z 各维 sinh，log s_b、u 线性；
     运算与 g4_common.TokCodec.inv 相同）→ s_b = exp(log s_b) → 每分支 R12n-s 控制点 P0..P3（P0 远端、P3 近端连接点）：
       seg_k = s_b · (z_k · sd + μ)（k = 0..3，每段 3 维；μ、sd 按解剖、按根 / 非根取 r12n stats.json；运算顺序同 r12n_common.decode）；
       根：P3 = seg_3（Q = 根坐标系原点）；非根（r12ns）：P3 := 父分支解码后的 P0；P2 = P3 + seg_2，P1 = P2 + seg_1，P0 = P1 + seg_0。
     沿树累加两种：jump（指针跳跃：P0(b) = Σ_{b 到根的路径} disp，disp = seg_0 + seg_1 + seg_2（根另加 seg_3），⌈log2 最大深度⌉ 次 gather；缺省）；
       level（按代循环，浮点运算顺序与 r12n_common.decode 逐位相同；供核对，也可微）。
     根坐标系 → 病人坐标系（裁剪框 mm）：P @ Fr + o（Bernstein 基行和为 1，所以在控制点上做与 decode_graph_meta 在稠密曲线上做的相同）。
       Fr 给定（本例的量化位姿 = g4_common.quant_pose），或由根弦方向 t 经 frame0 现算（= tree_codec._frame0，含 |t̂·e_z| > 0.9 时参考轴换成 e_x）。
     对 token 可微（clip 之外梯度为 0）；f32=True 模拟 g4_common.split_tok 的 float32 舍入（z、s_b 过 float32），只用于逐位核对。
     jvp()：J(x0)·dx（torch.func.jvp），供 §1.6 线性化几何损失。
2. struct_feats（numpy；按代逆序 = 逆广度优先累积，按代正序下传）：与切段无关的结构特征——叶数、Strahler 阶、分叉深度（只数 ≥ 2 子的祖先）、
     分叉高度、单子链序号与链长、按叶数的兄弟名次、对父分叉的对数叶占比、父分叉的子数；切段链上的结点一律取链头的值（链序号与链长除外）。
     另给旧特征（深度、深度占比、子树大小、高度、兄弟序、兄弟数、根序号、按子树大小的兄弟名次、对数子树占比、子分支数）作对照。
     contract_chains：把单子链收缩成一个结点（只用于核对不变性与对照）。
3. crowding（torch）：每分支内段（t ∈ [0.15, 0.85]，同 g4_common.SURF_T）m 个点到「非自身、非父、非子、非兄弟」分支内段点的最近距离 ÷ 本分支 s_b
     （无量纲）；多根树的各根之间不算兄弟（超根不是分支）。先在分支级用包围球剪枝（下界 |c_i − c_j| − r_i − r_j > 本分支上界即剔除，上界 =
     到可比分支中点的最近距离；剪枝是精确的），再只对候选对算点距。grand=True 另排除祖父与孙（即只留树距 ≥ 3，同 §4 穿插口径）。
4. 区间（离散化）逻辑斯蒂混合似然 mix_logprob_interval：混合定义在 TokCodec 标准化空间；每个元素的概率 = 混合 CDF 在原值格
     [q − Δ/2, q + Δ/2]（q = round(x / Δ)·Δ）经同一变换映到的区间 [lo, hi] 上的增量——即 G4.collate(quant=True) 的 lo / hi，
     与 g4_diff 变分上界 L_0 同一个格、同一个码长口径（比特数 = 原值按 Δ 量化后的离散码的码长，与是否压尾无关）。
     log(σ(a) − σ(b)) = log expm1(a − b) − softplus(a) − softplus(−b)（a > b），float64，全域数值稳定；对数尺度截到 [LS_MIN, LS_MAX]（同 g1_model）。
     cell_bounds：g4_common.TokCodec.cell 的 torch 版（给模型产出的 token 用；真实数据直接用 collate 的 lo / hi）。

核对（一次，内联断言；只读 Train 码库与 Train 的 os2s2 表征；不训练）：
  python experiments/repr/g5_torch.py check [--gpu N] [--threads 16]   → outputs/gen5/b1_torch/check.json（+ check.log）
解释器 nnunet_v4。不读 Val / Test。
"""
import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "experiments/repr") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments/repr"))
import g4_common as G4                                                               # noqa: E402（只用 numpy；顺带设好 r12n_common 等的路径）

if __name__ == "__main__":                                                           # 只在直接运行时绑定设备（须在 import torch 之前）；被 import 时不动环境变量
    _g = None
    for _i, _x in enumerate(sys.argv):
        if _x == "--gpu" and _i + 1 < len(sys.argv):
            _g = sys.argv[_i + 1]
        elif _x.startswith("--gpu="):
            _g = _x.split("=", 1)[1]
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if _g in (None, "cpu") else str(_g)

import torch                                                                         # noqa: E402
import torch.nn as nn                                                                # noqa: E402
import torch.nn.functional as F                                                      # noqa: E402

RN, C1, GB = G4.RN, G4.C1, G4.GB
ZD, ZROOT = G4.ZD, G4.ZROOT
LS_MIN, LS_MAX = -9.0, 6.0                                                           # = g1_model.LS_MIN / LS_MAX（z̃ 单位的混合分量对数尺度范围）
SURF_T = G4.SURF_T                                                                   # 分支内段 t ∈ [0.15, 0.85]
G4_CFG = ROOT / "outputs/gen4/diff_R12s_B3/config.json"                              # codec（mean / std / tail / k）与 xcfg.clip
G4_DELTA = ROOT / "outputs/gen4/delta_R12s_B3.json"                                  # FREEZE_G4 的 Δ（几何 c = 0.0002、表面 c = 0.002）
BANK = ROOT / "outputs/gen4/bank_R12s_B3"
OUT = ROOT / "outputs/gen5/b1_torch"


# ------------------------------------------------------------------------------------------------
# 0. 根坐标系
# ------------------------------------------------------------------------------------------------
def frame0(t):
    """= tree_codec._frame0（torch，可成批）。t (..., 3) 根弦方向（不必单位长）→ (Fr (..., 3, 3)，行 = [t̂, u, t̂ × u]；
    sw (...) bool：|t̂·e_z| > 0.9 时参考轴由 e_z 换成 e_x（切换标志，§1.2 的条件之一）)。切换处不连续，这是约定本身的性质。"""
    tn = t / torch.linalg.vector_norm(t, dim=-1, keepdim=True).clamp_min(1e-9)
    sw = tn[..., 2].abs() > 0.9
    ez = torch.zeros_like(tn); ez[..., 2] = 1.0
    ex = torch.zeros_like(tn); ex[..., 0] = 1.0
    u = torch.linalg.cross(tn, torch.where(sw[..., None], ex, ez), dim=-1)
    u = u / torch.linalg.vector_norm(u, dim=-1, keepdim=True).clamp_min(1e-9)
    return torch.stack([tn, u, torch.linalg.cross(tn, u, dim=-1)], -2), sw


def gen_depth(gpar, br):
    """(B, T) 生成顺序父指针 → 深度（超根 0、根 1；补齐处 0）。指针跳跃，与 g1_common.stream_to_gen 的 depth 相同。"""
    d = br.long(); A = gpar
    for _ in range(max(1, math.ceil(math.log2(max(gpar.shape[1], 2))))):
        d = d + d.gather(1, A); A = A.gather(1, A)
    return d


# ------------------------------------------------------------------------------------------------
# 1. 解码
# ------------------------------------------------------------------------------------------------
class R12Decoder(nn.Module):
    """标准化 token → 病人坐标系的 R12n-s 控制点。见模块说明第 1 条。buffers 一律 float64；计算精度由 dtype 参数定。"""

    def __init__(self, mean, std, tail="asinh", k=3, clip=None, rn_stats=None, anats=None):
        super().__init__()
        assert tail in ("asinh", "none")
        self.tail = tail; self.k = int(k); self.D = ZD + 1 + self.k; self.anats = list(anats or C1.AN_ORDER)
        st = rn_stats if rn_stats is not None else RN.stats()
        self.register_buffer("mean", torch.as_tensor(np.asarray(mean, np.float64)))
        self.register_buffer("std", torch.as_tensor(np.asarray(std, np.float64)))
        self.register_buffer("clip", None if clip is None else torch.as_tensor(np.asarray(clip, np.float64)))
        self.register_buffer("mu", torch.tensor([[st[a]["root"]["mu"], st[a]["child"]["mu"]] for a in self.anats], dtype=torch.float64))   # (A, 2, 12)：[解剖, 根 / 非根]
        self.register_buffer("sd", torch.tensor([[st[a]["root"]["sd"], st[a]["child"]["sd"]] for a in self.anats], dtype=torch.float64))
        assert self.mean.shape == self.std.shape == (self.D,) and (clip is None or self.clip.shape == (self.D,)) and self.mu.shape == (len(self.anats), 2, ZD)

    @classmethod
    def from_codec(cls, codec, clip=None, **kw):
        return cls(codec.mean, codec.std, codec.tail, codec.k, clip, **kw)

    @classmethod
    def from_g4(cls, cfg_path=G4_CFG, **kw):
        """G4 冻结运行的 codec（mean / std / tail / k）与采样截断 clip（xcfg.clip）。"""
        c = json.loads(Path(cfg_path).read_text()); cd = c["codec"]
        return cls(cd["mean"], cd["std"], cd["tail"], cd["k"], c["xcfg"]["clip"], **kw)

    def raw(self, x, clamp=True, dtype=torch.float64):
        """标准化 x (…, D) → (z (…, 12), log s_b (…), u (…, k))，原值（= TokCodec.inv；clamp 时先截到 ±clip，同 g4_diff.ddim）。"""
        x = x.to(dtype)
        if clamp and self.clip is not None:
            c = self.clip.to(dtype); x = torch.maximum(torch.minimum(x, c), -c)
        y = x * self.std.to(dtype) + self.mean.to(dtype)
        z = torch.sinh(y[..., :ZD]) if self.tail == "asinh" else y[..., :ZD]
        return z, y[..., ZD], y[..., ZD + 1:]

    def geometry(self, z, logsb, b, Fr=None, o=None, t=None, mode="jump", f32=False, check=False):
        """原值 z (B, T, 12)、log s_b (B, T) + 批 b（gpar、valid、an；depth 可选）→ dict：
          P (B, T, 4, 3)：控制点 [P0, P1, P2, P3]，给了 Fr 或 t 时为病人坐标（裁剪框 mm），否则为根坐标系；超根与补齐处 0。
          Pl：根坐标系的控制点；sb (B, T)；br：分支掩码；isroot；Fr (B, 3, 3) 或 None；sw：frame0 的切换标志（只在由 t 建系时给）。
        mode：jump（指针跳跃）| level（按代，逐位同 r12n_common.decode）。f32：z、s_b 过 float32（模拟 split_tok）。check：断言指针已全部跳到超根。"""
        gpar, valid, an = b["gpar"], b["valid"], b["an"]; B, T = gpar.shape; dev = gpar.device; dtype = z.dtype
        pos = torch.arange(T, device=dev)[None].expand(B, T); br = valid & (pos > 0); isroot = br & (gpar == 0)
        if f32:
            z = z.to(torch.float32).to(dtype); s = torch.exp(logsb.to(torch.float64)).to(torch.float32).to(dtype)
        else:
            s = torch.exp(logsb)
        kind = (~isroot).long(); ai = an[:, None].expand(B, T)
        mu = self.mu.to(dtype)[ai, kind]; sd = self.sd.to(dtype)[ai, kind]                          # (B, T, 12)
        seg = (s[..., None] * (z * sd + mu)).reshape(B, T, 4, 3)                                     # seg_k = P_k − P_{k+1}（k ≤ 2）；seg_3 = P3 − Q（只根有效）
        depth = b.get("depth")
        if mode == "jump":
            zero = torch.zeros_like(seg[:, :, 0])
            disp = seg[:, :, 0] + seg[:, :, 1] + seg[:, :, 2] + torch.where(isroot[..., None], seg[:, :, 3], zero)
            S = torch.where(br[..., None], disp, zero); A = gpar                                     # 超根 S = 0、A = 0：吸收
            dmax = int(depth.max()) if depth is not None else T
            for _ in range(math.ceil(math.log2(max(dmax, 1)))):
                S = S + S.gather(1, A[..., None].expand(B, T, 3)); A = A.gather(1, A)
            if check:
                assert bool((A == 0).all()), "指针跳跃未收敛到超根（depth 与 gpar 不一致？）"
            P0 = S
            P3 = torch.where(isroot[..., None], seg[:, :, 3], P0.gather(1, gpar[..., None].expand(B, T, 3)))
            P2 = P3 + seg[:, :, 2]; P1 = P2 + seg[:, :, 1]
            P = torch.stack([P0, P1, P2, P3], 2) * br[..., None, None].to(dtype)
        elif mode == "level":
            depth = gen_depth(gpar, br) if depth is None else depth
            gf = (gpar + torch.arange(B, device=dev)[:, None] * T).reshape(-1); segf = seg.reshape(B * T, 4, 3)
            idx = torch.nonzero(br.reshape(-1)).squeeze(1); d = depth.reshape(-1)[idx]; o_ = torch.argsort(d, stable=True); idx, d = idx[o_], d[o_]
            cnt = torch.bincount(d, minlength=int(d.max()) + 1 if len(d) else 1).tolist(); rank = torch.zeros(B * T, dtype=torch.long, device=dev)
            parts_i, parts_v, prev, s0 = [], [], None, 0
            for lv in range(1, len(cnt)):
                ii = idx[s0:s0 + cnt[lv]]; s0 += cnt[lv]; sg = segf[ii]
                P3 = sg[:, 3] if lv == 1 else prev[rank[gf[ii]]]                                     # 第 1 代全是根（Q = 原点：0 + seg_3 = seg_3）
                P2 = P3 + sg[:, 2]; P1 = P2 + sg[:, 1]; P0 = P1 + sg[:, 0]
                rank[ii] = torch.arange(len(ii), device=dev); prev = P0
                parts_i.append(ii); parts_v.append(torch.stack([P0, P1, P2, P3], 1))
            P = torch.zeros(B * T, 4, 3, dtype=dtype, device=dev)
            if parts_i:
                P = P.index_put((torch.cat(parts_i),), torch.cat(parts_v))
            P = P.reshape(B, T, 4, 3)
        else:
            raise ValueError(mode)
        sw = None
        if Fr is None and t is not None:
            Fr, sw = frame0(t.to(dtype))
        Pl = P
        if Fr is not None:
            o = torch.zeros(B, 3, dtype=dtype, device=dev) if o is None else o.to(dtype)
            P = (torch.einsum("btkc,bcd->btkd", Pl, Fr.to(dtype)) + o[:, None, None, :]) * br[..., None, None].to(dtype)
        return dict(P=P, Pl=Pl, sb=s * br.to(dtype), br=br, isroot=isroot, Fr=Fr, sw=sw)

    def forward(self, x, b, Fr=None, o=None, t=None, mode="jump", clamp=True, f32=False, dtype=torch.float64, check=False):
        """x (B, T, D) 标准化 token（G4 collate 布局）→ geometry() 的 dict，另加原值 z、logsb、u。"""
        z, logsb, u = self.raw(x, clamp, dtype)
        out = self.geometry(z, logsb, b, Fr=Fr, o=o, t=t, mode=mode, f32=f32, check=check)
        out.update(z=z, logsb=logsb, u=u)
        return out

    def jvp(self, x0, dx, b, **kw):
        """(P(x0), J(x0)·dx)，J 在 x0 处取（§1.6 线性化几何损失用）。kw 同 forward（f32 须为 False）。"""
        assert not kw.get("f32", False)
        return torch.func.jvp(lambda x: self.forward(x, b, **kw)["P"], (x0,), (dx,))


# ------------------------------------------------------------------------------------------------
# 2. 结构特征（numpy）
# ------------------------------------------------------------------------------------------------
NEW_KEYS = ("leaves", "strahler", "bif_depth", "bif_height", "chain_idx", "chain_len", "sib_rank_leaf", "log_leaf_share", "n_sib_anat")
INV_KEYS = ("leaves", "strahler", "bif_depth", "bif_height", "sib_rank_leaf", "log_leaf_share", "n_sib_anat")   # 链收缩后不变的（链序号、链长描述切段本身）
OLD_KEYS = ("depth", "depth_rel", "size", "height", "sib", "nsib", "rootid", "sib_rank_size", "log_size_share", "nchild")


def struct_feats(nchild, gpar, valid=None):
    """生成顺序（位置 0 = 超根）的拓扑 → 结构特征 dict（numpy；形状同输入，超根与补齐处 0）。
    nchild、gpar：(n + 1,) 单棵，或 (B, T) 补齐批（G4 collate 布局）；valid 缺省 = 位置 ≤ Σ nchild。
    新特征（与切段无关；单子链上的结点取链头的值，链序号 / 链长除外）：
      leaves 子树叶数；strahler（叶 1；子中最大阶出现 ≥ 2 次则 +1；单子结点取子的阶）；bif_depth 祖先中 ≥ 2 子的个数（根 0）；
      bif_height 向下到叶的路径上 ≥ 2 子结点（含自身）个数的最大值（叶 0）；chain_idx 在单子链中的序号（链头 0）；chain_len 链长；
      sib_rank_leaf 链头在父分叉的子中按叶数从大到小的名次（并列按生成位置；根在各根中排）；log_leaf_share log(链头叶数 / 父分叉叶数)
      （根：对全部叶）；n_sib_anat 父分叉的子数（根：根数）。chain_head 为链头的生成位置（辅助量，非特征）。
    旧特征（对照；受切段影响）：depth（超根 0、根 1）、depth_rel（÷ 该树最大深度）、size 子树分支数、height 到叶的最长结点数、sib 兄弟序、
      nsib 兄弟数、rootid、sib_rank_size 按子树大小的兄弟名次、log_size_share log(size / 父的 size)（根：÷ n）、nchild。"""
    nchild = np.asarray(nchild, np.int64); gpar = np.asarray(gpar, np.int64); single = nchild.ndim == 1
    if single:
        nchild, gpar = nchild[None], gpar[None]; valid = None if valid is None else np.asarray(valid, bool)[None]
    B, T = nchild.shape; pos = np.broadcast_to(np.arange(T), (B, T))
    valid = (pos <= nchild.sum(1, keepdims=True)) if valid is None else np.asarray(valid, bool)
    br = valid & (pos > 0); N = B * T; brf = br.ravel(); nc = nchild.ravel(); pf = pos.ravel()
    gp = (gpar + np.arange(B)[:, None] * T).ravel()
    dep = brf.astype(np.int64); A = gp.copy()                                        # 深度：指针跳跃（超根指向自身、深度 0）
    for _ in range(int(np.ceil(np.log2(max(T, 2))))):
        dep = dep + dep[A]; A = A[A]
    bv = np.flatnonzero(brf); o = np.argsort(dep[bv], kind="stable"); bv_s = bv[o]; dmax = int(dep[bv].max()) if len(bv) else 0
    cuts = np.searchsorted(dep[bv_s], np.arange(1, dmax + 2)); levels = [bv_s[cuts[i]:cuts[i + 1]] for i in range(dmax)]
    I = lambda: np.zeros(N, np.int64)
    L, S, Hb, Hn, size, mS, cS, mHb, mHn = I(), I(), I(), I(), I(), I(), I(), I(), I()
    for v in reversed(levels):                                                       # 逆广度优先：子结点（下一代）都已算完
        leaf = nc[v] == 0
        L[v] = np.where(leaf, 1, L[v]); size[v] += 1
        S[v] = np.where(leaf, 1, mS[v] + (cS[v] >= 2)); Hb[v] = np.where(leaf, 0, mHb[v] + (nc[v] >= 2)); Hn[v] = np.where(leaf, 0, mHn[v] + 1)
        p = gp[v]
        np.add.at(L, p, L[v]); np.add.at(size, p, size[v])
        np.maximum.at(mS, p, S[v]); np.maximum.at(mHb, p, Hb[v]); np.maximum.at(mHn, p, Hn[v])
        np.add.at(cS, p, (S[v] == mS[p]).astype(np.int64))                          # 同一父的子都在这一代：最大值已定
    bd, ci, head = I(), I(), np.arange(N)
    for li, v in enumerate(levels):                                                  # 正序：父先于子
        if li == 0:
            continue                                                                 # 根：bd 0、链头自身、序号 0
        p = gp[v]; bif = nc[p] >= 2
        bd[v] = bd[p] + bif; head[v] = np.where(bif, v, head[p]); ci[v] = np.where(bif, 0, ci[p] + 1)
    clen = I(); np.maximum.at(clen, head[bv], ci[bv] + 1)

    def rank_by(key):
        """兄弟（同一 gp）间按 key 从大到小、再按生成位置的名次。"""
        oo = np.lexsort((pf[bv], -key[bv], gp[bv])); g = gp[bv][oo]
        st = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]; r = np.arange(len(oo)) - np.repeat(st, np.diff(np.r_[st, len(oo)]))
        out = I(); out[bv[oo]] = r
        return out
    sib = rank_by(np.zeros(N, np.int64)); rid = I()
    for li, v in enumerate(levels):
        rid[v] = sib[v] if li == 0 else rid[gp[v]]
    ph = gp[head]; dmax_t = np.repeat(np.array([dep[b * T:(b + 1) * T].max() for b in range(B)], np.int64), T)   # 父分叉（链头的父）；每树最大深度
    with np.errstate(divide="ignore", invalid="ignore"):
        f = dict(leaves=L[head], strahler=S, bif_depth=bd, bif_height=Hb, chain_idx=ci, chain_len=clen[head], sib_rank_leaf=rank_by(L)[head],
                 log_leaf_share=np.log(L[head] / np.maximum(L[ph], 1)), n_sib_anat=nc[ph], chain_head=head - (np.arange(N) // T) * T,
                 depth=dep, depth_rel=dep / np.maximum(dmax_t, 1), size=size, height=Hn, sib=sib, nsib=nc[gp], rootid=rid, sib_rank_size=rank_by(size),
                 log_size_share=np.log(size / np.maximum(size[gp], 1)), nchild=nc.copy())
    out = {}
    for k_, v in f.items():
        v = np.where(brf, v, 0).reshape(B, T)
        out[k_] = v[0] if single else v
    return out


def contract_chains(nchild, gpar):
    """单棵树（生成顺序）→ 把每条单子链收缩成一个结点：(收缩树的 nchild, gpar（生成顺序）, map (n + 1,)：原生成位置 → 收缩树的生成位置)。
    收缩树里兄弟的相对顺序与原树相同（链头按原生成位置编号，bfs_order 按编号排兄弟）。"""
    nchild = np.asarray(nchild, np.int64); gpar = np.asarray(gpar, np.int64); n = len(nchild) - 1
    head = struct_feats(nchild, gpar)["chain_head"]; p = np.arange(n + 1)
    heads = np.flatnonzero((p > 0) & (head == p)); hid = np.full(n + 1, -1, np.int64); hid[heads] = np.arange(len(heads))
    ph = gpar[heads]; par_c = np.where(ph == 0, -1, hid[head[ph]])
    g = C1.stream_to_gen(par_c); posc = np.empty(len(heads), np.int64); posc[g["order"]] = np.arange(1, len(heads) + 1)
    mp = np.zeros(n + 1, np.int64); mp[1:] = posc[hid[head[1:]]]
    return g["nchild"], g["gpar"], mp


# ------------------------------------------------------------------------------------------------
# 3. 拥挤度
# ------------------------------------------------------------------------------------------------
def inner_weights(m=8, t_range=SURF_T, dtype=torch.float64, device="cpu"):
    """(m, 4) Bernstein 3 阶在 t = linspace(t_range, m) 上的权重，列序 [P0, P1, P2, P3]（= curve_basis.design(t, 3, "bern")）。"""
    from curve_basis import design, BERN
    return torch.as_tensor(design(np.linspace(t_range[0], t_range[1], m), 3, BERN), dtype=dtype, device=device)


def inner_points(P, m=8, t_range=SURF_T):
    """P (B, T, 4, 3) 控制点 → (B, T, m, 3) 内段点。"""
    return torch.einsum("mk,btkc->btmc", inner_weights(m, t_range, P.dtype, P.device), P)


def _excluded(gp, T, grand):
    """gp (Bc, T) 生成顺序父指针 → (Bc, T, T) bool：j 是 i 自身 / 父 / 子 / 兄弟（同一真实父；超根不算）[/ 祖父 / 孙]。"""
    Ii = torch.arange(T, device=gp.device)[None, :, None]; Jj = torch.arange(T, device=gp.device)[None, None, :]
    pi = gp[:, :, None]; pj = gp[:, None, :]
    ex = (Ii == Jj) | (Jj == pi) | (pj == Ii) | ((pi == pj) & (pi > 0))
    if grand:
        gg = gp.gather(1, gp)                                                        # 祖父（根 / 根的子：超根 0）
        ex = ex | ((Jj == gg[:, :, None]) & (gg[:, :, None] > 0)) | ((gg[:, None, :] == Ii) & (Ii > 0))
    return ex


def _pdist(a, b_):
    """(…, n, 3) × (…, k, 3) → (…, n, k) 欧氏距离，直接求差的平方和（不用矩阵乘的近似式，与 numpy 暴力参照同精度）。
    CPU 用 cdist 的直接算法；GPU 用广播（cdist 的直接算法在 GPU 上慢约 60 倍，B1 实测 30 ms 对 0.5 ms）。"""
    if a.is_cuda:
        return torch.linalg.vector_norm(a[..., :, None, :] - b_[..., None, :, :], dim=-1)
    return torch.cdist(a, b_, compute_mode="donot_use_mm_for_euclid_dist")


@torch.no_grad()
def _nearest(X, br, gp, grand, max_cells, max_pairs, tol):
    """X (B, T, m, 3) 内段点 → (dmin (B, T)（无可比分支 = inf），nn (B, T) 最近分支的生成位置（无 = −1）)。"""
    B, T, m, _ = X.shape; dev = X.device; dt = X.dtype
    c = X.mean(2); r = torch.linalg.vector_norm(X - c[:, :, None], dim=-1).amax(2); mid = X[:, :, m // 2]
    dmin = torch.full((B, T), math.inf, dtype=dt, device=dev); nn_ = torch.full((B, T), -1, dtype=torch.long, device=dev)
    nval = (br.sum(1) + 1).tolist(); b0 = 0; cdist = _pdist
    while b0 < B:                                                                    # 按树分块：块内 Bc × T'² ≤ max_cells
        b1 = b0 + 1; Tc = nval[b0]
        while b1 < B and (b1 + 1 - b0) * max(Tc, nval[b1]) ** 2 <= max_cells:
            Tc = max(Tc, nval[b1]); b1 += 1
        sl = slice(b0, b1); Bc = b1 - b0; brc = br[sl, :Tc]; gpc = gp[sl, :Tc]
        allowed = ~_excluded(gpc, Tc, grand) & brc[:, :, None] & brc[:, None, :]
        UB = torch.where(allowed, cdist(mid[sl, :Tc], mid[sl, :Tc]), torch.full((), math.inf, dtype=dt, device=dev)).amin(2)   # 真实点对距离 ⇒ 上界
        LB = cdist(c[sl, :Tc], c[sl, :Tc]) - r[sl, :Tc, None] - r[sl, None, :Tc]                                                    # 包围球 ⇒ 下界
        bb, ii, jj = torch.nonzero(allowed & (LB <= UB[:, :, None] + tol), as_tuple=True); del allowed, LB
        dp = torch.empty(len(bb), dtype=dt, device=dev); Xc = X[sl, :Tc]
        for s in range(0, len(bb), max_pairs):
            e = s + max_pairs; dp[s:e] = cdist(Xc[bb[s:e], ii[s:e]], Xc[bb[s:e], jj[s:e]]).flatten(1).amin(1)
        key = bb * Tc + ii; dm = torch.full((Bc * Tc,), math.inf, dtype=dt, device=dev).scatter_reduce(0, key, dp, "amin")
        hit = dp == dm[key]; jb = torch.full((Bc * Tc,), T, dtype=torch.long, device=dev).scatter_reduce(0, key[hit], jj[hit], "amin")
        dmin[sl, :Tc] = dm.view(Bc, Tc); nn_[sl, :Tc] = torch.where(jb < T, jb, torch.full_like(jb, -1)).view(Bc, Tc)
        b0 = b1
    return dmin, nn_


def crowding(P, sb, gpar, valid, m=8, t_range=SURF_T, grand=False, grad=False, max_cells=16_000_000, max_pairs=200_000, tol=1e-6):
    """每分支的拥挤度 ratio = 内段点到可比分支（非自身 / 父 / 子 / 兄弟 [/ 祖父 / 孙]）内段点的最近距离 ÷ 本分支 s_b。
    P (B, T, 4, 3) 控制点（任一刚体坐标系）；sb (B, T)；gpar、valid (B, T)。→ dict(ratio (B, T)，dmin (B, T) mm，nn (B, T) 最近分支的生成位置)；
    无可比分支的分支 ratio = dmin = inf、nn = −1；超根与补齐处同。grad=True：最近对搜索不求导，再对选中的对重算距离（对 P、sb 可微）。"""
    B, T = gpar.shape; pos = torch.arange(T, device=gpar.device)[None].expand(B, T); br = valid & (pos > 0)
    X = inner_points(P.detach(), m, t_range)
    dmin, nn_ = _nearest(X, br, gpar, grand, max_cells, max_pairs, tol)
    if grad:
        Xg = inner_points(P, m, t_range); ok = nn_ >= 0
        Xj = Xg.gather(1, nn_.clamp(min=0)[:, :, None, None].expand_as(Xg))
        dg = torch.linalg.vector_norm(Xg[:, :, :, None] - Xj[:, :, None], dim=-1).flatten(2).amin(2)
        dmin = torch.where(ok, dg, dmin)
    return dict(ratio=dmin / torch.where(br, sb, torch.ones_like(sb)), dmin=dmin, nn=nn_)


def crowd_feat(ratio, cap=32.0):
    """有界的网络输入：log1p(min(ratio, cap))（inf → log1p(cap)）。"""
    return torch.log1p(torch.clamp(ratio, max=cap))


# ------------------------------------------------------------------------------------------------
# 4. 区间（离散化）逻辑斯蒂混合似然
# ------------------------------------------------------------------------------------------------
def _softplus(x):
    return torch.clamp_min(x, 0) + torch.log1p(torch.exp(-x.abs()))


def _log_expm1(d):
    """log(e^d − 1)，d > 0；两支各在安全输入上求值（torch.where 的另一支不产生 NaN 梯度）。"""
    big = d > 1.0
    hi = torch.where(big, d, torch.full_like(d, 2.0)); lo = torch.where(big, torch.full_like(d, 0.5), d)
    return torch.where(big, hi + torch.log1p(-torch.exp(-hi)), torch.log(torch.expm1(lo)))


def mix_logprob_interval(par, lo, hi, n_mix, em=None, ls_min=LS_MIN, ls_max=LS_MAX):
    """par (…, 3·n_mix)：[权重 logit, 均值, 对数尺度]（TokCodec 标准化空间）；lo、hi (…)：格在标准化空间的下 / 上沿（G4.collate(quant=True) 的 lo / hi，
    或 cell_bounds）→ log P(格) (…)，nat，float64；em 为 False 处为 0。P = Σ_k w_k [σ((hi − μ_k)/s_k) − σ((lo − μ_k)/s_k)]。"""
    par = par.to(torch.float64); lo = lo.to(torch.float64); hi = hi.to(torch.float64)
    lw, mu, ls = par[..., :n_mix], par[..., n_mix:2 * n_mix], par[..., 2 * n_mix:3 * n_mix].clamp(ls_min, ls_max)
    inv = torch.exp(-ls); a = (hi[..., None] - mu) * inv; b = (lo[..., None] - mu) * inv; d = ((hi - lo)[..., None] * inv).clamp_min(1e-300)
    lp = torch.logsumexp(F.log_softmax(lw, -1) + _log_expm1(d) - _softplus(a) - _softplus(-b), -1)
    return lp if em is None else torch.where(em, lp, torch.zeros_like(lp))


def mix_cdf(par, y, n_mix, ls_min=LS_MIN, ls_max=LS_MAX):
    """混合在标准化空间的 CDF（float64）。"""
    par = par.to(torch.float64); lw, mu, ls = par[..., :n_mix], par[..., n_mix:2 * n_mix], par[..., 2 * n_mix:3 * n_mix].clamp(ls_min, ls_max)
    return (torch.softmax(lw, -1) * torch.sigmoid((y.to(torch.float64)[..., None] - mu) * torch.exp(-ls))).sum(-1)


def codec_tensors(codec, device="cpu"):
    """TokCodec → (mean, std, delta) float64 张量。"""
    return tuple(torch.as_tensor(np.asarray(v, np.float64), device=device) for v in (codec.mean, codec.std, codec.delta))


def cell_bounds(x_raw, mean, std, delta, tail="asinh"):
    """= TokCodec.cell（torch，float64）：原值 (…, D) → (格中心, 下沿, 上沿)，均为标准化值；q = round(x / Δ)·Δ（四舍六入五成双，同 np.round）。"""
    x = x_raw.to(torch.float64); q = torch.round(x / delta) * delta; h = 0.5 * delta

    def fwd(v):
        if tail == "asinh":
            v = torch.cat([torch.asinh(v[..., :ZD]), v[..., ZD:]], -1)
        return (v - mean) / std
    return fwd(q), fwd(q - h), fwd(q + h)


# ------------------------------------------------------------------------------------------------
# 5. 核对（一次；内联断言）
# ------------------------------------------------------------------------------------------------
def _index_one(p):
    z = np.load(p); par = z["par"]; dep = z["depth"]
    return dict(uid=p.stem, an=str(z["anatomy"]), n=int(len(par)), depth=int(dep.max()), n_root=int((par < 0).sum()))


def _pick(index):
    """最深 3、最大 3、多根解剖各自根数最多 1，再补气道、主动脉中最大 1，凑 12 个以内（去重）。"""
    want = []
    want += sorted(index, key=lambda r: (r["depth"], r["n"]))[-3:]
    want += sorted(index, key=lambda r: (r["n"], r["depth"]))[-3:]
    for an in ("coronary", "cerebral", "mesenteric", "liver", "pulmonary"):
        want.append(max([r for r in index if r["an"] == an], key=lambda r: (r["n_root"], r["n"])))
    for an in ("airway", "aorta"):
        want.append(max([r for r in index if r["an"] == an], key=lambda r: r["n"]))
    seen, out = set(), []
    for r in want:
        if r["uid"] not in seen:
            seen.add(r["uid"]); out.append(r)
    return out[:12]


def _ref_tree(t, rep):
    """G4 的解码路径（g4_sample.decode_case）：生成顺序 token → 码流编号 → split_tok → build_rr（本例量化位姿）→ 控制点（根系 / 病人系）。"""
    par = t["par"].astype(np.int64); tok_s = G4.gen_to_stream_tok(t["tok"].astype(np.float64), t["order"])
    z, sb, _ = G4.split_tok(tok_s, par); rr = G4.build_rr(par, z, sb, t["anatomy"], rep, True)
    cl = np.asarray(rr["curve"], np.float64).reshape(-1, 4, 3)
    return cl, cl @ rr["root_frame"] + rr["root_pos"], rr


def _naive_struct(nchild, gpar):
    """逐结点递归的参照实现（只用于核对 struct_feats）。"""
    n = len(nchild) - 1; kids = [[] for _ in range(n + 1)]
    for v in range(1, n + 1):
        kids[gpar[v]].append(v)
    L = np.zeros(n + 1, np.int64); S = np.zeros(n + 1, np.int64); H = np.zeros(n + 1, np.int64)
    sys.setrecursionlimit(100_000)

    def up(v):
        for c in kids[v]:
            up(c)
        if v == 0:
            return
        if not kids[v]:
            L[v], S[v], H[v] = 1, 1, 0; return
        L[v] = sum(L[c] for c in kids[v]); m = max(S[c] for c in kids[v]); S[v] = m + (sum(S[c] == m for c in kids[v]) >= 2)
        H[v] = max(H[c] for c in kids[v]) + (len(kids[v]) >= 2)
    up(0)
    bd = np.zeros(n + 1, np.int64); ci = np.zeros(n + 1, np.int64); head = np.arange(n + 1)
    for v in range(1, n + 1):                                                       # 生成顺序：父在前
        p = gpar[v]
        if p > 0:
            bif = len(kids[p]) >= 2; bd[v] = bd[p] + bif; head[v] = v if bif else head[p]; ci[v] = 0 if bif else ci[p] + 1
    clen = np.zeros(n + 1, np.int64)
    for v in range(1, n + 1):
        clen[head[v]] = max(clen[head[v]], ci[v] + 1)
    return dict(leaves=L[head], strahler=S, bif_height=H, bif_depth=bd, chain_idx=ci, chain_len=clen[head])


def _brute_crowd(X, gpar, grand):
    """numpy 暴力参照：X (n + 1, m, 3) 生成顺序内段点（行 0 = 超根）→ 每分支到可比分支点的最近距离（inf = 无）。"""
    n = X.shape[0] - 1; m = X.shape[1]; gp = np.asarray(gpar, np.int64); pts = X[1:].reshape(-1, 3); own = np.repeat(np.arange(1, n + 1), m)
    gg = gp[gp]; out = np.full(n + 1, np.inf)
    for s in range(1, n + 1, 64):
        rows = np.arange(s, min(n + 1, s + 64)); P_ = X[rows].reshape(-1, 3); ro = np.repeat(rows, m)
        D = np.sqrt(((P_[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
        i = ro[:, None]; j = own[None, :]
        ex = (i == j) | (j == gp[i]) | (gp[j] == i) | ((gp[i] == gp[j]) & (gp[i] > 0))
        if grand:
            ex |= ((j == gg[i]) & (gg[i] > 0)) | (gg[j] == i)
        D[ex] = np.inf; dm = D.min(1).reshape(len(rows), m).min(1); out[rows] = dm
    return out


def _timeit(fn, reps=5, sync=None):
    fn()
    if sync:
        sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn()
        if sync:
            sync()
        ts.append(time.perf_counter() - t0)
    return dict(median_ms=round(1e3 * float(np.median(ts)), 2), min_ms=round(1e3 * float(np.min(ts)), 2), reps=reps)


def cmd_check(a):
    from multiprocessing import Pool
    from common import uids
    from graph_rep import decode_graph_meta
    from curve_basis import design, BERN
    from tree_codec import _frame0, N_DENSE
    import g1_model as GM
    torch.set_num_threads(a.threads); OUTD = Path(a.out); OUTD.mkdir(parents=True, exist_ok=True); t_start = time.time()
    res = dict(section="EXPERIMENT_LOG §82.42.69 B1：g5_torch.py 核对（内联断言，一次）", time=time.strftime("%Y-%m-%d %H:%M:%S"), cmd=" ".join(sys.argv),
               commit=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               python=sys.executable, torch=torch.__version__, threads=torch.get_num_threads(), loadavg=os.getloadavg())
    log = lambda *s: print(*s, flush=True)

    # ---- 选树（只读 Train 码库）----
    train = {u for _, u in uids("Train")}; files = sorted((BANK / "Train").glob("*.npz")); assert len(files) == len(train) and all(p.stem in train for p in files)
    with Pool(32) as pool:
        index = pool.map(_index_one, files, chunksize=16)
    cases = _pick(index); res["cases"] = cases
    log(f"[check] Train 码库 {len(index)} 例；选 {len(cases)} 例：" + "；".join(f"{r['an']} {r['uid']} N={r['n']} 深={r['depth']} 根={r['n_root']}" for r in cases))
    trees = [GB.load_tree(BANK / "Train" / f"{r['uid']}.npz") for r in cases]; reps = [G4.load_rep(r["uid"], "os2s2") for r in cases]
    stats = json.loads((BANK / "stats.json").read_text()); delta = json.loads(G4_DELTA.read_text())["delta"]
    codec = G4.TokCodec(stats, "asinh", delta); dec = R12Decoder.from_g4()
    assert np.array_equal(dec.mean.numpy(), codec.mean) and np.array_equal(dec.std.numpy(), codec.std), "G4 config 的 codec 与码库 stats.json 不一致"
    ds_names = sorted({t["ds"] for t in trees}); pt = [G4.prep_tree(t, ds_names) for t in trees]
    cb = G4.collate(pt, codec, quant=True); b = {k: torch.as_tensor(v) for k, v in cb.items()}; B, T = b["gpar"].shape
    em = cb["em"]; x64 = np.zeros((B, T, codec.D))
    for i, t in enumerate(trees):
        x64[i, :t["n"] + 1] = codec.fwd(t["tok"].astype(np.float64)) * em[i, :t["n"] + 1]                # = collate 的 x0，但不过 float32
    clip = dec.clip.numpy(); over = [int(((np.abs(x64[i]) > clip) & em[i]).sum()) for i in range(B)]; res["clip_active_elems"] = over
    log(f"[check] 批 B={B} T={T}；超出 clip 的有效元素数（逐例）{over}")

    # ---- 参照：G4 解码路径 ----
    refs = [_ref_tree(t, rep) for t, rep in zip(trees, reps)]
    Fr = torch.as_tensor(np.stack([r[2]["root_frame"] for r in refs])); o = torch.as_tensor(np.stack([r[2]["root_pos"] for r in refs]))
    res["frame_switch"] = [bool(abs(r[2]["root_frame"][0][2]) > 0.9) for r in refs]

    def to_stream(P, i):
        """生成顺序 (B, T, 4, 3) 的第 i 棵 → 码流编号 (n, 4, 3)（同 G4.gen_to_stream_tok）。"""
        out = np.zeros((trees[i]["n"], 4, 3)); out[trees[i]["order"]] = P[i, 1:trees[i]["n"] + 1].detach().cpu().double().numpy()
        return out
    err = lambda P, which: [float(np.abs(to_stream(P, i) - refs[i][which]).max()) for i in range(B)]
    ext = [float(np.abs(r[1]).max()) for r in refs]; res["max_abs_coord_mm"] = ext
    E = {}
    # (a) 原值 token 直接进 geometry（f32 模拟）：level 应逐位相同，jump 只差求和顺序
    zr = torch.as_tensor(np.stack([np.pad(t["tok"][:, :ZD].astype(np.float64), ((0, T - t["n"] - 1), (0, 0))) for t in trees]))
    lr = torch.as_tensor(np.stack([np.pad(t["tok"][:, ZD].astype(np.float64), (0, T - t["n"] - 1)) for t in trees]))
    for mode in ("level", "jump"):
        g = dec.geometry(zr, lr, b, mode=mode, f32=True, check=True); E[f"raw_{mode}_local"] = err(g["Pl"], 0)
        g = dec.geometry(zr, lr, b, Fr=Fr, o=o, mode=mode, f32=True); E[f"raw_{mode}_patient"] = err(g["P"], 1)
    assert max(E["raw_level_local"]) == 0.0, f"level 模式应与 r12n_common.decode 逐位相同：{E['raw_level_local']}"
    assert max(E["raw_jump_local"]) < 1e-9 and max(E["raw_jump_patient"]) < 1e-9 and max(E["raw_level_patient"]) < 1e-9
    # (b) 完整路径：标准化 token（float64）→ clip → 逆变换 → 解码（f32 模拟）
    xs = torch.as_tensor(x64)
    for mode in ("jump", "level"):
        E[f"std64_{mode}_patient"] = err(dec(xs, b, Fr=Fr, o=o, mode=mode, f32=True)["P"], 1)
    ok = [i for i in range(B) if over[i] == 0]
    assert not ok or max(E["std64_jump_patient"][i] for i in ok) < 1e-9, E["std64_jump_patient"]
    E["std64_jump_patient_noclamp"] = err(dec(xs, b, Fr=Fr, o=o, f32=True, clamp=False)["P"], 1); assert max(E["std64_jump_patient_noclamp"]) < 1e-9
    # (c) 训练用的可微路径（float64，不模拟 float32 舍入）、collate 的 float32 x0 + float32 计算（GPU 训练口径）
    E["std64_jump_patient_nof32"] = err(dec(xs, b, Fr=Fr, o=o)["P"], 1)
    E["x0f32_jump_patient_f32compute"] = err(dec(b["x0"], b, Fr=Fr.float(), o=o.float(), dtype=torch.float32)["P"].double(), 1)
    # (d) 由根弦方向 t 建系（frame0）对本例 Fr；frame0 对 numpy _frame0（含切换边界两侧）
    gt = dec(xs, b, t=Fr[:, 0], o=o, f32=True); E["std64_jump_patient_frame_from_t"] = err(gt["P"], 1)
    E["frame0_vs_case_Fr"] = float((gt["Fr"] - Fr).abs().max()); assert E["frame0_vs_case_Fr"] < 1e-12 and max(E["std64_jump_patient_frame_from_t"]) < 1e-9
    assert [bool(s) for s in gt["sw"]] == res["frame_switch"]
    rng = np.random.default_rng(0); tt = rng.standard_normal((4000, 3)); tt[:2000] /= np.linalg.norm(tt[:2000], axis=1, keepdims=True)
    zz = 0.9 + rng.uniform(-1e-6, 1e-6, 1000); ph = rng.uniform(0, 2 * np.pi, 1000); rr_ = np.sqrt(1 - zz ** 2)
    tt[2000:3000] = np.stack([rr_ * np.cos(ph), rr_ * np.sin(ph), zz * rng.choice([-1, 1], 1000)], 1)       # 切换边界 |t_z| = 0.9 附近
    tt[3000:] = tt[3000:] * rng.uniform(0.1, 10, (1000, 1))                                                # 非单位长
    F0, sw0 = frame0(torch.as_tensor(tt)); Fn = np.stack([_frame0(v) for v in tt])
    E["frame0_vs_numpy_maxdiff"] = float(np.abs(F0.numpy() - Fn).max()); E["frame0_switch_count"] = int(sw0.sum())
    assert E["frame0_vs_numpy_maxdiff"] < 1e-14 and bool((sw0.numpy() == (np.abs(tt[:, 2] / np.linalg.norm(tt, axis=1)) > 0.9)).all())
    # (e) 真实 token 对重建几何（码库 z、sb）：差在 token 存 float32(log s_b)（G4 token 格式本身的性质，非解码器）
    E["tok_vs_reconstruction_geometry_local"] = []
    for i, t in enumerate(trees):
        recon = RN.decode(t["z"], t["par"].astype(np.int64), t["sb"].astype(np.float64), t["anatomy"], "r12ns").reshape(-1, 4, 3)
        E["tok_vs_reconstruction_geometry_local"].append(float(np.abs(refs[i][0] - recon).max()))
    # (f) 与 decode_graph_meta 的锚点（同一 t 网格的稠密曲线）
    Ac = design(np.linspace(0.0, 1.0, N_DENSE), 3, BERN); Pm = dec(xs, b, Fr=Fr, o=o, f32=True)["P"]; E["anchor_vs_decode_graph_meta"] = []
    for i in range(B):
        C, _, own, tg = decode_graph_meta(refs[i][2], alpha=1.0, K=1.0, synth_junc=False)
        Q = np.einsum("tk,nkc->ntc", Ac, to_stream(Pm, i)); kk = np.rint(tg * (N_DENSE - 1)).astype(np.int64)
        assert np.allclose(np.linspace(0.0, 1.0, N_DENSE)[kk], tg, rtol=0, atol=0)
        E["anchor_vs_decode_graph_meta"].append(float(np.abs(Q[own, kk] - C).max()))
    assert max(E["anchor_vs_decode_graph_meta"]) < 1e-9
    # (g) 可微：jvp 对中心差分、反向对 jvp、jump 与 level 的梯度
    sub = [i for i in range(B) if trees[i]["n"] <= 400][:4] or [0]; bs = {k: v[sub] for k, v in b.items()}; Tn = int(bs["valid"].sum(1).max())
    bs = {k: (v[:, :Tn] if v.dim() >= 2 else v) for k, v in bs.items()}; x0 = xs[sub][:, :Tn].clone(); ems = torch.as_tensor(em[sub][:, :Tn])
    v_ = torch.as_tensor(np.random.default_rng(1).standard_normal(x0.shape)) * ems; kw = dict(Fr=Fr[sub], o=o[sub])
    Pv, Jv = dec.jvp(x0, v_, bs, **kw); eps = 1e-6
    fd = (dec(x0 + eps * v_, bs, **kw)["P"] - dec(x0 - eps * v_, bs, **kw)["P"]) / (2 * eps)
    E["jvp_vs_fd_rel"] = float((Jv - fd).abs().max() / Jv.abs().max())
    w = torch.as_tensor(np.random.default_rng(2).standard_normal(Pv.shape)); gx = {}
    for mode in ("jump", "level"):
        xx = x0.clone().requires_grad_(True); (dec(xx, bs, mode=mode, **kw)["P"] * w).sum().backward(); gx[mode] = xx.grad
    E["grad_dot_v_vs_jvp_rel"] = float(abs((gx["jump"] * v_).sum() - (Jv * w).sum()) / abs((Jv * w).sum()))
    E["grad_jump_vs_level_maxdiff"] = float((gx["jump"] - gx["level"]).abs().max())
    assert E["jvp_vs_fd_rel"] < 1e-6 and E["grad_dot_v_vs_jvp_rel"] < 1e-10 and E["grad_jump_vs_level_maxdiff"] < 1e-9
    res["decode"] = E
    log("[check] 解码 最大误差（mm）：" + "；".join(f"{k} {max(v) if isinstance(v, list) else v:.3g}" for k, v in E.items()))

    # ---- 结构特征 ----
    fb = struct_feats(cb["nchild"], cb["gpar"], cb["valid"]); SF = {}
    for i, t in enumerate(trees):                                                    # 成批 = 逐棵；新特征 = 递归参照
        fi = struct_feats(t["nchild"], t["gpar"]); n1 = t["n"] + 1
        assert all(np.array_equal(fb[k_][i, :n1], fi[k_]) for k_ in fi), "成批与逐棵不一致"
        nv = _naive_struct(t["nchild"].astype(np.int64), t["gpar"].astype(np.int64))
        assert all(np.array_equal(fi[k_][1:], nv[k_][1:]) for k_ in nv), f"与递归参照不一致：{t['uid']}"
        assert np.array_equal(fi["depth"], t["depth"]) and np.array_equal(fi["sib"], t["sib"]) and np.array_equal(fi["rootid"], t["rootid"])
        assert np.array_equal(fi["size"][1:], np.asarray(t["addr"][1:, 3], np.int64)) and int(fi["leaves"][1:][t["gpar"][1:] == 0].sum()) == int((t["nchild"][1:] == 0).sum())
    # 链收缩不变性 + 旧特征受切段影响的比例：12 例 + 每解剖随机 20 例（Train）
    rng = np.random.default_rng(3); extra = []
    for an in C1.AN_ORDER:
        us = [r["uid"] for r in index if r["an"] == an]; extra += list(rng.choice(us, min(20, len(us)), replace=False))
    pool_t = trees + [GB.load_tree(BANK / "Train" / f"{u}.npz") for u in extra if u not in {r["uid"] for r in cases}]
    chg = {an: {k_: [0, 0] for k_ in OLD_KEYS + INV_KEYS} for an in C1.AN_ORDER}; unary = {an: [0, 0] for an in C1.AN_ORDER}
    for t in pool_t:
        fo = struct_feats(t["nchild"], t["gpar"]); ncc, gpc, mp = contract_chains(t["nchild"], t["gpar"]); fc = struct_feats(ncc, gpc)
        for k_ in INV_KEYS:
            assert np.array_equal(fo[k_][1:], fc[k_][mp[1:]]), f"{k_} 链收缩后变了：{t['uid']}"
        assert not fc["chain_idx"][1:].any() and (fc["chain_len"][1:] == 1).all()
        for k_ in OLD_KEYS + INV_KEYS:
            d_ = ~np.isclose(fo[k_][1:].astype(np.float64), fc[k_][mp[1:]].astype(np.float64), rtol=0, atol=1e-12)
            chg[t["anatomy"]][k_][0] += int(d_.sum()); chg[t["anatomy"]][k_][1] += len(d_)
        unary[t["anatomy"]][0] += int((t["nchild"][1:] == 1).sum()); unary[t["anatomy"]][1] += t["n"]
    SF["n_trees_invariance"] = len(pool_t)
    SF["frac_changed_by_contraction"] = {an: {k_: round(v[0] / max(v[1], 1), 4) for k_, v in d.items()} for an, d in chg.items()}
    SF["frac_unary_nodes"] = {an: round(v[0] / max(v[1], 1), 4) for an, v in unary.items()}
    res["struct"] = SF
    log("[check] 结构特征：成批 = 逐棵 = 递归参照；链收缩不变（" + str(len(pool_t)) + " 棵）。旧特征被链收缩改变的比例（深度 / 子树大小 / 高度 / 兄弟名次）："
        + "；".join(f"{an} {d['depth']:.2f}/{d['size']:.2f}/{d['height']:.2f}/{d['sib_rank_size']:.2f}" for an, d in SF["frac_changed_by_contraction"].items()))

    # ---- 拥挤度 ----
    CR = {}; Pp = dec(xs, b, Fr=Fr, o=o, f32=True); valid = b["valid"]
    for grand in (False, True):
        cr = crowding(Pp["P"], Pp["sb"], b["gpar"], valid, grand=grand)
        for i in sorted({int(np.argmax([t["n"] for t in trees])), next(i for i, t in enumerate(trees) if t["anatomy"] == "coronary"), next(i for i, t in enumerate(trees) if t["n_root"] > 2)}):
            n1 = trees[i]["n"] + 1; ref = _brute_crowd(inner_points(Pp["P"][i:i + 1, :n1]).numpy()[0], trees[i]["gpar"], grand)
            mine = cr["dmin"][i, :n1].numpy(); fin = np.isfinite(ref)
            assert np.array_equal(fin[1:], np.isfinite(mine[1:])) and np.abs(mine[1:][fin[1:]] - ref[1:][fin[1:]]).max() < 1e-9, f"拥挤度与暴力参照不一致：{trees[i]['uid']}"
            CR.setdefault("brute_force_maxdiff_mm", []).append(float(np.abs(mine[1:][fin[1:]] - ref[1:][fin[1:]]).max()))
        rat = cr["ratio"].numpy(); br_ = cb["valid"] & (np.arange(T)[None] > 0)
        CR["grand" if grand else "pcs"] = {trees[i]["anatomy"] + " " + trees[i]["uid"]: dict(median=round(float(np.median(rat[i][br_[i]])), 3),
                                                                                                  frac_lt1=round(float(np.mean(rat[i][br_[i]] < 1)), 4),
                                                                                                  frac_inf=round(float(np.mean(~np.isfinite(rat[i][br_[i]]))), 4)) for i in range(B)}
    c0 = crowding(Pp["P"], Pp["sb"], b["gpar"], valid); Pg = Pp["P"].clone().requires_grad_(True); cg = crowding(Pg, Pp["sb"], b["gpar"], valid, grad=True)
    fin = torch.isfinite(c0["ratio"]); assert torch.equal(fin, torch.isfinite(cg["ratio"])) and float((cg["dmin"][fin] - c0["dmin"][fin]).abs().max()) < 1e-9
    cg["ratio"][fin].sum().backward(); CR["grad_finite"] = bool(torch.isfinite(Pg.grad).all()); assert CR["grad_finite"]
    res["crowding"] = CR
    log(f"[check] 拥挤度 对暴力参照最大差 {max(CR['brute_force_maxdiff_mm']):.2e} mm；可微重算梯度有限")

    # ---- 区间混合似然 ----
    LK = {}; mean_t, std_t, delta_t = codec_tensors(codec)
    tok_all = torch.as_tensor(np.concatenate([t["tok"][1:].astype(np.float64) for t in trees]))
    heavy = tok_all.clone(); heavy[:, :ZD] *= torch.as_tensor(np.random.default_rng(4).standard_t(1.5, heavy[:, :ZD].shape))            # 加重尾，检验大 |z|
    for nm, xr in (("bank_tokens", tok_all), ("heavy_tail", heavy)):
        c_t, lo_t, hi_t = cell_bounds(xr, mean_t, std_t, delta_t, codec.tail); c_n, lo_n, hi_n = codec.cell(xr.numpy())
        LK[f"cell_bounds_vs_TokCodec_{nm}"] = float(max(np.abs(c_t.numpy() - c_n).max(), np.abs(lo_t.numpy() - lo_n).max(), np.abs(hi_t.numpy() - hi_n).max()))
        assert LK[f"cell_bounds_vs_TokCodec_{nm}"] < 1e-12
    K = 5; g = torch.Generator().manual_seed(5); LK["normalisation"] = {}
    for j in (0, 9, 12, 13):                                                          # asinh z、根专用 z、log s_b（线性）、u（线性）
        for sc_name, ls_rng in (("wide", (-2.5, 0.0)), ("narrow", (-8.5, -6.0))):
            par = torch.cat([torch.randn(K, generator=g), torch.rand(K, generator=g) * 4 - 2, torch.rand(K, generator=g) * (ls_rng[1] - ls_rng[0]) + ls_rng[0]])
            mus = par[K:2 * K]; sc = torch.exp(par[2 * K:]); y_lo = float((mus - 30 * sc).min()); y_hi = float((mus + 30 * sc).max())
            if sc_name == "wide":
                y_lo, y_hi = max(y_lo, -8.0), min(y_hi, 8.0)
            yy = torch.tensor([y_lo, y_hi], dtype=torch.float64) * std_t[j] + mean_t[j]
            xr_lo, xr_hi = (torch.sinh(yy) if j < ZD else yy).tolist(); n_lo = math.floor(xr_lo / delta_t[j].item()); n_hi = math.ceil(xr_hi / delta_t[j].item())
            q = torch.arange(n_lo, n_hi + 1, dtype=torch.float64) * delta_t[j]; X = torch.zeros(len(q), codec.D, dtype=torch.float64); X[:, j] = q
            _, lo_, hi_ = cell_bounds(X, mean_t, std_t, delta_t, codec.tail); lo_, hi_ = lo_[:, j], hi_[:, j]
            lp = mix_logprob_interval(par.expand(len(q), 3 * K), lo_, hi_, K); s_grid = float(torch.exp(lp).sum())
            tails = float(mix_cdf(par, lo_[:1], K)[0] + 1 - mix_cdf(par, hi_[-1:], K)[0])
            LK["normalisation"][f"dim{j}_{sc_name}"] = dict(n_cells=len(q), sum_grid=s_grid, tails=tails, sum_plus_tails_minus_1=s_grid + tails - 1.0)
            assert abs(s_grid + tails - 1.0) < 1e-9, LK["normalisation"][f"dim{j}_{sc_name}"]                 # 网格（截到标准化 ±8）+ 两侧解析尾部 = 1
            assert sc_name == "wide" or s_grid > 1 - 1e-9, LK["normalisation"][f"dim{j}_{sc_name}"]           # 窄混合：网格覆盖 ±30 个尺度，网格本身求和 ≈ 1
    # 与 g1_model.mix_logprob（线性维、整数格、float32、窄格中点近似）同一口径
    j = 13; par = torch.cat([torch.randn(K, generator=g), torch.rand(K, generator=g) * 4 - 2, torch.rand(K, generator=g) * 2.5 - 3.5])
    nn_ = torch.arange(-3000, 3001); X = torch.zeros(len(nn_), codec.D, dtype=torch.float64); X[:, j] = nn_.double() * delta_t[j]
    _, lo_, hi_ = cell_bounds(X, mean_t, std_t, delta_t, codec.tail); mine = mix_logprob_interval(par.expand(len(nn_), 3 * K), lo_[:, j], hi_[:, j], K)
    g1 = GM.mix_logprob(par.float().expand(len(nn_), 3 * K), nn_, torch.full((len(nn_),), float(delta_t[j])), float(mean_t[j]), float(std_t[j]), K).double()
    sel = mine > -30; LK["vs_g1_mix_logprob_max_abs_nat"] = float((mine[sel] - g1[sel]).abs().max()); assert LK["vs_g1_mix_logprob_max_abs_nat"] < 5e-3
    # 梯度有限（窄格、极端参数）
    pp = torch.cat([torch.randn(K, generator=g), torch.randn(K, generator=g) * 50, torch.full((K,), -20.0)]).requires_grad_(True)
    lpx = mix_logprob_interval(pp.expand(64, 3 * K), torch.linspace(-60, 60, 64, dtype=torch.float64), torch.linspace(-60, 60, 64, dtype=torch.float64) + 2.7e-4, K)
    lpx.sum().backward(); LK["grad_finite_extreme"] = bool(torch.isfinite(pp.grad).all() and torch.isfinite(lpx).all()); assert LK["grad_finite_extreme"]
    res["likelihood"] = LK
    log("[check] 区间似然：格界 = TokCodec.cell；网格求和 + 尾部 − 1 最大 " + f"{max(abs(v['sum_plus_tails_minus_1']) for v in LK['normalisation'].values()):.2e}；"
        + f"对 g1_model.mix_logprob 最大差 {LK['vs_g1_mix_logprob_max_abs_nat']:.2e} nat")

    # ---- 计时（CPU；有 GPU 时另计 GPU，并断言 GPU 与 CPU 的 float64 结果一致）----
    TM = {}; x32 = b["x0"]; parl0 = torch.randn(B, T, codec.D, 3 * K, generator=torch.Generator().manual_seed(6))

    def bench(dev, sync):
        bd = {k: v.to(dev) for k, v in b.items()}; dd = dec.to(dev); xs_ = xs.to(dev); x32_ = x32.to(dev); Fr_, o_ = Fr.to(dev), o.to(dev); out = {}
        out["decode_fwd_f64_jump"] = _timeit(lambda: dd(xs_, bd, Fr=Fr_, o=o_), sync=sync)
        out["decode_fwd_f32_jump"] = _timeit(lambda: dd(x32_, bd, Fr=Fr_.float(), o=o_.float(), dtype=torch.float32), sync=sync)
        out["decode_fwd_f64_level"] = _timeit(lambda: dd(xs_, bd, Fr=Fr_, o=o_, mode="level"), sync=sync)

        def fb_():
            xx = x32_.clone().requires_grad_(True); dd(xx, bd, Fr=Fr_.float(), o=o_.float(), dtype=torch.float32)["P"].square().sum().backward()
        out["decode_fwd_bwd_f32_jump"] = _timeit(fb_, sync=sync)
        g32 = dd(x32_, bd, Fr=Fr_.float(), o=o_.float(), dtype=torch.float32)
        out["crowding_f32_pcs"] = _timeit(lambda: crowding(g32["P"], g32["sb"], bd["gpar"], bd["valid"]), sync=sync)
        g64 = dd(xs_, bd, Fr=Fr_, o=o_)
        out["crowding_f64_pcs"] = _timeit(lambda: crowding(g64["P"], g64["sb"], bd["gpar"], bd["valid"]), sync=sync)
        parl = parl0.to(dev); lo_d, hi_d, em_d = bd["lo"], bd["hi"], bd["em"]

        def lk_():
            pr = parl.clone().requires_grad_(True); mix_logprob_interval(pr, lo_d, hi_d, K, em_d).sum().backward()
        out["interval_mix_fwd_bwd_K5"] = _timeit(lk_, sync=sync)
        vals = dict(P=g64["P"].cpu(), dmin=crowding(g64["P"], g64["sb"], bd["gpar"], bd["valid"])["dmin"].cpu(), lp=mix_logprob_interval(parl, lo_d, hi_d, K, em_d).cpu())
        return out, vals
    TM["cpu"], vc = bench(torch.device("cpu"), None)
    TM["cpu"]["struct_feats_batch_numpy"] = _timeit(lambda: struct_feats(cb["nchild"], cb["gpar"], cb["valid"]))
    TM["batch"] = dict(B=B, T=T, tokens=B * T, branches=int(sum(t["n"] for t in trees)), threads=torch.get_num_threads())
    if torch.cuda.is_available():
        TM["gpu_name"] = torch.cuda.get_device_name(0); TM["gpu"], vg = bench(torch.device("cuda:0"), torch.cuda.synchronize); dec.to("cpu")
        fin = torch.isfinite(vc["dmin"])
        GV = dict(decode_f64_maxdiff_mm=float((vg["P"] - vc["P"]).abs().max()), crowding_f64_same_finite=bool(torch.equal(fin, torch.isfinite(vg["dmin"]))),
                  crowding_f64_maxdiff_mm=float((vg["dmin"][fin] - vc["dmin"][fin]).abs().max()), interval_mix_maxdiff_nat=float((vg["lp"] - vc["lp"]).abs().max()))
        assert GV["decode_f64_maxdiff_mm"] < 1e-9 and GV["crowding_f64_same_finite"] and GV["crowding_f64_maxdiff_mm"] < 1e-9 and GV["interval_mix_maxdiff_nat"] < 1e-9, GV
        res["gpu_vs_cpu_f64"] = GV; log("[check] GPU 对 CPU（float64）：" + "；".join(f"{k} {v}" for k, v in GV.items()))
    res["timing"] = TM
    log("[check] 计时（ms，中位）CPU：" + "；".join(f"{k} {v['median_ms']}" for k, v in TM["cpu"].items())
        + ("" if "gpu" not in TM else "\n[check] GPU（" + TM["gpu_name"] + "）：" + "；".join(f"{k} {v['median_ms']}" for k, v in TM["gpu"].items())))
    res["sec"] = round(time.time() - t_start, 1); res["all_asserts_passed"] = True
    (OUTD / "check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"[check] 全部断言通过；{res['sec']} s → {OUTD / 'check.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("check", help="核对解码 / 结构特征 / 拥挤度 / 区间似然（内联断言，一次；只读 Train）")
    c.add_argument("--gpu", default="cpu", help="cpu（缺省）或卡号（只用于 GPU 计时）"); c.add_argument("--threads", type=int, default=16); c.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.cmd == "check":
        cmd_check(a)


if __name__ == "__main__":
    main()
