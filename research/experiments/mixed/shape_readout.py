#!/usr/bin/env python3
"""形状码读出（EXPERIMENT_LOG §82.7）：在表征解码出的锚点上、带逐段形状码的隐式读出，auto-decoder 方式训练。

潜码 z_i = Gen(锚点特征_i) + 形状残差_i：
  分支上的锚点   形状残差 = sum_k B_k(t_i) Z[owner_i, k]   （每个分支一条三次潜码曲线，4 个控制点 × D 维）
  缝合（分叉）锚点 各自一个自由的 D 维残差
训练：Gen、解码器全局共享；每棵 Train 树的形状码作为该树自己的参数一起优化（DeepSDF 式 auto-decoder），加 L2 先验。
损失 = 薄壳 |Phi - y_mesh| / 体素 + 离表面符号铰链 + 中心线在管内铰链（Phi(c_i) <= -r_i/2）+ lam_code · mean(code^2)。
数据全部常驻 GPU（读出 v1 的瓶颈是逐步取数拷贝，§81.9.1）。
选检查点的代理：每 eval_every 步在 21 棵 Val 树（每个数据集 1 棵）上冻结网络、现拟合形状码 300 步，报薄壳 |误差|；
最终选择走编码 + 体素评估（encode_shape.py，§82.7 预登记）。
"""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/mixed"))
from common import BANK, uids, anchor_features_canon, dataset_weights       # noqa: E402
from generalize_b1 import Gen                                                 # noqa: E402
from learned_local import Decoder                                             # noqa: E402
from train_b1 import blend                                                    # noqa: E402

def blend_sel(z, dec, idx, wgt, off, rad):
    """与 train_b1.blend 同一数学，只把 z[idx]（二维下标）换成一维 index_select（§82.22.2 提速）。

    二维高级索引的反向走按排序累加的核函数：补丁空位 clamp 到锚点 0，形成大量重复下标，单个 warp 串行处理，
    实测每次反向约 22 ms，占拟合 GPU 时间的 81%。index_select 的反向是 index_add_，同样数据约快 7 倍。
    代价：index_add_ 用原子加，浮点求和顺序不固定（与逐次运行之间的微小差异同量级）。只用于编码端；训练仍用 blend。"""
    m = idx >= 0
    zi = torch.index_select(z, 0, idx.clamp(min=0).reshape(-1)).reshape(*idx.shape, z.shape[1])
    phi = dec(zi, off) * rad
    w = wgt * m
    return (w * phi).sum(-1) / w.sum(-1).clamp(min=1e-12)


def film_shape(dec):
    """解码器隐藏层的 (层数, 宽度)：FiLM 系数的形状（§82.25）。"""
    lin = [m for m in dec.net if isinstance(m, torch.nn.Linear)]
    return len(lin) - 1, lin[0].out_features


def dec_film(dec, x, g, b):
    """解码器前向，隐藏层线性输出 h 改为 h·(1+g_l)+b_l（输出层不调制）。g、b 形如 (..., 层数, 宽度)，
    前导维可广播到 x 去掉最后一维后的形状。g = b = 0 时与 dec.net(x) 相同。"""
    h = x; li = 0; nh = g.shape[-2]
    for m in dec.net:
        h = m(h)
        if isinstance(m, torch.nn.Linear):
            if li < nh:
                h = h * (1.0 + g[..., li, :]) + b[..., li, :]
            li += 1
    return h.squeeze(-1)


def blend_film(z, dec, idx, wgt, off, rad, g, b):
    """blend_sel 加逐点 FiLM：g、b 为 (点数, 层数, 宽度) 或可广播的形状（§82.25）。"""
    m = idx >= 0
    zi = torch.index_select(z, 0, idx.clamp(min=0).reshape(-1)).reshape(*idx.shape, z.shape[1])
    phi = dec_film(dec, torch.cat([zi, off], dim=-1), g[:, None], b[:, None]) * rad
    w = wgt * m
    return (w * phi).sum(-1) / w.sum(-1).clamp(min=1e-12)


def dec_film_blocks(dec, x, g, b, bounds):
    """dec_film 的按树切块版（§82.26.1 提速）：x 的第 0 维按 bounds=[(起, 止), …] 分属各树，第 i 块用 g[i]、b[i]
    调制（g、b 形如 (树数, 层数, 宽度)）。数学与 dec_film(x, g[tid], b[tid]) 相同；反向是块内求和，
    不经 g[tid] 那种几十万个重复下标的累加（那一步实测占拟合 GPU 时间的 76%）。"""
    h = x; li = 0; nh = g.shape[-2]
    for m in dec.net:
        h = m(h)
        if isinstance(m, torch.nn.Linear):
            if li < nh:
                h = torch.cat([h[s0:s1] * (1.0 + g[i, li]) + b[i, li] for i, (s0, s1) in enumerate(bounds)])
            li += 1
    return h.squeeze(-1)


def blend_film_blocks(z, dec, idx, wgt, off, rad, g, b, bounds):
    """blend_film 的按树切块版：g、b 为 (树数, 层数, 宽度)，bounds 为各树的点区间。"""
    m = idx >= 0
    zi = torch.index_select(z, 0, idx.clamp(min=0).reshape(-1)).reshape(*idx.shape, z.shape[1])
    phi = dec_film_blocks(dec, torch.cat([zi, off], dim=-1), g, b, bounds) * rad
    w = wgt * m
    return (w * phi).sum(-1) / w.sum(-1).clamp(min=1e-12)


def bern(t, deg=3):
    """deg 阶 Bernstein 基 (n, deg+1)；缝合锚点的 t 为 NaN，按 0 处理（它们不用曲线，用各自的自由残差）。"""
    from math import comb
    t = np.nan_to_num(t, nan=0.0)[:, None]; k = np.arange(deg + 1)[None, :]
    return (np.array([comb(deg, j) for j in range(deg + 1)])[None, :] * t ** k * (1 - t) ** (deg - k)).astype(np.float32)


bern3 = bern                                               # 旧名，缺省 3 阶


def _load(args):
    uid, tag, keep_b, keep_f = args[:4]; deg_c = args[4] if len(args) > 4 else 3
    s = np.load(BANK / f"{uid}.{tag}.npz")
    C, R = s["C"].astype(np.float64), s["R"].astype(np.float64)
    own = s["owner"].astype(np.int64); jn = own < 0
    jid = np.full(len(own), -1, np.int64); jid[jn] = np.arange(int(jn.sum()))
    nb, nf = min(keep_b, len(s["b_y"])), min(keep_f, len(s["f_y"]))
    return dict(uid=uid, ds=uid.split("__")[0], vox=float(s["vox"]), F=anchor_features_canon(C, R),
                owner=own, jid=jid, B=bern(s["t"], deg_c), n_branch=int(s["n_branch"]), n_junc=int(jn.sum()),
                r=(R / float(s["K"])).astype(np.float32),
                b=[s["b_idx"][:nb], s["b_wgt"][:nb], s["b_off"][:nb], s["b_rad"][:nb], s["b_y"][:nb]],
                f=[s["f_idx"][:nf], s["f_wgt"][:nf], s["f_off"][:nf], s["f_rad"][:nf], s["f_y"][:nf]],
                c=[s["c_idx"], s["c_wgt"], s["c_off"], s["c_rad"]])


class Tree:
    """一棵树常驻 GPU 的全部张量 + 求潜码。"""

    def __init__(self, t, dev, D):
        T = lambda v, dt=torch.float32: torch.as_tensor(v, dtype=dt, device=dev)
        self.uid, self.ds, self.vox = t["uid"], t["ds"], t["vox"]
        self.F = T(t["F"]); self.B = T(t["B"]); self.r = T(t["r"])
        own = t["owner"]; self.on_br = T(own >= 0, torch.bool); self.own = T(np.maximum(own, 0), torch.int64)
        self.jid = T(np.maximum(t["jid"], 0), torch.int64); self.n_branch, self.n_junc = t["n_branch"], t["n_junc"]
        self.b = [T(t["b"][0], torch.int32), T(t["b"][1]), T(t["b"][2]), T(t["b"][3]), T(t["b"][4])]
        self.f = [T(t["f"][0], torch.int32), T(t["f"][1]), T(t["f"][2]), T(t["f"][3]), T(t["f"][4])]
        self.c = [T(t["c"][0], torch.int32), T(t["c"][1]), T(t["c"][2]), T(t["c"][3])]
        self.sign_sets = []                                # 编码端的「只带内外号」监督集（§82.16），训练不用

    def add_sign_set(self, idx, wgt, off, rad, sgn, batch, dev):
        """编码端追加一组只带内外号的点（体素中心；sgn = +1 在外 / −1 在内），每步从中抽 batch 个做符号铰链。"""
        T = lambda v, dt=torch.float32: torch.as_tensor(v, dtype=dt, device=dev)
        if len(sgn):
            self.sign_sets.append(([T(idx, torch.int32), T(wgt), T(off), T(rad), T(sgn)], batch))

    def new_codes(self, D, dev):
        return (torch.zeros(self.n_branch, self.B.shape[1], D, device=dev), torch.zeros(max(self.n_junc, 1), D, device=dev))

    def latent(self, gen, Zs, Zj):
        res_br = torch.einsum("nk,nkd->nd", self.B, Zs[self.own])
        res = torch.where(self.on_br[:, None], res_br, Zj[self.jid])
        return gen(None, self.F) + res

    def loss(self, z, dec, pts, far_pts, center_w, g, sign_w=0.0, sign_m=0.25, dense_w=0.0):
        dev = z.device
        b = torch.randint(0, len(self.b[4]), (pts,), device=dev, generator=g)
        pb = blend(z, dec, self.b[0][b].long(), self.b[1][b], self.b[2][b], self.b[3][b]); yb = self.b[4][b]
        L = (pb - yb).abs().mean() / self.vox
        if sign_w > 0:                                     # 表层体素中心的内外判定（§82.8），真值恒满足
            L = L + sign_w * torch.relu(torch.minimum(yb.abs(), torch.full_like(yb, sign_m * self.vox)) - torch.sign(yb) * pb).mean() / self.vox
        if len(self.f[4]):
            c = torch.randint(0, len(self.f[4]), (far_pts,), device=dev, generator=g)
            pr = blend(z, dec, self.f[0][c].long(), self.f[1][c], self.f[2][c], self.f[3][c])
            L = L + torch.relu(2.0 * self.vox - torch.sign(self.f[4][c]) * pr).mean() / self.vox
        if center_w > 0:
            phic = blend(z, dec, self.c[0].long(), self.c[1], self.c[2], self.c[3])
            L = L + center_w * torch.relu(phic + 0.5 * self.r).mean() / self.vox
        if dense_w > 0:                                    # 体素中心到 marching-cubes 面至少 0.289 体素，边距 sign_m ≤ 0.25 真值恒满足
            for (s, n) in self.sign_sets:
                c = torch.randint(0, len(s[4]), (n,), device=dev, generator=g)
                ps = blend(z, dec, s[0][c].long(), s[1][c], s[2][c], s[3][c])
                L = L + dense_w * torch.relu(sign_m * self.vox - s[4][c] * ps).mean() / self.vox
        return L

    def build_pool(self):
        """把薄壳、离表面、中心、各内外号集拼成一个池（§82.16 提速）：loss_fused 每步一次 gather + 一次 blend。"""
        sets = [self.b[:4], self.f[:4], self.c[:4]] + [s[:4] for s, _ in self.sign_sets]
        self._po = np.cumsum([0] + [len(x[0]) for x in sets]).tolist()
        self._pool = [torch.cat([x[j] for x in sets]) for j in range(4)]

    def sample(self, pts, far_pts, center_w, g, dense_w=0.0):
        """loss_fused 的抽样部分：池内下标（随机数调用顺序与 loss 相同）+ 各段的局部下标。"""
        dev = self._pool[0].device; o = self._po; nf = len(self.f[4]); jf = None
        ib = torch.randint(0, len(self.b[4]), (pts,), device=dev, generator=g); sel = [ib]
        if nf:
            jf = torch.randint(0, nf, (far_pts,), device=dev, generator=g); sel.append(jf + o[1])
        if center_w > 0:
            sel.append(torch.arange(o[2], o[3], device=dev))
        js = []
        if dense_w > 0:
            for k, (s, n) in enumerate(self.sign_sets):
                js.append(torch.randint(0, len(s[4]), (n,), device=dev, generator=g)); sel.append(js[-1] + o[3 + k])
        return torch.cat(sel), (ib, jf, js)

    def loss_fused(self, z, dec, pts, far_pts, center_w, g, sign_w=0.0, sign_m=0.25, dense_w=0.0):
        """与 loss 同一数学、同一随机数调用顺序（抽到的点逐一相同），只把各项的 blend 并成一次；须先 build_pool()。"""
        sel, meta = self.sample(pts, far_pts, center_w, g, dense_w); P = self._pool
        phi = blend_sel(z, dec, P[0][sel].long(), P[1][sel], P[2][sel], P[3][sel])
        return self.loss_from(phi, meta, pts, far_pts, center_w, sign_w, sign_m, dense_w)

    def loss_from(self, phi, meta, pts, far_pts, center_w, sign_w=0.0, sign_m=0.25, dense_w=0.0):
        """已按 sample() 的顺序算好的 phi → 损失（与 loss 同式）。"""
        ib, jf, js = meta; o = self._po; nf = len(self.f[4])
        pb = phi[:pts]; yb = self.b[4][ib]; i = pts
        L = (pb - yb).abs().mean() / self.vox
        if sign_w > 0:
            L = L + sign_w * torch.relu(torch.minimum(yb.abs(), torch.full_like(yb, sign_m * self.vox)) - torch.sign(yb) * pb).mean() / self.vox
        if nf:
            pr = phi[i:i + far_pts]; i += far_pts
            L = L + torch.relu(2.0 * self.vox - torch.sign(self.f[4][jf]) * pr).mean() / self.vox
        if center_w > 0:
            phic = phi[i:i + o[3] - o[2]]; i += o[3] - o[2]
            L = L + center_w * torch.relu(phic + 0.5 * self.r).mean() / self.vox
        if dense_w > 0:
            for (s, n), j in zip(self.sign_sets, js):
                ps = phi[i:i + n]; i += n
                L = L + dense_w * torch.relu(sign_m * self.vox - s[4][j] * ps).mean() / self.vox
        return L

    @torch.no_grad()
    def band_err(self, z, dec):
        e = []
        for i in range(0, len(self.b[4]), 65536):
            s = slice(i, i + 65536)
            e.append((blend(z, dec, self.b[0][s].long(), self.b[1][s], self.b[2][s], self.b[3][s]) - self.b[4][s]).abs())
        return float(torch.cat(e).mean()) / self.vox


def sga_round(y, tau, g):
    """随机 Gumbel 退火取整（SGA；Yang, Bamler & Mandt, NeurIPS 2020）：在 floor / ceil 之间做松弛单热采样，
    logits = −atanh(到该端的距离)/τ，τ → 0 时趋于就近取整；梯度经松弛权重回传。"""
    yf = torch.floor(y); r = y - yf; eps = 1e-5
    lg = torch.stack([-torch.atanh(r.clamp(-1 + eps, 1 - eps)), -torch.atanh((1 - r).clamp(-1 + eps, 1 - eps))], -1) / tau
    u = torch.rand(lg.shape, device=y.device, generator=g).clamp(1e-10, 1 - 1e-10)
    return yf + torch.softmax((lg - torch.log(-torch.log(u))) / tau, -1)[..., 1]


def fit_codes_multi(trees, gen, dec, steps, lr, pts, far_pts, center_w, lam, dev, seed=0, sign_w=0.0, sign_m=0.25,
                    sched="const", dense_w=0.0, init=None, qref=None, film=None, rate=None, amp=None):
    """多棵树一起拟合（§82.16 提速）。各树的码、损失、抽样（各自的随机数发生器、同一 seed）都独立，
    只把全部树的 blend 并成一次前向；Adam 逐元素更新，所以与逐棵 fit_codes(fused=True) 同一数学。
    返回每棵树的 (Zs, Zj)。init：每棵树的 (Zs, Zj) 列表。qref 同 fit_codes。
    film=dict(lr_scale, lam, q)（§82.25）：每棵树另带 FiLM 系数 (g, b)，与码一起拟合（学习率 lr·lr_scale，
    L2 先验 lam，qref 阶段按步长 q 同样量化）；此时返回与 init 都是 (Zs, Zj, g, b)。
    rate=dict(lam, s=[(阶+1, D) 尺度], j=[(D,) 尺度], f=[(2, 层数) 尺度 或 None], nj=[分叉数])（§82.29）：只在 qref 阶段生效，
    每棵树加 lam · 码率 / 8000（码率为熵模型下松弛符号的 −log2 P，比特；lam 以「每 kB」计）。"""
    D = gen.net[-1].out_features; nt = len(trees)
    bo = np.cumsum([0] + [t.n_branch for t in trees]).tolist(); jo = np.cumsum([0] + [max(t.n_junc, 1) for t in trees]).tolist()
    ao = np.cumsum([0] + [len(t.F) for t in trees]).tolist()
    if init is None:
        Zs = torch.zeros(bo[-1], trees[0].B.shape[1], D, device=dev); Zj = torch.zeros(jo[-1], D, device=dev)
    else:
        Zs = torch.cat([x[0].detach() for x in init]).clone(); Zj = torch.cat([x[1].detach() for x in init]).clone()
    Zs.requires_grad_(True); Zj.requires_grad_(True)
    if film is not None:
        nl, hw = film_shape(dec)
        if init is not None and len(init[0]) == 4:
            Gf = torch.stack([x[2].detach() for x in init]).clone(); Bf = torch.stack([x[3].detach() for x in init]).clone()
        else:
            Gf = torch.zeros(nt, nl, hw, device=dev); Bf = torch.zeros(nt, nl, hw, device=dev)
        Gf.requires_grad_(True); Bf.requires_grad_(True)
    with torch.no_grad():                                  # Gen 与锚点特征都冻结：基础潜码是常量
        z0 = torch.cat([gen(None, t.F) for t in trees])
    Ball = torch.cat([t.B for t in trees]); onb = torch.cat([t.on_br for t in trees])
    own = torch.cat([t.own + bo[i] for i, t in enumerate(trees)]); jid = torch.cat([t.jid + jo[i] for i, t in enumerate(trees)])
    for t in trees:
        t.build_pool()
    po = np.cumsum([0] + [len(t._pool[0]) for t in trees]).tolist()
    pool = [torch.cat([torch.where(t._pool[0] >= 0, t._pool[0] + ao[i], t._pool[0]) for i, t in enumerate(trees)])] + \
           [torch.cat([t._pool[j] for t in trees]) for j in (1, 2, 3)]
    groups = [{"params": [Zs, Zj], "lr": lr}] + ([{"params": [Gf, Bf], "lr": lr * film["lr_scale"]}] if film is not None else [])
    opt = torch.optim.Adam(groups)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if sched == "cos" else None
    gs = [torch.Generator(device=dev).manual_seed(seed) for _ in trees]
    for it in range(steps):
        if film is not None:                               # FiLM 系数的量化前向（与码同一方式，步长 film["q"]）
            if qref is None:
                Gq, Bq = Gf, Bf
            elif qref["mode"] == "ste":
                qf = film["q"]; Gq = Gf + (torch.round(Gf / qf) * qf - Gf).detach(); Bq = Bf + (torch.round(Bf / qf) * qf - Bf).detach()
            else:
                qf = film["q"]; tau_f = qref["tau0"] * (qref["tau1"] / qref["tau0"]) ** (it / max(steps - 1, 1))
                Gq = torch.stack([qf * sga_round(Gf[i] / qf, tau_f, gs[i]) for i in range(nt)])
                Bq = torch.stack([qf * sga_round(Bf[i] / qf, tau_f, gs[i]) for i in range(nt)])
        if qref is None:
            Zs_, Zj_ = Zs, Zj
        elif qref["mode"] == "ste":
            q_ = qref["q"]; Zs_ = Zs + (torch.round(Zs / q_) * q_ - Zs).detach(); Zj_ = Zj + (torch.round(Zj / q_) * q_ - Zj).detach()
        else:                                              # SGA：各树用自己的发生器，与逐棵拟合相同
            q_ = qref["q"]; tau = qref["tau0"] * (qref["tau1"] / qref["tau0"]) ** (it / max(steps - 1, 1))
            Zs_ = torch.cat([q_ * sga_round(Zs[bo[i]:bo[i + 1]] / q_, tau, gs[i]) for i in range(nt)])
            Zj_ = torch.cat([q_ * sga_round(Zj[jo[i]:jo[i + 1]] / q_, tau, gs[i]) for i in range(nt)])
        z = z0 + torch.where(onb[:, None], torch.einsum("nk,nkd->nd", Ball, Zs_[own]), Zj_[jid])
        sel, metas = [], []
        for i, t in enumerate(trees):
            s_, m_ = t.sample(pts, far_pts, center_w, gs[i], dense_w); sel.append(s_ + po[i]); metas.append((len(s_), m_))
        sel = torch.cat(sel)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(amp == "bf16")):   # §82.38：解码器前向可选 bf16，损失仍用 fp32
            if film is None:
                phi = blend_sel(z, dec, pool[0][sel].long(), pool[1][sel], pool[2][sel], pool[3][sel])
            else:                                              # 各树的点在 sel 里连续排列：按树切块调制（§82.26.1）
                cs = np.cumsum([0] + [n_ for n_, _ in metas]).tolist(); bounds = list(zip(cs[:-1], cs[1:]))
                phi = blend_film_blocks(z, dec, pool[0][sel].long(), pool[1][sel], pool[2][sel], pool[3][sel], Gq, Bq, bounds)
        phi = phi.float()
        L, k = 0.0, 0
        for i, (t, (n_, m_)) in enumerate(zip(trees, metas)):
            L = L + t.loss_from(phi[k:k + n_], m_, pts, far_pts, center_w, sign_w, sign_m, dense_w) + \
                lam * (Zs[bo[i]:bo[i + 1]].pow(2).mean() + Zj[jo[i]:jo[i + 1]].pow(2).mean())
            if film is not None:
                L = L + film["lam"] * (Gf[i].pow(2).mean() + Bf[i].pow(2).mean())
            if rate is not None and qref is not None:      # 码率项（§82.29）：松弛符号在熵模型下的比特数
                from entropy_model import bits_torch
                q_ = qref["q"]
                if rate.get("ctxrate") is not None:                # §82.37：分支码用形状码上下文熵模型的可导码率
                    rb = rate["ctxrate"].bits(rate["ctx"][i], Zs_[bo[i]:bo[i + 1]] / q_)
                else:
                    rb = bits_torch(Zs_[bo[i]:bo[i + 1]] / q_, rate["s"][i].expand_as(Zs_[bo[i]:bo[i + 1]]))
                if rate["nj"][i]:
                    yj = Zj_[jo[i]:jo[i] + rate["nj"][i]] / q_; rb = rb + bits_torch(yj, rate["j"][i].expand_as(yj))
                if film is not None and rate["f"][i] is not None:
                    yf = torch.stack([Gq[i], Bq[i]]) / film["q"]; rb = rb + bits_torch(yf, rate["f"][i][:, :, None].expand_as(yf))
                L = L + rate["lam"] * rb / 8000.0
            k += n_
        opt.zero_grad(set_to_none=True); L.backward(); opt.step()
        if sch is not None:
            sch.step()
    if film is not None:
        return [(Zs[bo[i]:bo[i + 1]].detach(), Zj[jo[i]:jo[i + 1]].detach(), Gf[i].detach(), Bf[i].detach()) for i in range(nt)]
    return [(Zs[bo[i]:bo[i + 1]].detach(), Zj[jo[i]:jo[i + 1]].detach()) for i in range(nt)]


def fit_codes(tree, gen, dec, steps, lr, pts, far_pts, center_w, lam, dev, seed=0, sign_w=0.0, sign_m=0.25,
              qat_q=0.0, qat_steps=0, sched="const", dense_w=0.0, init=None, qref=None, fused=False):
    """冻结网络，只拟合该树的形状码（编码 / 验证代理共用）。

    qat_q > 0 时最后 qat_steps 步边量化边拟合（§82.14）：前向用 round(Z/q)·q，反向直通（STE），
    让码停在「量化后仍好用」的位置；缺省 0 与原行为相同。
    §82.16：sched="cos" 学习率余弦退火到 0；dense_w > 0 时加上 tree.sign_sets 的符号铰链；init=(Zs, Zj) 从已有码接着拟合。
    §82.17：qref=dict(mode="ste"|"sga", q, tau0, tau1)——前向用量化后的码拟合（STE 直通，或 SGA 按步把 τ 从 tau0 指数退到 tau1）。
    """
    if init is None:
        Zs, Zj = tree.new_codes(gen.net[-1].out_features, dev)
    else:
        Zs, Zj = init[0].detach().clone(), init[1].detach().clone()
    Zs.requires_grad_(True); Zj.requires_grad_(True)
    opt = torch.optim.Adam([Zs, Zj], lr=lr); g = torch.Generator(device=dev).manual_seed(seed)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if sched == "cos" else None
    ste = lambda Z: Z + (torch.round(Z / qat_q) * qat_q - Z).detach()
    if fused:
        tree.build_pool()
    lossf = tree.loss_fused if fused else tree.loss
    for it in range(steps):
        if qref is not None:
            q_ = qref["q"]
            if qref["mode"] == "ste":
                z = tree.latent(gen, Zs + (torch.round(Zs / q_) * q_ - Zs).detach(), Zj + (torch.round(Zj / q_) * q_ - Zj).detach())
            else:
                tau = qref["tau0"] * (qref["tau1"] / qref["tau0"]) ** (it / max(steps - 1, 1))
                z = tree.latent(gen, q_ * sga_round(Zs / q_, tau, g), q_ * sga_round(Zj / q_, tau, g))
        elif qat_q > 0 and it >= steps - qat_steps:
            z = tree.latent(gen, ste(Zs), ste(Zj))
        else:
            z = tree.latent(gen, Zs, Zj)
        L = lossf(z, dec, pts, far_pts, center_w, g, sign_w, sign_m, dense_w) + lam * (Zs.pow(2).mean() + Zj.pow(2).mean())
        opt.zero_grad(set_to_none=True); L.backward(); opt.step()
        if sch is not None:
            sch.step()
    return Zs.detach(), Zj.detach()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--K", type=float, required=True)
    ap.add_argument("--steps", type=int, default=150000); ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--latent-dim", type=int, default=8); ap.add_argument("--dec-hidden", type=int, default=128)
    ap.add_argument("--dec-layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--lr-code", type=float, default=1e-2)
    ap.add_argument("--lam-code", type=float, default=1e-3); ap.add_argument("--center-w", type=float, default=1.0)
    ap.add_argument("--trees-per-step", type=int, default=4); ap.add_argument("--pts", type=int, default=8192)
    ap.add_argument("--far-pts", type=int, default=2048); ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--keep-band", type=int, default=30000); ap.add_argument("--keep-far", type=int, default=12000)
    ap.add_argument("--sign-w", type=float, default=0.0); ap.add_argument("--sign-m", type=float, default=0.25)
    ap.add_argument("--deg-code", type=int, default=3)
    ap.add_argument("--init", type=Path, default=None, help="从检查点载入 Gen / 解码器接着训（形状码从 0 重新学）")
    ap.add_argument("--code-noise", type=float, default=0.0,
                    help="训练时给形状码加 U(-q/2, q/2) 噪声（q = 该值），让读出对码量化稳健（§82.15）")
    ap.add_argument("--datasets", default=""); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--device", default="cuda:6")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device(a.device); a.out.mkdir(parents=True, exist_ok=True); tag = f"rb2_K{a.K:g}"
    dss = set(a.datasets.split(",")) if a.datasets else None
    tr_ids = uids("Train", dss); va_all = uids("Val", dss)
    if a.limit:
        tr_ids = [x for ds in sorted({d for d, _ in tr_ids}) for x in [y for y in tr_ids if y[0] == ds][:a.limit]]
    va_ids = [x for ds in sorted({d for d, _ in va_all}) for x in [y for y in va_all if y[0] == ds][:1]]
    t0 = time.monotonic()
    with Pool(32) as p:
        tr_raw = p.map(_load, [(u, tag, a.keep_band, a.keep_far, a.deg_code) for _, u in tr_ids], chunksize=4)
        va_raw = p.map(_load, [(u, tag, a.keep_band, a.keep_far, a.deg_code) for _, u in va_ids])
    D = a.latent_dim
    train = [Tree(t, dev, D) for t in tr_raw]; val = [Tree(t, dev, D) for t in va_raw]; del tr_raw, va_raw
    by = {}
    for i, t in enumerate(train):
        by.setdefault(t.ds, []).append(i)
    ks, pw = dataset_weights({k: len(v) for k, v in by.items()}, a.temp)
    print(f"载入 Train {len(train)} / Val 代理 {len(val)} 棵，{time.monotonic()-t0:.0f}s；"
          f"GPU 显存 {torch.cuda.memory_allocated(dev)/2**30:.1f} GB", flush=True)
    gen = Gen(0, 7, D).to(dev); dec = Decoder(D, a.dec_hidden, a.dec_layers).to(dev)
    if a.init is not None:
        ck0 = torch.load(a.init, map_location=dev, weights_only=False)
        gen.load_state_dict(ck0["gen"]); dec.load_state_dict(ck0["dec"])
        print(f"从 {a.init}（step {ck0['step']}）接着训", flush=True)
    codes = [t.new_codes(D, dev) for t in train]
    code_params = []
    for Zs, Zj in codes:
        Zs.requires_grad_(True); Zj.requires_grad_(True); code_params += [Zs, Zj]
    opt = torch.optim.Adam(list(gen.parameters()) + list(dec.parameters()), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    opt_c = torch.optim.Adam(code_params, lr=a.lr_code)
    g = torch.Generator(device=dev).manual_seed(a.seed); hist = []; tl = time.monotonic()
    for st in range(1, a.steps + 1):
        loss = 0.0
        for _ in range(a.trees_per_step):
            ds = ks[int(np.random.choice(len(ks), p=pw))]; i = by[ds][np.random.randint(len(by[ds]))]
            Zs, Zj = codes[i]; t = train[i]
            if a.code_noise > 0:
                q = a.code_noise
                z = t.latent(gen, Zs + (torch.rand_like(Zs) - 0.5) * q, Zj + (torch.rand_like(Zj) - 0.5) * q)
            else:
                z = t.latent(gen, Zs, Zj)
            loss = loss + t.loss(z, dec, a.pts, a.far_pts, a.center_w, g, a.sign_w, a.sign_m) + a.lam_code * (Zs.pow(2).mean() + Zj.pow(2).mean())
        loss = loss / a.trees_per_step
        if not torch.isfinite(loss):
            raise RuntimeError(f"非有限损失 step {st}")
        opt.zero_grad(set_to_none=True); opt_c.zero_grad(set_to_none=True); loss.backward()
        opt.step(); opt_c.step(); sch.step()
        if st % 1000 == 0:
            print(f"  step {st:6d} loss {float(loss):.4f}  {(time.monotonic()-tl):.0f} ms/步", flush=True); tl = time.monotonic()
        if st % a.eval_every == 0 or st == a.steps:
            gen.eval(); dec.eval()
            for p in list(gen.parameters()) + list(dec.parameters()):
                p.requires_grad_(False)
            res = {}
            for t in val:
                Zs, Zj = fit_codes(t, gen, dec, 300, a.lr_code, a.pts, a.far_pts, a.center_w, a.lam_code, dev, 0, a.sign_w, a.sign_m)
                res[t.ds] = t.band_err(t.latent(gen, Zs, Zj), dec)
            for p in list(gen.parameters()) + list(dec.parameters()):
                p.requires_grad_(True)
            gen.train(); dec.train()
            J = float(np.mean(list(res.values())))
            torch.save({"gen": gen.state_dict(), "dec": dec.state_dict(), "K": a.K, "latent_dim": D, "dec_hidden": a.dec_hidden,
                        "dec_layers": a.dec_layers, "deg_code": a.deg_code, "feature": "anchor_features_canon", "step": st,
                        "val_proxy": res, "J": J, "args": vars(a) | {"out": str(a.out)}}, a.out / f"shape_{st:06d}.pt")
            hist.append(dict(step=st, J=J, val=res)); (a.out / "history.json").write_text(json.dumps(hist, indent=1))
            print(f"  [Val 代理] step {st} 现拟合形状码后薄壳 |误差| {J:.4f} 体素 | " +
                  " ".join(f"{k}:{v:.3f}" for k, v in sorted(res.items())), flush=True)
    print("训练结束", flush=True)


if __name__ == "__main__":
    main()
