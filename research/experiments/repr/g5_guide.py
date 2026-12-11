#!/usr/bin/env python3
"""§82.42.78 B（= §82.42.76 第 2 步）：框架 D 的采样时互斥引导（不重训）。新文件；不改 g5_diff / g5_gen_adapt / g5_sample 的采样逻辑。

罚项（每棵树）：P = Σ_{树距 ≥ 3 的分支对 (i, j)} Σ_{内段点对} relu(m·(r_i + r_j) − d)²，m = 0.5；
  内段点 = 每分支三次 Bézier 在 t ∈ [0.15, 0.85] 上等距 8 点（g5_torch.inner_points，与 g5_torch.crowding 同）；
  d = 两点欧氏距离（mm，R12Decoder 根坐标系；距离与刚体位姿无关）；r = 该分支 s_b（mm）；
  「树距 ≥ 3」= 排除同一分支、父子、兄弟（同一非超根父）、祖孙（g5_torch._excluded(grand=True)；不同根下的分支计入），与 g5_eval_l2.crossing 的排除集合相同；
  每个无序点对只计一次。d、r 都由 g5_torch.R12Decoder 从 x̂₀ 解码（float64），梯度经 z 与 log s_b 回传。
引导（DDIM 每一步，在 x̂₀ 截断与已知元素替换之后、自条件特征与 ε 之前）：
  x̂₀ ← x̂₀ − w · ∇P / (‖∇P‖ + ε) · σ_t，‖·‖ 为该树全部元素的 2-范数，σ_t = sc.sn[t]，ε = 1e-12；随后重新截到 ±clip、已知元素重新置回。
  P = 0 的树不变。w = 0 时不计算罚项，逐运算等同 g5_diff.ddim（小批量核对逐位相同）。
  旋钮只有 w（knobs["guide_w"]）。引导后的样本不再对应模型的似然，比特只报未引导的上界。
接口：g5_sample.py ... --gen g5_guide --ckpt <D 的 best.pt> --knobs '{"eta": 0, "guide_w": 1}'（其余同 g5_gen_adapt 的 D）。
  每批的罚项读数（引导前第一步 / 最后一步的 P 与「有重叠的点对数」）追加写到环境变量 G5_GUIDE_REC 指定的 jsonl（未设则不写）。
w 的选择规则（读数之前写定，2026-10-23 11:5x；§82.42.76 第 2 步「肺 + 肝 穿插比相对真实最接近 1，且几何层主键不比 w = 0 差 5 % 以上」的操作化）：
  穿插比 = g5_eval_l2 eval JSON 里该解剖 crossing 的「生成均值 / 真实均值」（§82.42.75 次读数表的同一量）；
  接近度 = (|ln 穿插比_肺| + |ln 穿插比_肝|) / 2；候选 = L2 主键 ≤ 1.05 × L2 主键(w = 0) 的 w；取接近度最小者，并列取较小的 w。
解释器 nnunet_v4。只读 Train（condT / 整链 s = 100）；Val 只在 FREEZE_G5_FINAL 登记之后由 g5_sample 的门放行。
"""
import hashlib, json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import torch                                                                         # noqa: E402
import g5_gen_adapt as GA                                                            # noqa: E402

MFAC, NPTS, EPS = 0.5, 8, 1e-12


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def penalty(dec, b, x0, mfac=MFAC, npts=NPTS):
    """x0 (B, T, D) 标准化（float64，可带梯度）→ (P (B,) 可微, n_pairs (B,) 重叠点对数)。"""
    import g5_torch as GT
    g = dec(x0, b, mode="jump"); X = GT.inner_points(g["Pl"], npts); sb = g["sb"]; br = g["br"]; gp = b["gpar"]
    B = x0.shape[0]; out = []; npair = []
    for i in range(B):
        n = int(br[i].sum())
        if n < 2:
            out.append(x0.new_zeros(())); npair.append(0); continue
        T = n + 1
        Xi = X[i, 1:T].reshape(-1, 3); ri = sb[i, 1:T].repeat_interleave(npts); bi = torch.arange(n, device=x0.device).repeat_interleave(npts)
        allowed = ~GT._excluded(gp[i:i + 1, :T], T, True)[0, 1:, 1:]                  # (n, n) 分支级：树距 ≥ 3
        with torch.no_grad():                                                       # 候选点对：按行分块（大树 > 10⁴ 点时控制显存）
            Xd = Xi.detach(); rd = ri.detach(); N = len(Xd); col = torch.arange(N, device=x0.device); ps, qs = [], []
            for s0 in range(0, N, 1024):                                            # 距离 = 直接求差的平方和（GT._pdist：GPU 广播 / CPU cdist 直接算法，同一数值）
                e0 = min(N, s0 + 1024)
                Dm = GT._pdist(Xd[s0:e0], Xd)
                c = (Dm < mfac * (rd[s0:e0, None] + rd[None, :])) & allowed[bi[s0:e0]][:, bi] & (col[None, :] > col[s0:e0, None])
                pp, qq = torch.nonzero(c, as_tuple=True); ps.append(pp + s0); qs.append(qq); del Dm, c
            p = torch.cat(ps); q = torch.cat(qs)
        if len(p) == 0:
            out.append((Xi.sum() * 0.0)); npair.append(0); continue
        d = torch.linalg.vector_norm(Xi[p] - Xi[q], dim=-1); h = torch.relu(mfac * (ri[p] + ri[q]) - d)
        out.append((h ** 2).sum()); npair.append(int(len(p)))
    return torch.stack(out), np.asarray(npair)


def guide_step(dec, b, x0, sig, w, em):
    """一次引导：→ (新 x̂₀（未截断、未置已知）, P (B,) 引导前, n_pairs)。"""
    x = x0.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        P, npair = penalty(dec, b, x)
        gr = torch.autograd.grad(P.sum(), x)[0] * em
    nrm = torch.linalg.vector_norm(gr.flatten(1), dim=1)[:, None, None]
    return x0 - w * gr / (nrm + EPS) * sig, P.detach(), npair


STATS = []


def make_ddim(GD, w):
    """返回与 g5_diff.ddim 同签名的函数：w > 0 时插入引导步；w = 0 时直接调用原函数。"""
    orig = GD.ddim
    if w == 0:
        return orig
    DF, ZD, amp, sc_feats = GD.DF, GD.ZD, GD.amp, GD.sc_feats

    def ddim(model, dec, sc, b, xT, steps, eta=0.0, zs=None, cv=None, known=None, kmask=None, keps=None, geo_exact=False):
        # = g5_diff.ddim 逐行，另加「引导」一段（标 ★）
        dev = xT.device; m = b["em"].double(); x = xT.double() * m; B = x.shape[0]; ts = DF.ddim_steps(steps, sc.T); cl = model.clip
        with amp(dev):
            model.set_topo(b)
        D = x.shape[-1]
        gd = torch.zeros(D, dtype=torch.bool, device=dev); gd[:ZD + 1] = True
        gk = None
        if known is not None:
            known = known.double() * m; kmask = kmask & b["em"]; keps = (keps if keps is not None else torch.zeros_like(known)).double()
        if geo_exact:
            assert known is not None and model.geo_tok is not None, "geo_exact 需要 known 与以 --geo-drop 训练的模型"
            gmask = gd.expand_as(known) & b["em"]; kmask = kmask & ~gmask; gk = torch.ones(B, dtype=torch.bool, device=dev)
        feats = torch.zeros(B, x.shape[1], D + 14, device=dev) if model.sc_in is not None else None
        p_first = p_last = None; n_first = n_last = None
        for i, t in enumerate(ts):
            tp = ts[i + 1] if i + 1 < len(ts) else 0; tt = torch.full((B,), t, dtype=torch.long, device=dev)
            if known is not None:
                x = torch.where(kmask, sc.sa[t] * known + sc.sn[t] * keps, x)
            if geo_exact:
                x = torch.where(gmask, known, x)
            with amp(dev):
                vh = model(b, x.float(), tt, sc=feats, cv=cv, geo_known=gk, topo_ready=True)
            a, s = sc.sa[t], sc.sn[t]; x0 = torch.minimum(torch.maximum(a * x - s * vh.double(), -cl), cl)
            if known is not None:
                x0 = torch.where(kmask, known, x0)
            if geo_exact:
                x0 = torch.where(gmask, known, x0)
            # ★ 引导
            x0, P, npair = guide_step(dec, b, x0 * m, s, w, m)
            x0 = torch.minimum(torch.maximum(x0, -cl), cl) * m
            if known is not None:
                x0 = torch.where(kmask, known, x0)
            if geo_exact:
                x0 = torch.where(gmask, known, x0)
            if i == 0:
                p_first, n_first = P.cpu().numpy(), npair
            p_last, n_last = P.cpu().numpy(), npair
            # ★ 引导结束
            if model.sc_in is not None:
                feats = sc_feats(dec, b, x0 * m)
            eps = (x - a * x0) / s; abp = sc.ab[tp]; abt = sc.ab[t]
            if eta > 0 and tp > 0:
                sig = eta * torch.sqrt((1 - abp) / (1 - abt)) * torch.sqrt(1 - abt / abp)
                x = (torch.sqrt(abp) * x0 + torch.sqrt((1 - abp - sig ** 2).clamp_min(0)) * eps + sig * zs[i].double()) * m
            else:
                x = (sc.sa[tp] * x0 + sc.sn[tp] * eps) * m
        if known is not None:
            x = torch.where(kmask, known, x)
        if geo_exact:
            x = torch.where(gmask, known, x)
        with torch.no_grad():
            Pf, nf = penalty(dec, b, x)
        STATS.append(dict(P_first=p_first.tolist(), n_first=n_first.tolist(), P_last=p_last.tolist(), n_last=n_last.tolist(), P_final=Pf.cpu().numpy().tolist(), n_final=nf.tolist()))
        return x
    return ddim


class GuideAdapt:
    uses_pose = True

    def __init__(self, ckpt, dev):
        self.base = GA.load_generator(ckpt, dev); assert isinstance(self.base, GA.DAdapt), "互斥引导只实现于框架 D"
        self.codec = self.base.codec; self.kind = self.base.kind + "_guide"; self.steps = 50; self.last_w = None

    def info(self):
        inf = dict(self.base.info()); inf.update(kind=self.kind, guide=dict(module="experiments/repr/g5_guide.py", sha256=_sha(__file__), m=MFAC, npts=NPTS,
                                                                           rule="x̂₀ ← x̂₀ − w·∇P/(‖∇P‖+ε)·σ_t（§82.42.76 第 2 步）", w_last=self.last_w))
        return inf

    def sample(self, items, seed=None, knobs=None):
        k = dict(knobs or {}); w = float(k.pop("guide_w", 0.0)); self.last_w = w
        GD = self.base.GD; orig = GD.ddim; GD.ddim = make_ddim(GD, w); STATS.clear()
        try:
            out = self.base.sample(items, seed, k); self.steps = self.base.steps
        finally:
            GD.ddim = orig
        p = os.environ.get("G5_GUIDE_REC")
        if p and STATS:
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(dict(w=w, sids=[it["sid"] for it in items], m=[it.get("m") for it in items], batches=list(STATS)), ensure_ascii=False) + "\n")
        return out

    def bits(self, items, toks):
        return None


def load_generator(ckpt, dev, **kw):
    return GuideAdapt(ckpt, dev)
