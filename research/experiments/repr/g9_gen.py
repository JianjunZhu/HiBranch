#!/usr/bin/env python3
"""G9（EXPERIMENT_LOG §82.42.116）：挤引导 + 整树尺度保持。包在 g7_gen.G7Adapt 外面（不改任何冻结文件；knobs 不含 size_iters 时逐运算等同 g7_gen）。

问题（§82.42.115）：挤引导（尤其 m ≥ 3）把树撑大——外框 / PCA 尺度变大，P1a 看不到。
做法（v1，单侧尺度上限）：每个去噪步的挤引导（g5_guide.guide_step）之后，加一段「尺度回拉」：
  X = 每分支 Bézier 曲线上 t ∈ [0, 1] 等距 12 点（根坐标系；PCA 尺度与刚体位姿无关），s_k = 加权协方差特征值的平方根（k = 1..3，降序），
  上限 u_k(n) = a_k + b_k·log n + q90_k（Train 排除 sel_ref 与 B0 的真实树：锚点 PCA log sd 对 log 分支数的 OLS + 残差 90 分位；`--size-cap` json），
  P_s = Σ_k relu(log s_k − u_k)²——只压超出真实 90 分位带的树，不放大偏小的树。
  从挤引导后的 x̂₀ 出发做 iters 次归一化梯度步 x ← x − η·∇P_s/‖∇P_s‖，η 依次试 w·σ_t·{1, 1/2, 1/4, 1/8}，取使 P_s 最小者（不降则不动）。
  只作用于 geo_anat 解剖；冻结罚项解剖不变；挤罚项本身的梯度步不变。
（v0 草稿「以本步引导前的 x̂₀ 为锚」在小批量核对时把肝树压到比无挤引导还小——早期去噪步的 x̂₀ 本身偏收缩——弃用，未上任何读数。）
knobs：g7_gen 全部键 + "size_iters": int（缺省 0 = 关）+ "size_cap": json 路径 + "size_sig": float（只在 σ_t ≤ 该值的去噪步施加；缺省每步）。解释器 nnunet_v4。
"""
import hashlib, sys
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import torch                                                                         # noqa: E402
import g5_guide as G5G                                                               # noqa: E402
import g7_gen as G7                                                                  # noqa: E402

EPS = 1e-12


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _logsd(dec, b, x):
    import g5_torch as GT
    g = dec(x, b, mode="jump"); P = GT.inner_points(g["Pl"], 12, (0.0, 1.0)); br = g["br"].to(P.dtype)   # P (B, T, 12, 3)，br (B, T)
    w = br[:, :, None].expand(-1, -1, P.shape[2]).reshape(P.shape[0], -1)
    X = P.reshape(P.shape[0], -1, 3); nw = w.sum(1).clamp_min(1)[:, None]
    mu = (X * w[..., None]).sum(1) / nw; Xc = (X - mu[:, None]) * w[..., None].sqrt()
    C = Xc.transpose(1, 2) @ Xc / nw[..., None]; ev = torch.linalg.eigvalsh(C + 1e-6 * torch.eye(3, dtype=C.dtype, device=C.device)).flip(-1)
    return 0.5 * torch.log(ev), br.sum(1)                                            # (B, 3) 降序、(B,) 分支数


def make_guide_step(orig, iters, cap, sig_max=None):
    a, bb, q = (torch.tensor(cap[k], dtype=torch.float64) for k in ("a", "b", "q90"))

    def pen(dec, b, x):
        ls, n = _logsd(dec, b, x); u = (a.to(ls) + bb.to(ls) * torch.log(n.clamp_min(1))[:, None] + q.to(ls))
        return (torch.relu(ls - u) ** 2).sum(1)

    def guide_step(dec, b, x0, sig, w, em):
        x1, P, npair = orig(dec, b, x0, sig, w, em)
        if sig_max is not None and float(torch.as_tensor(sig).max()) > sig_max:      # 只在后段（σ_t ≤ sig_max）施加：前段 x̂₀ 本身模糊，不作尺度判断
            return x1, P, npair
        for _ in range(iters):
            x = x1.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                Ps = pen(dec, b, x)
                if not bool((Ps > 0).any()):
                    break
                gr = torch.autograd.grad(Ps.sum(), x)[0] * em
            nrm = torch.linalg.vector_norm(gr.flatten(1), dim=1)[:, None, None]; d = gr / (nrm + EPS)
            best = x1; bestP = Ps.detach()
            with torch.no_grad():
                for f in (1.0, 0.5, 0.25, 0.125):
                    xc = x1 - f * w * d * sig; pc = pen(dec, b, xc)
                    better = pc < bestP
                    best = torch.where(better[:, None, None], xc, best); bestP = torch.where(better, pc, bestP)
            x1 = best
        return x1, P, npair
    return guide_step


class G9Adapt(G7.G7Adapt):
    def __init__(self, ckpt, dev):
        super().__init__(ckpt, dev); self.kind = self.base.kind + "_g9"

    def info(self):
        inf = super().info(); inf.update(kind=self.kind, g9=dict(module="experiments/repr/g9_gen.py", sha256=_sha(__file__), size=getattr(self, "_sk", None)))
        return inf

    def sample(self, items, seed=None, knobs=None):
        import json
        k = dict(knobs or {}); sk = int(k.pop("size_iters", 0)); capf = k.pop("size_cap", None); smax = k.pop("size_sig", None); self._sk = (sk, capf, smax)
        ga = k.get("geo_anat"); an = {it["an"] for it in items}
        on = sk > 0 and k.get("guide") == "geo" and len(an) == 1 and (ga is None or next(iter(an)) in ga)
        orig = G5G.guide_step
        if on:
            cap = json.loads((G7.ROOT / capf).read_text())["params"][next(iter(an))]
            G5G.guide_step = make_guide_step(orig, sk, cap, smax)
        try:
            return super().sample(items, seed, k)
        finally:
            G5G.guide_step = orig


def load_generator(ckpt, dev, **kw):
    return G9Adapt(ckpt, dev)
