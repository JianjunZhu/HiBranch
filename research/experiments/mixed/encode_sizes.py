#!/usr/bin/env python3
"""§82.42.2：本方法的更小档（形状码阶数上限 3、可不带逐例调制、可换几何层 λ）。encode_shape.py 原样执行。
只给码率代理 CtxRate.bits 补一层：码曲线阶数上限 < 5 时，把松弛符号在控制点维补零到 6 个。补的位置都在 d_b 之后，
被 act 掩码屏蔽，不进比特；阶数上限为 5 时与原函数逐位相同。已采纳的 ctx_rate.py 不改。"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/mixed")); sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
import ctx_rate as CR                                                   # noqa: E402
import encode_shape as ES                                               # noqa: E402

_bits = CR.CtxRate.bits


def bits(self, t, y):
    if y.shape[1] < CR.NK:
        y = torch.cat([y, torch.zeros(y.shape[0], CR.NK - y.shape[1], y.shape[2], device=y.device, dtype=y.dtype)], 1)
    return _bits(self, t, y)


CR.CtxRate.bits = bits


def rate_of(items, a, dev):
    """同 ES.rate_of，只改静态先验的切片：P_v1 每个解剖的尺度向量按 6 个控制点排布（6×8 + 分叉 8 + FiLM 2×层数），
    阶数上限 < 5 时，分叉与 FiLM 的尺度仍取第 48 位之后，而不是 nk×8 之后（原函数在 nk = 6 时与此逐位相同）。"""
    import numpy as np
    if not a.rate_lam or a.PRIOR is None:
        return None
    nk, D, NKP = a.DEGC + 1, a.D, CR.NK
    out = dict(lam=a.rate_lam, s=[], j=[], f=[], nj=[], ctx=[], ctxrate=getattr(a, "CTXRATE", None))
    for it in items:
        sc = torch.as_tensor(np.asarray(a.PRIOR.get(it["anatomy"], a.PRIOR["_all"]), np.float32), device=dev)
        out["s"].append(sc[:nk * D].reshape(nk, D)); out["j"].append(sc[NKP * D:NKP * D + D])
        out["f"].append(sc[NKP * D + D:].reshape(2, -1) if a.film else None); out["nj"].append(it["tree"].n_junc)
        if out["ctxrate"] is not None:
            out["ctx"].append(out["ctxrate"].tree_ctx(it["u"], it["anatomy"], it["geo_sym"], it.get("deg_b")))
    return out


ES.rate_of = rate_of

if __name__ == "__main__":
    ES.main()
