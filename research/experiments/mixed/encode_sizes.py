#!/usr/bin/env python3
"""§82.42.2: Smaller tier (shape code order upper limit 3, optional per-case modulation, optional geometry layer λ). encode_shape.py executed as is.
Add a layer to CtxRate.bits: when the bitrate curve order is less than 5, pad zero symbols in the control point dimension to 6, at the position after d_b,
Masked by act, no bit entry; identical bit-wise to original function when order cap is 5. ctx_rate.py adopted, unchanged."""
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
    """Same as ES.rate_of, only modify the static prior slices: P_v1 scales vector per anatomy arranged at 6 control points (6×8 + branching 8 + FiLM 2×layers),
    Upper stage limit < 5: branching and FiLM scale still take after position 48, not after nk×8 (original function matches bit by bit at nk = 6)."""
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
