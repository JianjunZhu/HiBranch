#!/usr/bin/env python3
"""Entropy model of shape codes and FiLM coefficients vs. real bitstream (EXPERIMENT_LOG §82.29, v2).

symbol (integer) from quantization in encode_shape.py:
  sym = [round(Zs/q) by (branch, control point k, dim d) flatten, round(Zj[:n_junc]/q) by (fork, dim d) flatten]
  sym_film = round([g, b] / q_f), shaped as (2, layers, width)
Position category (deg-order, latent code D-dim, hidden layer L-layer):
  branch code  k·D + d                      total (deg+1)·D types
  Split code: (deg+1)·D + d              Total D types
  FiLM (deg+1)·D + D + (γβ·L + layer) total 2·L types
A discrete Laplace with mean 0 for each anatomy and category: P(k) = F(k+½) − F(k−½), scale b estimated by maximum likelihood using the symbol from the Train subset
(If sample count < min_n, revert to the same category of full anatomy. True bitstream uses constriction's QuantizedLaplace interval coding.
"""
import json, math, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/pylibs"))

SUPPORT = 255                                             # symbol value in [-255, 255]; measured |symbol| ≤ 32 (§82.29)


def classes(n_branch, n_junc, deg, D, film_shape=None):
    """sym (flattened with sym_film) position category of each symbol."""
    nk = deg + 1
    c_s = np.tile(np.arange(nk * D), n_branch)
    c_j = nk * D + np.tile(np.arange(D), n_junc)
    out = [c_s, c_j]
    if film_shape is not None:
        two, L, H = film_shape
        out.append(nk * D + D + np.repeat(np.arange(two * L), H))
    return np.concatenate(out).astype(np.int64)


def n_classes(deg, D, L=2):
    return (deg + 1) * D + D + 2 * L


def _dl_logp(k, b):
    """log P(k) of discrete Laplace (mean 0, scale b), k being an integer array."""
    a = np.abs(k).astype(np.float64)
    p0 = 1.0 - np.exp(-0.5 / b)                           # k = 0
    pk = 0.5 * (np.exp(-(a - 0.5) / b) - np.exp(-(a + 0.5) / b))
    return np.log(np.where(a == 0, p0, np.maximum(pk, 1e-300)))


def fit_scale(k):
    """One-dimensional maximum likelihood: golden section search on log b ∈ [log 0.05, log 200]."""
    k = np.asarray(k)
    if len(k) == 0:
        return 1.0
    f = lambda lb: -_dl_logp(k, math.exp(lb)).sum()
    lo, hi = math.log(0.05), math.log(200.0); g = (math.sqrt(5) - 1) / 2
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo); f1, f2 = f(x1), f(x2)
    for _ in range(80):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1; x1 = hi - g * (hi - lo); f1 = f(x1)
        else:
            lo, x1, f1 = x1, x2, f2; x2 = lo + g * (hi - lo); f2 = f(x2)
    return math.exp((lo + hi) / 2)


def fit_prior(samples, nc, min_n=50):
    """samples: {anatomy: [(symbol_array, category_array), ...]} → {anatomy: list of scales per category, "_all": all}."""
    pooled = defaultdict(list); per = defaultdict(lambda: defaultdict(list))
    for an, lst in samples.items():
        for s, c in lst:
            for ci in np.unique(c):
                v = s[c == ci]; per[an][int(ci)].append(v); pooled[int(ci)].append(v)
    allc = [fit_scale(np.concatenate(pooled[ci])) if pooled[ci] else 1.0 for ci in range(nc)]
    prior = {"_all": allc, "_n": {}}
    for an in per:
        sc = []
        for ci in range(nc):
            v = np.concatenate(per[an][ci]) if per[an][ci] else np.zeros(0)
            sc.append(fit_scale(v) if len(v) >= min_n else allc[ci])
        prior[an] = sc; prior["_n"][an] = int(sum(len(np.concatenate(x)) for x in per[an].values()))
    return prior


def scales_for(prior, anatomy, cls):
    sc = np.asarray(prior.get(anatomy, prior["_all"]), np.float64)
    return sc[cls]


def ideal_bits(sym, scales):
    return float(-_dl_logp(np.asarray(sym), np.asarray(scales)).sum() / math.log(2))


def rc_encode(sym, scales):
    """Bitstream: constriction interval encoding + decoding verification. Return (byte count, bit-by-bit reconstruction?)."""
    import constriction
    sym = np.asarray(sym, np.int32)
    if len(sym) == 0:
        return 0, True
    if np.abs(sym).max() > SUPPORT:
        raise ValueError(f"Symbol out of support ±{SUPPORT}")
    model = constriction.stream.model.QuantizedLaplace(-SUPPORT, SUPPORT)
    means = np.zeros(len(sym)); sc = np.asarray(scales, np.float64)
    enc = constriction.stream.queue.RangeEncoder(); enc.encode(sym, model, means, sc)
    comp = enc.get_compressed()
    dec = constriction.stream.queue.RangeDecoder(comp)
    return int(comp.nbytes), bool(np.array_equal(dec.decode(model, means, sc), sym))


MU_GRID, LS_GRID = 256.0, 64.0      # §82.31.3: Grid parameters of probabilistic model (mean 1/256; log2 scale 1/64)


def qparams(mu, scale):
    """Place the (mean, scale) of the learned entropy model onto a fixed grid and pass it to the interval encoder.

    Float parameters computed by the encoding and decoding ends may differ at the last bit (empirical: same case, same model, two runs, one decoding failure, §82.31.3);
    After grid quantization, divergence occurs only when within ~1e-15 of grid boundaries; probability is negligible; code length loss ~1e-5 bit/symbol."""
    mu = np.round(np.asarray(mu, np.float64) * MU_GRID) / MU_GRID
    sc = np.exp2(np.round(np.log2(np.asarray(scale, np.float64)) * LS_GRID) / LS_GRID)
    return mu, sc


def bits_torch(y, b):
    """Differentiable bitrate (bits): -log2 P(y), where y is the relaxed real symbol (SGA), b is the scale of the same shape."""
    import torch
    a = y.abs()
    # |y| ≥ ½: P = ½·exp(−(|y|−½)/b)·(1 − exp(−1/b))
    lpk = math.log(0.5) - (a - 0.5) / b + torch.log1p(-torch.exp(-1.0 / b).clamp(max=1 - 1e-12))
    # |y| < ½: one segment removed from each side, P = 1 − ½[exp(−(½−|y|)/b) + exp(−(½+|y|)/b)]
    lpc = torch.log((1 - 0.5 * (torch.exp(-(0.5 - a.clamp(max=0.5)) / b) + torch.exp(-(0.5 + a) / b))).clamp(min=1e-12))
    lp = torch.where(a >= 0.5, lpk, lpc)
    return -lp.sum() / math.log(2)


def save(prior, path):
    Path(path).write_text(json.dumps(prior, indent=1, ensure_ascii=False))


def load(path):
    return json.loads(Path(path).read_text())
