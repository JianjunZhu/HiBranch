#!/usr/bin/env python3
"""G1.2 (EXPERIMENT_LOG §82.42.30.8) Shared: data, address features, scale priors, position reading network. Read-only Train (split same as G1: split.json's train / sel_ref).

Address feature: move the first 6 columns of geo_bitstream.addr_matrix (depth, sibling_order, child_branch_count, subtree_size, bitstream_index i, total_branch_count n; under bitstream index i) to generation order
  (Position 0 = super-root, entire row is 0, only column 6 = n; feats10 uses the same 10 quantities as mixed_codec.MixedCodec.embed. All known once full topology is given.
Prior scale (change 2): N = branch count. Bucket = 16 logarithmically spaced bins (integer boundaries) over [1, NMAX]; p(bucket | (dataset) = G1 empirical frequency of this dataset in the training set
  (Add 0.5 pseudocount per bucket to avoid the holdout tree falling into empty buckets; this was not pre-registered; integers are uniformly distributed within buckets. log p(N) = log p(bucket) − log(number of integers in bucket).
Position reading (edit 3): ReadNet branch-wise MLP, input consists only of the branch's own (k, yq), 10 address features and anatomy; output is normalized
  [start xyz, midpoint xyz, end xyz, log mean radius] in the root frame in mm before applying the root rotation and translation.
"""
import json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("third_party/pylibs", "experiments/mixed", "experiments/spectral/scripts", "experiments/repr"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))
import g1_common as C1                                                               # noqa: E402

OUT = C1.OUT / "g12"
NBUCKET = 16; NMAX = 4096                                                            # Upper bound of branch count (Train max < 4096; cap.json upper limit is included)
EDGES = np.unique(np.round(np.geomspace(1, NMAX + 1, NBUCKET + 1)).astype(np.int64)); assert len(EDGES) == NBUCKET + 1
NRO = 10                                                                             # Reading dimension


def bucket_of(n):
    return np.clip(np.searchsorted(EDGES, np.asarray(n), side="right") - 1, 0, NBUCKET - 1)


def addr_gen(par):
    """bitstream index parent pointer → address matrix ordered by generation (nb + 1, 6) float32."""
    from geo_bitstream import addr_matrix
    par = np.asarray(par, np.int64); nb = len(par); A = addr_matrix(par)[:, :6]; order = C1.bfs_order(par)
    out = np.zeros((nb + 1, 6), np.float32); out[1:] = A[order]; out[0, 5] = nb
    return out


def addr_from_nchild(nchild):
    """Number of child branches in generation order (position 0 = root count) → address matrix (same as addr_gen)."""
    par, _ = C1.gen_to_stream(np.asarray(nchild, np.int64))
    return addr_gen(par)


def feats10(A):
    """A (..., 6) torch → (..., 10): same 10 quantities as MixedCodec.embed."""
    import torch
    d, s, ar, sz, i, n = [A[..., k] for k in range(6)]
    return torch.stack([d / 16.0, s / 4.0, ar / 4.0, torch.log1p(sz) / 6.0, i / n.clamp(min=1), torch.log1p(n) / 7.0, torch.sin(d), torch.cos(d),
                        torch.sin(i / 32.0), torch.cos(i / 32.0)], -1)


def load_data(seed=0, limit_per_anat=0, limit_ref_per_anat=0):
    """Same as g1_train.load_data, also provide address for each tree (n + 1, 6) → (training tree, holdout tree, dataset list, symbol bank)."""
    lib = C1.load_library(); split = C1.load_split(); ds_names = sorted({r["ds"] for r in lib.values()})
    rng = np.random.default_rng([seed, 77]); tr, ref = [], []
    for ai, an in enumerate(C1.AN_ORDER):
        tu = list(split["train"][an]); ru = list(split["sel_ref"][an]); assert not set(tu) & set(ru)
        if limit_per_anat and len(tu) > limit_per_anat:
            tu = [tu[i] for i in sorted(rng.choice(len(tu), limit_per_anat, replace=False))]
        if limit_ref_per_anat and len(ru) > limit_ref_per_anat:
            ru = ru[:limit_ref_per_anat]
        for us, dst in ((tu, tr), (ru, ref)):
            for u in us:
                t = C1.prep_tree(lib[u], ai, ds_names.index(lib[u]["ds"]) + 1); t["addr"] = addr_gen(lib[u]["par"]); dst.append(t)
    return tr, ref, ds_names, lib


def collate(trees, ds_drop=None):
    b = C1.collate(trees, False, ds_drop); B, T = b["nchild"].shape; A = np.zeros((B, T, 6), np.float32)
    for x, t in enumerate(trees):
        A[x, :t["n"] + 1] = t["addr"]
    b["addr"] = A
    return b


def z_stats(trees, delta):
    z = np.concatenate([t["yq"][1:].astype(np.float64) * np.exp(-delta * t["k"][1:].astype(np.float64))[:, None] for t in trees])
    return z.mean(0), z.std(0) + 1e-6


def n_prior(tr, ds_names):
    """→ (len(ds_names) + 1, NBUCKET) of log p(bucket) | dataset) (row 0 = no dataset: all training trees), log of number of integer buckets (NBUCKET,)."""
    cnt = np.full((len(ds_names) + 1, NBUCKET), 0.5)
    for t in tr:
        b = int(bucket_of(t["n"])); cnt[t["ds_idx"], b] += 1; cnt[0, b] += 1
    return np.log(cnt / cnt.sum(1, keepdims=True)), np.log(np.diff(EDGES).astype(np.float64))


def lr_at(step, lr, warmup, max_steps, min_frac=0.1):
    if step < warmup:
        return lr * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return lr * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * p)))


def make_readnet(n_anat, nk, n_fourier=4, width=512, depth=4):
    import torch
    import torch.nn as nn
    import g1_model as GM

    class ReadNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.nf = n_fourier; self.e_an = nn.Embedding(n_anat, 32); self.e_k = nn.Embedding(nk + 1, 32)
            din = GM.P * (1 + 2 * n_fourier) + 1 + 10 + 32 + 32; L = []
            for j in range(depth):
                L += [nn.Linear(din if j == 0 else width, width), nn.GELU()]
            self.net = nn.Sequential(*L, nn.Linear(width, NRO))

        def forward(self, kidx, g, zt, f10, an):
            """kidx = k + kmax (arbitrary shape S); g(S); zt(S, 24) = (yq·e^{−g} − m)/s; f10(S, 10); an(S) → normalized reading (S, 10)."""
            x = torch.cat([GM.fourier(zt, self.nf).flatten(-2), g[..., None], f10, self.e_an(an), self.e_k(kidx.clamp(0, nk))], -1)
            return self.net(x.float())
    return ReadNet()


def load_readnet(path, dev):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = make_readnet(ck["n_anat"], ck["nk"]).to(dev); net.load_state_dict(ck["model"]); net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, ck
