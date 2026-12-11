#!/usr/bin/env python3
"""G1.2（EXPERIMENT_LOG §82.42.30.8）共用：数据、地址特征、规模先验、位置读数网络。只读 Train（划分同 G1：split.json 的 train / sel_ref）。

地址特征：geo_bitstream.addr_matrix 的前 6 列（深度、兄弟序、子分支数、子树大小、码流编号 i、总分支数 n；码流编号下），换到生成顺序
  （位置 0 = 超根，整行为 0，只有第 6 列 = n）；feats10 与 mixed_codec.MixedCodec.embed 用的 10 个量相同。给定完整拓扑后全部已知。
规模先验（改动 2）：N = 分支数。桶 = [1, NMAX] 上按对数等宽分 16 桶（整数边界）；p(桶 | 数据集) = G1 训练集里该数据集的经验频率
  （每桶加 0.5 的伪计数，免得留出树落进空桶时概率为 0；这一点预登记没有写）；桶内对整数均匀。log p(N) = log p(桶) − log(桶内整数个数)。
位置读数（改动 3）：ReadNet 逐分支 MLP，输入只有该分支自己的 (k, yq)、10 个地址特征与解剖；输出标准化后的
  [起点 xyz、中点 xyz、终点 xyz、log 平均半径]（根坐标系：编解码器输出的曲线系数所在的坐标系，mm；未乘根位姿、未加根位置）。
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
NBUCKET = 16; NMAX = 4096                                                            # 分支数上界（Train 最大 < 4096；cap.json 的上限也在其内）
EDGES = np.unique(np.round(np.geomspace(1, NMAX + 1, NBUCKET + 1)).astype(np.int64)); assert len(EDGES) == NBUCKET + 1
NRO = 10                                                                             # 读数维数


def bucket_of(n):
    return np.clip(np.searchsorted(EDGES, np.asarray(n), side="right") - 1, 0, NBUCKET - 1)


def addr_gen(par):
    """码流编号的父指针 → 生成顺序的地址矩阵 (nb + 1, 6) float32。"""
    from geo_bitstream import addr_matrix
    par = np.asarray(par, np.int64); nb = len(par); A = addr_matrix(par)[:, :6]; order = C1.bfs_order(par)
    out = np.zeros((nb + 1, 6), np.float32); out[1:] = A[order]; out[0, 5] = nb
    return out


def addr_from_nchild(nchild):
    """生成顺序的子分支数（位置 0 = 根数）→ 地址矩阵（与 addr_gen 相同）。"""
    par, _ = C1.gen_to_stream(np.asarray(nchild, np.int64))
    return addr_gen(par)


def feats10(A):
    """A (..., 6) torch → (..., 10)：与 MixedCodec.embed 相同的 10 个量。"""
    import torch
    d, s, ar, sz, i, n = [A[..., k] for k in range(6)]
    return torch.stack([d / 16.0, s / 4.0, ar / 4.0, torch.log1p(sz) / 6.0, i / n.clamp(min=1), torch.log1p(n) / 7.0, torch.sin(d), torch.cos(d),
                        torch.sin(i / 32.0), torch.cos(i / 32.0)], -1)


def load_data(seed=0, limit_per_anat=0, limit_ref_per_anat=0):
    """同 g1_train.load_data，另给每棵树 addr (n + 1, 6)。→ (训练树, 留出树, 数据集名单, 符号库)。"""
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
    """→ (len(ds_names) + 1, NBUCKET) 的 log p(桶 | 数据集)（行 0 = 不给数据集：全体训练树），与桶内整数个数的对数 (NBUCKET,)。"""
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
            """kidx = k + kmax（任意形状 S）；g (S)；zt (S, 24) = (yq·e^{−g} − m)/s；f10 (S, 10)；an (S) → 标准化读数 (S, 10)。"""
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
