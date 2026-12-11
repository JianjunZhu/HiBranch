#!/usr/bin/env python3
"""第 5 项（EXPERIMENT_LOG §82.37）：SGA 阶段的码率项改用形状码上下文熵模型（可导）。

与 ctx_entropy.features / ctx_entropy_deg.features 同一特征布局，但对一棵树的全部 (分支, k, 维) 一次算出（torch，可导）：
上下文取当前松弛码本身（本分支前两个控制点、父分支控制点、本控制点前 d 维），梯度同时经目标与上下文回传。
阶数感知模型（ck["deg"]）只计 k ≤ d_b 的控制点，父分支块为父分支控制点升到 5 阶后的值。
码率只用于拟合；真实码流仍由 ctx_entropy(_deg).py 的 float64 CPU 编码给出。"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/mixed"))
sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
import ctx_entropy as CE                                              # noqa: E402

NK, D = CE.NK, CE.D


class CtxRate:
    def __init__(self, ck_path, codec, stats, cfg, dev):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        self.net = CE.Net(ck["d_in"], ck["H"]); self.net.load_state_dict(ck["state"]); self.net = self.net.to(dev).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.g0, self.g1 = np.asarray(ck["gstat"][0]), np.asarray(ck["gstat"][1]); self.deg = bool(ck.get("deg")); self.dev = dev
        self.GF = CE.GeoFeat(codec, stats, cfg)
        if self.deg:
            from ctx_entropy_deg import ELEV
            E = np.zeros((NK, NK, NK))                                      # E[d]：(6, 6)，前 d+1 列为 d → 5 阶升阶
            for d in range(NK):
                E[d][:, :d + 1] = ELEV[d]
            self.E = torch.as_tensor(E, dtype=torch.float32, device=dev)
        M = np.tril(np.ones((D, D)), -1)                                    # M[d, j] = j < d（本控制点已解出的维）
        self.M = torch.as_tensor(M, dtype=torch.float32, device=dev)

    def tree_ctx(self, uid, an, geo_sym, deg_b=None):
        """一棵树的静态上下文（不随码变）：解剖、拓扑、几何特征、父指针、阶数。"""
        c = dict(uid=uid, an=an, par=np.asarray(geo_sym["par"], np.int64), yq=np.asarray(geo_sym["yq"], np.int64),
                 k=np.asarray(geo_sym["k"], np.int64))
        geo = (self.GF(c) - self.g0) / self.g1; topo = CE.topo_feat(c["par"]); nb = len(c["par"])
        T = lambda v, dt=torch.float32: torch.as_tensor(v, dtype=dt, device=self.dev)
        out = dict(an=CE.ANS.index(an), topo=T(topo), geo=T(geo), par=T(np.maximum(c["par"], 0), torch.int64), hp=T(c["par"] >= 0, torch.bool), nb=nb)
        if self.deg:
            db = np.asarray(deg_b, np.int64); out["deg"] = T(db, torch.int64)
            out["act"] = T(np.arange(NK)[None, :] <= db[:, None], torch.bool)                # (nb, 6)
        return out

    def bits(self, t, y):
        """y：(nb, 6, 8) 松弛符号（码 / q）→ 比特（标量，可导）。"""
        nb = t["nb"]; dev = self.dev; na = len(CE.ANS)
        prev1 = torch.cat([torch.zeros(nb, 1, D, device=dev), y[:, :-1]], 1); prev2 = torch.cat([torch.zeros(nb, 2, D, device=dev), y[:, :-2]], 1)
        if self.deg:
            Se = torch.einsum("bij,bjd->bid", self.E[t["deg"].clamp(min=0)], y) * (t["deg"] >= 0)[:, None, None]
            pb = Se[t["par"]]
            phas = (t["hp"] & (t["deg"][t["par"]] >= 0)).float()
        else:
            pb = y[t["par"]]
        pb = (pb.reshape(nb, NK * D) * t["hp"][:, None]) / 4.0                                          # (nb, 48)
        # 逐 (b, k, d) 拼特征
        B, K, Dd = nb, NK, D
        an = torch.zeros(B, K, Dd, na, device=dev); an[..., t["an"]] = 1.0
        ko = torch.eye(K, device=dev)[None, :, None, :].expand(B, K, Dd, K)
        topo = t["topo"][:, None, None, :].expand(B, K, Dd, 4); geo = t["geo"][:, None, None, :].expand(B, K, Dd, 5)
        p1 = (prev1 / 4.0)[:, :, None, :].expand(B, K, Dd, D); p2 = (prev2 / 4.0)[:, :, None, :].expand(B, K, Dd, D)
        pp = pb[:, None, None, :].expand(B, K, Dd, NK * D)
        do = torch.eye(Dd, device=dev)[None, None, :, :].expand(B, K, Dd, Dd)
        cur = (y[:, :, None, :] * self.M[None, None, :, :]) / 4.0
        parts = [an, ko, topo, geo, p1, p2, pp, do, cur]
        if self.deg:
            dg = torch.zeros(B, NK, device=dev); dg[torch.arange(B, device=dev), t["deg"].clamp(min=0)] = 1.0
            parts += [dg[:, None, None, :].expand(B, K, Dd, NK), phas[:, None, None, None].expand(B, K, Dd, 1)]
        X = torch.cat(parts, -1).reshape(B * K * Dd, -1)
        mu, b = self.net(X); bits = CE.dl_bits(y.reshape(-1), mu, b).reshape(B, K, Dd)
        if self.deg:
            bits = bits * t["act"][:, :, None]
        return bits.sum()
