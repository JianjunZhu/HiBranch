#!/usr/bin/env python3
"""§82.42.49 带瓶颈的表面层（超网络式，不量化版）：网络。

  编码端（只在编码时用）：Trunk（与 §82.42.41 的编码器同一主干：观测张量 + 站位标量特征 → 192 维 token，4 层空间近邻消息传递）→ 瓶颈头
     整树臂 T-d：z = MLP([token 的平均, token 的逐维最大])                 ∈ R^d        （d = 0 时没有编码端，也没有逐例表面参数）
     分支臂 B-k：u_b = MLP(分支 b 自身锚点 token 的平均)                    ∈ R^k / 分支 （没有锚点的分支 u_b = 0；分叉不另留）
  共享的展开网络 Expand（解码端）：输入 = 只依赖已解码几何的站位特征（7 维锚点特征、t、是否缝合、log(r / 体素)、体素间距比、d_b 的 one-hot）+ 瓶颈量
     站位 token = MLP(几何特征) + Linear(瓶颈量)（整树臂：z 广播到所有站位；分支臂：u_b 加到该分支的锚点上，缝合锚点为 0）
     → 4 层同样的消息传递 → LayerNorm 后再加一次 Linear(瓶颈量) → 与 §82.42.41 相同的分支头 / 分叉头
     → 与 ③ 同格式的连续码 (Zs (n_branch, 4, 8), Zj (max(n_junc, 1), 8))；末层零初始化。
  之后接现有读出网络（一起微调）。六臂除瓶颈外结构相同。
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/mixed/surf_enc"))
import se_common as SC  # noqa: E402
import se_model as SM  # noqa: E402
from se_model import MP, mlp, NKC, D  # noqa: E402

ARMS = {"T0": ("tree", 0), "T64": ("tree", 64), "T256": ("tree", 256), "T1024": ("tree", 1024), "B1": ("branch", 1), "B4": ("branch", 4),
        "B8": ("branch", 8), "B16": ("branch", 16), "B32": ("branch", 32)}     # §82.42.51：每分支数的扫描（除 k 外与 B4 相同）
ARMS.update({"R12_B3": ("branch", 3), "R12_B8": ("branch", 8), "R12_B16": ("branch", 16)})   # §82.42.62 追加 1：R12 几何底座上的加性瓶颈（结构同 B-k）
# §82.42.65：R12n-s 几何底座上的 B 定稿臂；Bnest = 前缀嵌套（训练时每棵树随机取 k、只留前 k 维；推理时按 k_use 截断）
ARMS.update({"R12s_B3": ("branch", 3), "R12s_B8": ("branch", 8), "R12s_B16": ("branch", 16), "R12s_Bnest": ("branch", 16)})
NEST = {"R12s_Bnest": (0, 1, 2, 3, 4, 6, 8, 12, 16)}
ARMS.update({"R12s_B2": ("branch", 2), "R12s_B4": ("branch", 4)})   # §82.42.79：档位改为 k = 2 / 4 / 8 / 16（结构同 R12s_B3 / B8 / B16）
ARMS.update({"R12s_B0": ("branch", 0)})   # 用户 10-24「把 k=0 补了」：不存表面码，表面完全由共享网络按几何给出（结构同 R12s_B2，无编码端）
N_GEO = 7 + 1 + 1 + 1 + 3 + 6


def geo_feats(x):
    n = x["F"].shape[0]; own = x["owner"]; onb = own >= 0; oc = own.clamp(min=0); db = x["deg_b"].long()
    dcls = torch.where(onb, db[oc].clamp(min=0), torch.full_like(oc, 4)) + 1
    r = x["R"] / x["K"]
    return torch.cat([x["F"], x["t"][:, None], (~onb).float()[:, None], torch.log(r / x["vox"])[:, None],
                      (x["sp"] / x["vox"])[None].expand(n, 3), nn.functional.one_hot(dcls, 6).float()], -1)


def edges(x):
    own = x["owner"]; onb = own >= 0; j = x["nn"].long(); rel = (x["C"][j] - x["C"][:, None]) / x["R"][:, None, None]
    same = (onb[:, None] & onb[j] & (own[:, None] == own[j])).float()
    e = torch.cat([rel, rel.norm(dim=-1, keepdim=True), torch.log(x["R"][j] / x["R"][:, None])[..., None], same[..., None],
                   ((x["t"][j] - x["t"][:, None]) * same)[..., None]], -1)
    return j, e


class Trunk(nn.Module):
    """§82.42.41 编码器的主干（se_model.Encoder 去掉输出头；同一组输入、同样的层）。"""

    def __init__(self, H=192, layers=4):
        super().__init__()
        self.ring = nn.Sequential(nn.Conv1d(SC.N_RHO, 64, 3, padding=1, padding_mode="circular"), nn.GELU(),
                                  nn.Conv1d(64, 64, 3, padding=1, padding_mode="circular"), nn.GELU())
        self.ring_out = nn.Linear(64 * SC.N_TH, H)
        self.scal = mlp(N_GEO + 1 + 2 * SC.N_RHO, H, H)
        self.mp = nn.ModuleList([MP(H) for _ in range(layers)]); self.norm = nn.LayerNorm(H)

    def forward(self, x):
        n = x["F"].shape[0]
        s = torch.cat([geo_feats(x), x["ctr"][:, None], x["axial"].reshape(n, -1)], -1)
        h = self.scal(s) + self.ring_out(self.ring(x["ring"]).reshape(n, -1)); j, e = edges(x)
        for l in self.mp:
            h, _ = l(h, j, e)
        return self.norm(h)


class Expand(nn.Module):
    def __init__(self, kind, d, H=192, layers=4):
        super().__init__()
        self.kind, self.d, self.H = kind, d, H
        self.geo = mlp(N_GEO, H, H)
        if d:
            self.inj1 = nn.Linear(d, H); self.inj2 = nn.Linear(d, H)
        self.mp = nn.ModuleList([MP(H) for _ in range(layers)]); self.norm = nn.LayerNorm(H)
        self.head_b = mlp(2 * H + NKC + NKC, H, D, 3); self.head_j = mlp(H, H, D, 3)
        for hd in (self.head_b, self.head_j):
            nn.init.zeros_(hd[-1].weight); nn.init.zeros_(hd[-1].bias)

    def spread(self, x, b):
        """瓶颈量 → 每站位的 (n, d)。整树臂：广播；分支臂：按 owner 取，缝合锚点为 0。"""
        own = x["owner"]; onb = own >= 0
        if self.kind == "tree":
            return b[None].expand(len(own), self.d)
        return b[own.clamp(min=0)] * onb[:, None]

    def forward(self, x, b=None):
        own = x["owner"]; onb = own >= 0; oc = own.clamp(min=0); db = x["deg_b"].long(); dev = own.device
        h = self.geo(geo_feats(x))
        if self.d:
            sb = self.spread(x, b); h = h + self.inj1(sb)
        j, e = edges(x)
        for l in self.mp:
            h, _ = l(h, j, e)
        h = self.norm(h)
        if self.d:
            h = h + self.inj2(sb)
        nb = int(x["n_branch"]); nj = max(int(x["n_junc"]), 1); H = self.H
        w = x["B"] * onb[:, None]
        num = torch.zeros(nb, NKC, H, device=dev).index_add_(0, oc, w[:, :, None] * h[:, None, :])
        den = torch.zeros(nb, NKC, device=dev).index_add_(0, oc, w)
        pooled = num / den.clamp(min=1e-6)[..., None]
        cnt = torch.zeros(nb, device=dev).index_add_(0, oc, onb.float())
        mean = torch.zeros(nb, H, device=dev).index_add_(0, oc, h * onb[:, None]) / cnt.clamp(min=1)[:, None]
        ko = torch.eye(NKC, device=dev)[None].expand(nb, NKC, NKC)
        do = nn.functional.one_hot(db.clamp(min=0), NKC).float()[:, None].expand(nb, NKC, NKC)
        Zs = self.head_b(torch.cat([pooled, mean[:, None].expand(nb, NKC, H), ko, do], -1))
        Zs = Zs * (torch.arange(NKC, device=dev)[None] <= db[:, None])[..., None]
        Zj = torch.zeros(nj, D, device=dev)
        if int(x["n_junc"]):
            Zj = Zj.index_add(0, x["jid"].long()[~onb], self.head_j(h[~onb]))
        return Zs, Zj


class BNeck(nn.Module):
    """一个臂：编码端（Trunk + 瓶颈头）+ 展开网络。"""

    def __init__(self, arm, H=192, layers=4):
        super().__init__()
        self.arm = arm; self.kind, self.d = ARMS[arm]; self.H = H
        self.nest = NEST.get(arm); self.k_use = None          # 嵌套臂：训练随机 k，推理用 k_use（None = 全部 d 维）
        self.expand = Expand(self.kind, self.d, H, layers)
        if self.d:
            self.trunk = Trunk(H, layers)
            self.head = mlp(2 * H, 256, self.d, 3) if self.kind == "tree" else mlp(H, H, self.d, 3)

    def encode(self, x):
        """→ 瓶颈量：整树臂 (d,)；分支臂 (n_branch, k)；T-0 为 None。"""
        if not self.d:
            return None
        h = self.trunk(x)
        if self.kind == "tree":
            return self.head(torch.cat([h.mean(0), h.amax(0)], -1))
        own = x["owner"]; onb = own >= 0; oc = own.clamp(min=0); nb = int(x["n_branch"])
        cnt = torch.zeros(nb, device=h.device).index_add_(0, oc, onb.float())
        mean = torch.zeros(nb, self.H, device=h.device).index_add_(0, oc, h * onb[:, None]) / cnt.clamp(min=1)[:, None]
        return self.head(mean) * (cnt > 0)[:, None]

    def prefix(self, b, k):
        """嵌套臂：只保留前 k 维（其余置 0）。"""
        return b * (torch.arange(self.d, device=b.device) < k).to(b.dtype)

    def forward(self, x):
        b = self.encode(x)
        if self.nest:
            k = self.nest[int(torch.randint(len(self.nest), (1,)))] if self.training else (self.d if self.k_use is None else self.k_use)
            b = self.prefix(b, k)
        return self.expand(x, b) + (b,)

    def n_bottleneck(self, n_branch):
        d = self.d if (not self.nest or self.k_use is None) else self.k_use
        return 0 if not self.d else (d if self.kind == "tree" else d * int(n_branch))


def rng_state():
    import numpy as np, random
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, numpy=np.random.get_state(), py=random.getstate())


def set_rng_state(s):
    import numpy as np, random
    torch.set_rng_state(s["torch"].cpu())                                     # 10-16 修正：map_location 会把随机数状态搬上 GPU，须是 CPU ByteTensor
    if s.get("cuda") is not None:
        torch.cuda.set_rng_state_all([x.cpu() for x in s["cuda"]])
    np.random.set_state(s["numpy"]); random.setstate(s["py"])
