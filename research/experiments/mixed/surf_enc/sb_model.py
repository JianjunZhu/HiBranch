#!/usr/bin/env python3
"""§82.42.49 Bottlenecked surface layer (hypernetwork-style, unquantized version): network.

  Encoding end (used only during encoding): Trunk (same trunk as encoder in §82.42.41: observation tensor + pose scalar features → 192-dimensional token, 4-layer spatial neighbor message passing) → bottleneck head
     Whole-tree arm T-d: z = MLP([mean of token, element-wise max of token]) ∈ R^d  (d = 0 implies no encoding end, no per-case surface parameters)
     Branch arm B-k: u_b = MLP(mean of anchor token of branch b itself) ∈ R^k / branch (u_b = 0 if branch has no anchor; no additional split)
  Shared expanded network Expand (decoder): input = station feature only dependent on decoded geometry (7D anchor features, t, suturing flag, log(r/voxel), voxel spacing ratio, one-hot of d_b) + bottleneck quantity
     position_token = MLP(geometry_features) + Linear(bottleneck_amount) (whole_arm: z broadcasted to all positions; branch_arm: u_b added to the anchor of the branch, seam anchor set to 0)
     → 4 layers of identical message passing → LayerNorm followed by another Linear (bottleneck size) → identical branch head / fork head as in §82.42.41
     → Continuous code in the same format as ③ (Zs (n_branch, 4, 8), Zj (max(n_junc, 1), 8)); zero initialization at the last layer.
  Then connect to existing readout network (jointly fine-tuned). Six-armed structure identical except for bottleneck.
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
        "B8": ("branch", 8), "B16": ("branch", 16), "B32": ("branch", 32)}     # §82.42.51: Branch count scanning (same as B4 except for k)
ARMS.update({"R12_B3": ("branch", 3), "R12_B8": ("branch", 8), "R12_B16": ("branch", 16)})   # Addendum 1: Additive bottleneck on R12 geometry base (structural equivalent to B-k)
# §82.42.65: R12n-s geometry base of B final arm; Bnest = prefix nesting (during training, randomly select k dimensions per tree, retain only top k; during inference, truncate according to k_use)
ARMS.update({"R12s_B3": ("branch", 3), "R12s_B8": ("branch", 8), "R12s_B16": ("branch", 16), "R12s_Bnest": ("branch", 16)})
NEST = {"R12s_Bnest": (0, 1, 2, 3, 4, 6, 8, 12, 16)}
ARMS.update({"R12s_B2": ("branch", 2), "R12s_B4": ("branch", 4)})   # §82.42.79: tier changed to k = 2 / 4 / 8 / 16 (structure same as R12s_B3 / B8 / B16)
ARMS.update({"R12s_B0": ("branch", 0)})   # User 10-24 "added k=0": no surface code, surface fully given by shared network geometry (structure same as R12s_B2, no encoded ends)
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
    """Trunk of the encoder (se_model.Encoder remove output head; same inputs, same layers)."""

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
        """Bottleneck volume → (n, d) per station. Whole tree arm: broadcast; branch arm: by owner, seam anchor to 0."""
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
    """one arm: encoded end (Trunk + neck head) + expansion network."""

    def __init__(self, arm, H=192, layers=4):
        super().__init__()
        self.arm = arm; self.kind, self.d = ARMS[arm]; self.H = H
        self.nest = NEST.get(arm); self.k_use = None          # Nested arm: training random k, inference uses k_use (None = all d-dimensional)
        self.expand = Expand(self.kind, self.d, H, layers)
        if self.d:
            self.trunk = Trunk(H, layers)
            self.head = mlp(2 * H, 256, self.d, 3) if self.kind == "tree" else mlp(H, H, self.d, 3)

    def encode(self, x):
        """→ Bottleneck amount: whole tree arm (d,), branch arm (n_branch, k); T-0 is None."""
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
        """Nested arm: keep only the first k dimensions (set the rest to 0)."""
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
    torch.set_rng_state(s["torch"].cpu())                                     # 10-16 Fix: map_location moves random state to GPU, must be CPU ByteTensor
    if s.get("cuda") is not None:
        torch.cuda.set_rng_state_all([x.cpu() for x in s["cuda"]])
    np.random.set_state(s["numpy"]); random.setstate(s["py"])
