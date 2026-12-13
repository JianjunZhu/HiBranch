"""Branch-indexed surface encoder, latent expansion and continuous field readout."""
import torch
import torch.nn as nn
from . import observations as SC

ARMS = {f"R12s_B{k}": ("branch", k) for k in (2, 4, 8, 16)}
NEST = {}
NKC, D = 4, 8
N_GEO = 19


def mlp(i, h, o, n=2):
    L = []; d = i
    for _ in range(n - 1):
        L += [nn.Linear(d, h), nn.GELU()]; d = h
    return nn.Sequential(*L, nn.Linear(d, o))


class MP(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.msg = mlp(H + 7, H, H); self.upd = mlp(3 * H, H, H); self.n1 = nn.LayerNorm(H); self.n2 = nn.LayerNorm(H)

    def forward(self, h, nn_idx, e):
        hn = self.n1(h); m = self.msg(torch.cat([hn[nn_idx], e], -1))                 # (n, k, H)
        return h + self.upd(torch.cat([hn, m.mean(1), m.amax(1)], -1)), None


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
    """Surface encoder trunk with circular convolutions and spatial message passing."""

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


class Gen(nn.Module):
    """(optional per-tree code, anchor descriptor) -> per-anchor latent. code_dim=0 is allowed."""

    def __init__(self, code_dim, feat_dim, latent_dim, hidden=128, layers=4):
        super().__init__()
        self.code_dim = code_dim
        dims = [code_dim + feat_dim] + [hidden] * (layers - 1) + [latent_dim]
        mods = []
        for i in range(len(dims) - 1):
            mods.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                mods.append(nn.SiLU())
        self.net = nn.Sequential(*mods)

    def forward(self, code, feat):
        if self.code_dim == 0:
            return self.net(feat)
        return self.net(torch.cat([code.expand(feat.shape[0], -1), feat], -1))


class Decoder(nn.Module):
    """Shared local decoder: (latent, normalised offset) -> SDF in units of the patch radius."""

    def __init__(self, latent_dim, hidden=64, layers=3):
        super().__init__()
        dims = [latent_dim + 3] + [hidden] * (layers - 1) + [1]
        mods = []
        for i in range(len(dims) - 1):
            mods.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                mods.append(nn.SiLU())
        self.net = nn.Sequential(*mods)

    def forward(self, z, off):
        return self.net(torch.cat([z, off], dim=-1)).squeeze(-1)


def blend_sel(z, dec, idx, wgt, off, rad):
    """shape_readout.blend_sel original formula."""
    m = idx >= 0
    zi = torch.index_select(z, 0, idx.clamp(min=0).reshape(-1)).reshape(*idx.shape, z.shape[1])
    phi = dec(zi, off) * rad; w = wgt * m
    return (w * phi).sum(-1) / w.sum(-1).clamp(min=1e-12)


def latent(gen, x, Zs, Zj):
    """shape_readout.Tree.latent original formula."""
    own = x["owner"]; onb = own >= 0
    res_br = torch.einsum("nk,nkd->nd", x["B"], Zs[own.clamp(min=0)])
    return gen(None, x["F"]) + torch.where(onb[:, None], res_br, Zj[x["jid"].clamp(min=0)])
