"""VAEsselSparse network (rewritten according to Section 3 and Implementation Details of arXiv 2605.01382v1; unofficial implementation).

Must be run in conda environment pcgc (MinkowskiEngine 0.5.4, torch 1.13.1). The paper uses TorchSparse++, this implementation uses MinkowskiEngine.

Structure (follow the paper's instructions; for items not specified in the paper, use values listed in outputs/baselines/vaessel/PREREG.md; implement only according to PREREG)
  Encoder stem: 3^3 sparse convolution 1→32 + GN + ReLU (only on foreground voxels) (channel width see PREREG appendix A1: full resolution 32, others 128 / 256)
          Three "residual sparse blocks → stride 2 sparse convolution downsample" (Eq. (1)): Res(32)→Down(32→128), Res(128)→Down(128→256), Res(256)→Down(256→384)
          → bottleneck voxel as token, add 3D sinusoidal positional encoding → 3 sparse window self-attention blocks (384 channels, 8 heads) → LN → two linear layers outputting μ, log σ² (each of dimension c)
  Decoder: Linear c→384 + Positional Encoding → 3 Sparse Window Self-Attention Blocks → LN →
          Three "sparse transpose conv upsample → residual sparse block" (Eq. (4)): Up(384→256)→Res(256), Up(256→128)→Res(128), Up(128→32)→Res(32)
          → 1×1×1 sparse convolution yields occupancy logit
          Upsampling uses MinkowskiGenerativeConvolutionTranspose (generates all 2³ child coordinates per coordinate, no pruning), so the evaluation coordinates at full resolution
          = all voxels within the r_s³ block corresponding to each bottleneck coordinate; ground truth foreground must be contained within it (bottleneck coordinate = foreground coordinate quantized by r_s).
  Residual block: y = ReLU(GN(conv3³(x))); y = GN(conv3³(y)); out = ReLU(x + y)
  GN per case, per group (8 groups) compute mean and variance over all active voxels in this case (sparse version of GroupNorm)
  Attention, non-overlapping 3D window (window side length W bottleneck cells), second block window shifted by W/2 (Swin-style); bucketized and padded by token count within window, then apply standard multi-head attention
          (PyTorch 1.13 does not have scaled_dot_product_attention. Pre-LN, MLP expansion by 4 times, GELU, no dropout.
  Positional encoding: bottleneck integer coordinates q (= voxel coordinates / r_s), 64 frequencies per axis of sin, cos at 1/10000^(k/64), concatenated into 384-dimensional (same as TRELLIS absolute positional encoding).
"""
import math

import torch
import torch.nn as nn
import MinkowskiEngine as ME


def _st(F, like):
    return ME.SparseTensor(F, coordinate_map_key=like.coordinate_map_key, coordinate_manager=like.coordinate_manager)


def onehot_batch(b, B):
    """[N] batch index → [N, B] float one-hot matrix. Use it for per-case summation and filling via matrix multiplication:
    index_add_ / Reverse advanced indexing will add millions of atomic rows to B×G positions, causing severe contention (measured reverse step takes 15 s)."""
    return torch.zeros(len(b), B, device=b.device, dtype=torch.float32).scatter_(1, b[:, None], 1.0)


class SGN(nn.Module):
    """Sparse GroupNorm: statistics per case (coordinate column 0 is batch index), per group."""
    def __init__(self, C, G=8, eps=1e-5):
        super().__init__()
        assert C % G == 0
        self.G, self.eps = G, eps
        self.weight = nn.Parameter(torch.ones(C)); self.bias = nn.Parameter(torch.zeros(C))

    def forward(self, x):
        F = x.F; b = x.C[:, 0].long(); N, C = F.shape; G = self.G; B = int(b.max()) + 1
        O = onehot_batch(b, B)
        Fg = F.view(N, G, C // G)
        cnt = O.sum(0).clamp_min(1) * (C // G)                               # [B]
        mean = (O.t() @ Fg.sum(-1)) / cnt[:, None]                           # [B, G]
        xc = Fg - (O @ mean)[:, :, None]
        var = (O.t() @ (xc * xc).sum(-1)) / cnt[:, None]
        out = (xc * (O @ torch.rsqrt(var + self.eps))[:, :, None]).view(N, C) * self.weight + self.bias
        return _st(out, x)


def relu(x):
    return _st(torch.relu(x.F), x)


class Res(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.c1 = ME.MinkowskiConvolution(C, C, kernel_size=3, stride=1, dimension=3)
        self.n1 = SGN(C)
        self.c2 = ME.MinkowskiConvolution(C, C, kernel_size=3, stride=1, dimension=3)
        self.n2 = SGN(C)

    ckpt = False                                                             # §82.42.61: Re-calculate activation during training (memory-saving only; coordinates unchanged, forward computation identical)

    def _body(self, F, x):
        xx = _st(F, x)
        y = relu(self.n1(self.c1(xx)))
        y = self.n2(self.c2(y))
        return torch.relu(F + y.F)

    def forward(self, x):
        if self.ckpt and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return _st(checkpoint(self._body, x.F, x, use_reentrant=False), x)
        return _st(self._body(x.F, x), x)


class Down(nn.Module):
    def __init__(self, Ci, Co):
        super().__init__()
        self.c = ME.MinkowskiConvolution(Ci, Co, kernel_size=2, stride=2, dimension=3); self.n = SGN(Co)

    def forward(self, x):
        return relu(self.n(self.c(x)))


class Up(nn.Module):
    def __init__(self, Ci, Co):
        super().__init__()
        self.c = ME.MinkowskiGenerativeConvolutionTranspose(Ci, Co, kernel_size=2, stride=2, dimension=3); self.n = SGN(Co)

    def forward(self, x):
        return relu(self.n(self.c(x)))


def sincos_pe(q, dim=384):
    """q: [N, 3] float grid coordinates → [N, dim]. Each axis has dim/6 frequencies."""
    fd = dim // 6
    freqs = 1.0 / (10000.0 ** (torch.arange(fd, device=q.device, dtype=torch.float32) / fd))
    a = q[:, :, None].float() * freqs                                # N, 3, fd
    return torch.cat([a.sin(), a.cos()], -1).reshape(q.shape[0], -1)


def window_groups(b, q, W, shift):
    """Group by window: return [(idx [nW, L] long, valid [nW, L] bool), ...], L is power-of-2 bucketed (windows in same bucket padded to same length)."""
    w = torch.div(q + shift, W, rounding_mode="floor")
    key = torch.cat([b[:, None], w], 1)
    _, inv = torch.unique(key, dim=0, return_inverse=True)
    nW = int(inv.max()) + 1
    counts = torch.bincount(inv, minlength=nW)
    inv_s, order = torch.sort(inv, stable=True)
    starts = torch.cumsum(counts, 0) - counts
    pos = torch.arange(len(inv), device=b.device) - starts[inv_s]
    lp = (2 ** torch.ceil(torch.log2(counts.float().clamp_min(1)))).long()  # Pad length per window
    out = []
    for L in torch.unique(lp).tolist():
        sel = torch.nonzero(lp == L).squeeze(1)
        row = torch.full((nW,), -1, dtype=torch.long, device=b.device); row[sel] = torch.arange(len(sel), device=b.device)
        m = lp[inv_s] == L
        idx = torch.zeros(len(sel), L, dtype=torch.long, device=b.device)
        valid = torch.zeros(len(sel), L, dtype=torch.bool, device=b.device)
        r, p = row[inv_s[m]], pos[m]
        idx[r, p] = order[m]; valid[r, p] = True
        out.append((idx, valid))
    return out


class WinAttn(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h, self.d = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim); self.proj = nn.Linear(dim, dim)

    def forward(self, x, groups):
        N, C = x.shape
        qkv = self.qkv(x)
        res, perm = [], []
        for idx, valid in groups:
            nW, L = idx.shape
            t = qkv[idx].view(nW, L, 3, self.h, self.d).permute(2, 0, 3, 1, 4)     # 3, nW, h, L, d
            att = torch.matmul(t[0], t[1].transpose(-1, -2)) * (self.d ** -0.5)
            att = att.masked_fill(~valid[:, None, None, :], float("-inf")).softmax(-1)
            o = torch.matmul(att, t[2]).permute(0, 2, 1, 3).reshape(nW, L, C)
            res.append(o[valid]); perm.append(idx[valid])
        res, perm = torch.cat(res), torch.cat(perm)
        return self.proj(res[torch.argsort(perm)])                        # Each token appears exactly once: placed back in original order


class Block(nn.Module):
    def __init__(self, dim, heads, shift):
        super().__init__()
        self.shift = shift
        self.ln1 = nn.LayerNorm(dim); self.attn = WinAttn(dim, heads)
        self.ln2 = nn.LayerNorm(dim); self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, groups):
        x = x + self.attn(self.ln1(x), groups[self.shift])
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    def __init__(self, dim=384, heads=8, depth=3, window=8):
        super().__init__()
        self.W = window
        self.blocks = nn.ModuleList([Block(dim, heads, shift=(i % 2 == 1)) for i in range(depth)])
        self.ln = nn.LayerNorm(dim)

    def forward(self, t, b, q):
        groups = {False: window_groups(b, q, self.W, 0), True: window_groups(b, q, self.W, self.W // 2)}
        for blk in self.blocks:
            t = blk(t, groups)
        return self.ln(t)


class VAEsselSparse(nn.Module):
    def __init__(self, c=2, widths=(32, 128, 256), dim=384, heads=8, depth_enc=3, depth_dec=3, window=8, down4=False, extra=None):
        super().__init__()
        self.c, self.dim, self.widths = c, dim, tuple(widths)
        w0, w1, w2 = widths
        self.down4 = down4
        # extra = additional levels beyond three downsampling steps of 2; default is down4 (0 or 1 level), matching old checkpoint names exactly (§82.42.61: r_s = 8·2^extra)
        self.n_extra = int(extra) if extra is not None else (1 if down4 else 0)
        self.rs = 8 * 2 ** self.n_extra                                      # 4/3 step size 2 downsample (§82.42.26 4K tier)
        # encoder
        self.stem = ME.MinkowskiConvolution(1, w0, kernel_size=3, stride=1, dimension=3); self.stem_n = SGN(w0)
        self.e0, self.d0 = Res(w0), Down(w0, w1)
        self.e1, self.d1 = Res(w1), Down(w1, w2)
        self.e2, self.d2 = Res(w2), Down(w2, dim)
        for k in range(self.n_extra):
            setattr(self, f"e{3 + k}", Res(dim)); setattr(self, f"d{3 + k}", Down(dim, dim))
        self.enc_tf = Transformer(dim, heads, depth_enc, window)
        self.mu = nn.Linear(dim, c); self.logvar = nn.Linear(dim, c)
        # decoder
        self.z_in = nn.Linear(c, dim)
        self.dec_tf = Transformer(dim, heads, depth_dec, window)
        for k in range(self.n_extra):
            setattr(self, f"u{3 + k}", Up(dim, dim)); setattr(self, f"r{3 + k}", Res(dim))
        self.u2, self.r2 = Up(dim, w2), Res(w2)
        self.u1, self.r1 = Up(w2, w1), Res(w1)
        self.u0, self.r0 = Up(w1, w0), Res(w0)
        self.head = ME.MinkowskiConvolution(w0, 1, kernel_size=1, stride=1, bias=True, dimension=3)

    def encode(self, x):
        """x: foreground voxel SparseTensor (feature constant 1) → (bottleneck SparseTensor, μ, log σ²)."""
        h = relu(self.stem_n(self.stem(x)))
        h = self.d0(self.e0(h)); h = self.d1(self.e1(h)); h = self.d2(self.e2(h))
        for k in range(self.n_extra):
            h = getattr(self, f"d{3 + k}")(getattr(self, f"e{3 + k}")(h))
        C = h.C; b = C[:, 0].long(); q = torch.div(C[:, 1:], self.rs, rounding_mode="floor")
        t = self.enc_tf(h.F + sincos_pe(q, self.dim), b, q)
        return h, self.mu(t), self.logvar(t).clamp(-30.0, 20.0)

    def decode(self, z, like):
        """z: [N, c], like: bottleneck coordinates (tensor_stride = r_s) of SparseTensor → full-resolution occupancy logit of SparseTensor."""
        C = like.C; b = C[:, 0].long(); q = torch.div(C[:, 1:], self.rs, rounding_mode="floor")
        u = self.dec_tf(self.z_in(z) + sincos_pe(q, self.dim), b, q)
        y = _st(u, like)
        for k in reversed(range(self.n_extra)):
            y = getattr(self, f"r{3 + k}")(getattr(self, f"u{3 + k}")(y))
        y = self.r2(self.u2(y)); y = self.r1(self.u1(y)); y = self.r0(self.u0(y))
        return self.head(y)

    def enable_dec_ckpt(self):
        """§82.44.61: During training of each residual block at the decoding end, recompute activations (recompute forward values during backward pass, do not store intermediate activations). Parameters, state_dict, and forward computation values remain unchanged."""
        for k in [0, 1, 2] + [3 + j for j in range(self.n_extra)]:
            getattr(self, f"r{k}").ckpt = True

    def forward(self, x, sample=True):
        h, mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample else mu
        return self.decode(z, h), mu, logvar, h


def latent_tensor(q_list, z_list, rs, device):
    """Reconstruct bottleneck as SparseTensor: q_list are bottleneck grid coordinates [N_i, 3] (integers), z_list are [N_i, c]."""
    coords = ME.utils.batched_coordinates([torch.as_tensor(q, dtype=torch.int32) * rs for q in q_list], dtype=torch.int32, device=device)
    feats = torch.cat([torch.as_tensor(z, dtype=torch.float32) for z in z_list]).to(device)
    return ME.SparseTensor(feats, coordinates=coords, tensor_stride=rs, device=device)


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))
