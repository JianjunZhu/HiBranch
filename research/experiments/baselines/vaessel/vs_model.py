"""VAEsselSparse 网络（按论文 arXiv 2605.01382v1 第 3 节与 Implementation Details 重写；非官方实现）。

须在 conda 环境 pcgc 中运行（MinkowskiEngine 0.5.4，torch 1.13.1）。论文用的是 TorchSparse++，本实现用 MinkowskiEngine。

结构（论文给的照做；论文没给的取值写在 outputs/baselines/vaessel/PREREG.md，这里只按 PREREG 实现）
  编码器  stem：3³ 稀疏卷积 1→32 + GN + ReLU（只在前景体素上）（通道宽度见 PREREG 追加 A1：全分辨率 32，其余 128 / 256）
          三个「残差稀疏块 → 步长 2 稀疏卷积下采样」（式 (1)）：Res(32)→Down(32→128)，Res(128)→Down(128→256)，Res(256)→Down(256→384)
          → 瓶颈体素当 token，加 3D 坐标正弦位置编码 → 3 个稀疏窗口自注意力块（384 通道、8 头）→ LN → 两个线性层给出 μ、log σ²（各 c 维）
  解码器  线性 c→384 + 位置编码 → 3 个稀疏窗口自注意力块 → LN →
          三个「稀疏转置卷积上采样 → 残差稀疏块」（式 (4)）：Up(384→256)→Res(256)，Up(256→128)→Res(128)，Up(128→32)→Res(32)
          → 1×1×1 稀疏卷积给出占据 logit
          上采样用 MinkowskiGenerativeConvolutionTranspose（每个坐标生成全部 2³ 个子坐标、不剪枝），所以全分辨率的求值坐标
          = 每个瓶颈坐标对应的 r_s³ 块内的全部体素；真值前景必在其中（瓶颈坐标 = 前景坐标按 r_s 量化）。
  残差块  y = ReLU(GN(conv3³(x)))；y = GN(conv3³(y))；out = ReLU(x + y)
  GN      逐例、逐组（8 组）在该例全部活跃体素上求均值方差（稀疏版 GroupNorm）
  注意力  非重叠 3D 窗口（窗口边长 W 个瓶颈格），第 2 个块窗口平移 W/2（Swin 式）；按窗口内 token 数分桶补齐后做普通多头注意力
          （torch 1.13 没有 scaled_dot_product_attention）。pre-LN，MLP 扩张 4 倍、GELU，无 dropout。
  位置编码  瓶颈格整数坐标 q（= 体素坐标 / r_s），每轴 64 个频率 1/10000^(k/64) 的 sin、cos，三轴拼成 384 维（TRELLIS 的绝对位置编码同式）。
"""
import math

import torch
import torch.nn as nn
import MinkowskiEngine as ME


def _st(F, like):
    return ME.SparseTensor(F, coordinate_map_key=like.coordinate_map_key, coordinate_manager=like.coordinate_manager)


def onehot_batch(b, B):
    """[N] 批下标 → [N, B] 浮点独热矩阵。逐例求和与回填都用它做矩阵乘：
    index_add_ / 高级索引的反向会把几百万行原子加到 B×G 个位置上，争用极重（实测一步反向 15 s）。"""
    return torch.zeros(len(b), B, device=b.device, dtype=torch.float32).scatter_(1, b[:, None], 1.0)


class SGN(nn.Module):
    """稀疏 GroupNorm：统计量逐例（坐标第 0 列为批下标）、逐组。"""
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

    ckpt = False                                                             # §82.42.61：训练时激活重算（只省显存；坐标不变，前向同式）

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
    """q：[N, 3] 浮点格坐标 → [N, dim]。每轴 dim/6 个频率。"""
    fd = dim // 6
    freqs = 1.0 / (10000.0 ** (torch.arange(fd, device=q.device, dtype=torch.float32) / fd))
    a = q[:, :, None].float() * freqs                                # N, 3, fd
    return torch.cat([a.sin(), a.cos()], -1).reshape(q.shape[0], -1)


def window_groups(b, q, W, shift):
    """按窗口分组：返回 [(idx [nW, L] long, valid [nW, L] bool), …]，L 取 2 的幂分桶（同桶窗口补齐到同长）。"""
    w = torch.div(q + shift, W, rounding_mode="floor")
    key = torch.cat([b[:, None], w], 1)
    _, inv = torch.unique(key, dim=0, return_inverse=True)
    nW = int(inv.max()) + 1
    counts = torch.bincount(inv, minlength=nW)
    inv_s, order = torch.sort(inv, stable=True)
    starts = torch.cumsum(counts, 0) - counts
    pos = torch.arange(len(inv), device=b.device) - starts[inv_s]
    lp = (2 ** torch.ceil(torch.log2(counts.float().clamp_min(1)))).long()  # 每窗口补齐长度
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
        return self.proj(res[torch.argsort(perm)])                        # 每个 token 恰出现一次：按原次序放回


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
        # extra = 在三次步长 2 下采样之外再加几级（§82.42.61：r_s = 8·2^extra）；缺省按 down4（0 或 1 级），与旧检查点逐名相同
        self.n_extra = int(extra) if extra is not None else (1 if down4 else 0)
        self.rs = 8 * 2 ** self.n_extra                                      # 四次/三次步长 2 下采样（§82.42.26 4K 档）
        # 编码器
        self.stem = ME.MinkowskiConvolution(1, w0, kernel_size=3, stride=1, dimension=3); self.stem_n = SGN(w0)
        self.e0, self.d0 = Res(w0), Down(w0, w1)
        self.e1, self.d1 = Res(w1), Down(w1, w2)
        self.e2, self.d2 = Res(w2), Down(w2, dim)
        for k in range(self.n_extra):
            setattr(self, f"e{3 + k}", Res(dim)); setattr(self, f"d{3 + k}", Down(dim, dim))
        self.enc_tf = Transformer(dim, heads, depth_enc, window)
        self.mu = nn.Linear(dim, c); self.logvar = nn.Linear(dim, c)
        # 解码器
        self.z_in = nn.Linear(c, dim)
        self.dec_tf = Transformer(dim, heads, depth_dec, window)
        for k in range(self.n_extra):
            setattr(self, f"u{3 + k}", Up(dim, dim)); setattr(self, f"r{3 + k}", Res(dim))
        self.u2, self.r2 = Up(dim, w2), Res(w2)
        self.u1, self.r1 = Up(w2, w1), Res(w1)
        self.u0, self.r0 = Up(w1, w0), Res(w0)
        self.head = ME.MinkowskiConvolution(w0, 1, kernel_size=1, stride=1, bias=True, dimension=3)

    def encode(self, x):
        """x：前景体素的 SparseTensor（特征恒为 1）→ (瓶颈 SparseTensor, μ, log σ²)。"""
        h = relu(self.stem_n(self.stem(x)))
        h = self.d0(self.e0(h)); h = self.d1(self.e1(h)); h = self.d2(self.e2(h))
        for k in range(self.n_extra):
            h = getattr(self, f"d{3 + k}")(getattr(self, f"e{3 + k}")(h))
        C = h.C; b = C[:, 0].long(); q = torch.div(C[:, 1:], self.rs, rounding_mode="floor")
        t = self.enc_tf(h.F + sincos_pe(q, self.dim), b, q)
        return h, self.mu(t), self.logvar(t).clamp(-30.0, 20.0)

    def decode(self, z, like):
        """z：[N, c]，like：瓶颈坐标（tensor_stride = r_s）的 SparseTensor → 全分辨率占据 logit 的 SparseTensor。"""
        C = like.C; b = C[:, 0].long(); q = torch.div(C[:, 1:], self.rs, rounding_mode="floor")
        u = self.dec_tf(self.z_in(z) + sincos_pe(q, self.dim), b, q)
        y = _st(u, like)
        for k in reversed(range(self.n_extra)):
            y = getattr(self, f"r{3 + k}")(getattr(self, f"u{3 + k}")(y))
        y = self.r2(self.u2(y)); y = self.r1(self.u1(y)); y = self.r0(self.u0(y))
        return self.head(y)

    def enable_dec_ckpt(self):
        """§82.42.61：解码端各残差块训练时做激活重算（反向时重算前向，不存中间激活）。参数、state_dict、前向数值不变。"""
        for k in [0, 1, 2] + [3 + j for j in range(self.n_extra)]:
            getattr(self, f"r{k}").ckpt = True

    def forward(self, x, sample=True):
        h, mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample else mu
        return self.decode(z, h), mu, logvar, h


def latent_tensor(q_list, z_list, rs, device):
    """从存下的潜码重建瓶颈 SparseTensor：q_list 为每例瓶颈格坐标 [N_i, 3]（整数），z_list 为 [N_i, c]。"""
    coords = ME.utils.batched_coordinates([torch.as_tensor(q, dtype=torch.int32) * rs for q in q_list], dtype=torch.int32, device=device)
    feats = torch.cat([torch.as_tensor(z, dtype=torch.float32) for z in z_list]).to(device)
    return ME.SparseTensor(feats, coordinates=coords, tensor_stride=rs, device=device)


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))
