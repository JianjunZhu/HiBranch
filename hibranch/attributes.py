"""Differentiable, branch-aligned control measurements and a code-space update."""
import numpy as np
import torch
NPTS = 16

def inner_points(control, count, interval):
    t = np.linspace(interval[0], interval[1], count)
    weights = np.stack(((1 - t)**3, 3*t*(1 - t)**2, 3*t*t*(1 - t), t**3), axis=-1)
    basis = torch.as_tensor(weights, dtype=control.dtype, device=control.device)
    return torch.einsum("mk,btkc->btmc", basis, control)

def main_bif(gpar):
    """Generation order parent pointer (n + 1,) → (c1, c2) main fork's two child branch positions; no fork → (-1, -1)."""
    gpar = np.asarray(gpar, np.int64); n1 = len(gpar); size = np.ones(n1, np.int64); size[0] = 0
    for j in range(n1 - 1, 0, -1):                                                   # Breadth-first: child after parent
        if gpar[j] > 0:
            size[gpar[j]] += size[j]
    kids = [[] for _ in range(n1)]
    for j in range(1, n1):
        kids[gpar[j]].append(j)
    roots = kids[0]
    if not roots:
        return -1, -1
    v = max(roots, key=lambda r: (size[r], -r))
    while len(kids[v]) == 1:
        v = kids[v][0]
    if len(kids[v]) < 2:
        return -1, -1
    k = sorted(kids[v], key=lambda c: (-size[c], c))
    return int(k[0]), int(k[1])


def attrs_geom(Pl, sb, br, isroot, c12):
    """Pl (B, T, 4, 3) root coordinate system control points, sb (B, T), br / isroot (B, T) bool, c12 (B, 2) long (-1 = none) → dict name → (B,)."""
    f = br.to(Pl.dtype); X = inner_points(Pl, NPTS, (0.0, 1.0))                  # (B, T, m, 3)
    seg = torch.linalg.vector_norm(X[:, :, 1:] - X[:, :, :-1], dim=-1) * f[..., None]  # (B, T, m − 1)
    Lb = seg.sum(-1); length = Lb.sum(1)
    chord = torch.linalg.vector_norm(Pl[:, :, 0] - Pl[:, :, 3], dim=-1) * f
    tort = length / chord.sum(1).clamp_min(1e-6)
    M = 0.5 * (X[:, :, 1:] + X[:, :, :-1]); w = seg.detach()
    W = w.sum((1, 2)).clamp_min(1e-9)
    cen = (w[..., None] * M).sum((1, 2)) / W[:, None]
    size = torch.sqrt(((w * ((M - cen[:, None, None, :]) ** 2).sum(-1)).sum((1, 2)) / W).clamp_min(1e-12))
    rootr = torch.where(isroot, sb, torch.full_like(sb, -1e9)).max(1).values
    B = Pl.shape[0]; ar = torch.arange(B, device=Pl.device); c1 = c12[:, 0].clamp_min(0); c2 = c12[:, 1].clamp_min(0)
    d1 = Pl[ar, c1, 0] - Pl[ar, c1, 3]; d2 = Pl[ar, c2, 0] - Pl[ar, c2, 3]
    cs = (d1 * d2).sum(-1) / (torch.linalg.vector_norm(d1, dim=-1) * torch.linalg.vector_norm(d2, dim=-1)).clamp_min(1e-9)
    ang = torch.rad2deg(torch.acos(cs.clamp(-1 + 1e-6, 1 - 1e-6)))
    ang = torch.where(c12[:, 0] >= 0, ang, torch.full_like(ang, float("nan")))
    return dict(size=size, rootr=rootr, length=length, tort=tort, angle=ang)

def attribute_step(dec, b, x0, em, names, gamma, cap=0.5):
    """x0 (B, T, D) normalized → attribute-guided x0 (same shape). b with e4_tgt (B, k) original target, e4_sd (B, k), e4_c (B, 2)."""
    k = len(names); tgt = b["e4_tgt"].double(); sd = b["e4_sd"].double(); ok = torch.isfinite(tgt)
    if not bool(ok.any()):
        return x0
    gm = torch.zeros(x0.shape[-1], dtype=torch.bool, device=x0.device); gm[:13] = True
    msk = (em.bool() & gm).to(x0.dtype)
    x = x0.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        g = dec(x, b, mode="jump"); A = attrs_geom(g["Pl"], g["sb"], g["br"], g["isroot"], b["e4_c"])
        V = torch.stack([A[n] / sd[:, j] for j, n in enumerate(names)], 1)            # (B, k)
        Gs = []
        for j in range(k):
            vj = torch.where(ok[:, j], V[:, j], torch.zeros_like(V[:, j]))
            gj = torch.autograd.grad(vj.sum(), x, retain_graph=j + 1 < k, allow_unused=True)[0]
            Gs.append((torch.zeros_like(x) if gj is None else gj) * msk)
    G = torch.stack(Gs, 1).flatten(2)                                                # (B, k, N)
    e = torch.where(ok, V.detach() - tgt / sd, torch.zeros_like(tgt))                # (B, k)
    e = torch.nan_to_num(e, nan=0.0)
    G = torch.nan_to_num(G, nan=0.0, posinf=0.0, neginf=0.0)
    GG = G @ G.transpose(1, 2)                                                       # (B, k, k)
    lam = 1e-8 * GG.diagonal(dim1=1, dim2=2).sum(-1).clamp_min(1e-30) / k
    I = torch.eye(k, dtype=GG.dtype, device=GG.device)
    sol = torch.linalg.solve(GG + lam[:, None, None] * I + 1e-30 * I, e[..., None])  # (B, k, 1)
    d = -gamma * (G.transpose(1, 2) @ sol)[..., 0]                           # (B, N)
    d = d.clamp(-cap, cap).reshape(x0.shape)
    return x0 + d
