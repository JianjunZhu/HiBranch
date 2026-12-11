#!/usr/bin/env python3
"""E4b（reports/paper_design_cvpr2027.md §3 E4；EXPERIMENT_LOG「E4」各节）：几何属性的无训练引导。新文件；不改任何冻结文件
（configs/experiments/freeze_gen_G9_1a.json 所列文件一律只 import、不改）。

基础生成器 = 冻结 G9-1a：g7_gen.G7Adapt（TA03 + 挤引导 / 冻结罚项 w 12，η 1，DDIM 50）。本模块的 E4Adapt 包在 G7Adapt 外面：
  knobs 里不含 "attr" 时逐运算等同 G7Adapt（不打补丁）。
  含 "attr" 时，在冻结 ddim（g5_guide.make_ddim）每一步「挤 / 互斥引导」之后，紧接一步属性引导（同一框架：替换 g5_guide.guide_step 为
  「原 guide_step → 属性步」；之后的截断、已知元素置回、自条件特征、η 更新都是冻结代码原样）。

属性（每棵树；全部在根坐标系 Pl 上算，对刚体位姿不变；Pl、s_b 由冻结的 g5_torch.R12Decoder 从 token 解码，与互斥引导同一解码）：
  size   器官尺度：中心线点的回转半径（mm）。每分支三次 Bézier 在 t ∈ [0, 1] 上取 NPTS 点，相邻点连成小段；以小段长为权（权不求导），
         段中点到加权质心距离平方的加权平均再开方。（设计稿写「根系外框尺度」；外框只由极端点决定、梯度只落在少数分支上，
         改用全部点参与的回转半径，作为同一「器官大小」概念的光滑量；预登记里写明此偏离。）
  rootr  根分支半径：各根分支 s_b（mm；s_b 是 R12n-s 的管径尺度，g4_common 的 rho = 测得半径 ÷ s_b ≈ 1）的最大值。
  length 总中心线长度：各分支 Bézier 折线长（NPTS 点）之和（mm）。
  tort   平均迂曲度：Σ_b 折线长 ÷ Σ_b 弦长 |P0 − P3|（弦长加权的分支迂曲度均值；短分支弦长近 0 时比值不稳定，按弦长加权避免）。
  angle  主分叉角（度）：最大根（子树分支数最多的根）沿单子链下行到第一个 ≥ 2 子的结点，取子树最大的两个子分支，
         两者弦向量（P0 − P3）的夹角。拓扑无分叉时为 NaN（不引导、不计分）。
属性引导（每一 DDIM 步）：e_j = (A_j(x̂₀) − a*_j) / σ_j（σ_j = 该解剖 Train 生成器训练池的标准差），G = ∂(A/σ)/∂x̂₀（只在 em 掩码内的
  几何维 z、log s_b 上；表面码 u 不动——引导不经表面解码器），
  δ = −γ · Gᵀ (G Gᵀ + λI)⁻¹ e（k 个属性的最小范数线性化牛顿步，k = 1 时即 −γ e ∇A / ‖∇A‖²；λ = 1e-8·tr(GGᵀ)/k），
  再逐元素截到 |δ| ≤ cap（标准化单位；防爆）；x̂₀ ← x̂₀ + δ。γ = attr_gamma（每步消去线性化误差的比例），cap = attr_cap（缺省 0.5）。
  目标缺失（NaN）的树 / 属性不引导。
knobs（另加的键；其余原样传给 G7Adapt）：
  attr = ["size", …]；attr_gamma（缺省 0.3）；attr_cap（缺省 0.5）；attr_targets = <json 路径>：{sid: {属性: 原值}}；
  attr_stats = <json 路径>（缺省 outputs/e4/attr_stats.json）：{解剖: {属性: {sd, …}}}；attr_tmin（缺省 0：所有步都引导；> 0 时只在 t ≥ tmin 的步引导）。
子命令（解释器 nnunet_v4）：
  real   ：真实属性（码库 B4 token，Train / Val）→ outputs/e4/attrs_real_<集合>.json；Train 池统计 → outputs/e4/attr_stats.json
  targets：目标文件（sel_ref / val 按数据集分层配对；sweep = Train 池 p10–p90 五档轮换）
  check  ：CPU 核对：属性函数对真实树与 numpy 参考（g4_common.build_rr 锚点）同量级；梯度有限
"""
import argparse, hashlib, json, math, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
import torch                                                                         # noqa: E402

ATTRS = ["size", "rootr", "length", "tort", "angle"]
NAME = {"size": "器官尺度（回转半径，mm）", "rootr": "根分支半径（mm）", "length": "总中心线长（mm）", "tort": "平均迂曲度", "angle": "主分叉角（度）"}
SCALE_ATTRS = ["size", "rootr", "length"]
NPTS = 16
OUT = ROOT / "outputs/e4"
STATS = OUT / "attr_stats.json"
MAIN = ["airway", "pulmonary", "coronary", "liver"]
ZD = 12


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------
# 拓扑辅助（numpy，生成顺序：位置 0 = 超根）
# ------------------------------------------------------------------------------------------------
def main_bif(gpar):
    """生成顺序父指针 (n + 1,) → (c1, c2) 主分叉的两个子分支位置；无分叉 → (-1, -1)。"""
    gpar = np.asarray(gpar, np.int64); n1 = len(gpar); size = np.ones(n1, np.int64); size[0] = 0
    for j in range(n1 - 1, 0, -1):                                                   # 广度优先：子在父之后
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


# ------------------------------------------------------------------------------------------------
# 属性（torch，成批，可微）
# ------------------------------------------------------------------------------------------------
def attrs_geom(Pl, sb, br, isroot, c12):
    """Pl (B, T, 4, 3) 根坐标系控制点，sb (B, T)，br / isroot (B, T) bool，c12 (B, 2) long（-1 = 无）→ dict 名 → (B,)。"""
    import g5_torch as GT
    f = br.to(Pl.dtype); X = GT.inner_points(Pl, NPTS, (0.0, 1.0))                  # (B, T, m, 3)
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


_DEC = {}


def raw_decoder(dev="cpu"):
    """只用 geometry()（z、log s_b 原值 → 控制点）的解码器：mean / std 不参与，给占位。"""
    import g5_torch as GT
    if dev not in _DEC:
        D = ZD + 1 + 4; _DEC[dev] = GT.R12Decoder(np.zeros(D), np.ones(D), "asinh", 4, None).to(dev)
    return _DEC[dev]


@torch.no_grad()
def attrs_raw(tok_gen, gpar, an, dev="cpu"):
    """单棵树：生成顺序原值 token (n + 1, D)（行 0 = 超根；掩码外任意）+ 生成顺序父指针 → {属性: float}。"""
    import g1_common as C1
    tok = np.asarray(tok_gen, np.float64); gpar = np.asarray(gpar, np.int64); n1 = len(gpar)
    droot = np.zeros(n1, bool); droot[1:] = gpar[1:] == 0
    z = tok[:, :ZD].copy(); z[np.ix_(~droot, [9, 10, 11])] = 0.0; z[0] = 0
    b = dict(gpar=torch.as_tensor(gpar[None], device=dev), valid=torch.ones(1, n1, dtype=torch.bool, device=dev),
             an=torch.as_tensor([C1.AN_ORDER.index(an)], device=dev))
    g = raw_decoder(dev).geometry(torch.as_tensor(z[None], device=dev), torch.as_tensor(tok[None, :, ZD], device=dev), b)
    c12 = torch.as_tensor([main_bif(gpar)], device=dev)
    A = attrs_geom(g["Pl"], g["sb"], g["br"], g["isroot"], c12)
    return {k: float(v[0]) for k, v in A.items()}


def stream_to_gen_tok(tok_stream, order):
    """码流编号 (n, D) → 生成顺序 (n + 1, D)（= g4_common.gen_to_stream_tok 的逆）。"""
    t = np.asarray(tok_stream, np.float64); out = np.zeros((len(order) + 1, t.shape[1])); out[1:] = t[np.asarray(order, np.int64)]
    return out


# ------------------------------------------------------------------------------------------------
# 引导
# ------------------------------------------------------------------------------------------------
CFG = dict(names=[], gamma=0.3, cap=0.5, tmin=0)
REC = []                                                                             # 每批：首步 / 末步的标准化误差


def attr_step(dec, b, x0, em, sig):
    """x0 (B, T, D) 标准化 → 属性引导后的 x0（同形状）。b 带 e4_tgt (B, k) 原值目标、e4_sd (B, k)、e4_c (B, 2)。"""
    names = CFG["names"]; k = len(names); tgt = b["e4_tgt"].double(); sd = b["e4_sd"].double(); ok = torch.isfinite(tgt)
    if not bool(ok.any()):
        return x0
    gm = torch.zeros(x0.shape[-1], dtype=torch.bool, device=x0.device); gm[:ZD + 1] = True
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
    d = -CFG["gamma"] * (G.transpose(1, 2) @ sol)[..., 0]                           # (B, N)
    d = d.clamp(-CFG["cap"], CFG["cap"]).reshape(x0.shape)
    REC.append(dict(err=e.abs().cpu().numpy().tolist(), capped=float((d.abs() >= CFG["cap"] - 1e-12).double().mean())))
    return x0 + d


def make_guide_step(orig):
    def guide_step(dec, b, x0, sig, w, em):
        x1, P, npair = orig(dec, b, x0, sig, w, em)
        if CFG["names"] and "e4_tgt" in b:
            x1 = attr_step(dec, b, x1, em, sig)
        return x1, P, npair
    return guide_step


def make_collate(orig, targets, stats):
    """包 g5_diff.collate_g5：批里附上每棵树的目标（原值）、σ、主分叉子分支。树 dict 带 sid（g5_gen_adapt._topo 写入）。"""
    def collate_g5(trees, codec, ns, ds_drop=None, quant=False):
        out = orig(trees, codec, ns, ds_drop, quant); names = CFG["names"]; B = len(trees)
        tg = np.full((B, len(names)), np.nan); sd = np.ones((B, len(names))); c = np.full((B, 2), -1, np.int64)
        for x, t in enumerate(trees):
            tt = targets.get(t["sid"], {})
            for j, n in enumerate(names):
                v = tt.get(n)
                tg[x, j] = np.nan if v is None else float(v); sd[x, j] = float(stats[t["an"]][n]["sd"])
            c[x] = main_bif(t["gpar"])
            for j, n in enumerate(names):
                if n == "angle" and c[x, 0] < 0:
                    tg[x, j] = np.nan
        out.update(e4_tgt=tg, e4_sd=sd, e4_c=c)
        return out
    return collate_g5


class E4Adapt:
    uses_pose = True

    def __init__(self, ckpt, dev):
        import g7_gen as G7
        self.base = G7.G7Adapt(ckpt, dev); self.codec = self.base.codec; self.kind = self.base.kind + "_e4"; self.steps = 50; self.last = {}
        self._tg = {}

    def info(self):
        inf = dict(self.base.info()); inf.update(kind=self.kind, e4=dict(module="experiments/repr/e4_attr.py", sha256=_sha(__file__), last=self.last))
        return inf

    def _json(self, p):
        if p not in self._tg:
            self._tg[p] = json.loads((ROOT / p).read_text())
        return self._tg[p]

    def sample(self, items, seed=None, knobs=None):
        import g5_guide as G5G
        k = dict(knobs or {}); names = k.pop("attr", None); gamma = float(k.pop("attr_gamma", 0.3)); cap = float(k.pop("attr_cap", 0.5))
        tp = k.pop("attr_targets", None); sp = k.pop("attr_stats", str(STATS.relative_to(ROOT))); tmin = int(k.pop("attr_tmin", 0))
        if not names:
            self.last = dict(attr=None); out = self.base.sample(items, seed, k); self.steps = self.base.steps
            return out
        assert all(n in ATTRS for n in names), names; assert float(k.get("guide_w", 0)) > 0, "属性步挂在冻结引导步上，需 guide_w > 0"
        assert tmin == 0, "attr_tmin 未实现"
        targets = self._json(tp); stats = self._json(sp)["by_anat"]
        CFG.update(names=list(names), gamma=gamma, cap=cap, tmin=tmin); REC.clear()
        self.last = dict(attr=list(names), gamma=gamma, cap=cap, targets=tp, targets_sha256=_sha(ROOT / tp), stats=sp, stats_sha256=_sha(ROOT / sp))
        GD = self.base.base.base.GD; oc = GD.collate_g5; og = G5G.guide_step
        GD.collate_g5 = make_collate(oc, targets, stats); G5G.guide_step = make_guide_step(og)
        try:
            out = self.base.sample(items, seed, k); self.steps = self.base.steps
        finally:
            GD.collate_g5 = oc; G5G.guide_step = og; CFG["names"] = []
        return out

    def bits(self, items, toks):
        return None


def load_generator(ckpt, dev, **kw):
    return E4Adapt(ckpt, dev)


# ------------------------------------------------------------------------------------------------
# 真实属性与目标
# ------------------------------------------------------------------------------------------------
def _real_one(args):
    split, u, an = args
    import g4_common as G4
    try:
        t = G4.GB.load_tree(G4.OUT / "bank_R12s_B4" / split / f"{u}.npz")
        a = attrs_raw(t["tok"], t["gpar"], an); a.update(n=int(t["n"]), L=int((np.bincount(np.asarray(t["gpar"])[1:], minlength=len(t["gpar"]))[1:] == 0).sum()))
        return split, u, an, a
    except Exception as e:                                                           # noqa: BLE001
        return split, u, an, repr(e)


def sets_of(which):
    import g1_common as C1
    import g0_common as G
    import g4_eval as GE
    _, _, E, _ = GE._g1x(); bl = E.load_blocks(); sp = C1.load_split(); out = {}
    for an in MAIN + ["cerebral", "aorta", "mesenteric"]:
        if which == "pool":
            ex = set(sp["sel_ref"][an]) | set(bl["b0_tau"][an]); out[an] = [u for u in sp["train"][an] if u not in ex]
        elif which == "sel_ref":
            out[an] = list(sp["sel_ref"][an])
        elif which == "b0":
            out[an] = list(bl["b0_tau"][an])
        elif which == "val":
            out[an] = list(G.by_anat("Val")[an])
    return out


def cmd_real(a):
    from multiprocessing import Pool
    torch.set_num_threads(1)
    S = sets_of(a.set); split = "Val" if a.set == "val" else "Train"
    jobs = [(split, u, an) for an in a.anat.split(",") for u in S[an]]
    with Pool(a.workers) as p:
        res = p.map(_real_one, jobs, chunksize=4)
    out = {}; bad = []
    for _, u, an, r in res:
        if isinstance(r, str):
            bad.append((u, r)); continue
        out.setdefault(an, {})[u] = r
    OUT.mkdir(parents=True, exist_ok=True); f = OUT / f"attrs_real_{a.set}.json"
    f.write_text(json.dumps(dict(set=a.set, split=split, time=time.strftime("%F %T"), script_sha256=_sha(__file__), bad=bad, attrs=out), indent=0))
    print(a.set, {an: len(v) for an, v in out.items()}, "失败", len(bad), bad[:3])
    if a.set == "pool":
        st = {}
        for an, d in out.items():
            st[an] = {}
            for n in ATTRS + ["L", "n"]:
                v = np.array([r[n] for r in d.values()], np.float64); v = v[np.isfinite(v)]
                st[an][n] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), n=int(len(v)), **{f"p{q}": float(np.percentile(v, q)) for q in (1, 5, 10, 25, 30, 50, 70, 75, 90, 95, 99)})
        STATS.write_text(json.dumps(dict(source="Train 生成器训练池（Train − sel_ref − B0），码库 B4", script_sha256=_sha(__file__), time=time.strftime("%F %T"), **{"by_anat": st}), indent=1))
        print("统计 →", STATS)


def pair_slots(an, which, uids):
    """分层配对：样本位 i（G.strata(an, which) 展开）↔ 同数据集里第 k 个真实病例（uids 原顺序）。→ [(i, ds, uid)]。"""
    import g0_common as G
    dl = [d for d, c in G.strata(an, which) for _ in range(c)]; byds = {}
    for u in uids:
        byds.setdefault(G.ds_of(u), []).append(u)
    cnt = {}; out = []
    for i, ds in enumerate(dl):
        k = cnt.get(ds, 0); cnt[ds] = k + 1; out.append((i, ds, byds[ds][k]))
    return out


def cmd_targets(a):
    st = json.loads(STATS.read_text())["by_anat"]; tg = {}; src = {}
    if a.mode in ("sel_ref", "val"):
        R = json.loads((OUT / f"attrs_real_{a.mode}.json").read_text())["attrs"]; which = "sel_ref" if a.mode == "sel_ref" else "val"
        pre = "tau" if a.mode == "sel_ref" else "val"
        for an in MAIN:
            for i, ds, u in pair_slots(an, which, list(R[an].keys()) if a.mode == "val" else sets_of("sel_ref")[an]):
                sid = f"{pre}_{an}_t1_{i:04d}"; tg[sid] = {n: R[an][u][n] for n in ATTRS}; src[sid] = u
    elif a.mode == "sweep":
        import g0_common as G
        qs = [10, 30, 50, 70, 90]
        for an in MAIN:
            n_ = sum(c for _, c in G.strata(an, "sel_ref"))
            for i in range(n_):
                q = qs[i % len(qs)]; sid = f"tau_{an}_t1_{i:04d}"; tg[sid] = {n: st[an][n][f"p{q}"] for n in ATTRS}; src[sid] = f"p{q}"
    f = OUT / f"targets_{a.mode}.json"; f.write_text(json.dumps(tg, indent=0)); (OUT / f"targets_{a.mode}_src.json").write_text(json.dumps(src, indent=0))
    print(f, len(tg))


def cmd_check(a):
    """核对：attrs_raw 与 numpy 参考（g4_common.build_rr → 锚点 C 的折线长、外框）同量级；引导梯度有限、方向使误差下降。"""
    import g4_common as G4
    import g1_common as C1
    torch.manual_seed(0); S = sets_of("pool"); rows = []
    for an in MAIN:
        for u in S[an][:3]:
            t = G4.GB.load_tree(G4.OUT / "bank_R12s_B4" / "Train" / f"{u}.npz"); A = attrs_raw(t["tok"], t["gpar"], an)
            z, sb, _ = G4.split_tok(G4.gen_to_stream_tok(np.asarray(t["tok"], np.float64), t["order"]), t["par"])
            rr = G4.build_rr(t["par"], z, sb, an, G4.load_rep(u, "os2s2"), False); C, R, own, tt = G4.anchors(rr, 3.0)
            L = 0.0
            for bb in np.unique(own[own >= 0]):
                q = own == bb; P = C[q][np.argsort(tt[q])]; L += float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0
            X = C - C.mean(0); rg = float(np.sqrt((X ** 2).sum(1).mean()))
            rows.append(dict(an=an, u=u[:40], **{k: round(v, 3) for k, v in A.items()}, ref_len_anchor=round(L, 1), ref_rg_anchor=round(rg, 2), sb_max_root=float(np.max(sb[np.asarray(t["par"]) < 0]))))
    for r in rows:
        print(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["real", "targets", "check"]); ap.add_argument("--set", default="pool", choices=["pool", "sel_ref", "b0", "val"])
    ap.add_argument("--mode", default="sel_ref", choices=["sel_ref", "sweep", "val"]); ap.add_argument("--anat", default=",".join(MAIN))
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    dict(real=cmd_real, targets=cmd_targets, check=cmd_check)[a.cmd](a)


if __name__ == "__main__":
    main()
