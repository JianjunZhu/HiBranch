#!/usr/bin/env python3
"""G12（EXPERIMENT_LOG §82.42.183 起）：冠脉布局量与采样期布局罚项。新文件；不改任何冻结文件。

布局量（根坐标系 = r12n_common.decode / g5_torch.R12Decoder 的 Pl，单位 mm，与刚体位姿无关）：
  每分支三次 Bézier 在 t ∈ [0, 1] 上等距 NPTS 点（g5_torch.inner_points）；
  L_b   = 分支折线弧长；
  根树  = 沿父指针归到的根分支；树总长 = 树内 L_b 之和；主树 = 总长最大的根树，次树 = 第二大；
  c_k   = 根树全部采样点的均值；R_main = 主树采样点到 c_main 的最大距离；d_cc = ‖c_main − c_second‖（按大小，同掩膜层 cc_dist 的口径）。
罚项（每例）：P = Σ_b relu(L_b − L_hi)² + relu(R_main − R_hi)² + relu(d_cc − d_hi)² + relu(d_lo − d_cc)²
  阈值取 Train 真实（排除 sel_ref）的分位：L_hi = 全部分支弧长 99.5 %，R_hi = 95 %，d_lo / d_hi = 5 % / 95 %（取内侧分位而非 1 / 99 % 边界：
  G11b 把两树间距截到 1 % 边界，掩膜层测量噪声使一半样本落到「过近」一侧，见 §82.42.183 诊断）。
子命令 stats：在 Train 真实码库（outputs/gen4/bank_R12s_B4/Train，排除 sel_ref）上算上述量的分布 → outputs/gen12/layout_stats.json。
子命令 probe：在已落盘生成样本（<gen_dir>/diag/*.npz）上算布局量，与 g11_audit 的码层缺陷标记对照（只读 Train）。
解释器 nnunet_v4（CPU 即可）。
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr")); sys.path.insert(0, str(ROOT / "experiments/mixed/norad"))
NPTS = 12
STATS = ROOT / "outputs/gen12/layout_stats.json"
Q = dict(L_hi=0.995, R_hi=0.95, d_lo=0.05, d_hi=0.95)


def inner_points(Pl, npts=NPTS):
    """Pl (..., 4, 3) 控制点 [P0..P3] → (..., npts, 3)，t ∈ [0, 1] 等距（与 g5_torch.inner_points(…, (0, 1)) 同公式）。"""
    import torch
    t = torch.linspace(0.0, 1.0, npts, dtype=Pl.dtype, device=Pl.device)[:, None]
    P0, P1, P2, P3 = Pl[..., 0, None, :], Pl[..., 1, None, :], Pl[..., 2, None, :], Pl[..., 3, None, :]
    return (1 - t) ** 3 * P0 + 3 * (1 - t) ** 2 * t * P1 + 3 * (1 - t) * t ** 2 * P2 + t ** 3 * P3


def quantities(Pl, rootid):
    """单例：Pl (n, 4, 3) torch、rootid (n,) LongTensor（各分支所属根分支的下标）→ dict（torch 标量 / 向量，可微）。"""
    import torch
    X = inner_points(Pl)                                                              # (n, npts, 3)
    L = torch.linalg.vector_norm(X[:, 1:] - X[:, :-1], dim=-1).sum(1)                 # (n,)
    roots = torch.unique(rootid)
    tot = torch.stack([L[rootid == r].sum() for r in roots])
    order = torch.argsort(tot.detach(), descending=True)
    cs, Rm = [], None
    for j, k in enumerate(order[:2].tolist()):
        pts = X[rootid == roots[k]].reshape(-1, 3); c = pts.mean(0); cs.append(c)
        if j == 0:
            Rm = torch.linalg.vector_norm(pts - c, dim=-1).max()
    d = torch.linalg.vector_norm(cs[0] - cs[1]) if len(cs) == 2 else None
    return dict(L=L, R_main=Rm, d_cc=d, n_roots=len(roots))


def penalty_one(Pl, rootid, thr):
    import torch
    q = quantities(Pl, rootid)
    P = torch.relu(q["L"] - thr["L_hi"]).pow(2).sum() + torch.relu(q["R_main"] - thr["R_hi"]).pow(2)
    if q["d_cc"] is not None:
        P = P + torch.relu(q["d_cc"] - thr["d_hi"]).pow(2) + torch.relu(thr["d_lo"] - q["d_cc"]).pow(2)
    return P


def rootid_of_par(par):
    par = np.asarray(par, np.int64); r = np.arange(len(par))
    for i in range(len(par)):                                                         # 码流顺序：父在子前
        if par[i] >= 0:
            assert par[i] < i, "父指针须先于子"
            r[i] = r[par[i]]
    return r


def decode_np(z, par, sb, an):
    import g4_common as G4, r12n_common as RN
    return RN.decode(z, par, sb, an, G4.VARIANT).reshape(len(par), 4, 3)


def q_np(D, par):
    import torch
    q = quantities(torch.as_tensor(D, dtype=torch.float64), torch.as_tensor(rootid_of_par(par)))
    return dict(L=q["L"].numpy(), R_main=float(q["R_main"]), d_cc=float(q["d_cc"]) if q["d_cc"] is not None else np.nan, n_roots=q["n_roots"])


def real_q(an, split="Train"):
    import g1_common as C1, g4_common as G4
    sel = set(C1.load_split()["sel_ref"][an]); import g0_common as G0
    out = {}
    for u in G0.by_anat(split)[an]:
        if u in sel:
            continue
        f = ROOT / "outputs/gen4/bank_R12s_B4" / split / f"{u}.npz"
        if not f.is_file():
            raise FileNotFoundError(f"Missing layout training code {f}")
        b = np.load(f); par = b["par"].astype(np.int64)
        tok = np.concatenate([b["z"], b["logsb"][:, None], b["u"]], 1).astype(np.float64)
        z, sb, _ = G4.split_tok(tok, par); out[u] = q_np(decode_np(z, par, sb, an), par)
    return out


def cmd_stats(a):
    rep = {}
    for an in a.anat.split(","):
        R = real_q(an)
        if not R:
            raise ValueError(f"No eligible training cases for {an}")
        L = np.concatenate([v["L"] for v in R.values()])
        Rm = np.array([v["R_main"] for v in R.values()]); d = np.array([v["d_cc"] for v in R.values()]); d = d[np.isfinite(d)]
        if not len(d):
            raise ValueError(f"Layout statistics need a multi-root training case for {an}")
        rep[an] = dict(n=len(R), L_hi=float(np.quantile(L, Q["L_hi"])), R_hi=float(np.quantile(Rm, Q["R_hi"])),
                       d_lo=float(np.quantile(d, Q["d_lo"])), d_hi=float(np.quantile(d, Q["d_hi"])),
                       desc=dict(L_p50_p99_max=np.percentile(L, [50, 99, 100]).tolist(), R_p5_50_95_99=np.percentile(Rm, [5, 50, 95, 99]).tolist(),
                                 d_p1_5_50_95_99=np.percentile(d, [1, 5, 50, 95, 99]).tolist(), n_two_tree=int(len(d))), q=Q)
        print(an, json.dumps(rep[an], ensure_ascii=False))
    STATS.parent.mkdir(parents=True, exist_ok=True); json.dump(rep, open(STATS, "w"), ensure_ascii=False, indent=1)


def cmd_probe(a):
    import g4_common as G4
    thr = json.load(open(STATS))[a.anat]; rows = {}
    for f in sorted((Path(a.gen_dir) / "diag").glob(f"*_{a.anat}_*.npz")):
        d = np.load(f, allow_pickle=True); par = d["par"].astype(np.int64)
        z, sb, _ = G4.split_tok(d["tok_sample"].astype(np.float64), par); q = q_np(decode_np(z, par, sb, a.anat), par)
        rows[f.stem] = dict(Lmax=float(q["L"].max()), nL=int((q["L"] > thr["L_hi"]).sum()), R=q["R_main"], d=q["d_cc"],
                            viol=bool((q["L"] > thr["L_hi"]).any() or q["R_main"] > thr["R_hi"] or not (thr["d_lo"] <= q["d_cc"] <= thr["d_hi"])))
    json.dump(rows, open(a.out, "w"), indent=1); v = np.array([r["viol"] for r in rows.values()])
    print(a.gen_dir, len(rows), "布局罚项 > 0 的比例 %.1f%%" % (100 * v.mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("stats"); s.add_argument("--anat", default="coronary")
    p = sp.add_parser("probe"); p.add_argument("--gen-dir", required=True); p.add_argument("--anat", default="coronary"); p.add_argument("--out", required=True)
    a = ap.parse_args(); {"stats": cmd_stats, "probe": cmd_probe}[a.cmd](a)
