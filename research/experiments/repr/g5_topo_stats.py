#!/usr/bin/env python3
"""§82.42.69 拓扑层的单独测量（只用 Train：sel_ref 真实树 vs 各生成器在 Train 阶段（tau）落盘的拓扑）。
拓扑 = 抽象树（父指针），不经几何、不经渲染。逐树量：分支数 N、根数、最大深度、平均叶深、子分支数直方图、根的 Strahler 阶、
内部结点的子树大小不对称（最大子树占比）、前两代签名（根数 | 各根的子数 | 各第二代结点的子数）。
用法：python experiments/repr/g5_topo_stats.py [--out outputs/gen5/topo_stats_train.json]"""
import argparse, collections, glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g1_common as C1

ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / "outputs/gen4/bank_R12s_B3"
G12 = ROOT / "outputs/repr/g1/g12/arm_noro/gen_tau"                       # G1.2 主臂各 τ 的 Train 阶段拓扑（G4 沿用 τ = 0.5）
G3 = ROOT / "outputs/repr/g3/tau/t0.85/gen/diag"                           # G3 冻结 τ = 0.85，Train 阶段


def from_par(par):
    par = np.asarray(par, np.int64); n = len(par); ch = [[] for _ in range(n)]; roots = []
    for i, p in enumerate(par):
        (roots if p < 0 else ch[p]).append(i)
    return roots, ch


def stats(par):
    roots, ch = from_par(par); n = len(par)
    depth = np.zeros(n, np.int64); order = []; q = list(roots)
    for r in roots:
        depth[r] = 1
    while q:
        i = q.pop(0); order.append(i)
        for c in ch[i]:
            depth[c] = depth[i] + 1; q.append(c)
    size = np.ones(n, np.int64); strahler = np.ones(n, np.int64)
    for i in reversed(order):
        if ch[i]:
            size[i] += sum(size[c] for c in ch[i]); so = sorted((strahler[c] for c in ch[i]), reverse=True)
            strahler[i] = so[0] + 1 if len(so) > 1 and so[0] == so[1] else so[0]
    nch = np.array([len(c) for c in ch]); leaves = nch == 0
    asym = [max(size[c] for c in ch[i]) / sum(size[c] for c in ch[i]) for i in range(n) if len(ch[i]) >= 2]
    sig = str(sorted((len(ch[r]), tuple(sorted(len(ch[c]) for c in ch[r]))) for r in roots))      # 与结点编号顺序无关的规范形：各根 (子数, 各子的子数升序)
    return dict(N=n, n_roots=len(roots), max_depth=int(depth.max()), mean_leaf_depth=float(depth[leaves].mean()), root_strahler=int(max(strahler[r] for r in roots)),
                nch_hist=np.bincount(np.minimum(nch, 4), minlength=5).tolist(), asym_mean=float(np.mean(asym)) if asym else np.nan,
                asym_root=float(asym[0]) if asym and len(ch[roots[0]]) >= 2 else np.nan, sig2=sig)


DESC = ("logN", "max_depth", "mean_leaf_depth", "f0", "f1", "f2", "f3", "f4", "root_strahler", "asym_mean", "asym_root")


def desc(r):
    h = np.asarray(r["nch_hist"], np.float64); h = h / h.sum()
    return np.array([np.log(r["N"]), r["max_depth"], r["mean_leaf_depth"], *h, r["root_strahler"],
                     np.nan_to_num(r["asym_mean"], nan=0.5), np.nan_to_num(r["asym_root"], nan=1.0)], np.float64)


def one_nna(A, B, mu, sd, seed=0, boot=1000):
    """L1-1NNA：A 生成、B 参照的描述向量（按参照解剖 Train 的 mu / sd 标准化）→ 留一 1-NN 准确率（%）与自助 95% 区间。"""
    X = (np.vstack([A, B]) - mu) / sd; lab = np.r_[np.zeros(len(A)), np.ones(len(B))]
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
    def acc(idx):
        Ds = D[np.ix_(idx, idx)]; nn = np.argmin(Ds, 1); return 100 * float(np.mean(lab[idx][nn] == lab[idx]))
    full = acc(np.arange(len(X))); rng = np.random.default_rng(seed); nA = len(A)
    bs = [acc(np.r_[rng.integers(nA, size=nA), nA + rng.integers(len(B), size=len(B))]) for _ in range(boot)]
    return dict(acc=round(full, 1), ci95=[round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)], n_gen=len(A), n_ref=len(B))


def js_sig(ra, rb):
    ca, cb = collections.Counter(r["sig2"] for r in ra), collections.Counter(r["sig2"] for r in rb); keys = sorted(set(ca) | set(cb))
    p = np.array([ca[k] for k in keys], float) / len(ra); q = np.array([cb[k] for k in keys], float) / len(rb); m = (p + q) / 2
    kl = lambda x, y: float(np.sum(x[x > 0] * np.log2(x[x > 0] / y[x > 0])))
    return round(0.5 * kl(p, m) + 0.5 * kl(q, m), 4)


def summarise(rows):
    if not rows:
        return None
    q = lambda k: [float(np.percentile([r[k] for r in rows if np.isfinite(r[k])], p)) for p in (10, 50, 90)]
    H = np.sum([r["nch_hist"] for r in rows], 0); sig = collections.Counter(r["sig2"] for r in rows)
    return dict(n=len(rows), **{k: q(k) for k in ("N", "max_depth", "mean_leaf_depth", "root_strahler", "asym_mean", "asym_root", "n_roots")},
                nch_pct=[round(100 * x / H.sum(), 2) for x in H], top_sig2=[(s, round(100 * c / len(rows), 1)) for s, c in sig.most_common(5)],
                n_distinct_sig2=len(sig))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "outputs/gen5/topo_stats_train.json")); a = ap.parse_args()
    sp = C1.load_split()["sel_ref"]; out = {}; tri = {}
    import g0_common as G
    for an in C1.AN_ORDER:
        real = [stats(np.load(BANK / "Train" / f"{u}.npz")["par"]) for u in sp[an] if (BANK / "Train" / f"{u}.npz").exists()]
        sel = set(sp[an]); others = [u for u in G.by_anat("Train")[an] if u not in sel and (BANK / "Train" / f"{u}.npz").exists()]
        rng = np.random.default_rng(20261022); pick = [others[i] for i in rng.choice(len(others), min(len(real), len(others)), replace=False)]
        real2 = [stats(np.load(BANK / "Train" / f"{u}.npz")["par"]) for u in pick]          # 真实对真实的参照（Train 中 sel_ref 以外、同解剖、同数量）
        allr = [stats(np.load(BANK / "Train" / f"{u}.npz")["par"]) for u in G.by_anat("Train")[an][:2000] if (BANK / "Train" / f"{u}.npz").exists()]
        Dall = np.array([desc(r) for r in allr]); mu, sd = Dall.mean(0), Dall.std(0) + 1e-9; Dref = np.array([desc(r) for r in real])
        tri[an] = dict(real=real, mu=mu, sd=sd, Dref=Dref)
        out[an] = dict(real=summarise(real), real2=summarise(real2))
        out[an]["real2"]["L1_1NNA"] = one_nna(np.array([desc(r) for r in real2]), Dref, mu, sd); out[an]["real2"]["JS_sig2"] = js_sig(real2, real)
        for t in ("0.5", "0.7", "0.85", "1"):
            g12 = []
            for f in sorted(glob.glob(str(G12 / f"t{t}" / "symbols" / f"tau_{an}_t{t}_*.npz"))):
                z = np.load(f)
                if "error" not in z.files:
                    g12.append(stats(z["gpar"][1:] - 1))                       # gpar：生成顺序（BFS）下的父结点号，0 为虚根
            out[an][f"G12_t{t}"] = summarise(g12)
            if g12:
                out[an][f"G12_t{t}"]["L1_1NNA"] = one_nna(np.array([desc(r) for r in g12]), Dref, mu, sd); out[an][f"G12_t{t}"]["JS_sig2"] = js_sig(g12, real)
        g3 = [stats(np.load(f)["par"]) for f in sorted(glob.glob(str(G3 / f"tau_{an}_*.npz")))]
        out[an]["G3_t0.85"] = summarise(g3)
        if g3:
            out[an]["G3_t0.85"]["L1_1NNA"] = one_nna(np.array([desc(r) for r in g3]), Dref, mu, sd); out[an]["G3_t0.85"]["JS_sig2"] = js_sig(g3, real)
    cand = [k for k in out[C1.AN_ORDER[0]] if k.startswith("G12_t") or k.startswith("G3")]
    score = {k: float(np.mean([abs(out[an][k]["L1_1NNA"]["acc"] - 50) for an in C1.AN_ORDER])) for k in cand}
    best = min(score.values()); tied = [k for k, v in score.items() if v - best < 0.5]
    tau_of = lambda k: float(k.split("_t")[1]); chosen = max(tied, key=tau_of)
    out["_select"] = dict(rule="§82.42.69 第 1 步：7 解剖 |L1-1NNA − 50| 等权平均最小；差 < 0.5 视为并列，取较大的 τ", score=score, tied=tied, chosen=chosen)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("选择:", json.dumps(out["_select"], ensure_ascii=False))
    for an, d in out.items():
        if an.startswith("_"):
            continue
        print(f"\n== {an}  L1-1NNA / JS：" + "  ".join(f"{k} {v['L1_1NNA']['acc']}{v['L1_1NNA']['ci95']}/{v['JS_sig2']}" for k, v in d.items() if v and "L1_1NNA" in v))
        for k, s in d.items():
            if s:
                print(f"  {k:9s} n={s['n']:3d} N={s['N'][1]:.0f}[{s['N'][0]:.0f},{s['N'][2]:.0f}] 深度={s['max_depth'][1]:.0f}[{s['max_depth'][0]:.0f},{s['max_depth'][2]:.0f}] "
                      f"叶深={s['mean_leaf_depth'][1]:.1f} 根Strahler={s['root_strahler'][1]:.0f} 不对称={s['asym_mean'][1]:.3f} 根分裂={s['asym_root'][1]:.2f} "
                      f"根数={s['n_roots'][1]:.0f} 子数%(0/1/2/3/≥4)={s['nch_pct']} 前两代签名种类={s['n_distinct_sig2']} 最常见={s['top_sig2'][:3]}")


if __name__ == "__main__":
    main()
