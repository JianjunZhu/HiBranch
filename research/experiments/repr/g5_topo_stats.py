#!/usr/bin/env python3
"""Topological layer individual measurement (using Train: sel_ref true tree vs. topologies saved to disk by each generator during Train phase (tau)).
Topology = abstract tree (parent pointer), independent of geometry and rendering. Per-tree metrics: branch count N, root count, maximum depth, average leaf depth, subtree count histogram, root Strahler order,
Internal node subtree sizes asymmetric (maximum subtree ratio), first two generations of signatures (root count) | Number of children per root | Number of children for each second-generation node).
Usage: python experiments/repr/g5_topo_stats.py [--out outputs/gen5/topo_stats_train.json]"""
import argparse, collections, glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g1_common as C1

ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / "outputs/gen4/bank_R12s_B3"
G12 = ROOT / "outputs/repr/g1/g12/arm_noro/gen_tau"                       # G1.2 Topology of arm τ during Train phase (G4 uses τ = 0.5)
G3 = ROOT / "outputs/repr/g3/tau/t0.85/gen/diag"                           # G3 freeze τ = 0.85, Train stage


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
    sig = str(sorted((len(ch[r]), tuple(sorted(len(ch[c]) for c in ch[r]))) for r in roots))      # Normalized form independent of node numbering order: (children count, sorted by children's child counts)
    return dict(N=n, n_roots=len(roots), max_depth=int(depth.max()), mean_leaf_depth=float(depth[leaves].mean()), root_strahler=int(max(strahler[r] for r in roots)),
                nch_hist=np.bincount(np.minimum(nch, 4), minlength=5).tolist(), asym_mean=float(np.mean(asym)) if asym else np.nan,
                asym_root=float(asym[0]) if asym and len(ch[roots[0]]) >= 2 else np.nan, sig2=sig)


DESC = ("logN", "max_depth", "mean_leaf_depth", "f0", "f1", "f2", "f3", "f4", "root_strahler", "asym_mean", "asym_root")


def desc(r):
    h = np.asarray(r["nch_hist"], np.float64); h = h / h.sum()
    return np.array([np.log(r["N"]), r["max_depth"], r["mean_leaf_depth"], *h, r["root_strahler"],
                     np.nan_to_num(r["asym_mean"], nan=0.5), np.nan_to_num(r["asym_root"], nan=1.0)], np.float64)


def one_nna(A, B, mu, sd, seed=0, boot=1000):
    """L1-1NNA: A generated, B reference description vector (normalized by reference anatomy train's mu/sd) → leave-one-out 1-NN accuracy (%) and bootstrap 95% interval."""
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
        real2 = [stats(np.load(BANK / "Train" / f"{u}.npz")["par"]) for u in pick]          # Reference to real-to-real (in Train, excluding sel_ref, same anatomy, same count)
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
                    g12.append(stats(z["gpar"][1:] - 1))                       # gpar: parent node index in BFS generation order, 0 for virtual root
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
    out["_select"] = dict(rule="Minimize mean |L1-1NNA − 50| across seven anatomies. Prefer the larger τ when scores differ by less than 0.5.", score=score, tied=tied, chosen=chosen)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("Select:", json.dumps(out["_select"], ensure_ascii=False))
    for an, d in out.items():
        if an.startswith("_"):
            continue
        print(f"\n== {an}  L1-1NNA / JS: " + "  ".join(f"{k} {v['L1_1NNA']['acc']}{v['L1_1NNA']['ci95']}/{v['JS_sig2']}" for k, v in d.items() if v and "L1_1NNA" in v))
        for k, s in d.items():
            if s:
                print(f"  {k:9s} n={s['n']:3d} N={s['N'][1]:.0f}[{s['N'][0]:.0f},{s['N'][2]:.0f}depth={s['max_depth'][1]:.0f}[{s['max_depth'][0]:.0f},{s['max_depth'][2]:.0f}] "
                      f"LeafDepth={s['mean_leaf_depth'][1]:.1f} Root Strahler ={s['root_strahler'][1]:.0f} asymmetric={s['asym_mean'][1]:.3f} root split={s['asym_root'][1]:.2f} "
                      f"number_of_roots={s['n_roots'][1]:.0f} Number of offspring % (0/1/2/3/≥4)={s['nch_pct']} First two generations signature types ={s['n_distinct_sig2']} most common={s['top_sig2'][:3]}")


if __name__ == "__main__":
    main()
