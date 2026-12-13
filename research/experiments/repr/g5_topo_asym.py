#!/usr/bin/env python3
"""§82.42.69 Add: left-right / deep asymmetry (using Train: sel_ref real vs G1.2 τ 0.5 / τ 1 topology vs G4 selected stage sample geometry).
- Topological layer: ① Main bifurcation (the first node from root where one of the two major subtrees has ≥10% of the descendants of the node; airway i.e. carina) ratio of branch counts between the two major subtrees (larger / sum);
         ② Tier-wise asymmetry: for nodes with ≥5 branches and ≥2 children per generation/subtree, median of maximum subtree proportion (tree-averaged); ③ same measure stratified by subtree size tier.
- Geometry layer (G4 tau_s50 sample, geometry = G4 diffusion; real = R12n-s decode): total central length ratio of the two main branch subtrees, outer boundary volume ratio.
write outputs/gen5/topo_asym_train.json."""
import glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g1_common as C1

ROOT = Path(__file__).resolve().parents[2]; BANK = ROOT / "outputs/gen4/bank_R12s_B3"; G12 = ROOT / "outputs/repr/g1/g12/arm_noro/gen_tau"
GD = ROOT / "outputs/gen4/gen_R12s_B3/tau_s50"; DMAX = 20; SBIN = [5, 10, 20, 50, 100, 200, 500, 100000]


def tree(par):
    par = np.asarray(par, np.int64); n = len(par); ch = [[] for _ in range(n)]; roots = []
    for i, p in enumerate(par):
        (roots if p < 0 else ch[p]).append(i)
    order, q, dep = [], list(roots), np.zeros(n, np.int64)
    for r in roots:
        dep[r] = 1
    while q:
        i = q.pop(0); order.append(i)
        for c in ch[i]:
            dep[c] = dep[i] + 1; q.append(c)
    size = np.ones(n, np.int64)
    for i in reversed(order):
        size[i] += sum(size[c] for c in ch[i])
    return roots, ch, dep, size, order


def main_split(roots, ch, size, order):
    for v in order:
        if len(ch[v]) >= 2:
            s = sorted((size[c] for c in ch[v]), reverse=True)
            if s[1] >= 0.1 * (size[v] - 1):
                big = sorted(ch[v], key=lambda c: -size[c])[:2]; return v, big
    return None, None


def topo_feats(par):
    roots, ch, dep, size, order = tree(par); v, big = main_split(roots, ch, size, order)
    share_main = size[big[0]] / (size[big[0]] + size[big[1]]) if v is not None else np.nan
    bydep = {}; bysz = {}
    for u in range(len(par)):
        if len(ch[u]) >= 2 and size[u] >= 5:
            sh = max(size[c] for c in ch[u]) / (size[u] - 1)
            bydep.setdefault(int(dep[u]), []).append(sh); b = int(np.searchsorted(SBIN, size[u], side="right") - 1); bysz.setdefault(b, []).append(sh)
    return dict(main=share_main, main_depth=int(dep[v]) if v is not None else -1, bydep={d: float(np.mean(x)) for d, x in bydep.items()}, bysz={b: float(np.mean(x)) for b, x in bysz.items()}), (v, big, ch)


def sub_nodes(ch, r):
    out, st = [], [r]
    while st:
        i = st.pop(); out.append(i); st.extend(ch[i])
    return out


def geo_share(par, C, own, tt):
    _, (v, big, ch) = topo_feats(par)
    if v is None:
        return np.nan, np.nan
    L, V = [], []
    for b in big:
        nodes = set(sub_nodes(ch, b)); m = np.isin(own, list(nodes)); tot = 0.0
        for k in nodes:
            mk = own == k
            if mk.sum() >= 2:
                P = C[mk][np.argsort(tt[mk])]; tot += float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        L.append(tot); P = C[m]; V.append(float(np.prod(np.ptp(P, 0) + 1.0)) if len(P) else 0.0)
    return (max(L) / sum(L) if sum(L) > 0 else np.nan), (max(V) / sum(V) if sum(V) > 0 else np.nan)          # Record NaN and count separately when both subtrees lack anchors


def agg(rows):
    m = [r["main"] for r in rows if np.isfinite(r["main"])]
    dep = {d: float(np.median([r["bydep"][d] for r in rows if d in r["bydep"]])) for d in range(1, DMAX + 1) if sum(d in r["bydep"] for r in rows) >= 5}
    sz = {f"{SBIN[b]}–{SBIN[b + 1] - 1}": float(np.median([r["bysz"][b] for r in rows if b in r["bysz"]])) for b in range(len(SBIN) - 1) if sum(b in r["bysz"] for r in rows) >= 5}
    return dict(n=len(rows), main_share=[round(float(np.percentile(m, p)), 3) for p in (10, 50, 90)], main_depth=float(np.median([r["main_depth"] for r in rows])),
                bydepth={k: round(v, 3) for k, v in dep.items()}, bysize={k: round(v, 3) for k, v in sz.items()})


def main():
    import g4_common as G4
    sel = C1.load_split()["sel_ref"]; out = {}
    K = float(np.load(next(iter(sorted((GD / "diag").glob("*.npz")))))["K"])
    for an in C1.AN_ORDER:
        real, gl_r = [], []
        for u in sel[an]:
            t = G4.GB.load_tree(BANK / "Train" / f"{u}.npz"); par = t["par"].astype(np.int64); real.append(topo_feats(par)[0])
            if an in ("airway", "pulmonary"):
                rr = G4.build_rr(par, t["z"], t["sb"].astype(np.float64), t["anatomy"], G4.load_rep(u, "os2s2"), True); C, R, own, tt = G4.anchors(rr, K); gl_r.append(geo_share(par, C, own, tt))
        out[an] = dict(real=agg(real))
        for tau in ("0.5", "1"):
            rows = []
            for f in sorted(glob.glob(str(G12 / f"t{tau}" / "symbols" / f"tau_{an}_t{tau}_*.npz"))):
                z = np.load(f)
                if "error" not in z.files:
                    rows.append(topo_feats(z["gpar"][1:].astype(np.int64) - 1)[0])
            out[an][f"G12_t{tau}"] = agg(rows)
        if an in ("airway", "pulmonary"):
            gl_g = []
            for f in sorted((GD / "diag").glob(f"tau_{an}_*.npz")):
                d = np.load(f); gl_g.append(geo_share(d["par"].astype(np.int64), d["C"], d["owner"], d["t"]))
            q = lambda X, j: [round(float(np.nanpercentile([x[j] for x in X], p)), 3) for p in (10, 50, 90)]
            out[an]["geo_main_share"] = dict(real_len=q(gl_r, 0), real_vol=q(gl_r, 1), g4_len=q(gl_g, 0), g4_vol=q(gl_g, 1), n_real=len(gl_r), n_g4=len(gl_g),
                                            n_nan_real=int(sum(not np.isfinite(x[0]) for x in gl_r)), n_nan_g4=int(sum(not np.isfinite(x[0]) for x in gl_g)))
    p = ROOT / "outputs/gen5/topo_asym_train.json"; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for an, d in out.items():
        print(f"\n== {an}")
        for k in ("real", "G12_t0.5", "G12_t1"):
            s = d[k]; print(f"  {k:9s} main fork subtree proportion p10/50/90 {s['main_share']}(Median generation of the main bifurcation {s['main_depth']:.0f})")
            print(f"            Maximum subtree proportion per generation {s['bydepth']}")
            print(f"            by subtree size {s['bysize']}")
        if "geo_main_share" in d:
            print("  Geometry (main fork into two subtrees)", d["geo_main_share"])


if __name__ == "__main__":
    main()
