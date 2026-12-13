#!/usr/bin/env python3
"""E4b reading (EXPERIMENT_LOG E4 §82.42.132 registered protocol). ReadOnly e4_chain written jsonl (properties) and codes/ (codes), true properties json.
Subcommands:
  control --arms name=directory[:attributes,attributes] ... --targets <json> [--cands directory_prefix --K 2,4,8 --rej attribute_combination ...] --tag T
        → outputs/e4/read/control_<T>.json / .md: Spearman ρ (target vs. achieved) per arm, per primary anatomy, per attribute, |Actual − Target| mean / median of ÷ σ, n;
          Attributes outside controlled properties: KS of sel_ref real (or --real-set).
          Rejection sampling arm: candidate directory <prefix>m0..m7 (m candidates without guidance for the same sid), K take the top K, selected by Euclidean distance of normalized error on controlled attributes; choice_<T>.json.
  compose --choice <json> --name arm_name --cands directory_prefix --out directory: assemble an arm by concatenating selected renderings (u_sample/masks, meas/gen/u_sample symlinks, jsonl lines), same as g9_compose.
  cross --dirs name=directory ... : code_level_crossing (g7_gen.penalty_geo protocol, m 1, κ 4, 12 points: spatial collision count between distant node pairs on tree / 100 branches), additionally calc sel_ref true → outputs/e4/read/cross_<name>.json
Interpreter nnunet_v4 (cross using only CPU).
"""
import argparse, glob, json, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
import e4_attr as EA                                                                 # noqa: E402

MAIN = EA.MAIN; ATTRS = EA.ATTRS; RD = ROOT / "outputs/e4/read"


def rows_of(d):
    R = {}
    for f in sorted(glob.glob(str(ROOT / d / "samples_s*.jsonl"))):
        for l in open(f):
            if l.strip():
                r = json.loads(l); R[r["sid"]] = r
    return R


def stats():
    return json.loads((ROOT / "outputs/e4/attr_stats.json").read_text())["by_anat"]


def real_attrs(which="sel_ref"):
    return json.loads((ROOT / f"outputs/e4/attrs_real_{which}.json").read_text())["attrs"]


def spearman(x, y):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float); m = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[m], y[m]).statistic) if m.sum() > 2 else float("nan")


def control_table(R, T, st, ctrl, real):
    """R: {sid: row} (row attrs); T: target; ctrl: controlled attribute list → {an: {property: dict}}."""
    from scipy.stats import ks_2samp
    out = {}
    for an in MAIN:
        sids = sorted(s for s in R if s.split("_")[1] == an); out[an] = {}
        for n in ATTRS:
            sd = st[an][n]["sd"]; tg = np.array([T[s][n] if s in T else np.nan for s in sids], float); ac = np.array([R[s]["attrs"][n] for s in sids], float)
            m = np.isfinite(tg) & np.isfinite(ac); e = np.abs(ac[m] - tg[m]) / sd
            rv = np.array([v[n] for v in real[an].values()], float); rv = rv[np.isfinite(rv)]; av = ac[np.isfinite(ac)]
            out[an][n] = dict(ctrl=n in ctrl, n=int(m.sum()), rho=spearman(tg, ac), err_mean=float(e.mean()) if len(e) else None, err_med=float(np.median(e)) if len(e) else None,
                              ks_real=float(ks_2samp(av, rv).statistic) if len(av) > 1 else None, med=float(np.median(av)) if len(av) else None, med_real=float(np.median(rv)))
    return out


def reject(cands, K, names, T, st):
    """cands: [{sid: row}] (m = 0..); take top K; → ({sid: selected_row}, {sid: m})."""
    out, ch = {}, {}
    for sid in cands[0]:
        an = sid.split("_")[1]; best = None
        for m in range(K):
            r = cands[m].get(sid)
            if r is None:
                continue
            d = 0.0; ok = False
            for n in names:
                t = T[sid][n]; v = r["attrs"][n]
                if np.isfinite(t) and np.isfinite(v):
                    d += ((v - t) / st[an][n]["sd"]) ** 2; ok = True
            d = d if ok else 0.0
            if best is None or d < best[0]:
                best = (d, m, r)
        out[sid] = best[2]; ch[sid] = best[1]
    return out, ch


def cmd_control(a):
    st = stats(); T = json.loads((ROOT / a.targets).read_text()); real = real_attrs(a.real_set); res = {}; choices = {}
    for spec in a.arms:
        nm, rest = spec.split("=", 1); d, _, at = rest.partition(":"); ctrl = [x for x in at.split(",") if x]
        R = rows_of(d); res[nm] = dict(dir=d, ctrl=ctrl, n=len(R), table=control_table(R, T, st, ctrl, real))
    if a.cands:
        C = [rows_of(f"{a.cands}{m}") for m in range(8)]
        for combo in a.rej:
            names = combo.split(",")
            for K in map(int, a.K.split(",")):
                R, ch = reject(C, K, names, T, st); nm = f"REJ{K}_{'+'.join(names)}"
                res[nm] = dict(dir=f"{a.cands}*", ctrl=names, n=len(R), K=K, table=control_table(R, T, st, names, real)); choices[nm] = ch
    RD.mkdir(parents=True, exist_ok=True)
    (RD / f"control_{a.tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False)); (RD / f"choice_{a.tag}.json").write_text(json.dumps(choices))
    L = [f"# E4 control reading {a.tag}(Objective {a.targets})", "", "| arm| attribute| " + " | ".join(f"{an} ρ / error" for an in MAIN) + " | 4 anatomy average ρ / error |", "|---|---|" + "---:|" * 5]
    for nm, r in res.items():
        for n in r["ctrl"]:
            cells = [r["table"][an][n] for an in MAIN]
            L.append(f"| {nm} | {n} | " + " | ".join(f"{c['rho']:.2f} / {c['err_mean']:.2f}" for c in cells) + f" | {np.mean([c['rho'] for c in cells]):.2f} / {np.mean([c['err_mean'] for c in cells]):.2f} |")
    L += ["", "Uncontrolled properties: real KS (arm / control U)", "", "| arm| " + " | ".join(f"{an}" for an in MAIN) + " |", "|---|" + "---:|" * 4]
    base = res.get(a.base)
    for nm, r in res.items():
        cells = []
        for an in MAIN:
            ks = [r["table"][an][n]["ks_real"] for n in ATTRS if n not in r["ctrl"]]; kb = [base["table"][an][n]["ks_real"] for n in ATTRS if n not in r["ctrl"]] if base else ks
            cells.append(f"{np.mean(ks):.3f} ({np.mean(kb):.3f})")
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    (RD / f"control_{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


def cmd_compose(a):
    ch = json.loads((ROOT / a.choice).read_text())[a.name]; o = ROOT / a.out
    (o / "u_sample/masks").mkdir(parents=True, exist_ok=True); (o / "meas/gen/u_sample").mkdir(parents=True, exist_ok=True); (o / "codes").mkdir(exist_ok=True)
    rows = {m: rows_of(f"{a.cands}{m}") for m in set(ch.values())}
    with open(o / "samples_s00.jsonl", "w") as fh:
        for sid, m in sorted(ch.items()):
            src = (ROOT / f"{a.cands}{m}").resolve(); r = dict(rows[m][sid]); r["rej_m"] = m; fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            for sub in ("u_sample/masks", "meas/gen/u_sample", "codes"):
                f = src / sub / f"{sid}.npz"; t = o / sub / f"{sid}.npz"
                if f.exists() and not t.exists():
                    os.symlink(f, t)
    (o / "compose.json").write_text(json.dumps(dict(vars(a), n=len(ch), m_hist=np.bincount(list(ch.values()), minlength=8).tolist()), default=str)); print(o, len(ch))


# ------------------------------------------------------------------------------------------------
def crossing(tok_gen, gpar, an):
    """→ (strictly interleaved point pairs, branch count). diameter = set of point pairs from g7_gen.penalty_geo (geodesic diameter used by G9 squeeze guidance), parameter taken from g7_diag_cross's "wall collision" version:
    m = 1 (d < r_i + r_j), κ = 4 (along tree geodesic distance > 4 (r_i + r_j), exclude fork naturally adjacent), each branch Bézier t ∈ [0, 1] 12 points; r = s_b."""
    import torch
    import g1_common as C1
    import g5_torch as GT
    import g7_gen as G7
    tok = np.asarray(tok_gen, np.float64); gp = np.asarray(gpar, np.int64); n1 = len(gp); droot = np.zeros(n1, bool); droot[1:] = gp[1:] == 0
    x = tok[:, :EA.ZD + 1].copy(); x[np.ix_(~droot, [9, 10, 11])] = 0.0; x[0] = 0
    D = EA.ZD + 1; dec = GT.R12Decoder(np.zeros(D), np.ones(D), "none", 0, None)   # tail: none, mean: 0, std: 1, truncation: none: input is original [z, log s_b]
    b = dict(gpar=torch.as_tensor(gp[None]), valid=torch.ones(1, n1, dtype=torch.bool), an=torch.as_tensor([C1.AN_ORDER.index(an)]))
    G7.GEO.update(m=1.0, kappa=4.0, npts=12)
    with torch.no_grad():
        _, npair = G7.penalty_geo(dec, b, torch.as_tensor(x[None]))
    return int(npair[0]), n1 - 1


def _cross_job(args):
    kind, key, an = args
    import g4_common as G4
    try:
        if kind in ("real", "realval"):
            t = G4.GB.load_tree(G4.OUT / "bank_R12s_B4" / ("Val" if kind == "realval" else "Train") / f"{key}.npz"); c, n = crossing(t["tok"], t["gpar"], an)
        else:
            z = np.load(key); tg = EA.stream_to_gen_tok(z["tok"], z["order"]); c, n = crossing(tg, z["gpar"], an)
        return kind, key, an, (c, n)
    except Exception as e:                                                           # noqa: BLE001
        return kind, key, an, repr(e)


def cmd_cross(a):
    from multiprocessing import Pool
    import torch
    torch.set_num_threads(1); RD.mkdir(parents=True, exist_ok=True)
    jobs = []
    if not (RD / "cross_real_sel_ref.json").exists():
        S = EA.sets_of("sel_ref"); jobs += [("real", u, an) for an in MAIN for u in S[an]]
    if a.val and not (RD / "cross_real_val.json").exists():                          # Val read (after E4 §82.42.141): Val true reference
        S = EA.sets_of("val"); jobs += [("realval", u, an) for an in MAIN for u in S[an]]
    for spec in a.dirs:
        nm, d = spec.split("=", 1)
        if (RD / f"cross_{nm}.json").exists() and not a.force:
            continue
        for f in sorted((ROOT / d / "codes").glob("*.npz")):
            an = f.stem.split("_")[1]
            if an in MAIN:
                jobs.append((nm, str(f), an))
    with Pool(a.workers) as p:
        res = p.map(_cross_job, jobs, chunksize=2)
    out = {}
    for kind, key, an, v in res:
        out.setdefault(kind, {}).setdefault(an, {})[Path(key).stem if kind not in ("real", "realval") else key] = v
    for kind, d in out.items():
        nm = {"real": "real_sel_ref", "realval": "real_val"}.get(kind, kind)
        (RD / f"cross_{nm}.json").write_text(json.dumps(d))
        print(nm, {an: float(np.mean([100 * c / n for c, n in (v for v in dd.values() if not isinstance(v, str))])) for an, dd in d.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["control", "compose", "cross"])
    ap.add_argument("--arms", nargs="*", default=[]); ap.add_argument("--targets", default="outputs/e4/targets_sel_ref.json"); ap.add_argument("--real-set", default="sel_ref")
    ap.add_argument("--cands", default=None); ap.add_argument("--K", default="2,4,8"); ap.add_argument("--rej", nargs="*", default=[]); ap.add_argument("--base", default="U")
    ap.add_argument("--tag", default="t"); ap.add_argument("--choice", default=None); ap.add_argument("--name", default=None); ap.add_argument("--out", default=None)
    ap.add_argument("--dirs", nargs="*", default=[]); ap.add_argument("--workers", type=int, default=32); ap.add_argument("--force", action="store_true"); ap.add_argument("--val", action="store_true")
    a = ap.parse_args()
    dict(control=cmd_control, compose=cmd_compose, cross=cmd_cross)[a.cmd](a)


if __name__ == "__main__":
    main()
