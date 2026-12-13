#!/usr/bin/env python3
"""Mask / skeleton layer attribute readings for external baseline "VesselTok EDM + rejection sampling" (EXPERIMENT_LOG E4-VT pre-registration node). New file; do not modify any frozen files.

Why in mask layer: E4's code level attributes (e4_attr.attrs_geom) require this method's branch code (Bézier control points + s_b), while VesselTok outputs only mask occupancy without this code?.
Thus, at the mask/skeleton level, recompute both sides using the same measurement function (this method's arm, VesselTok's arm, true target, σ), with input being frozen CMP measurements
(gen_eval.measure_mask: fill holes → max 26-connected components → kimimaro skeleton → deburr → root = thickest terminal branch → BFS; iterate branch length L, average radius rbar,
Curvature DM = L / chord_length; branching angle theta; along skeleton with arc-length uniform 2048 points (mm); this script only performs the following mapping, without re-running skeleton:
  size organ scale: pc rotation radius sqrt(mean) |x − x̄|²) (mm). pc sampled uniformly along arc length ≈ code level "with small segment length as weight" rotational radius.
  rootr  root branch radius: rbar (mm) of root branch (BFS index 0 = thickest terminal branch).
  length total centerline length: total_len (mm, sum of 3-point sliding average polyline lengths for each branch).
  tort   average tortuosity: Σ L ÷ Σ (L / DM) (using only DM-limited branches; = chord-length weighted, as defined at the same code level).
  angle: main branch angle: theta[0] = angle between the starting directions of the two thickest subtending branches at the first branch (typically the root) in BFS with ≥2 sub-branches (degrees); no branching → NaN.
Measurement failed (ok = False: empty mask, voxel count exceeds computational limit, skeletonization failed, etc.) → all properties NaN.
σ: Standard deviation of the true mask at the same measurement (per anatomy) during generator training pool (Train - sel_ref - B0, same as e4_attr's pool).
Target pairing with E4 (outputs/e4/targets_<sel_ref|val>_src.json: sample position → true case), take the same measurement from the true case mask.
Rejection sampling: candidate m = 0..K−1, take |a − a*| / σ smallest; attribute non-finite candidate distance = +∞ (all non-finite → take m = 0).
  (This method E4's e4_read.reject sets non-finite values to 0; almost all code level attributes are finite, mask layer measurements fail, thus explicitly excluded, as noted in pre-registration
sub-command (interpreter nnunet_v4):
  real    --set pool|sel_ref|val: real mask attribute → outputs/e4/vt/mattrs_real_<set>.json (pool alternatively writes σ → mattr_stats.json)
  targets --mode sel_ref|val     : → outputs/e4/vt/mtargets_<mode>.json
  check : Spearman correlation between code level and mask level attributes (sel_ref true, our method Train U) – only description
  control --stage tau|val --arms name=directory[:attributes] ... --cands name=prefix ... --K 2,4,8 --tag T
                                  → outputs/e4/vt/read/control_<T>.{json,md}, choice_<T>.json (e4_read.compose can be used directly)
  copy    --stage tau|val --cands prefix --choice <json> --tag T: computes replication rate / nearest neighbor ratio / data replication test p for each rejected sampling arm derived from s9 (g5_decide s9)
Do not read Test.
"""
import argparse, glob, hashlib, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))

ATTRS = ["size", "rootr", "length", "tort", "angle"]
MAIN = ["airway", "pulmonary", "coronary", "liver"]
OUT = ROOT / "outputs/e4/vt"
RD = OUT / "read"
REALMEAS = ROOT / "outputs/repr/g0/meas/real"
NAN = float("nan")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mask_attrs(f):
    """freeze CMP measurement npz → {property: float} (failure → all NaN)."""
    f = Path(f)
    if not f.exists():
        return {n: NAN for n in ATTRS} | dict(ok=False)
    z = np.load(f, allow_pickle=True)
    if not bool(z["ok"]):
        return {n: NAN for n in ATTRS} | dict(ok=False)
    pc = z["pc"].astype(np.float64); size = float(np.sqrt(((pc - pc.mean(0)) ** 2).sum(1).mean()))
    L = z["L"].astype(np.float64); DM = z["DM"].astype(np.float64); gen = z["gen"]
    rootr = float(z["rbar"][0]); assert gen[0] == 0
    m = np.isfinite(DM) & (DM > 0) & (L > 0); tort = float(L[m].sum() / (L[m] / DM[m]).sum()) if m.any() else NAN
    th = z["theta"]; angle = float(th[0]) if len(th) else NAN
    return dict(size=size, rootr=rootr, length=float(z["total_len"]), tort=tort, angle=angle, ok=True)


def sets_of(which):
    import e4_attr as EA
    return EA.sets_of(which)


def _real_job(u):
    return u, mask_attrs(REALMEAS / f"{u}.npz")


def cmd_real(a):
    from multiprocessing import Pool
    if a.set == "val":
        assert (ROOT / "configs/experiments/freeze_e4_vt.json").exists(), "Val real properties are read only after E4-VT freeze"
    S = sets_of(a.set)
    with Pool(a.workers) as p:
        res = {an: dict(p.map(_real_job, S[an], chunksize=8)) for an in MAIN}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"mattrs_real_{a.set}.json").write_text(json.dumps(dict(set=a.set, time=time.strftime("%F %T"), script_sha256=_sha(__file__), attrs=res)))
    print(a.set, {an: (len(v), sum(r["ok"] for r in v.values())) for an, v in res.items()})
    if a.set == "pool":
        st = {}
        for an, d in res.items():
            st[an] = {}
            for n in ATTRS:
                v = np.array([r[n] for r in d.values()], float); v = v[np.isfinite(v)]
                st[an][n] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), n=int(len(v)), **{f"p{q}": float(np.percentile(v, q)) for q in (10, 50, 90)})
        (OUT / "mattr_stats.json").write_text(json.dumps(dict(source="Train generator training pool real mask (freeze CMP measurement)", script_sha256=_sha(__file__), by_anat=st), indent=1))
        for an in MAIN:
            print(an, {n: round(st[an][n]["sd"], 3) for n in ATTRS})


def cmd_targets(a):
    if a.mode == "val":
        assert (ROOT / "configs/experiments/freeze_e4_vt.json").exists()
    src = json.loads((ROOT / f"outputs/e4/targets_{a.mode}_src.json").read_text())
    R = json.loads((OUT / f"mattrs_real_{a.mode}.json").read_text())["attrs"]; flat = {u: r for d in R.values() for u, r in d.items()}
    tg = {sid: {n: flat[u][n] for n in ATTRS} for sid, u in src.items()}
    (OUT / f"mtargets_{a.mode}.json").write_text(json.dumps(tg, indent=0)); print(a.mode, len(tg), "Objective is not finite: ", {n: sum(not np.isfinite(t[n]) for t in tg.values()) for n in ATTRS})


def spearman(x, y):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float); m = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[m], y[m]).statistic) if m.sum() > 2 else NAN


def rows_of(d):
    R = {}
    for f in sorted(glob.glob(str(ROOT / d / "samples_s*.jsonl"))):
        for l in open(f):
            if l.strip():
                r = json.loads(l); R[r["sid"]] = r
    return R


def arm_attrs(d, sids):
    return {s: mask_attrs(ROOT / d / "meas/gen/u_sample" / f"{s}.npz") for s in sids}


def cmd_check(a):
    """Code level vs mask level: sel_ref real (attrs_real_sel_ref.json vs current measurement) vs current method Train U (jsonl attrs vs current measurement) Spearman."""
    C = json.loads((ROOT / "outputs/e4/attrs_real_sel_ref.json").read_text())["attrs"]; M = json.loads((OUT / "mattrs_real_sel_ref.json").read_text())["attrs"]
    U = rows_of("outputs/e4/r/U_m0"); out = {}
    for an in MAIN:
        us = list(C[an]); ss = sorted(s for s in U if s.split("_")[1] == an); MU = arm_attrs("outputs/e4/r/U_m0", ss)
        out[an] = {n: dict(real=spearman([C[an][u][n] for u in us], [M[an][u][n] for u in us]),
                           ours_U=spearman([U[s]["attrs"][n] for s in ss], [MU[s][n] for s in ss])) for n in ATTRS}
    (RD.mkdir(parents=True, exist_ok=True)); (RD / "check_code_vs_mask.json").write_text(json.dumps(out, indent=1))
    for an in MAIN:
        print(an, {n: (round(v["real"], 2), round(v["ours_U"], 2)) for n, v in out[an].items()})


def control_table(A, T, st, ctrl, real):
    from scipy.stats import ks_2samp
    out = {}
    for an in MAIN:
        sids = sorted(s for s in A if s.split("_")[1] == an); out[an] = {}
        for n in ATTRS:
            sd = st[an][n]["sd"]; tg = np.array([T[s][n] for s in sids], float); ac = np.array([A[s][n] for s in sids], float)
            m = np.isfinite(tg) & np.isfinite(ac); e = np.abs(ac[m] - tg[m]) / sd
            rv = np.array([v[n] for v in real[an].values()], float); rv = rv[np.isfinite(rv)]; av = ac[np.isfinite(ac)]
            out[an][n] = dict(ctrl=n in ctrl, n_slot=len(sids), n=int(m.sum()), rho=spearman(tg, ac),
                              err_mean=float(e.mean()) if len(e) else None, err_med=float(np.median(e)) if len(e) else None,
                              ks_real=float(ks_2samp(av, rv).statistic) if len(av) > 1 else None, med=float(np.median(av)) if len(av) else None,
                              med_real=float(np.median(rv)))
    return out


def reject(C, K, names, T, st):
    """C: [{sid: attribute}] (m = 0..) → ({sid: selected attribute}, {sid: m}). Infinite → +∞; Full +∞ → m = 0."""
    out, ch = {}, {}
    for sid in C[0]:
        an = sid.split("_")[1]; best = (np.inf, 0)
        for m in range(K):
            r = C[m].get(sid)
            if r is None:
                continue
            d = 0.0
            for n in names:
                t, v = T[sid][n], r[n]
                if not np.isfinite(t):
                    continue                                                         # Target missing: this property is not involved
                d = d + ((v - t) / st[an][n]["sd"]) ** 2 if np.isfinite(v) else np.inf
            if d < best[0]:
                best = (d, m)
        out[sid] = C[best[1]][sid]; ch[sid] = int(best[1])
    return out, ch


def slots(stage):
    import g0_common as G
    which = "sel_ref" if stage == "tau" else "val"
    return [f"{stage}_{an}_t1_{i:04d}" for an in MAIN for i in range(sum(c for _, c in G.strata(an, which)))]


def cmd_control(a):
    st = json.loads((OUT / "mattr_stats.json").read_text())["by_anat"]; mode = "sel_ref" if a.stage == "tau" else "val"
    T = json.loads((OUT / f"mtargets_{mode}.json").read_text()); real = json.loads((OUT / f"mattrs_real_{mode}.json").read_text())["attrs"]
    S = slots(a.stage); assert set(S) == set(T), (len(S), len(T)); res = {}; choices = {}
    for spec in a.arms:
        nm, rest = spec.split("=", 1); d, _, at = rest.partition(":"); ctrl = [x for x in at.split(",") if x]
        A = arm_attrs(d, S); res[nm] = dict(dir=d, ctrl=ctrl, n_ok=sum(r["ok"] for r in A.values()), table=control_table(A, T, st, ctrl, real))
        print(nm, res[nm]["n_ok"], flush=True)
    for spec in a.cands:
        nm, pre = spec.split("=", 1); C = []
        for m in range(8):
            d = f"{pre}{m}"
            if not (ROOT / d).exists():
                break
            C.append(arm_attrs(d, S))
        print(nm, "candidates", len(C), [sum(r["ok"] for r in c.values()) for c in C], flush=True)
        res[f"{nm}_cand_ok"] = dict(per_m=[sum(r["ok"] for r in c.values()) for c in C])
        for n in ATTRS:
            for K in map(int, a.K.split(",")):
                if K > len(C):
                    continue
                A, ch = reject(C, K, [n], T, st); k = f"{nm}_REJ{K}_{n}"
                res[k] = dict(dir=f"{pre}*", ctrl=[n], K=K, n_ok=sum(r["ok"] for r in A.values()), table=control_table(A, T, st, [n], real),
                              m_hist=np.bincount(list(ch.values()), minlength=8).tolist()); choices[k] = ch
    RD.mkdir(parents=True, exist_ok=True)
    (RD / f"control_{a.tag}.json").write_text(json.dumps(dict(time=time.strftime("%F %T"), script_sha256=_sha(__file__), stage=a.stage, arms=res), indent=1, ensure_ascii=False))
    (RD / f"choice_{a.tag}.json").write_text(json.dumps(choices))
    L = [f"# E4-VT mask layer control reading {a.tag} (stage {a.stage}; target mtargets_{mode}; σ = (pool true mask)", "",
         "| arm| attribute| Effective measurement| " + " | ".join(f"{an} ρ / error ÷ σ" for an in MAIN) + " | Uncontrolled attribute KS mean (airway / pulmonary / coronary / hepatic) |", "|---|---|---:|" + "---|" * 5]
    for nm, r in res.items():
        if "table" not in r:
            continue
        for n in (r["ctrl"] or ["—"]):
            cells = [r["table"][an][n] if n != "—" else None for an in MAIN]
            ks = [np.mean([r["table"][an][x]["ks_real"] for x in ATTRS if x not in r["ctrl"] and r["table"][an][x]["ks_real"] is not None]) for an in MAIN]
            L.append(f"| {nm} | {n} | {r['n_ok']} | " + " | ".join("—" if c is None else f"{c['rho']:.2f} / {c['err_mean']:.2f}" for c in cells)
                     + " | " + " / ".join(f"{k:.3f}" for k in ks) + " |")
    (RD / f"control_{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


def cmd_copy(a):
    """Iterate over candidate s9 (outputs/e4/vt/s9/<stage>_m<m>.json) → J4 replication rate, nearest neighbor ratio, data replication test p (same as g5_decide formula)."""
    import g5_decide as D
    ref = json.loads(D.REF_PREP.read_text())["by_anat"]; S9 = {}
    for m in range(8):
        f = ROOT / a.s9pre.replace("{m}", str(m))
        if f.exists():
            S9[m] = json.loads(f.read_text())["by_anat"]
    ch = json.loads((ROOT / a.choice).read_text()); out = {}
    arms = {"U(m0)": None, **{k: v for k, v in ch.items() if k.startswith(a.prefix)}}
    for nm, c in arms.items():
        out[nm] = {}
        for an in MAIN:
            idx = {m: dict(zip(S9[m][an]["sid"], zip(S9[m][an]["d_all"], S9[m][an]["d_g1"]))) for m in S9}
            sids = sorted(idx[0])
            pick = [idx[0 if c is None else c[s]][s] for s in sids]
            d_all = np.array([p[0] for p in pick], float); d_g1 = np.array([p[1] for p in pick], float)
            s = D.s9_summary(d_all, d_g1, ref[an]["tau_copy"]); sr = ref[an]["sel_ref"]
            ratio = s["nn_g1train_median"] / sr["nn_g1train_median"]; t = D.mw_less(d_g1, sr["d_g1"])
            out[nm][an] = dict(copy_rate=s["copy_rate"], nn_ratio=ratio, data_copy_p=t["p"], n=s["n"])
    RD.mkdir(parents=True, exist_ok=True); (RD / f"copy_{a.tag}.json").write_text(json.dumps(out, indent=1))
    for nm, r in out.items():
        print(nm, " | ".join(f"{an} {v['copy_rate']:.1f}% {v['nn_ratio']:.2f} p={v['data_copy_p']:.2g}" for an, v in r.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["real", "targets", "check", "control", "copy"])
    ap.add_argument("--set", default="pool", choices=["pool", "sel_ref", "val"]); ap.add_argument("--mode", default="sel_ref", choices=["sel_ref", "val"])
    ap.add_argument("--stage", default="tau", choices=["tau", "val"]); ap.add_argument("--arms", nargs="*", default=[]); ap.add_argument("--cands", nargs="*", default=[])
    ap.add_argument("--K", default="2,4,8"); ap.add_argument("--tag", default="t"); ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--s9pre", default=None); ap.add_argument("--choice", default=None); ap.add_argument("--prefix", default="VT_")
    a = ap.parse_args()
    dict(real=cmd_real, targets=cmd_targets, check=cmd_check, control=cmd_control, copy=cmd_copy)[a.cmd](a)


if __name__ == "__main__":
    main()
