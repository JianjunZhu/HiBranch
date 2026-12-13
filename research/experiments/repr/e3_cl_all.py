#!/usr/bin/env python3
"""E3 缺失区中心线 precision / recall / F1，全部臂、全部解剖（事后次读数，口径预登记 EXPERIMENT_LOG §82.42.161 A；新文件）。

定义与 §82.42.139 / §82.42.151 的 VesselTok 比较完全相同：直接 import e3_vt.skel_mm / e3_vt.cl_metrics（容差 2 mm）。
  T = 完整真值 Lee 骨架（e3_eval.refcache）∩ V，V = H \\ O⁺；P = 预测掩膜 Lee 骨架 \\ O⁺；recall / precision / F1 逐补全计算。
聚合：每输入 K 个补全 nanmean → 档内对输入 nanmean → 三档等权；另报逐解剖（全部档合并、对输入 nanmean）。
只读已落盘掩膜（outputs/e3/enc、outputs/e3/runs），不生成样本、不读 Test。解释器 nnunet_v4。
  python experiments/repr/e3_cl_all.py run --split sel_ref|val --workers 48
  python experiments/repr/e3_cl_all.py summary --split sel_ref|val
  python experiments/repr/e3_cl_all.py diff --split sel_ref|val --pairs ours_tf-nn,oracle-ours_tf   # 配对差的重采样区间
"""
import argparse, json, os, sys, time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
import e3_vt as VT                                                                   # noqa: E402  （设置 ARBOR_BANK 与 sys.path）
import numpy as np                                                                   # noqa: E402

OUT = ROOT / "outputs/e3"
DST = OUT / "cl_all"
ARMS = {"sel_ref": [("nn", 1), ("ours", 4), ("ours_tf", 4), ("oracle", 4)], "val": [("nn", 1), ("ours_tf", 4), ("oracle", 4)]}
MET = ("CL_F1_H", "CL_recall_H", "CL_precision_H")


def one(args):
    split, c = args
    try:
        import e3_eval as EV
        from common import load_mask
        from scipy import ndimage as ndi
        t0 = time.monotonic(); cid, uid = c["cid"], c["uid"]
        d = np.load(VT.SHARED / f"{uid}.npz"); L = load_mask(d); sp = d["spacing"].astype(np.float64)
        z = np.load(OUT / "cut" / split / "cases" / f"{cid}.npz"); sh = L.shape; O = EV.unpack(z, "O", sh); H = EV.unpack(z, "H", sh)
        Od = ndi.binary_dilation(O, EV.S26, iterations=2); V = H & ~Od; S_L, _ = EV.refcache(uid, L); T = np.argwhere(S_L & V) * sp
        Hd = ndi.binary_dilation(H, EV.S26, iterations=2)
        rows = [dict(arm="none", k=0, **VT.cl_metrics(np.zeros((0, 3)), T))]
        dp = OUT / "enc" / split / "sbneck_R12s_B4_c_nq" / "masks" / f"{cid}.npz"
        if dp.exists():
            rows.append(dict(arm="direct", k=0, **VT.cl_metrics(VT.skel_mm(EV.load_mask_npz(dp, sh), sp, Od), T)))
        for arm, K in ARMS[split]:
            for k in range(K):
                mp = OUT / "runs" / split / arm / "masks" / f"{cid}_k{k}.npz"
                if mp.exists():
                    pred = EV.load_mask_npz(mp, sh)
                    rows.append(dict(arm=arm, k=k, Dice_O=EV.dice(pred & ~Hd, O & ~Hd),
                                     **VT.cl_metrics(VT.skel_mm(pred, sp, Od), T)))
        return [dict(r, cid=cid, uid=uid, an=c["an"], tier=c["tier"], n_true_cl=int(len(T)), sec=round(time.monotonic() - t0, 1)) for r in rows]
    except Exception as e:                                                           # noqa: BLE001
        import traceback
        return [dict(cid=c.get("cid"), error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-800:])]


def cmd_run(a):
    sys.argv = [sys.argv[0]]
    import e3_complete as ECm
    from multiprocessing import Pool
    cs = ECm.cases(a.split, a.only); o = DST / a.split; o.mkdir(parents=True, exist_ok=True)
    # Resume by (input, method, candidate). Missing masks can arrive between runs.
    fp = o / "rows.jsonl"
    rows = {}
    if fp.exists():
        for line in fp.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["cid"], r.get("arm"), r.get("k")] = r
    required = {(arm, k) for arm, count in ARMS[a.split] for k in range(count)}
    todo = []
    for c in cs:
        cid = c["cid"]
        stale = False
        for arm, k in required:
            mp = OUT / "runs" / a.split / arm / "masks" / f"{cid}_k{k}.npz"
            key = (cid, arm, k)
            if not mp.exists():
                rows.pop(key, None)
            elif "Dice_O" not in rows.get(key, {}) or mp.stat().st_mtime_ns > fp.stat().st_mtime_ns:
                stale = True
        if stale or (cid, "none", 0) not in rows or (cid, None, None) in rows:
            todo.append(c)
    print(f"{a.split}: {len(cs)} inputs, updating {len(todo)}", flush=True)
    with Pool(a.workers) as p:
        for rs in p.imap_unordered(one, [(a.split, c) for c in todo], chunksize=1):
            cid = rs[0]["cid"]
            for arm, k in required | {(None, None), ("none", 0), ("direct", 0)}:
                rows.pop((cid, arm, k), None)
            for r in rs:
                rows[cid, r.get("arm"), r.get("k")] = r
            if "error" in rs[0]:
                print("ERR", cid, rs[0]["error"], flush=True)
    tmp = fp.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w") as fh:
        for r in rows.values():
            fh.write(json.dumps(r) + "\n")
    tmp.replace(fp)
    coverage = {}
    for arm, count in ARMS[a.split]:
        missing = [[c["cid"], k] for c in cs for k in range(count)
                   if (c["cid"], arm, k) not in rows]
        coverage[arm] = dict(inputs=len(cs), expected=len(cs)*count,
                             scored=len(cs)*count-len(missing), missing=missing)
        print(f"{arm}: {coverage[arm]['scored']}/{coverage[arm]['expected']} candidate scores")
    (o / "coverage.json").write_text(json.dumps(coverage, indent=2))
    if not cs or any((c["cid"], None, None) in rows for c in cs):
        raise RuntimeError(f"No inputs or scoring errors. Inspect {fp}")
    print("done", flush=True)


def agg(rows, keyf):
    """rows → {组: {指标: 值}}：每输入 K 个补全 nanmean，组内对输入 nanmean。"""
    from collections import defaultdict
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[keyf(r)][r["cid"]].append(r)
    out = {}
    for g, cd in per.items():
        out[g] = {}
        for m in MET:
            v = []
            for xs in cd.values():
                a_ = np.array([x[m] for x in xs], float)
                v.append(np.nan if np.all(np.isnan(a_)) else float(np.nanmean(a_)))
            v = np.array(v, float)
            out[g][m] = float(np.nanmean(v)) if np.any(~np.isnan(v)) else float("nan")
        out[g]["n_input"] = len(cd)
    return out


def cmd_summary(a):
    o = DST / a.split; R = [json.loads(l) for l in open(o / "rows.jsonl") if l.strip()]
    err = [r for r in R if "error" in r]; R = [r for r in R if "error" not in r]
    arms = ["none", "direct"] + [x for x, _ in ARMS[a.split]]
    S = {"_meta": dict(split=a.split, n_rows=len(R), n_err=len(err), n_input=len({r["cid"] for r in R}), tau_mm=VT.TAU_MM,
                       note="事后次读数（§82.42.161 A），无通过线；三档等权；定义 = e3_vt.cl_metrics")}
    for arm in arms:
        rr = [r for r in R if r["arm"] == arm]
        if not rr:
            continue
        tiers = agg(rr, lambda r: r["tier"])
        S[arm] = {m: float(np.mean([tiers[t][m] for t in ("t10", "t25", "t50")])) for m in MET}
        S[arm]["tiers"] = tiers; S[arm]["anat"] = agg(rr, lambda r: r["an"])
        atm = [r for r in rr if r["uid"].startswith("ATM22__")]
        if atm:
            ta = agg(atm, lambda r: r["tier"]); S[arm]["ATM22_three_tier"] = {m: float(np.mean([ta[t][m] for t in ("t10", "t25", "t50")])) for m in MET}
        # 对输入重采样 1,000 次的 95% 区间（F1，三档等权；只作描述）
    rng = np.random.default_rng(0)
    for arm in arms:
        if arm not in S:
            continue
        rr = [r for r in R if r["arm"] == arm]; by = {}
        for r in rr:
            by.setdefault(r["tier"], {}).setdefault(r["cid"], []).append(r["CL_F1_H"])
        bs = []
        for _ in range(1000):
            ts = []
            for t in ("t10", "t25", "t50"):
                v = np.array([np.nanmean(x) for x in by[t].values()]); ts.append(np.nanmean(v[rng.integers(0, len(v), len(v))]))
            bs.append(np.mean(ts))
        S[arm]["CL_F1_H_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    json.dump(S, open(o / "summary.json", "w"), ensure_ascii=False, indent=1)
    L = [f"# E3 缺失区中心线 P / R / F1（{a.split}；§82.42.161 A 事后次读数；容差 {VT.TAU_MM} mm；三档等权，%）", "",
         f"输入 {S['_meta']['n_input']}，行 {len(R)}，错误 {len(err)}", "", "| 臂 | F1 | recall | precision | F1 95% 区间 |", "|---|---|---|---|---|"]
    for arm in arms:
        if arm in S:
            x = S[arm]; L.append(f"| {arm} | {x['CL_F1_H']:.2f} | {x['CL_recall_H']:.2f} | {x['CL_precision_H']:.2f} | [{x['CL_F1_H_ci95'][0]:.2f}, {x['CL_F1_H_ci95'][1]:.2f}] |")
    L += ["", "## 分解剖（F1 / recall / precision；全部档合并）", "", "| 解剖 | " + " | ".join(arms) + " |", "|---" * (len(arms) + 1) + "|"]
    ans = sorted({r["an"] for r in R})
    for an in ans:
        L.append(f"| {an} (n={S['none']['anat'][an]['n_input']}) | " + " | ".join(
            f"{S[a_]['anat'][an]['CL_F1_H']:.1f} / {S[a_]['anat'][an]['CL_recall_H']:.1f} / {S[a_]['anat'][an]['CL_precision_H']:.1f}" if a_ in S and an in S[a_]["anat"] else "—" for a_ in arms) + " |")
    L += ["", "## ATM22 子集三档等权（与 §82.42.151 核对）", ""]
    for arm in arms:
        if arm in S and "ATM22_three_tier" in S[arm]:
            x = S[arm]["ATM22_three_tier"]; L.append(f"- {arm}: F1 {x['CL_F1_H']:.2f} / recall {x['CL_recall_H']:.2f} / precision {x['CL_precision_H']:.2f}")
    (o / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


def cmd_diff(a):
    """配对差（对输入重采样 1,000 次，三档等权）：每个指标 arm_a − arm_b；只用两臂都有行的输入。→ summary_diff.json。"""
    o = DST / a.split; R = [json.loads(l) for l in open(o / "rows.jsonl") if l.strip() and "error" not in l]
    pairs = [x.split("-") for x in a.pairs.split(",")]; out = {}; rng = np.random.default_rng(0)
    for A_, B_ in pairs:
        out[f"{A_}-{B_}"] = {}
        for m in MET:
            per = {}
            for r in R:
                if r["arm"] in (A_, B_):
                    per.setdefault((r["tier"], r["cid"]), {}).setdefault(r["arm"], []).append(r[m])
            T = {}
            for (t, cid), d in per.items():
                if A_ in d and B_ in d:
                    va, vb = np.array(d[A_], float), np.array(d[B_], float)
                    if np.any(~np.isnan(va)) and np.any(~np.isnan(vb)):
                        T.setdefault(t, []).append(float(np.nanmean(va)) - float(np.nanmean(vb)))
            T = {t: np.array(v) for t, v in T.items()}
            pt = float(np.mean([T[t].mean() for t in ("t10", "t25", "t50")]))
            bs = [np.mean([T[t][rng.integers(0, len(T[t]), len(T[t]))].mean() for t in ("t10", "t25", "t50")]) for _ in range(1000)]
            out[f"{A_}-{B_}"][m] = dict(diff=pt, ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n={t: int(len(v)) for t, v in T.items()})
    json.dump(out, open(o / "summary_diff.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(out, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "summary", "diff"]); ap.add_argument("--pairs", default="ours_tf-nn,oracle-ours_tf"); ap.add_argument("--split", default="sel_ref", choices=["sel_ref", "val"])
    ap.add_argument("--workers", type=int, default=48); ap.add_argument("--only", default="")
    a = ap.parse_args()
    dict(run=cmd_run, summary=cmd_summary, diff=cmd_diff)[a.cmd](a)


if __name__ == "__main__":
    main()
