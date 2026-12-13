#!/usr/bin/env python3
"""E3 Summary (Pre-registration EXPERIMENT_LOG §82.42.135): per-line results of e3_eval → primary measure, line pass, tier/anatomy table, best/average, diversity, disconnect count, paired bootstrap intervals.
Main score = tier-wise equally weighted average of (per input K completion average → input average) clDice_H and TD_H. Pairwise difference ours − nn: pair by tier input, input resample 1,000 times (seed 0),
Tier-3 samples are resampled and then averaged equally. Outputs: outputs/e3/eval/<split>/summary_<tag>.json and .md."""
import argparse, json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/e3"
KEYS = ["Dice_H", "clDice_H", "TD_H", "BD_H", "precision_H", "recall_H", "Dice_O", "Dice_Onb", "branch_recall", "branch_count_err"]
TIERS = ["t10", "t25", "t50"]
AN = ["airway", "cerebral", "pulmonary", "coronary", "liver", "aorta", "mesenteric"]


def nanmean(v):
    v = np.asarray([np.nan if x is None else x for x in v], float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="sel_ref"); ap.add_argument("--tag", default="main")
    ap.add_argument("--arms", default="none,direct,nn,ours,oracle,nopin"); ap.add_argument("--common", action="store_true", default=True)
    a = ap.parse_args(); E = OUT / "eval" / a.split
    R = [json.loads(l) for l in open(E / f"rows_{a.tag}.jsonl")]; arms = a.arms.split(",")
    per = defaultdict(lambda: defaultdict(list))                                     # (arm) → cid → [hang]
    meta = {}
    for r in R:
        per[r["arm"]][r["cid"]].append(r); meta[r["cid"]] = (r["tier"], r["an"])
    # Only use inputs common to all arms (common set)
    cids = sorted(set.intersection(*[set(per[x]) for x in arms if per[x]]))
    avg = {x: {c: {k: nanmean([q.get(k) for q in per[x][c]]) for k in KEYS} for c in cids} for x in arms if per[x]}
    best = {x: {c: {k: (np.nanmax if k not in ("branch_count_err",) else (lambda v: v[np.nanargmin(np.abs(v))]))(np.array([np.nan if q.get(k) is None else q[k] for q in per[x][c]], float))
                    if any(q.get(k) is not None for q in per[x][c]) else np.nan for k in KEYS} for c in cids} for x in arms if per[x]}
    res = dict(n_input=len(cids), by_tier={}, main={}, best_main={}, by_anat={})
    for x in avg:
        res["by_tier"][x] = {t: {k: nanmean([avg[x][c][k] for c in cids if meta[c][0] == t]) for k in KEYS} | {"n": sum(meta[c][0] == t for c in cids)} for t in TIERS}
        res["main"][x] = {k: nanmean([res["by_tier"][x][t][k] for t in TIERS]) for k in KEYS}
        bt = {t: {k: nanmean([best[x][c][k] for c in cids if meta[c][0] == t]) for k in KEYS} for t in TIERS}
        res["best_main"][x] = {k: nanmean([bt[t][k] for t in TIERS]) for k in KEYS}
        res["by_anat"][x] = {an: {k: nanmean([avg[x][c][k] for c in cids if meta[c][1] == an]) for k in KEYS} | {"n": sum(meta[c][1] == an for c in cids)} for an in AN}
    # Dice_O: average of all inputs (through line 2)
    res["dice_O_all"] = {x: nanmean([avg[x][c]["Dice_O"] for c in cids]) for x in avg}
    # Pairwise bootstrap: this method variants − nn (and Dice_O for direct); via lines (§82.42.135 / §82.42.140)
    rng = np.random.default_rng(0); boot = {}; res["pass"] = {}
    for me in [x for x in ("ours", "ours_tf") if x in avg]:
        if "nn" not in avg:
            break
        bm = {}
        for k in ("clDice_H", "TD_H"):
            d = {t: np.array([avg[me][c][k] - avg["nn"][c][k] for c in cids if meta[c][0] == t]) for t in TIERS}
            bs = [np.mean([np.nanmean(d[t][rng.integers(0, len(d[t]), len(d[t]))]) for t in TIERS if len(d[t])]) for _ in range(1000)]
            bm[k] = dict(diff=float(np.mean([np.nanmean(d[t]) for t in TIERS if len(d[t])])), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        d = np.array([avg[me][c]["Dice_O"] - avg["direct"][c]["Dice_O"] for c in cids]); bs = [np.nanmean(d[rng.integers(0, len(d), len(d))]) for _ in range(1000)]
        bm["Dice_O_minus_direct"] = dict(diff=float(np.nanmean(d)), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        boot[me] = bm; m = res["main"]
        res["pass"][me] = dict(beats_nn_clDice=bool(m[me]["clDice_H"] > m["nn"]["clDice_H"]), beats_nn_TD=bool(m[me]["TD_H"] > m["nn"]["TD_H"]),
                               obs_ok=bool(res["dice_O_all"][me] >= res["dice_O_all"]["direct"] - 0.5),
                               main_mean=float((m[me]["clDice_H"] + m[me]["TD_H"]) / 2))
        res["pass"][me]["n_pass"] = int(sum(res["pass"][me][k] for k in ("beats_nn_clDice", "beats_nn_TD", "obs_ok")))
    res["paired_boot"] = boot
    # diversity
    D = [json.loads(l) for l in open(E / f"div_{a.tag}.jsonl")]; Dm = {d["cid"]: d for d in D if d["cid"] in set(cids)}
    res["diversity"] = {x: {t: nanmean([Dm[c].get(f"div_{x}") for c in cids if meta[c][0] == t and c in Dm]) for t in TIERS} for x in ("ours", "ours_tf", "oracle")}
    # Disconnect count (geo line)
    disc = {}
    for x in ("ours", "ours_tf", "oracle", "nn", "nopin"):
        rows = []
        for f in sorted((OUT / "runs" / a.split / x).glob("rows_s*.jsonl")):
            rows += [json.loads(l) for l in open(f)]
        rows = list({r["sid"]: r for r in rows if r.get("cid") in set(cids) and "error" not in r}.values())   # Reverse filling may cause repeated rendering of the same sid: deduplicate by sid
        if rows:
            disc[x] = dict(n_sample=len(rows), sample_with_removed=int(sum(r["new_branch_removed"] > 0 for r in rows)), branches_removed=int(sum(r["new_branch_removed"] for r in rows)),
                           sample_with_disconnected=int(sum(r["new_branch_disconnected"] > 0 for r in rows)), branches_disconnected=int(sum(r["new_branch_disconnected"] for r in rows)),
                           new_branches=int(sum(r["n_new"] for r in rows)), anchors_removed=int(sum(r["new_anchor_removed_by_kc"] for r in rows)),
                           anchors_new=int(sum(r["new_anchor"] for r in rows)), errors=0)
    res["disconnect"] = disc
    # Interlacing ratio (second reading): average interlacing of arm / average interlacing of original case complete tree (e3_crossref.py)
    cf = E / "crossref.jsonl"
    if cf.exists():
        cr = {r["cid"]: r for r in map(json.loads, open(cf)) if "error" not in r}; cc = [c for c in cids if c in cr]
        ref = float(np.mean([cr[c]["crossing_orig"] for c in cc])); res["crossing"] = dict(orig=ref, obs=float(np.mean([cr[c]["crossing_obs"] for c in cc])), n=len(cc))
        for x in ("ours", "ours_tf", "oracle", "nn", "nopin"):
            rows = []
            for f in sorted((OUT / "runs" / a.split / x).glob("rows_s*.jsonl")):
                rows += [json.loads(l) for l in open(f)]
            v = defaultdict(list)
            for r in rows:
                if r.get("cid") in set(cc) and "crossing" in r:
                    v[r["cid"]].append(r["crossing"])
            if v:
                m = float(np.mean([np.mean(v[c]) for c in v])); res["crossing"][x] = m; res["crossing"][x + "_ratio"] = m / ref if ref > 0 else float("nan")
                res["crossing"][x + "_n"] = len(v)
    (E / f"summary_{a.tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    # md
    L = [f"# E3 Summary ({a.split}, {a.tag}, shared inputs {len(cids)})", "", "## Primary results (average over K candidates per input, then weight the three tiers equally)", "",
         "| arm| " + " | ".join(KEYS) + " |", "|" + "---|" * (len(KEYS) + 1)]
    for x in res["main"]:
        L.append(f"| {x} | " + " | ".join(f"{res['main'][x][k]:.2f}" for k in KEYS) + " |")
    L += ["", "## Tier division", ""]
    for t in TIERS:
        L += [f"### {t}", "", "| arm| n | " + " | ".join(KEYS) + " |", "|" + "---|" * (len(KEYS) + 2)]
        for x in res["by_tier"]:
            b = res["by_tier"][x][t]; L.append(f"| {x} | {b['n']} | " + " | ".join(f"{b[k]:.2f}" for k in KEYS) + " |")
        L.append("")
    L += ["## Best of K (equal weight across the three tiers)", "", "| arm| " + " | ".join(KEYS) + " |", "|" + "---|" * (len(KEYS) + 1)]
    for x in res["best_main"]:
        L.append(f"| {x} | " + " | ".join(f"{res['best_main'][x][k]:.2f}" for k in KEYS) + " |")
    L += ["", "## Dissection (all tiers merged)", ""]
    for an in AN:
        L += [f"### {an}", "", "| arm| n | " + " | ".join(KEYS) + " |", "|" + "---|" * (len(KEYS) + 2)]
        for x in res["by_anat"]:
            b = res["by_anat"][x][an]; L.append(f"| {x} | {b['n']} | " + " | ".join(f"{b[k]:.2f}" for k in KEYS) + " |")
        L.append("")
    L += ["By lines and paired intervals", "", "```", json.dumps(dict(pass_=res.get("pass"), dice_O_all=res["dice_O_all"], paired_boot=boot, diversity=res["diversity"], disconnect=disc, crossing=res.get("crossing")),
                                                     indent=1, ensure_ascii=False), "```"]
    (E / f"summary_{a.tag}.md").write_text("\n".join(L))
    print("\n".join(L[:12])); print(json.dumps(dict(pass_=res.get("pass"), dice_O_all=res["dice_O_all"], paired_boot=boot), ensure_ascii=False))


if __name__ == "__main__":
    main()
