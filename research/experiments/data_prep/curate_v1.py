#!/usr/bin/env python3
"""Normal morphology rules v1 (EXPERIMENT_LOG §78.5 / §79): Calculate component structures for all cases (including test) and determine inclusion/exclusion.

Criterion: retain component (≥ max(100 voxels, 1% of largest component)) of 26-connected components occupying mask ≥0.90, and "main component"
(Number of mask voxels ≥5% falls within the allowed anatomy morphology range. Read-only mask, count connected components,
Belongs to "QC summary test read-only"; rules registered before reading test. No files deleted; only outputs list.
"""
import argparse, glob, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np


import probe_datasets as P

RULES = {  # Number of main components allowed (modified according to ColonVessels segmentation list for two rows of mesentery, see §79.1)
    "CrossAir": (1, 1), "ATM22": (1, 1),
    "COSTA": (1, 3), "TopBrain-CT-A": (1, 3), "TopBrain-MR-A": (1, 3),
    "Lung3D-A": (1, 2), "AirRC-A": (1, 2), "HiPaS-A": (1, 2), "PARSE2022": (1, 2),
    "Lung3D-V": (1, 4), "AirRC-V": (1, 4), "HiPaS-V": (1, 4),
    "ImageCAS": (2, 2),
    "HVM-PV": (1, 1), "HVA-CT-PV": (1, 1), "HVM-HV": (1, 4), "HVA-CT-HV": (1, 4),   # v1.1: Hepatic veins 1–4 (approved by user 09-25)
    "TS-Aorta": (1, 1), "AVT": (1, 1),
    "ColonVessels-A": (1, 7), "ColonVessels-V": (1, 3),
}
KEPT_MIN, MAJOR_FRAC = 0.90, 0.05


def one(it):
    from scipy import ndimage as ndi
    sys.path.insert(0, str(P.ROOT / "experiments/spectral/scripts"))
    from tree_reconstruct import keep_components
    a, sp, _ = P.load(it)
    m = P.foreground(a, it["rule"]); del a
    out = dict(key=f'{it["ds"]}|{it["case"]}', ds=it["ds"], case=it["case"], probe=it.get("probe", ""), note=it.get("note", ""))
    if not m.any():
        out.update(fg=0, kept_frac=0.0, n_major=0); return out
    c, _ = P._crop(m, pad=1); tot = float(c.sum())
    lab, n = ndi.label(c, np.ones((3, 3, 3), dtype=bool)); sz = np.bincount(lab.ravel())[1:]
    kept = keep_components(c)
    out.update(fg=int(tot), kept_frac=float(kept.sum() / tot), n_major=int((sz >= MAJOR_FRAC * tot).sum()),
               comp_fracs=[round(float(x) / tot, 4) for x in np.sort(sz)[::-1][:8]])
    return out


def decide(r):
    lo, hi = RULES[r["ds"]]
    why = []
    if r["kept_frac"] < KEPT_MIN:
        why.append(f"Keep component ratio {r['kept_frac']:.2f}<{KEPT_MIN}")
    if not (lo <= r["n_major"] <= hi):
        why.append(f"main component {r['n_major']} not in {lo}–{hi}")
    return why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "decide"])
    ap.add_argument("--shards", type=int, default=1); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--out", default=str(P.ROOT / "outputs/curation_v1_2026-09-25"))
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.mode == "run":
        items = [it for it in json.load(open(P.CFG / "manifest.json")) if it["ds"] in RULES]
        items = [it for i, it in enumerate(items) if i % a.shards == a.shard]
        fn = out / f"comp_s{a.shard:02d}.jsonl"
        done = {json.loads(l)["key"] for l in open(fn)} if fn.exists() else set()
        with open(fn, "a") as fh:
            for it in items:
                if f'{it["ds"]}|{it["case"]}' in done:
                    continue
                try:
                    res = one(it)
                except Exception as e:
                    res = dict(key=f'{it["ds"]}|{it["case"]}', ds=it["ds"], case=it["case"], error=repr(e)[:300])
                fh.write(json.dumps(res) + "\n"); fh.flush()
        return
    R = {}
    for f in sorted(glob.glob(str(out / "comp_s*.jsonl"))):
        for line in open(f):
            r = json.loads(line); R[r["key"]] = r
    by = defaultdict(lambda: {"included": [], "excluded": []})
    errs = [r for r in R.values() if "error" in r]
    for r in sorted(R.values(), key=lambda r: r["key"]):
        if "error" in r:
            continue
        why = decide(r)
        if why:
            by[r["ds"]]["excluded"].append(dict(case=r["case"], reason="; ".join(why), note=r["note"],
                                                n_major=r["n_major"], kept_frac=round(r["kept_frac"], 3)))
        else:
            by[r["ds"]]["included"].append(r["case"])
    res = dict(rule_version="v1.1 (2026-09-25: Hepatic vein allowed range 1–3 changed to 1–4, see EXPERIMENT_LOG §79.4)", rule=dict(kept_min=KEPT_MIN, major_frac=MAJOR_FRAC, major_range=RULES,
                         keep_components="max(100 voxels, 1% of largest), 26-connected"),
               errors=[e["key"] for e in errs], datasets=by)
    dst = P.ROOT / "configs/experiments/data_curation_v1.json"
    json.dump(res, open(dst, "w"), ensure_ascii=False, indent=1)
    print(f"read error {len(errs)}; wrote {dst}")
    print("| dataset | Number of allowed subject components | all | included | excluded | Exclude case (reason) |"); print("|---|---|---:|---:|---:|---|")
    for ds in RULES:
        if ds not in by:
            continue
        inc, exc = by[ds]["included"], by[ds]["excluded"]
        lo, hi = RULES[ds]
        ex = "; ".join(f"{e['case']} ({e['reason']}; {e['note']})" for e in exc[:6]) + ("……" if len(exc) > 6 else "")
        print(f"| {ds} | {lo}–{hi} | {len(inc) + len(exc)} | {len(inc)} | {len(exc)} | {ex} |")


if __name__ == "__main__":
    main()
