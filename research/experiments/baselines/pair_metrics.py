#!/usr/bin/env python3
"""§82.41: Arm pairing (per case) on shared cases: J-layer difference of six metrics + decoupled topology indicators (median across 21 datasets)
Weighted average) and Wilcoxon signed-rank test; optional bytes (bytes field from bytes.jsonl in each arm)."""
import argparse, json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

KEYS = ("DSC", "clDice", "TD", "BD", "precision", "recall", "TD_k", "BD_k", "clDice_k", "db0", "db1")


def load(d, name):
    f = Path(d) / name
    out = {}
    if f.is_file():
        for l in open(f):
            r = json.loads(l)
            if "error" not in r:
                out[r["uid"]] = r
    return out


def J(rows, us, f):
    by = defaultdict(list)
    for u in us:
        by[u.split("__")[0]].append(f(rows[u]))
    return float(np.mean([np.median(v) for v in by.values()]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref", required=True); ap.add_argument("--run", required=True); ap.add_argument("--label", default="")
    ap.add_argument("--uids-file", type=Path, default=None); ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    R, S = load(a.ref, "metrics.jsonl"), load(a.run, "metrics.jsonl")
    us = sorted(set(R) & set(S))
    if a.uids_file:
        want = {l.strip() for l in open(a.uids_file) if l.strip()}; us = [u for u in us if u in want]
    out = dict(label=a.label, ref=a.ref, run=a.run, n=len(us), n_ds=len({u.split("__")[0] for u in us}), stats={})
    for k in KEYS:
        if not all(k in R[u] and k in S[u] for u in us):
            continue
        d = np.array([S[u][k] - R[u][k] for u in us], float)
        out["stats"][k] = dict(ref=J(R, us, lambda x: x[k]), run=J(S, us, lambda x: x[k]), p=float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0,
                               mean_ref=float(np.mean([R[u][k] for u in us])), mean_run=float(np.mean([S[u][k] for u in us])))
        out["stats"][k]["d"] = out["stats"][k]["run"] - out["stats"][k]["ref"]
    BR, BS = load(a.ref, "bytes.jsonl"), load(a.run, "bytes.jsonl")
    if all(u in BR and u in BS for u in us) and us:
        d = np.array([BS[u]["bytes"] - BR[u]["bytes"] for u in us], float)
        out["stats"]["bytes"] = dict(ref=J(BR, us, lambda x: x["bytes"]), run=J(BS, us, lambda x: x["bytes"]),
                                     p=float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)
        out["stats"]["bytes"]["d"] = out["stats"]["bytes"]["run"] - out["stats"]["bytes"]["ref"]
    if a.json:
        a.json.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{a.label}: shared {len(us)} Example ({out['n_ds']} a dataset)")
    for k, s in out["stats"].items():
        f = "{:.4f}" if k in ("clDice", "clDice_k") else "{:.2f}"
        print(f"  {k:10s} {f.format(s['ref']):>9s} → {f.format(s['run']):>9s} ({s['d']:+.4f}, p {s['p']:.2g})")


if __name__ == "__main__":
    main()
