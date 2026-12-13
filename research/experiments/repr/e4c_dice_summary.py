#!/usr/bin/env python3
"""E4 §82.42.145 B: E4c per-case metric aggregation. Read outputs/e4/e4c_dice/<set>/<slice>/metrics.jsonl (eval_masks.py --no-inner-kc) and tocrop.json
→ outputs/e4/e4c_dice/summary_<set>.{md,json}. Mean and median of DSC (Dice)/clDice/TD/BD/precision/recall per layer and main anatomy, along with n and failure count;
Expected count = the total number of cases from all sources in this anatomy set (failure = no mask or evaluation error); additionally, report the mean combined by 4 main anatomies per case. Usage: python e4c_dice_summary.py train|val"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; MAIN = ["airway", "pulmonary", "coronary", "liver"]
K6 = ("DSC", "clDice", "TD", "BD", "precision", "recall"); NEXP = dict(airway=179, pulmonary=270, coronary=96, liver=68)
ZH = dict(airway="Airway", pulmonary="pulmonary", coronary="Coronary arteries", liver="hepatic")
sys.path.insert(0, str(ROOT / "experiments/repr"))


def main():
    st = sys.argv[1]; base = ROOT / "outputs/e4/e4c_dice" / st; import g0_common as G
    an_of = {}
    for an in MAIN:
        for u in G.by_anat("Val")[an] if st == "val" else json.load(open(ROOT / "outputs/e4/attrs_real_sel_ref.json"))["attrs"][an]:
            an_of[u] = an
    out = {}; md = [f"# E4c per case metrics ({st}; eval_masks.py --no-inner-kc; mask from source case; single seed)\n",
                    "Per grid: mean (median). DSC, TD, BD, precision, recall are % (eval_masks output unchanged), clDice is 0–1.\n"]
    for L in ("L0", "L1", "L2"):
        f = base / L / "metrics.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in open(f) if l.strip()]; ok = [r for r in rows if "error" not in r]; out[L] = {}
        md += [f"\n## {L}\n", "| anatomy| n / expected| " + " | ".join(K6) + " |", "|---|---|" + "---|" * len(K6)]
        groups = [(an, [r for r in ok if an_of.get(r["uid"]) == an]) for an in MAIN] + [("pooled", [r for r in ok if an_of.get(r["uid"]) in MAIN])]
        for an, rs in groups:
            nexp = sum(NEXP.values()) if an == "pooled" else NEXP[an]; d = dict(n=len(rs), n_expected=nexp)
            cells = []
            for k in K6:
                v = np.array([r[k] for r in rs], float); v = v[np.isfinite(v)]; sc = 1
                d[k] = dict(mean=float(v.mean()), median=float(np.median(v))) if len(v) else None
                cells.append(f"{sc * v.mean():.{1 if k != 'clDice' else 3}f} ({sc * np.median(v):.{1 if k != 'clDice' else 3}f})" if len(v) else "—")
            out[L][an] = d; md.append(f"| {ZH.get(an, an)} | {len(rs)} / {nexp} | " + " | ".join(cells) + " |")
        tc = json.load(open(base / L / "tocrop.json"))["rows"]; out[L]["outside_crop_vox"] = int(sum(r["outside_crop"] for r in tc))
        out[L]["n_error"] = len(rows) - len(ok); md.append(f"\nEvaluation error {len(rows) - len(ok)}; Sum of voxels discarded outside clipping volume {out[L]['outside_crop_vox']}.")
    (ROOT / f"outputs/e4/e4c_dice/summary_{st}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (ROOT / f"outputs/e4/e4c_dice/summary_{st}.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
