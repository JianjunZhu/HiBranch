#!/usr/bin/env python3
"""Correct the side-by-side comparison between E4 Val and original E4 Val (EXPERIMENT_LOG §82.42.197). Read only saved disk values; do not recalculate any metrics.
→ outputs/repfix/e4/read/compare_<tag>.md: ① Code level control (ρ / error ÷ σ, controlled attribute) ② P1a with primary key (g5_val_eval, eval1 / eval2)
③ Mask layer control (e4_vt_rej same measurement; includes ourM and VesselTok frontal comparison with mask layer rejection sampling) ④ E4c per-case Dice / clDice (L0 / L1 / L2).
Note: The code level target and σ have been recomputed on the corrected code bank; the old and new "error ÷ σ" cannot be directly subtracted; the mask layer target and σ are identical on both sides, allowing direct comparison."""
import argparse, json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MAIN = ["airway", "pulmonary", "coronary", "liver"]; ATTRS = ["size", "rootr", "length", "tort", "angle"]


def J(p):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else None


def f2(x):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="val", choices=["val", "smoke"]); a = ap.parse_args()
    tag = a.mode; O = "outputs/repfix/e4" if a.mode == "val" else "outputs/repfix/e4_smoke"
    L = [f"# E4 Val: original representation vs corrected representation ({tag}; single seed; no post-read adjustment)", ""]
    co, cn = J("outputs/e4/read/control_val.json"), J(f"outputs/repfix/e4/read/control_{tag}.json")
    L += ["Code level control (controlled attributes; ρ / error ÷ σ, airway / pulmonary / coronary / hepatic; target and σ code bank for old and new)", "", "| arm | original | corrected |", "|---|---|---|"]
    for nm in cn:
        r = cn[nm]; o = co.get(nm) if co else None
        for n in r["ctrl"]:
            cell = lambda R: " · ".join(f"{f2(R['table'][an][n]['rho'])}/{f2(R['table'][an][n]['err_mean'])}" for an in MAIN) if R else "—"
            L.append(f"| {nm} | {cell(o)} | {cell(r)} |")
    L += ["", "## ② P1a (%, airway / pulmonary / coronary / hepatic) and primary mean|P1a − 50|", "", "| arm | Original P1a | Correct P1a | original key | corrected key |", "|---|---|---|---:|---:|"]
    for e in ("eval1", "eval2"):
        so, sn = J(f"outputs/e4/val/{e}/summary.json"), J(f"{O}/val/{e}/summary.json")
        if not sn:
            continue
        for arm in sn["chain_key"]:
            p = lambda S: " / ".join(f"{S['by_anat'][an][arm]['P1a']:.1f}" for an in MAIN) if S and arm in S["chain_key"] else "—"
            L.append(f"| {arm} ({e}) | {p(so)} | {p(sn)} | {f2(so['chain_key'].get(arm)) if so else '—'} | {f2(sn['chain_key'][arm])} |")
    vo, vn = J("outputs/e4/vt/read/control_val.json"), J(f"outputs/repfix/e4/vt/read/control_{tag}.json")
    L += ["", "Mask layer control (freeze CMP measurement for e4_vt_rej; target, σ unchanged; ρ / error ÷ σ, airway / pulmonary / coronary / hepatic; KS = mean KS of uncontrolled attributes against Val true)", "",
          "| arm | attribute | original | corrected | original KS | Correct KS |", "|---|---|---|---|---|---|"]
    if vn:
        for nm, r in vn["arms"].items():
            if "table" not in r:
                continue
            o = (vo or {}).get("arms", {}).get(nm)
            for n in (r["ctrl"] or ["—"]):
                cell = lambda R: "—" if (R is None or n == "—") else " · ".join(f"{f2(R['table'][an][n]['rho'])}/{f2(R['table'][an][n]['err_mean'])}" for an in MAIN)
                ks = lambda R: "—" if R is None else " / ".join(f"{np.mean([R['table'][an][x]['ks_real'] for x in ATTRS if x not in R['ctrl'] and R['table'][an][x]['ks_real'] is not None]):.3f}" for an in MAIN)
                L.append(f"| {nm} | {n} | {cell(o)} | {cell(r)} | {ks(o)} | {ks(r)} |")
    L += ["", "## ④ E4c Per-case metrics (Val; mean: DSC / clDice / precision / recall)", "", "| layer | original | corrected | Number of cases original / corrected |", "|---|---|---|---|"]
    for nm in ("L0", "L1", "L2"):
        def m(p):
            p = ROOT / p
            if not p.exists():
                return None, 0
            R = [json.loads(l) for l in open(p) if l.strip()]; R = [r for r in R if "DSC" in r]
            return " / ".join(f"{np.mean([r[k] for r in R]):.3f}" if k == "clDice" else f"{np.mean([r[k] for r in R]):.2f}" for k in ("DSC", "clDice", "precision", "recall")) if R else None, len(R)
        (a1, n1), (a2, n2) = m(f"outputs/e4/e4c_dice/val/{nm}/metrics.jsonl"), m(f"{O}/val/e4c_dice/{nm}/metrics.jsonl")
        L.append(f"| {nm} | {a1 or '—'} | {a2 or '—'} | {n1} / {n2} |")
    out = ROOT / f"outputs/repfix/e4/read/compare_{tag}.md"; out.write_text("\n".join(L) + "\n"); print("\n".join(L)); print("→", out)


if __name__ == "__main__":
    main()
