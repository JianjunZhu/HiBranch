#!/usr/bin/env python3
"""修正表示 E4 Val 与原 E4 Val 的并列对照（EXPERIMENT_LOG §82.42.197）。只读已落盘读数，不重算任何指标。
→ outputs/repfix/e4/read/compare_<tag>.md：① 码层控制（ρ / 误差 ÷ σ，被控属性）② P1a 与主键（g5_val_eval，eval1 / eval2）
③ 掩膜层控制（e4_vt_rej 同一测量；含本方法掩膜层拒绝采样 oursM 与 VesselTok 正面比）④ E4c 逐例 Dice / clDice（L0 / L1 / L2）。
注意：码层目标与 σ 已在修正码库上重算，新旧「误差 ÷ σ」不能直接相减；掩膜层目标与 σ 两边相同，可直接比。"""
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
    L = [f"# E4 Val：原表示 vs 修正表示（{tag}；单种子；读后不调）", ""]
    co, cn = J("outputs/e4/read/control_val.json"), J(f"outputs/repfix/e4/read/control_{tag}.json")
    L += ["## ① 码层控制（被控属性；ρ / 误差 ÷ σ，气 / 肺 / 冠 / 肝；目标与 σ 新旧各自的码库）", "", "| 臂 | 原 | 修正 |", "|---|---|---|"]
    for nm in cn:
        r = cn[nm]; o = co.get(nm) if co else None
        for n in r["ctrl"]:
            cell = lambda R: " · ".join(f"{f2(R['table'][an][n]['rho'])}/{f2(R['table'][an][n]['err_mean'])}" for an in MAIN) if R else "—"
            L.append(f"| {nm} | {cell(o)} | {cell(r)} |")
    L += ["", "## ② P1a（%，气 / 肺 / 冠 / 肝）与主键 mean|P1a − 50|", "", "| 臂 | 原 P1a | 修正 P1a | 原主键 | 修正主键 |", "|---|---|---|---:|---:|"]
    for e in ("eval1", "eval2"):
        so, sn = J(f"outputs/e4/val/{e}/summary.json"), J(f"{O}/val/{e}/summary.json")
        if not sn:
            continue
        for arm in sn["chain_key"]:
            p = lambda S: " / ".join(f"{S['by_anat'][an][arm]['P1a']:.1f}" for an in MAIN) if S and arm in S["chain_key"] else "—"
            L.append(f"| {arm}（{e}） | {p(so)} | {p(sn)} | {f2(so['chain_key'].get(arm)) if so else '—'} | {f2(sn['chain_key'][arm])} |")
    vo, vn = J("outputs/e4/vt/read/control_val.json"), J(f"outputs/repfix/e4/vt/read/control_{tag}.json")
    L += ["", "## ③ 掩膜层控制（e4_vt_rej 冻结 CMP 测量；目标、σ 新旧相同；ρ / 误差 ÷ σ，气 / 肺 / 冠 / 肝；KS = 未控属性对 Val 真实的 KS 均值）", "",
          "| 臂 | 属性 | 原 | 修正 | 原 KS | 修正 KS |", "|---|---|---|---|---|---|"]
    if vn:
        for nm, r in vn["arms"].items():
            if "table" not in r:
                continue
            o = (vo or {}).get("arms", {}).get(nm)
            for n in (r["ctrl"] or ["—"]):
                cell = lambda R: "—" if (R is None or n == "—") else " · ".join(f"{f2(R['table'][an][n]['rho'])}/{f2(R['table'][an][n]['err_mean'])}" for an in MAIN)
                ks = lambda R: "—" if R is None else " / ".join(f"{np.mean([R['table'][an][x]['ks_real'] for x in ATTRS if x not in R['ctrl'] and R['table'][an][x]['ks_real'] is not None]):.3f}" for an in MAIN)
                L.append(f"| {nm} | {n} | {cell(o)} | {cell(r)} | {ks(o)} | {ks(r)} |")
    L += ["", "## ④ E4c 逐例指标（Val；均值：DSC / clDice / precision / recall）", "", "| 层 | 原 | 修正 | 例数 原 / 修正 |", "|---|---|---|---|"]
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
