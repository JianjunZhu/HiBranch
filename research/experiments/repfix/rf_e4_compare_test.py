#!/usr/bin/env python3
"""Correct the parallelism and pre-registration gate determination between E4:Val once (§91) and freezing Test once (EXPERIMENT_LOG §82.42.201 item 2). Read only saved disk values, do not recalculate any indicators; write before any Test reading.
→ outputs/repfix/e4/read/compare_test.md / .json
Door (retain original pre-registered, unmodified):
  Code level (§82.42.132): Controlled attribute has ρ ≥ 0.5 on 4 primary anatomy and ΔP1a (arm − this method U, same assessment) ≤ +5 → Pass. Applies to G_<attribute>@γ* at code level REJ2 / REJ8.
  Mask layer (§82.42.162): For each (attribute, K), 4 main anatomies ρ ≥ 0.5 and ΔP1a (relative to respective U: this method U / VT_U) ≤ +5. For oursM_REJK and VT_REJK.
  ρ = target vs. achieved Spearman; error = |Actual − Target| ÷ σ (σ = Train pool); KS = mean KS value of uncontrolled attributes against the true distribution under the same split. All single seeds.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; O = "outputs/repfix/e4"
MAIN = ["airway", "pulmonary", "coronary", "liver"]; ATTRS = ["size", "rootr", "length", "tort", "angle"]
ZH = dict(size="scale", rootr="root radius", length="total length", tort="Tortuosity", angle="Bifurcation angle")


def J(p):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else None


def f2(x):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.2f}"


def p1a(S, arm):
    return None if (S is None or arm not in S["chain_key"]) else [S["by_anat"][an][arm]["P1a"] for an in MAIN]


def gate(rho, dp):
    if rho is None or dp is None or any(r is None or not np.isfinite(r) for r in rho):
        return None
    return bool(all(r >= 0.5 for r in rho) and all(d <= 5 for d in dp))


def yn(g):
    return "—" if g is None else ("pass" if g else "fail")


def main():
    res = dict(code={}, mask={}); L = ["# E4 Correction Representation: Val once vs. freeze Test once (single seed; no adjustment after reading)", "",
                                        "Gate: code level §82.42.132 (4 anatomic ρ ≥ 0.5 and ΔP1a ≤ +5, ΔP1a = arm − this method U); mask level §82.42.162 (same formula, VT relative to VT_U). Four values sequentially are airway / lung / coronary / liver.", ""]
    # ---------------- ① code level
    cv, ct = J(f"{O}/read/control_val.json"), J(f"{O}/read/control_test.json")
    ev = {k: J(f"{O}/val/{k}/summary.json") for k in ("eval1", "eval2")}; et = {k: J(f"{O}/test/{k}/summary.json") for k in ("eval1", "eval2")}

    def code_dp(E, pre, nm):
        for S in E.values():
            a, u = p1a(S, f"{pre}_{nm}"), p1a(S, f"{pre}_U_m0")
            if a is not None and u is not None:
                return [x - y for x, y in zip(a, u)], a, u
        return None, None, None
    L += ["## ① Code level control and code level gate (e4_attr protocol; target = same partitioned real case attributes)", "",
          "| arm | split | ρ | error ÷ σ | P1a | ΔP1a | gate |", "|---|---|---|---|---|---|---|"]
    for nm in ["G_" + a for a in ATTRS] + [f"REJ{K}_{a}" for a in ATTRS for K in (2, 8)]:
        for sp, C, E, pre in (("Val", cv, ev, "V"), ("Test", ct, et, "T")):
            if not C or nm not in C:
                continue
            n = C[nm]["ctrl"][0]; tb = C[nm]["table"]
            rho = [tb[an][n]["rho"] for an in MAIN]; err = [tb[an][n]["err_mean"] for an in MAIN]
            dp, a, _ = code_dp(E, pre, nm); g = gate(rho, dp)
            res["code"].setdefault(nm, {})[sp] = dict(rho=rho, err=err, P1a=a, dP1a=dp, gate=g)
            L.append(f"| {nm} | {sp} | {' / '.join(f2(x) for x in rho)} | {' / '.join(f2(x) for x in err)} | "
                     f"{' / '.join(f'{x:.1f}' for x in a) if a else '—'} | {' / '.join(f'{x:+.1f}' for x in dp) if dp else '—'} | {yn(g)} |")
    for sp, E, pre in (("Val", ev, "V"), ("Test", et, "T")):
        u = p1a(E["eval1"], f"{pre}_U_m0")
        if u:
            L.append(f"\nHiBranch U ({sp})P1a: {' / '.join(f'{x:.1f}' for x in u)}; primary key {f2(E['eval1']['chain_key'][f'{pre}_U_m0'])}")
    L.append("\nPostprocessing scale control (no gate) ΔP1a: ")
    for nm in ("PS_size", "PS_rootr", "PS_length"):
        cells = []
        for sp, E, pre in (("Val", ev, "V"), ("Test", et, "T")):
            dp, _, _ = code_dp(E, pre, nm); cells.append(f"{sp} {' / '.join(f'{x:+.1f}' for x in dp) if dp else '—'}")
        L.append(f"- {nm}: " + "; ".join(cells))
    # ---------------- ② mask layer
    mv, mt = J(f"{O}/vt/read/control_val.json"), J(f"{O}/vt/read/control_test.json")
    e3v, e3t = J(f"{O}/val/eval3/summary.json"), J(f"{O}/test/eval3/summary.json")
    evv, evt = J("outputs/e4/vt/eval/val/summary.json"), J(f"{O}/vt/eval/test/summary.json")
    cpv, cpt = J("outputs/e4/vt/read/copy_val.json"), J(f"{O}/vt/read/copy_test.json")

    def ks(r):
        return [float(np.mean([r["table"][an][x]["ks_real"] for x in ATTRS if x not in r["ctrl"] and r["table"][an][x]["ks_real"] is not None])) for an in MAIN]
    L += ["", "## ② Mask layer control (freeze CMP measurement; target / σ is irrelevant) and mask layer gate: ourM selects 8 out of K mask layers against VesselTok (VT)", "",
          "| attribute | K | method | split | ρ | error ÷ σ | Uncontrolled KS | ΔP1a | gate | Copy rate Air/Coronary % |", "|---|---|---|---|---|---|---|---|---|---|"]
    for a in ATTRS:
        for K in (2, 4, 8):
            for meth, key, E_pair, upre in (("This method", f"oursM_REJ{K}_{a}", ((e3v, "V_"), (e3t, "T_")), ("V_U_m0", "T_U_m0")),
                                            ("VesselTok", f"VT_REJ{K}_{a}", ((evv, ""), (evt, "")), ("VT_U", "VT_U"))):
                for (sp, M, cp), (E, pre), uarm in zip((("Val", mv, cpv), ("Test", mt, cpt)), E_pair, upre):
                    if not M or key not in M["arms"]:
                        continue
                    r = M["arms"][key]; rho = [r["table"][an][a]["rho"] for an in MAIN]; err = [r["table"][an][a]["err_mean"] for an in MAIN]
                    pa, pu = p1a(E, f"{pre}{key}"), p1a(E, uarm); dp = [x - y for x, y in zip(pa, pu)] if pa and pu else None; g = gate(rho, dp)
                    c = (cp or {}).get(key); cps = f"{c['airway']['copy_rate']:.1f} / {c['coronary']['copy_rate']:.1f}" if c else "—"
                    res["mask"].setdefault(key, {})[sp] = dict(rho=rho, err=err, ks=ks(r), dP1a=dp, gate=g)
                    L.append(f"| {ZH[a]} | {K} | {meth} | {sp} | {' / '.join(f2(x) for x in rho)} | {' / '.join(f2(x) for x in err)} | "
                             f"{' / '.join(f'{x:.3f}' for x in ks(r))} | {' / '.join(f'{x:+.1f}' for x in dp) if dp else '—'} | {yn(g)} | {cps} |")
    L += ["", "Mask layer: this method employs code level guidance for G_<property>, code level rejection sampling codeREJ, and uncontrolled KS of U / VT_U (on the same split real): ", "", "| arm | split | Controlled property ρ | error ÷ σ | Uncontrolled KS |", "|---|---|---|---|---|"]
    for nm in ["U", "VT_U"] + ["G_" + a for a in ATTRS] + [f"codeREJ{K}_{a}" for K in (2, 8) for a in ATTRS]:
        for sp, M in (("Val", mv), ("Test", mt)):
            if not M or nm not in M["arms"]:
                continue
            r = M["arms"][nm]; n = r["ctrl"][0] if r["ctrl"] else None
            rho = " / ".join(f2(r["table"][an][n]["rho"]) for an in MAIN) if n else "—"; err = " / ".join(f2(r["table"][an][n]["err_mean"]) for an in MAIN) if n else "—"
            L.append(f"| {nm} | {sp} | {rho} | {err} | {' / '.join(f'{x:.3f}' for x in ks(r))} |")
    for sp, E in (("Val", evv), ("Test", evt)):
        u = p1a(E, "VT_U")
        if u:
            L.append(f"\nVT_U ({sp})P1a: {' / '.join(f'{x:.1f}' for x in u)}")
    # ---------------- ③ Counting
    L += ["", "## ③ Gate counting", "", "| group | Val | Test |", "|---|---|---|"]
    groups = [("Code level guidance G@γ*", [f"G_{a}" for a in ATTRS], "code"), ("code level REJ2", [f"REJ2_{a}" for a in ATTRS], "code"), ("code level REJ8", [f"REJ8_{a}" for a in ATTRS], "code"),
              ("Mask layer ourM (15 groups)", [f"oursM_REJ{K}_{a}" for a in ATTRS for K in (2, 4, 8)], "mask"),
              ("Mask layer VesselTok (15 sets)", [f"VT_REJ{K}_{a}" for a in ATTRS for K in (2, 4, 8)], "mask")]
    cnt = {}
    for gname, keys, lay in groups:
        cells = []
        for sp in ("Val", "Test"):
            gs = [res[lay].get(k, {}).get(sp, {}).get("gate") for k in keys]; ok = [k for k, g in zip(keys, gs) if g]
            cells.append(f"{len(ok)} / {sum(g is not None for g in gs)} ({', '.join(ok) if ok else 'none'})"); cnt[f"{gname}|{sp}"] = ok
        L.append(f"| {gname} | {cells[0]} | {cells[1]} |")
    # -- ④ Interpenetration / E4c (if exists)
    L += ["", "## ④ Code level crossing (one crossing point pair per 100 branches; e4_read.crossing protocol)", ""]
    for sp, real, pre, dirs in (("Val", "cross_real_val", "V", None), ("Test", "cross_real_test", "T", None)):
        cells = []
        for nm in [real] + [f"cross_{pre}_U_m0"] + [f"cross_{pre}_G_{a}" for a in ATTRS]:
            d = J(f"{O}/read/{nm}.json")
            if d:
                cells.append(f"{nm.replace('cross_', '')} " + " / ".join(f"{np.mean([100 * v[0] / v[1] for v in d[an].values() if not isinstance(v, str)]):.2f}" for an in MAIN))
        L.append(f"- {sp}: " + "; ".join(cells))
    L += ["", "## ⑤ E4c per-case metrics (DSC / clDice / precision / recall mean; number of cases)", "", "| layer | Val | Test |", "|---|---|---|"]
    for nm in ("L0", "L1", "L2"):
        cells = []
        for sp in ("val", "test"):
            p = ROOT / f"{O}/{sp}/e4c_dice/{nm}/metrics.jsonl"
            if not p.exists():
                cells.append("PENDING"); continue
            R = [json.loads(l) for l in open(p) if l.strip()]; R = [r for r in R if "DSC" in r]
            cells.append(" / ".join(f"{np.mean([r[k] for r in R]):.3f}" if k == "clDice" else f"{np.mean([r[k] for r in R]):.2f}" for k in ("DSC", "clDice", "precision", "recall")) + f" ({len(R)})")
        L.append(f"| {nm} | {cells[0]} | {cells[1]} |")
    out = ROOT / f"{O}/read/compare_test.md"; out.write_text("\n".join(L) + "\n")
    (ROOT / f"{O}/read/compare_test.json").write_text(json.dumps(dict(res=res, passed=cnt), indent=1, ensure_ascii=False, default=float))
    print("\n".join(L)); print("→", out)


if __name__ == "__main__":
    main()
