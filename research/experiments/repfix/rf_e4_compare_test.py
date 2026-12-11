#!/usr/bin/env python3
"""修正表示 E4：Val 一次（§91）与冻结 Test 一次（EXPERIMENT_LOG §82.42.201 第 2 项）的并列与预登记门判定。只读已落盘读数，不重算任何指标；写于任何 Test 读数之前。
→ outputs/repfix/e4/read/compare_test.md / .json
门（沿用原预登记，不改）：
  码层（§82.42.132）：被控属性在 4 个主解剖上 ρ ≥ 0.5 且 ΔP1a（臂 − 本方法 U，同一次评估）≤ +5 → 过。用于 G_<属性>@γ*、码层 REJ2 / REJ8。
  掩膜层（§82.42.162）：每（属性，K）4 个主解剖 ρ ≥ 0.5 且 ΔP1a（相对各自的 U：本方法 U / VT_U）≤ +5。用于 oursM_REJK 与 VT_REJK。
  ρ = 目标对实得的 Spearman；误差 = |实得 − 目标| ÷ σ（σ = Train 池）；KS = 未控属性对同一划分真实分布的 KS 均值。全部单种子。
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; O = "outputs/repfix/e4"
MAIN = ["airway", "pulmonary", "coronary", "liver"]; ATTRS = ["size", "rootr", "length", "tort", "angle"]
ZH = dict(size="尺度", rootr="根半径", length="总长", tort="迂曲度", angle="分叉角")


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
    return "—" if g is None else ("过" if g else "不过")


def main():
    res = dict(code={}, mask={}); L = ["# E4 修正表示：Val 一次 vs 冻结 Test 一次（单种子；读后不调）", "",
                                        "门：码层 §82.42.132（4 主解剖 ρ ≥ 0.5 且 ΔP1a ≤ +5，ΔP1a = 臂 − 本方法 U）；掩膜层 §82.42.162（同式，VT 相对 VT_U）。四个数依次为气道 / 肺 / 冠脉 / 肝。", ""]
    # ---------------- ① 码层
    cv, ct = J(f"{O}/read/control_val.json"), J(f"{O}/read/control_test.json")
    ev = {k: J(f"{O}/val/{k}/summary.json") for k in ("eval1", "eval2")}; et = {k: J(f"{O}/test/{k}/summary.json") for k in ("eval1", "eval2")}

    def code_dp(E, pre, nm):
        for S in E.values():
            a, u = p1a(S, f"{pre}_{nm}"), p1a(S, f"{pre}_U_m0")
            if a is not None and u is not None:
                return [x - y for x, y in zip(a, u)], a, u
        return None, None, None
    L += ["## ① 码层控制与码层门（e4_attr 口径；目标 = 同划分真实例属性）", "",
          "| 臂 | 划分 | ρ | 误差÷σ | P1a | ΔP1a | 门 |", "|---|---|---|---|---|---|---|"]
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
            L.append(f"\n本方法 U（{sp}）P1a：{' / '.join(f'{x:.1f}' for x in u)}；主键 {f2(E['eval1']['chain_key'][f'{pre}_U_m0'])}")
    L.append("\n后处理缩放（对照，不设门）ΔP1a：")
    for nm in ("PS_size", "PS_rootr", "PS_length"):
        cells = []
        for sp, E, pre in (("Val", ev, "V"), ("Test", et, "T")):
            dp, _, _ = code_dp(E, pre, nm); cells.append(f"{sp} {' / '.join(f'{x:+.1f}' for x in dp) if dp else '—'}")
        L.append(f"- {nm}：" + "；".join(cells))
    # ---------------- ② 掩膜层
    mv, mt = J(f"{O}/vt/read/control_val.json"), J(f"{O}/vt/read/control_test.json")
    e3v, e3t = J(f"{O}/val/eval3/summary.json"), J(f"{O}/test/eval3/summary.json")
    evv, evt = J("outputs/e4/vt/eval/val/summary.json"), J(f"{O}/vt/eval/test/summary.json")
    cpv, cpt = J("outputs/e4/vt/read/copy_val.json"), J(f"{O}/vt/read/copy_test.json")

    def ks(r):
        return [float(np.mean([r["table"][an][x]["ks_real"] for x in ATTRS if x not in r["ctrl"] and r["table"][an][x]["ks_real"] is not None])) for an in MAIN]
    L += ["", "## ② 掩膜层控制（冻结 CMP 测量；目标 / σ 与表示无关）与掩膜层门：本方法掩膜层 8 选 K（oursM）对 VesselTok（VT）", "",
          "| 属性 | K | 方法 | 划分 | ρ | 误差÷σ | 未控 KS | ΔP1a | 门 | 复制率 气/冠 % |", "|---|---|---|---|---|---|---|---|---|---|"]
    for a in ATTRS:
        for K in (2, 4, 8):
            for meth, key, E_pair, upre in (("本方法", f"oursM_REJ{K}_{a}", ((e3v, "V_"), (e3t, "T_")), ("V_U_m0", "T_U_m0")),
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
    L += ["", "掩膜层：本方法码层引导 G_<属性>、码层拒绝采样 codeREJ 与 U / VT_U 的未控 KS（对同划分真实）：", "", "| 臂 | 划分 | 被控属性 ρ | 误差÷σ | 未控 KS |", "|---|---|---|---|---|"]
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
            L.append(f"\nVT_U（{sp}）P1a：{' / '.join(f'{x:.1f}' for x in u)}")
    # ---------------- ③ 计数
    L += ["", "## ③ 过门计数", "", "| 组 | Val | Test |", "|---|---|---|"]
    groups = [("码层引导 G@γ*", [f"G_{a}" for a in ATTRS], "code"), ("码层 REJ2", [f"REJ2_{a}" for a in ATTRS], "code"), ("码层 REJ8", [f"REJ8_{a}" for a in ATTRS], "code"),
              ("掩膜层 本方法 oursM（15 组）", [f"oursM_REJ{K}_{a}" for a in ATTRS for K in (2, 4, 8)], "mask"),
              ("掩膜层 VesselTok（15 组）", [f"VT_REJ{K}_{a}" for a in ATTRS for K in (2, 4, 8)], "mask")]
    cnt = {}
    for gname, keys, lay in groups:
        cells = []
        for sp in ("Val", "Test"):
            gs = [res[lay].get(k, {}).get(sp, {}).get("gate") for k in keys]; ok = [k for k, g in zip(keys, gs) if g]
            cells.append(f"{len(ok)} / {sum(g is not None for g in gs)}（{', '.join(ok) if ok else '无'}）"); cnt[f"{gname}|{sp}"] = ok
        L.append(f"| {gname} | {cells[0]} | {cells[1]} |")
    # ---------------- ④ 穿插 / E4c（若已有）
    L += ["", "## ④ 码层穿插（每 100 分支严格穿插点对；e4_read.crossing 口径）", ""]
    for sp, real, pre, dirs in (("Val", "cross_real_val", "V", None), ("Test", "cross_real_test", "T", None)):
        cells = []
        for nm in [real] + [f"cross_{pre}_U_m0"] + [f"cross_{pre}_G_{a}" for a in ATTRS]:
            d = J(f"{O}/read/{nm}.json")
            if d:
                cells.append(f"{nm.replace('cross_', '')} " + " / ".join(f"{np.mean([100 * v[0] / v[1] for v in d[an].values() if not isinstance(v, str)]):.2f}" for an in MAIN))
        L.append(f"- {sp}：" + "；".join(cells))
    L += ["", "## ⑤ E4c 逐例指标（DSC / clDice / precision / recall 均值；例数）", "", "| 层 | Val | Test |", "|---|---|---|"]
    for nm in ("L0", "L1", "L2"):
        cells = []
        for sp in ("val", "test"):
            p = ROOT / f"{O}/{sp}/e4c_dice/{nm}/metrics.jsonl"
            if not p.exists():
                cells.append("PENDING"); continue
            R = [json.loads(l) for l in open(p) if l.strip()]; R = [r for r in R if "DSC" in r]
            cells.append(" / ".join(f"{np.mean([r[k] for r in R]):.3f}" if k == "clDice" else f"{np.mean([r[k] for r in R]):.2f}" for k in ("DSC", "clDice", "precision", "recall")) + f"（{len(R)}）")
        L.append(f"| {nm} | {cells[0]} | {cells[1]} |")
    out = ROOT / f"{O}/read/compare_test.md"; out.write_text("\n".join(L) + "\n")
    (ROOT / f"{O}/read/compare_test.json").write_text(json.dumps(dict(res=res, passed=cnt), indent=1, ensure_ascii=False, default=float))
    print("\n".join(L)); print("→", out)


if __name__ == "__main__":
    main()
