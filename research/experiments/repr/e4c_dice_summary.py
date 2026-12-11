#!/usr/bin/env python3
"""E4 §82.42.145 B：E4c 逐例指标汇总。读 outputs/e4/e4c_dice/<集合>/<层>/metrics.jsonl（eval_masks.py --no-inner-kc）与 tocrop.json
→ outputs/e4/e4c_dice/summary_<集合>.{md,json}。每层每主解剖：DSC（Dice）/ clDice / TD / BD / precision / recall 的均值与中位、n、失败数；
期望例数 = 该集合该解剖全部来源病例（失败 = 没有掩膜或评估报错）；另报 4 主解剖按例合并均值。用法：python e4c_dice_summary.py train|val"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; MAIN = ["airway", "pulmonary", "coronary", "liver"]
K6 = ("DSC", "clDice", "TD", "BD", "precision", "recall"); NEXP = dict(airway=179, pulmonary=270, coronary=96, liver=68)
ZH = dict(airway="气道", pulmonary="肺", coronary="冠脉", liver="肝")
sys.path.insert(0, str(ROOT / "experiments/repr"))


def main():
    st = sys.argv[1]; base = ROOT / "outputs/e4/e4c_dice" / st; import g0_common as G
    an_of = {}
    for an in MAIN:
        for u in G.by_anat("Val")[an] if st == "val" else json.load(open(ROOT / "outputs/e4/attrs_real_sel_ref.json"))["attrs"][an]:
            an_of[u] = an
    out = {}; md = [f"# E4c 逐例指标（{st}；eval_masks.py --no-inner-kc；对来源病例掩膜；单种子）\n",
                    "每格：均值（中位）。DSC、TD、BD、precision、recall 为 %（eval_masks 原样输出），clDice 为 0–1。\n"]
    for L in ("L0", "L1", "L2"):
        f = base / L / "metrics.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in open(f) if l.strip()]; ok = [r for r in rows if "error" not in r]; out[L] = {}
        md += [f"\n## {L}\n", "| 解剖 | n / 期望 | " + " | ".join(K6) + " |", "|---|---|" + "---|" * len(K6)]
        groups = [(an, [r for r in ok if an_of.get(r["uid"]) == an]) for an in MAIN] + [("合并", [r for r in ok if an_of.get(r["uid"]) in MAIN])]
        for an, rs in groups:
            nexp = sum(NEXP.values()) if an == "合并" else NEXP[an]; d = dict(n=len(rs), n_expected=nexp)
            cells = []
            for k in K6:
                v = np.array([r[k] for r in rs], float); v = v[np.isfinite(v)]; sc = 1
                d[k] = dict(mean=float(v.mean()), median=float(np.median(v))) if len(v) else None
                cells.append(f"{sc * v.mean():.{1 if k != 'clDice' else 3}f}（{sc * np.median(v):.{1 if k != 'clDice' else 3}f}）" if len(v) else "—")
            out[L][an] = d; md.append(f"| {ZH.get(an, an)} | {len(rs)} / {nexp} | " + " | ".join(cells) + " |")
        tc = json.load(open(base / L / "tocrop.json"))["rows"]; out[L]["outside_crop_vox"] = int(sum(r["outside_crop"] for r in tc))
        out[L]["n_error"] = len(rows) - len(ok); md.append(f"\n评估报错 {len(rows) - len(ok)}；裁剪框外丢弃体素合计 {out[L]['outside_crop_vox']}。")
    (ROOT / f"outputs/e4/e4c_dice/summary_{st}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (ROOT / f"outputs/e4/e4c_dice/summary_{st}.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
