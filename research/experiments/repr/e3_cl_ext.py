#!/usr/bin/env python3
"""E3 缺失区中心线 P / R / F1 给第二批对比方法（IF-Net 等）补算（协调者 10-31：与 ours_tf / nn / oracle 同一脚本同一口径）。新文件，不改 e3_cl_all.py。
做法：import e3_cl_all，只换臂表与输出目录，逐输入调用其 one()（定义 = e3_vt.cl_metrics，2 mm；空预测 F1 = 0、recall = 0、precision = NaN，与其他臂相同）；
然后把 e3_cl_all 已有 rows（nn / ours / ours_tf / oracle / none / direct）与新臂 rows 合并到 outputs/e3/cl_ext/<tag>/<split>/rows.jsonl，
用 e3_cl_all 的 cmd_summary（三档等权、逐解剖、F1 自助区间）与 cmd_diff（配对差，对输入重采样 1,000 次，三档等权）原函数出表。
  python experiments/repr/e3_cl_ext.py --split sel_ref|val --arms ifnet --tag ifnet --pairs ifnet-ours_tf,ifnet-nn
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "experiments/repr"))
import e3_cl_all as CA                                                               # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True, choices=["sel_ref", "val"]); ap.add_argument("--arms", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--pairs", required=True); ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args(); new = [(x, 1) for x in a.arms.split(",")]; orig = list(CA.ARMS[a.split])
    # 1) 新臂逐输入计算（one() 也会算 none / direct，合并时丢弃，用 e3_cl_all 原有的）
    CA.ARMS[a.split] = new; CA.DST = CA.OUT / "cl_ext" / a.tag / "new"
    CA.cmd_run(argparse.Namespace(split=a.split, only="", workers=a.workers))
    newrows = [json.loads(l) for l in open(CA.DST / a.split / "rows.jsonl") if l.strip()]
    newrows = [r for r in newrows if "error" in r or r["arm"] in {x for x, _ in new}]
    old = [json.loads(l) for l in open(CA.OUT / "cl_all" / a.split / "rows.jsonl") if l.strip()]
    o = CA.OUT / "cl_ext" / a.tag / a.split; o.mkdir(parents=True, exist_ok=True)
    with open(o / "rows.jsonl", "w") as fh:
        for r in old + newrows:
            fh.write(json.dumps(r) + "\n")
    # 2) 汇总与配对差（e3_cl_all 原函数）
    CA.ARMS[a.split] = orig + new; CA.DST = CA.OUT / "cl_ext" / a.tag
    CA.cmd_summary(argparse.Namespace(split=a.split)); CA.cmd_diff(argparse.Namespace(split=a.split, pairs=a.pairs))


if __name__ == "__main__":
    main()
