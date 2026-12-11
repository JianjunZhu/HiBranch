#!/usr/bin/env python3
"""§82.42.78 C：Val 整链的生成指标（参照 = Val）。新文件；冻结的 g4_eval / gen_eval / g1_eval / g12_eval 不改，函数原样调用。

为什么需要：g4_eval gen-sel 的参照写死为 sel_ref；gen-val 写死 G4 的 Val 样本号（val_<解剖>_t0.5_<i>）与 G1.x 的对照集合，G5 整链在 Val 上的
样本号是 val_<解剖>_t1_<i>（g5_sample chain，stage = val）。本脚本与 cmd_gen_sel 逐行同法（V.Ctx、BlockDists、compare_sets、validity_cascade），
只把参照换成 Val（g0_common.by_anat("Val")），B0 换成 blocks 的 b0_val；D、V、现任三个整链目录放进同一次计算（共用距离块，配对自助同一参照下标）。
S6：tau_cc = 0（与 Train 阶段 gen-sel / 守门同口径），另报 tau_cc = Val 口径（g1_eval.tau_cc_of，同 gen-val）。
整链主键 = 4 个主解剖 |P1a − 50| 的平均（g5_decide 同式，单种子）。要求 FREEZE_G5_FINAL.json 已存在。解释器 baselines。
用法：python experiments/repr/g5_val_eval.py --gen D=<目录> --gen V=<目录> --gen incumbent=<目录> --out outputs/gen5/g5final/C/eval_val
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g4_eval as GE4                                                                # noqa: E402

ROOT = GE4.ROOT
MAIN_AN = ("airway", "pulmonary", "coronary", "liver")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gen", action="append", required=True, help="名字=整链目录（u_sample 已测量）")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--workers", type=int, default=12); ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--anat", default="airway,cerebral,pulmonary,coronary,liver,aorta,mesenteric")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    a = ap.parse_args()
    if not (ROOT / "outputs/gen5/FREEZE_G5_FINAL.json").exists():
        raise SystemExit("FREEZE_G5_FINAL.json 不存在：Val 的生成指标要在全部冻结之后算")
    if a.split == "test" and not (ROOT / "configs/experiments/freeze_gen_G11_final.json").exists():
        raise SystemExit("最终 G11 冻结文件不存在：不得读取 Test")
    X, V, E, G = GE4._g1x(); c = V.Ctx(); bl = E.load_blocks(); va = G.by_anat("Test" if a.split == "test" else "Val", allow_test=a.split == "test")
    gens = [g.split("=", 1) for g in a.gen]
    kg = {nm: c.add(f"g5_{nm}", "u_sample", Path(d) / "meas", [Path(d)]) for nm, d in gens}
    summary = {}
    for an in a.anat.split(","):
        t0 = time.monotonic(); n = len(va[an]); sid = [f"{a.split}_{an}_t1_{i:04d}" for i in range(n)]
        sets = {"ref": [("real", u) for u in va[an]], "B0": [("real", u) for u in bl["b0_val"][an]], **{nm: [(k, x) for x in sid] for nm, k in kg.items()}}
        gn = [x for x in sets if x != "ref"]; c.assert_complete(sets, an)
        dists = V.BlockDists(c.store, sets, "ref", c.pre_ok, a.workers)
        res = E.compare_sets(c.store, sets, "ref", gn, an, c.iqr, dists, B=a.boot, pre_ok=c.pre_ok)
        tcc = V.tau_cc_of(c.store, bl, an)
        for x in gn:
            kd = sets[x][0][0]; keys = [k for _, k in sets[x]]
            res[x]["S6"] = E.validity_cascade(c.store, kd, keys, c.rec.get(kd, {}), c.lim, 0.0)
            res[x]["S6_tcc_val"] = E.validity_cascade(c.store, kd, keys, c.rec.get(kd, {}), c.lim, tcc)
            if kd.startswith("gen@"):
                res[x]["n_measured"] = int(sum(c.store.get(kd, k) is not None for k in keys))
        res["_meta"] = dict(n_ref=n, gen_dirs=dict(gens), tau_cc_val=tcc, sec=round(time.monotonic() - t0, 1),
                            note=f"{a.split}；参照 = {a.split}；S6 主读数 tau_cc = 0（同 Train 守门），S6_tcc_val 为 gen-val 口径")
        GE4.jdump(a.out / f"{an}.json", res)
        summary[an] = {nm: dict(P1a=res[nm]["P1a"]["acc"], P1b=res[nm].get("P1b", {}).get("acc"), S6=res[nm]["S6"]["+V6"], S6_V4=res[nm]["S6"]["+V4"]) for nm in [*kg, "B0"]}
        print(an, json.dumps(summary[an], ensure_ascii=False), flush=True)
    key = {nm: float(np.mean([abs(summary[an][nm]["P1a"] - 50) for an in MAIN_AN])) for nm in kg if all(an in summary for an in MAIN_AN)}
    GE4.jdump(a.out / "summary.json", dict(chain_key=key, by_anat=summary, split=a.split,
                                             rule="整链主键 = 4 个主解剖 |P1a − 50| 的平均（各臂同一测试队列）"))
    print(json.dumps(key, ensure_ascii=False))


if __name__ == "__main__":
    main()
