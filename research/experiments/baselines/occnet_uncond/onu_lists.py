#!/usr/bin/env python3
"""§82.42.86 OccNet 无条件生成基线：按解剖的训练名单（本机运行，只读 Train 划分）。

训练集 = outputs/repr/g1/split.json 的 train（G1 训练集 3,561 例，与本方法生成器 D 相同：
g5_diff.load_sets → g4_diff.load_sets → g1_common.load_split()["train"]）。
每个解剖：train.lst = 该解剖全部 G1 训练例；val.lst = 训练集内按 uid 排序等间隔 8 例（仍在训练集内，
只为让官方训练循环运行，不参与任何选择）；test.lst = val.lst（不读本项目 Val / Test）。
输出 <out>/<解剖>/{train,val,test}.lst 与 <out>/manifest.json。
"""
import argparse, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/baselines/official"))
from off_common import assert_not_test, split_pairs                                    # noqa: E402

AN_ORDER = ["airway", "cerebral", "pulmonary", "coronary", "liver", "aorta", "mesenteric"]   # = g1_common.AN_ORDER
N_VAL = 8


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=ROOT / "outputs/gen6/ext/occnet_uncond/lists")
    ap.add_argument("--split", type=Path, default=ROOT / "outputs/repr/g1/split.json")
    ap.add_argument("--paper-cohort", action="store_true", help="Require all seven anatomies and 3561 training cases")
    a = ap.parse_args()
    sp = json.loads(a.split.read_text())
    train_all = {u for _, u in split_pairs("Train")}
    man = dict(section="EXPERIMENT_LOG §82.42.86", source=str(a.split), rule=sp.get("rule"), n_val=N_VAL, anat={})
    seen = set()
    refs = {u for ids in sp["sel_ref"].values() for u in ids}
    if set(sp["train"]) - set(AN_ORDER):
        ap.error("Unknown anatomy in training split")
    tot = 0
    for an in AN_ORDER:
        tr = sorted(assert_not_test(sp["train"].get(an, [])))
        if not tr:
            continue
        if len(set(tr)) != len(tr) or not set(tr) <= train_all or set(tr) & (refs | seen):
            ap.error(f"Duplicate, reference or non-training UID in {an}")
        seen.update(tr)
        n = len(tr)
        count = min(n, N_VAL)
        val = [tr[(i * n) // count] for i in range(count)]
        d = a.out / an; d.mkdir(parents=True, exist_ok=True)
        for name, ids in (("train", tr), ("val", val), ("test", val)):
            (d / f"{name}.lst").write_text("\n".join(ids))                              # 官方按 '\n' 切分，末尾不留空行
        man["anat"][an] = dict(n_train=n, iters_per_epoch=-(-n // 64), val=val,
                               sha256_train=hashlib.sha256("\n".join(tr).encode()).hexdigest())
        tot += n; print(an, n, -(-n // 64))
    if not tot or tot != sp.get("total", {}).get("g1_train", tot):
        ap.error(f"Empty or inconsistent training cohort ({tot})")
    if a.paper_cohort and (tot != 3561 or set(man["anat"]) != set(AN_ORDER)):
        ap.error("Paper cohort requires 3561 training cases in seven anatomies")
    man["n_total"] = tot
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    print("total", tot)


if __name__ == "__main__":
    main()
