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
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=ROOT / "outputs/gen6/ext/occnet_uncond/lists"); a = ap.parse_args()
    sp = json.loads((ROOT / "outputs/repr/g1/split.json").read_text())
    train_all = {u for _, u in split_pairs("Train")}
    man = dict(section="EXPERIMENT_LOG §82.42.86", source="outputs/repr/g1/split.json['train']", rule=sp["rule"], n_val=N_VAL, anat={})
    tot = 0
    for an in AN_ORDER:
        tr = sorted(assert_not_test(sp["train"][an])); assert set(tr) <= train_all and not set(tr) & set(sp["sel_ref"][an])
        n = len(tr); val = [tr[(i * n) // N_VAL] for i in range(N_VAL)]
        d = a.out / an; d.mkdir(parents=True, exist_ok=True)
        for name, ids in (("train", tr), ("val", val), ("test", val)):
            (d / f"{name}.lst").write_text("\n".join(ids))                              # 官方按 '\n' 切分，末尾不留空行
        man["anat"][an] = dict(n_train=n, iters_per_epoch=-(-n // 64), val=val,
                               sha256_train=hashlib.sha256("\n".join(tr).encode()).hexdigest())
        tot += n; print(an, n, -(-n // 64))
    man["n_total"] = tot; assert tot == sp["total"]["g1_train"] == 3561, tot
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    print("total", tot)


if __name__ == "__main__":
    main()
