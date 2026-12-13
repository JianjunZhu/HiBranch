#!/usr/bin/env python3
"""§82.42.86 OccNet unconditional baseline generation: anatomy-based training list (native execution, read-only Train split).

training set = outputs/repr/g1/split.json's train (G1 training set, 3,561 cases, same as generator D in this method):
g5_diff.load_sets → g4_diff.load_sets → g1_common.load_split()["train"]).
Each anatomy: train.lst = all G1 training cases; val.lst = 8 evenly spaced cases by uid within training set (still within training set),
(only for official training loop to run, no participation in any selection); test.lst = val.lst (no reading of this project's Val / Test).
output <out>/<anatomy>/{train,val,test}.lst and <out>/manifest.json.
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
            (d / f"{name}.lst").write_text("\n".join(ids))                              # Official by '\n' split, no trailing blank line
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
