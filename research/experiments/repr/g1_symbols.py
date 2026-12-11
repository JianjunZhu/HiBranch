"""Build the grouped internal training/selection split using the paper protocol."""
import argparse
from collections import Counter
import json
import g1_common as C1


def cmd_split(a):
    import g0_common as G
    s = G.load_subsets(); tr = G.by_anat("Train")
    sel = {u for an in G.AN_ORDER for u in s["sel_ref"][an]}
    assert all(u in {x for v in tr.values() for x in v} for u in sel), "sel_ref 里有不在 Train 的病例"
    grp = {u: G.group_of(u) for an in G.AN_ORDER for u in tr[an]}
    sel_groups = {grp[u] for u in sel}
    out = dict(section="EXPERIMENT_LOG §82.42.30", rule="G1 训练集 = Train − sel_ref（outputs/repr/g0/subsets.json）− 与任一 sel_ref 病例同受检者组"
               "（g0_common.group_of：FAMILY + subject；跨数据集、跨解剖都算）的 Train 病例", subsets_seed=s["seed"],
               train={}, sel_ref={}, dropped_same_group={}, counts={})
    for an in G.AN_ORDER:
        keep = [u for u in tr[an] if u not in sel and grp[u] not in sel_groups]
        same = [u for u in tr[an] if u not in sel and grp[u] in sel_groups]
        out["train"][an] = keep; out["sel_ref"][an] = list(s["sel_ref"][an]); out["dropped_same_group"][an] = same
        out["counts"][an] = dict(train_all=len(tr[an]), sel_ref=len(s["sel_ref"][an]), dropped_same_group=len(same), g1_train=len(keep),
                                 g1_train_by_ds=dict(Counter(G.ds_of(u) for u in keep)))
        assert len(keep) + len(same) + len(s["sel_ref"][an]) == len(tr[an])
    kept_groups = {grp[u] for an in G.AN_ORDER for u in out["train"][an]}
    assert not kept_groups & sel_groups, "训练集与 sel_ref 仍有同组病例"
    out["total"] = {k: sum(v[k] for v in out["counts"].values()) for k in ("train_all", "sel_ref", "dropped_same_group", "g1_train")}
    C1.SPLIT.parent.mkdir(parents=True, exist_ok=True); C1.SPLIT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for an in G.AN_ORDER:
        c = out["counts"][an]; print(f"{an:10s} Train {c['train_all']:5d}  sel_ref {c['sel_ref']:4d}  同组剔除 {c['dropped_same_group']:4d}  G1 训练 {c['g1_train']:5d}")
    print("合计", out["total"])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["split"])
    cmd_split(parser.parse_args())
