#!/usr/bin/env python3
"""数据集划分 v1（EXPERIMENT_LOG §80）：按受检者切 T / S / G / test，剔除正常形态 v1.1 不合格的病例。

  T     训练：一切学习部件只在 T 上训练
  S     选择折：早停、选检查点、选配置、扫旋钮
  G     门槛集：开发期 go / no-go 判据（设计稿 §3.1），也作开发集报告
  test  冻结后只读一次

规则（固定种子 20260925，受检者为单位；同一受检者的动脉 / 静脉、CT / MR 同属一部分）：
  * 有官方 train / val / test 的（CrossAir、Lung3D）：官方 test -> test，官方 val -> G，官方 train 按组抽 10% -> S；
  * COSTA：官方 Ts -> test；Tr 内按中心分层抽总数的 10% -> G、10% -> S；
  * 此前已冻结的 test 预留（§77.2：AirRC、ImageCAS、HVA-CT、AVT、ColonVessels、TopBrain）原样转为 test；
    HVM 中心 1 整体为外部 test（U14）；
  * 其余（ATM'22、HiPaS、PARSE2022、TS-Aorta）按受检者抽 20% -> test；ATM 过去在 CrossAir 线上作外部验证读过的
    70 例（atm_all）不进 test；
  * 剩余部分再各抽总数的 10% -> G、10% -> S，其余为 T。
"""
import os, csv, hashlib, json, re, zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs/experiments"
SEED = 20260925
MAN = json.load(open(CFG / "data_probe_2026-09-24/manifest.json"))
RES = json.load(open(CFG / "data_probe_2026-09-24/test_reservation.json"))["reserved"]
CUR = json.load(open(CFG / "data_curation_v1.json"))
EXCL = {(ds, e["case"]) for ds, v in CUR["datasets"].items() for e in v["excluded"]}
DATASETS = ["CrossAir", "ATM22", "COSTA", "TopBrain-CT-A", "TopBrain-MR-A", "Lung3D-A", "Lung3D-V", "AirRC-A",
            "AirRC-V", "HiPaS-A", "HiPaS-V", "PARSE2022", "ImageCAS", "HVM-PV", "HVM-HV", "HVA-CT-PV", "HVA-CT-HV",
            "TS-Aorta", "AVT", "ColonVessels-A", "ColonVessels-V"]
# 同一受检者共用划分的数据集家族
FAMILY = {"Lung3D-A": "Lung3D", "Lung3D-V": "Lung3D", "AirRC-A": "AirRC", "AirRC-V": "AirRC",
          "HiPaS-A": "HiPaS", "HiPaS-V": "HiPaS", "HVM-PV": "HVM", "HVM-HV": "HVM", "HVA-CT-PV": "HVA-CT",
          "HVA-CT-HV": "HVA-CT", "TopBrain-CT-A": "TopBrain", "TopBrain-MR-A": "TopBrain",
          "ColonVessels-A": "ColonVessels", "ColonVessels-V": "ColonVessels"}


def rng(key):
    return np.random.default_rng(SEED + zlib.crc32(key.encode()))


def take(pool, k, key):
    pool = sorted(pool)
    k = min(k, len(pool))
    return set(np.asarray(pool)[rng(key).choice(len(pool), k, replace=False)].tolist()) if k else set()


def subject_of(ds, case, grp):
    if ds.startswith("TopBrain"):
        return re.search(r"_(\d{3})", case).group(1)
    return grp.get(case, case)


def family_split():
    """返回 {family: {subject: part}}，family 内所有数据集共用。"""
    by_fam = defaultdict(set)
    ca_grp, ca_off = {}, {}
    if any(row["ds"] == "CrossAir" for row in MAN):
        with open(os.environ["CROSSAIR_SPLIT_CSV"]) as handle:
            for row in csv.DictReader(handle):
                ca_grp[row["id"]] = row["patient_group"]
                ca_off[row["id"]] = row["split"]
    for it in MAN:
        if it["ds"] in DATASETS:
            by_fam[FAMILY.get(it["ds"], it["ds"])].add(subject_of(it["ds"], it["case"], ca_grp))
    out = {}
    for fam, subj in by_fam.items():
        n = len(subj); part = {}
        ten = int(round(0.10 * n)); twenty = int(round(0.20 * n))
        if fam == "CrossAir":
            g_split = defaultdict(set)
            for cid, g in ca_grp.items():
                g_split[g].add(ca_off[cid])
            assert all(len(v) == 1 for v in g_split.values()), "CrossAir 组跨官方划分"
            off = {g: next(iter(v)) for g, v in g_split.items()}
            train = [g for g in subj if off[g] == "train"]
            s = take(train, int(round(0.10 * len(train))), "CrossAir/S")
            for g in subj:
                part[g] = {"test": "test", "val": "G"}.get(off[g], "S" if g in s else "T")
        elif fam == "Lung3D":
            sub = {r["pid"].strip(): r["subset"].strip() for r in csv.DictReader(open(os.environ["LUNG3D_SPLIT_CSV"]))}
            train = [c for c in subj if sub[c] == "train"]
            s = take(train, int(round(0.10 * len(train))), "Lung3D/S")
            for c in subj:
                part[c] = {"test": "test", "val": "G"}.get(sub[c], "S" if c in s else "T")
        else:
            if fam == "COSTA":
                test = {it["case"] for it in MAN if it["ds"] == "COSTA" and "Ts" in it["note"]}
            elif fam == "HVM":
                test = {c for c in subj if c.startswith("C1/")}
            elif fam in ("AirRC", "ImageCAS", "HVA-CT", "AVT"):
                test = set(RES[fam])
                if fam == "AVT":                                  # 预留名单记的是病例目录名
                    test = {c for c in subj if c.split("/")[-1] in test}
            elif fam == "TopBrain":
                test = {p for p in subj if p in set(RES["TopCoW(+TopBrain) patients"])}
            elif fam == "ColonVessels":
                test = set(RES["ColonVessels patients"])
            else:                                                 # ATM22 / HiPaS / PARSE2022 / TS-Aorta
                banned = set()
                if fam == "ATM22":
                    banned = {i.replace("_0000", "") for i in json.load(open(CFG / "curve_ids/atm_all.json"))["ids"]}
                test = take([c for c in subj if c not in banned], twenty, f"{fam}/test")
            rest = [c for c in subj if c not in test]
            if fam == "COSTA":                                    # 按中心分层
                g, s = set(), set()
                by_c = defaultdict(list)
                for c in rest:
                    by_c[c.rsplit("_", 1)[-1]].append(c)
                for cen, cs in sorted(by_c.items()):
                    k = int(round(0.10 * n * len(cs) / len(rest)))
                    gg = take(cs, k, f"COSTA/G/{cen}"); g |= gg
                    s |= take([c for c in cs if c not in gg], k, f"COSTA/S/{cen}")
            else:
                g = take(rest, max(ten, 1), f"{fam}/G")
                s = take([c for c in rest if c not in g], max(ten, 1), f"{fam}/S")
            for c in subj:
                part[c] = "test" if c in test else ("G" if c in g else ("S" if c in s else "T"))
        out[fam] = part
    return out, ca_grp


def main():
    fam_part, ca_grp = family_split()
    res = {"version": "v1", "seed": SEED, "curation": CUR.get("rule_version"), "datasets": {}}
    rows = []
    for ds in DATASETS:
        fam = FAMILY.get(ds, ds)
        parts = {"T": [], "S": [], "G": [], "test": []}; excluded = []
        for it in MAN:
            if it["ds"] != ds:
                continue
            if (ds, it["case"]) in EXCL:
                excluded.append(it["case"]); continue
            parts[fam_part[fam][subject_of(ds, it["case"], ca_grp)]].append(it["case"])
        entry = {k: sorted(v) for k, v in parts.items()}
        entry["excluded_by_curation"] = sorted(excluded)
        entry["sha"] = {k: hashlib.sha256("\n".join(sorted(v)).encode()).hexdigest()[:16] for k, v in parts.items()}
        res["datasets"][ds] = entry
        rows.append((ds, {k: len(v) for k, v in parts.items()}, len(excluded)))
    # 检查：同一家族内同一受检者只在一个部分；各部分互斥
    for ds, e in res["datasets"].items():
        allc = [c for k in ("T", "S", "G", "test") for c in e[k]]
        assert len(allc) == len(set(allc)), f"{ds} 各部分有重叠"
    json.dump(res, open(CFG / "splits_v1.json", "w"), ensure_ascii=False, indent=1)
    # v2（用户 2026-09-25 选定三分法，EXPERIMENT_LOG §80.2）：Train = T ∪ S，Val = G，Test = test，名单不另抽样
    v2 = {"version": "v2", "derived_from": "splits_v1.json", "seed": SEED, "curation": CUR.get("rule_version"),
          "rule": "Train = v1 的 T ∪ S；Val = v1 的 G；Test = v1 的 test（内容不变）", "datasets": {}}
    for ds, e in res["datasets"].items():
        parts = {"Train": sorted(e["T"] + e["S"]), "Val": e["G"], "Test": e["test"]}
        assert not (set(parts["Train"]) & set(parts["Val"])) and not (set(parts["Train"]) & set(parts["Test"])) \
            and not (set(parts["Val"]) & set(parts["Test"])), f"{ds} v2 各部分重叠"
        v2["datasets"][ds] = {**parts, "excluded_by_curation": e["excluded_by_curation"],
                              "sha": {k: hashlib.sha256("\n".join(v).encode()).hexdigest()[:16] for k, v in parts.items()}}
    json.dump(v2, open(CFG / "splits_v2.json", "w"), ensure_ascii=False, indent=1)
    print("| 数据集 | Train | Val | Test | 正常形态剔除 |"); print("|---|---:|---:|---:|---:|")
    for ds, c, ex in rows:
        print(f"| {ds} | {c['T'] + c['S']} | {c['G']} | {c['test']} | {ex} |")


if __name__ == "__main__":
    main()
