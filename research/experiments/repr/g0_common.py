#!/usr/bin/env python3
"""T2a 第 0 关（G0，EXPERIMENT_LOG §82.42.1）共用：路径、解剖与划分、Train 子集、掩膜读写。

只依赖 numpy（两个 conda 环境都能 import：nnunet_v4 采样 / 重建，baselines 跑 kimimaro 测量）。
默认只读 Train / Val（splits_v2）；Test 必须由显式 allow_test=True 的最终冻结流程调用。
"""
import hashlib, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/mixed")); sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
from common import BANK, uids, load_mask                     # noqa: E402
from build_bank import ANATOMY                               # noqa: E402

OUT = ROOT / "outputs/repr/g0"
AN_ORDER = ["airway", "cerebral", "pulmonary", "coronary", "liver", "aorta", "mesenteric"]
AN_ZH = {"airway": "气道", "cerebral": "脑动脉", "pulmonary": "肺动静脉", "coronary": "冠脉", "liver": "肝血管",
         "aorta": "主动脉", "mesenteric": "肠系膜"}
TAUS = (0.7, 0.85, 1.0)
SUBSET_SEED = 20261001                     # Train 子集（τ 选择的参照集 / B0·R1 锚点集）的抽样种子
SEED_BASE = {"smoke": 9_000_000, "tau": 0, "val": 1_000_000, "test": 2_000_000}   # 各阶段使用互不重叠的种子起点
SMALL_N = 50                               # 生成数 < 50 的解剖照 GENERATION_PLAN_v1 §4.4 单独标注，只作描述
# 同一受检者的动 / 静脉（或 CT / MR）放在同一组，Train 子集按组互不相交
FAMILY = {"Lung3D-A": "Lung3D", "Lung3D-V": "Lung3D", "AirRC-A": "AirRC", "AirRC-V": "AirRC", "HiPaS-A": "HiPaS",
          "HiPaS-V": "HiPaS", "HVM-PV": "HVM", "HVM-HV": "HVM", "HVA-CT-PV": "HVA-CT", "HVA-CT-HV": "HVA-CT",
          "ColonVessels-A": "ColonVessels", "ColonVessels-V": "ColonVessels", "TopBrain-CT-A": "TopBrain",
          "TopBrain-MR-A": "TopBrain"}


def by_anat(split, allow_test=False):
    """{解剖: [uid…]}（splits_v2 顺序）。Test 仅允许最终冻结流程显式开启。"""
    assert split in ("Train", "Val", "Test"), f"未知划分：{split}"
    assert split != "Test" or allow_test, "G0 默认不读 Test；仅最终冻结流程可显式 allow_test=True"
    out = defaultdict(list)
    for ds, u in uids(split):
        out[ANATOMY[ds]].append(u)
    return {a: out[a] for a in AN_ORDER}


def train_by_ds():
    """{数据集: [Train uid…]}（splits_v2 顺序）。供体按数据集分层抽取。"""
    out = defaultdict(list)
    for ds, u in uids("Train"):
        out[ds].append(u)
    return dict(out)


def ds_of(u):
    return u.split("__")[0]


def strata(an, which="val"):
    """解剖 an 的分层：[(数据集, 例数)]，按 splits_v2 的数据集顺序。which = val（Val 各数据集的例数）或 sel_ref（选 τ 参照集）。"""
    if which in ("val", "test"):
        lst = by_anat("Val" if which == "val" else "Test", allow_test=(which == "test"))[an]
    else:
        lst = load_subsets()[which][an]
    order = []
    for ds, _ in uids("Test" if which == "test" else "Val"):
        if ANATOMY[ds] == an and ds not in order:
            order.append(ds)
    cnt = defaultdict(int)
    for u in lst:
        cnt[ds_of(u)] += 1
    return [(d, cnt[d]) for d in order if cnt[d] > 0]


def aniso(sp):
    sp = np.asarray(sp, np.float64)
    return float(sp.max() / sp.min())


def group_of(u):
    d = np.load(BANK / f"{u}.npz"); ds = str(d["ds"])
    return f"{FAMILY.get(ds, ds)}/{str(d['subject'])}"


def make_subsets():
    """每个解剖：Train 按受检者组随机分成两半，各从中无放回取 n_val(a) 例 → sel_ref（选 τ 的参照集）与 anchor（B0 / R1 的源）。"""
    tr, va = by_anat("Train"), by_anat("Val")
    out = dict(seed=SUBSET_SEED, rule="按受检者组（FAMILY + subject）随机对半分，两半各无放回取 n_val(a) 例；两份互不相交、组不相交",
               n_val={a: len(va[a]) for a in AN_ORDER}, sel_ref={}, anchor={}, n_train={a: len(tr[a]) for a in AN_ORDER})
    for ai, a in enumerate(AN_ORDER):
        rng = np.random.default_rng([SUBSET_SEED, ai]); n = len(va[a])
        grp = defaultdict(list)
        for u in sorted(tr[a]):
            grp[group_of(u)].append(u)
        keys = sorted(grp); perm = rng.permutation(len(keys)); half = len(keys) // 2
        side = [[u for k in perm[:half] for u in grp[keys[k]]], [u for k in perm[half:] for u in grp[keys[k]]]]
        assert min(len(s) for s in side) >= n, f"{a}：Train 不够分两份"
        pick = [sorted(rng.choice(sorted(s), n, replace=False).tolist()) for s in side]
        out["sel_ref"][a], out["anchor"][a] = pick
        assert not set(pick[0]) & set(pick[1])
    return out


def load_subsets():
    return json.loads((OUT / "subsets.json").read_text())


# R1 的编码来源（2026-10-01 协调者要求：GPU 显存紧张，编码进程降到每卡至多 1 个，优先复用现成产物）：
#   outputs/mixed/rate13/train_0.03   定稿方法在 Train 413 例（每数据集前 20 例）上的符号（§82.37）
#   outputs/repr/g0/r1_encode         本任务按锚点子集 anchor 起的编码（中途按组停止，已完成部分可用）
#   outputs/repr/g0/r1_encode_topup   冠脉补编（每卡至多 1 个进程）
# 三者旗标相同（final_method.json 的 encoder.flags + --split Train --no-score）。
R1_RUNS = [ROOT / "outputs/mixed/rate13/train_0.03", OUT / "r1_encode", OUT / "r1_encode_topup"]


def r1_rows():
    """{uid: (运行目录, 行)}：三个来源里成功编码、有 q = 0.1 符号文件的病例（后列的来源覆盖前列的同一 uid）。"""
    out = {}
    for run in R1_RUNS:
        for f in sorted(run.glob("val_s*.jsonl")):
            for l in open(f):
                r = json.loads(l)
                if "error" not in r and "shape_codec" in r and "0.1" in r["shape_codec"]["res"]:
                    out[r["uid"]] = (str(run), r)
    return out


def load_r1_subset():
    return json.loads((OUT / "r1_subset.json").read_text())


def sid_seed(sid):
    """点云抽样种子：样本 id 的 sha256 前 8 位（GENERATION_PLAN_v1 §3.2）。"""
    return int(hashlib.sha256(sid.encode()).hexdigest()[:8], 16)


def save_mask(path, P, **extra):
    """掩膜（bits = packbits，shape）+ 附加字段（体素间距等），原子写入。"""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, bits=np.packbits(np.asarray(P, bool).ravel()), shape=np.array(P.shape), **extra)
    tmp.replace(path)


def read_mask(path):
    z = np.load(path); shape = tuple(int(x) for x in z["shape"])
    return np.unpackbits(z["bits"])[: int(np.prod(shape))].reshape(shape).astype(bool), z


def bank_mask(uid):
    d = np.load(BANK / f"{uid}.npz")
    return load_mask(d), d["spacing"].astype(np.float64)
