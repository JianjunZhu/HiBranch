#!/usr/bin/env python3
"""Reference cohorts, morphology measurements and inter-set distance matrices."""
import argparse, hashlib, json, math, os, sys, time
from collections import Counter, defaultdict
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
import g0_common as G                                                               # noqa: E402
import gen_eval as E                                                                # noqa: E402

OUT1 = ROOT / "outputs/repr/g1"
ARMS = {"main": OUT1 / "main_full", "abl": OUT1 / "abl_anc"}
ARM_ZH = {"main": "G1 主臂（全局上下文）", "abl": "G1 消融臂（只看祖先链）"}
MAIN_AN = ("airway", "pulmonary", "coronary", "liver")                              # 主解剖（Val ≥ 50 例）；其余只描述
RENDERERS = ("cap", "net0")
CODE = ("g1_common.py", "g1_model.py", "g1_sample.py", "g1_eval.py", "g1_symbols.py", "g1_train.py", "gen_eval.py", "gen_g0.py", "g0_common.py")
SCRIPTS = ("run_g1_stage.sh", "run_g1_val.sh", "run_g1_measure_multi.sh", "run_g1_measure_loop.sh", "run_g1_tau_chain.sh")
BOOT_SEED = 4


def jload(p):
    return json.loads(Path(p).read_text())


def kind_of(name, var):
    return f"gen@{name}/{var}"


class Store1(E.Store):
    """(类, id) → 测量记录。G1 的类（gen@…）按登记的目录读，其余（real、r1、gen/pv1 …）读 G0 的测量目录。计算保护同 E.Store。"""

    def __init__(self):
        super().__init__(); self.roots = {}

    def add(self, name, var, meas_root):
        k = kind_of(name, var); self.roots[k] = Path(meas_root) / "gen" / var
        return k

    def get(self, kind, key):
        k = (kind, key)
        if k not in self.c:
            p = (self.roots[kind] / f"{key}.npz") if kind in self.roots else E.meas_path(kind, key)
            assert kind in self.roots or not kind.startswith("gen@"), f"未登记的类 {kind}"
            r = dict(np.load(p, allow_pickle=False)) if p.exists() else None
            if r is not None and "n_vox" in r and int(r["n_vox"]) > E.vox_limit(E.anat_of_key(kind, key)):
                r["ok"] = np.asarray(False); r["reason"] = np.array("体素数超过计算保护（2 × Train 最大前景体素数）")
            self.c[k] = r
        return self.c[k]


class Ctx:
    """一次指标计算的公共状态：测量索引、各类的生成记录、V3 上限、IQR。"""

    def __init__(self):
        self.store = Store1(); self.rec = {}; self.lim = E.train_max_ext(); self.iqr = jload(G.OUT / "train_iqr.json")

    def add(self, name, var, meas_root, gen_dirs):
        k = self.store.add(name, var, meas_root); r = {}
        for d in gen_dirs:
            for sid, x in E.gen_records(d).items():
                x = dict(x)
                if isinstance(x.get("mask_ext_mm_by"), dict):          # 记录里的 mask_ext_mm 取自主渲染器；这里换成本变体自己的
                    x["mask_ext_mm"] = x["mask_ext_mm_by"].get(var)
                r[sid] = x
        self.rec[k] = r
        return k

    def add_g0(self, gen_dirs):
        r = {}
        for d in gen_dirs:
            r.update(E.gen_records(d))
        self.rec["gen/pv1"] = r

    def pre_ok(self, kind, key):
        if not kind.startswith("gen"):
            return True
        r = self.rec.get(kind, {})
        return key in r and bool(E.validity_pre(r[key], self.lim, kind.split("/")[1])["V2"])

    def get(self, k):
        return self.store.get(*k) if self.pre_ok(*k) else None

    def assert_complete(self, sets, tag=""):
        """每个 G1 的生成 / 渲染条目都要有记录（成功或报错行）；过了 V1–V3–V2 的都要已经测过。
        否则没测完的样本会被当成无效样本悄悄算进指标。"""
        for n, items in sets.items():
            g = [(kd, k) for kd, k in items if kd.startswith("gen@")]
            miss = [k for kd, k in g if k not in self.rec[kd]]
            assert not miss, f"{tag} {n}：缺 {len(miss)} 条生成记录（如 {miss[:2]}）"
            todo = [k for kd, k in g if self.pre_ok(kd, k) and not (self.store.roots[kd] / f"{k}.npz").exists()]
            assert not todo, f"{tag} {n}：{len(todo)} 个样本还没测量（如 {todo[:2]}）"


class BlockDists(E.Dists):
    """同 E.Dists（(类, id) 两两之间的 CD，mm 与形状两种口径；无效条目的行列为 inf），但只算 compare_sets 与判定用得到的块：
    参照 × 参照、每个集合内部、每个集合 × 参照。其余块留 inf（不会被取用）。每块调用 E.dist_matrix，公式与 E.Dists 相同。
    更正（2026-10-08，冻结之后的改动，见 outputs/repr/g1/CORRECTION_2026-10-08_R1p.md）：E.dist_matrix 在 rows == cols 时只算
    「列下标 > 行下标」的格子、再按位置镜像，传入的下标必须升序。原先这里没有排序：与更早的集合共用条目而顺序不同的集合
    （第二阶段只有 R1′ 分层版）会得到 NaN，并覆盖更早那个集合（R1′）已算对的块，one_nna 又把含 NaN 的行记成「分类正确」。
    现在每个集合的下标先排成升序；建完后逐集合断言用得到的块里没有 NaN、有效条目之间都算到了。"""

    def __init__(self, store, sets, ref_name, pre_ok, workers):
        self.items = list(dict.fromkeys(k for v in sets.values() for k in v)); self.ix = {k: i for i, k in enumerate(self.items)}
        recs = [store.get(*k) if (pre_ok is None or pre_ok(*k)) else None for k in self.items]
        self.valid = np.array([r is not None and bool(r["ok"]) for r in recs]); self.D = {}; N = len(self.items)
        vi = lambda keys: sorted(i for i in dict.fromkeys(self.ix[k] for k in keys) if self.valid[i])     # 升序（见上）
        R = vi(sets[ref_name]); Rs = set(R); self.n_cd = 0
        for mode, key in (("mm", "pc"), ("shape", "pcn")):
            cl = [E.ok_cloud(r, key) if v else np.zeros((1, 3)) for r, v in zip(recs, self.valid)]
            D = np.full((N, N), np.inf)
            if R:
                D[np.ix_(R, R)] = E.dist_matrix(cl, R, R, workers); self.n_cd += len(R) * (len(R) - 1) // 2
            for n, keys in sets.items():
                Gi = vi(keys)
                if n == ref_name or not Gi:
                    continue
                D[np.ix_(Gi, Gi)] = E.dist_matrix(cl, Gi, Gi, workers); self.n_cd += len(Gi) * (len(Gi) - 1) // 2
                Gx = [i for i in Gi if i not in Rs]
                if Gx and R:
                    X = E.dist_matrix(cl, Gx, R, workers); D[np.ix_(Gx, R)] = X; D[np.ix_(R, Gx)] = X.T; self.n_cd += len(Gx) * len(R)
            for n, keys in sets.items():                                     # 取用前：每个集合 ∪ 参照 的块里不得有 NaN，有效条目之间都要有限
                I = sorted(set(vi(keys)) | Rs); blk = D[np.ix_(I, I)]
                assert not np.isnan(blk).any() and np.isfinite(blk).all(), f"距离块 {mode} / {n} 里有 NaN 或没算到的格子"
            assert not np.isnan(D).any(), f"距离矩阵 {mode} 里有 NaN"
            self.D[mode] = D


def tau_cc_of(store, bl, an):
    """V5 的阈（同 gen_eval.cmd_metrics 的 val 阶段）：该解剖 R1 块最大分量占比的 p5（R1 = G0 的 Train 重建，只读）。"""
    fr = [float(store.get("r1", r["uid"])["largest_frac"]) for r in bl["r1"][an]
          if store.get("r1", r["uid"]) is not None and "largest_frac" in store.get("r1", r["uid"])]
    return float(np.percentile(fr, 5)) if fr else 0.0


# =================================================================================================
# 选渲染器（只读 Train）
# =================================================================================================


# =================================================================================================
# 选 τ（只读 Train）
# =================================================================================================


# =================================================================================================
# 判定用：配对自助、到训练集的距离
# =================================================================================================


def dist_to_train(c, set_keys, train_uids, workers):
    """各样本到给定 Train 病例（真实测量）的 CD（mm 口径、去质心，同 gen_eval.s9_copy）。→ (ns, nt) 矩阵；无效样本整行 NaN，无效 Train 列 inf；
    样本本身是该 Train 病例时该格记 inf（排除自身）。"""
    recs = [c.get(k) for k in set_keys]; trecs = [c.store.get("real", u) for u in train_uids]
    cl = [E.ok_cloud(r, "pc") for r in recs] + [E.ok_cloud(r, "pc") for r in trecs]
    valid = np.array([x is not None for x in cl]); clouds = [x if x is not None else np.zeros((1, 3)) for x in cl]
    ns = len(recs); rows = [i for i in range(ns) if valid[i]]; cols = [ns + j for j in range(len(trecs)) if valid[ns + j]]
    D = np.full((ns, len(trecs)), np.nan)
    if rows and cols:
        Dv = E.dist_matrix(clouds, rows, cols, workers); cj = [x - ns for x in cols]
        for a_, i in enumerate(rows):
            D[i, :] = np.inf; D[i, cj] = Dv[a_]
            if set_keys[i][0] == "real" and set_keys[i][1] in train_uids:
                D[i, train_uids.index(set_keys[i][1])] = np.inf
    return D


# =================================================================================================
# Val 阶段（冻结之后）
# =================================================================================================


# =================================================================================================
# 汇总与图
# =================================================================================================
f1 = E.fmt
