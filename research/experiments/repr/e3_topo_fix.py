#!/usr/bin/env python3
"""E3 拓扑修正臂（ours_tf；EXPERIMENT_LOG E3 §82.42.140 预登记）：截桩子树叶数 m 的后验 = v3 精确后验 × 截桩信息的似然比（只用 Train 拟合）。

动机（§82.42.138）：v3 只看拓扑、不知道截桩半径，补出的子树约为真值的 2.5–2.8 倍；拓扑取真值时 clDice_H 6.33（> nn 4.29）。
做法（贝叶斯组合，不改 v3、不重训生成器）：
  p_tf(m | 观测拓扑, 截桩特征 x) ∝ p_v3(m | 观测拓扑, 截桩非叶) · q(b(m) | x) / π(b(m))
  b(m)：叶数分箱 {1, 2, 3–4, 5–8, 9–16, 17–32, 33–64, ≥ 65}；q(b | x)：每解剖一个多项逻辑回归（sklearn LogisticRegression，C = 1，标准化特征）；
  π(b)：同一训练集的箱频率（q 的训练先验）——q / π 即「截桩特征对箱的似然比」，箱内各 m 不另加权（箱内形状仍由 v3 决定）。
  训练样本：生成器训练集（outputs/repr/g1/split.json 的 train；不含 sel_ref 及其同组；Val / Test 不碰）每棵树中全部「内部分支且深度 ≥ 2」
    （不加半径条件），目标 = 该分支子树的叶数分箱。π = 这一总体的箱频率，于是 q / π = p(x | 箱) / p(x) 是截桩特征的似然比；
    v3 对一般内部结点的叶数先验 × 该似然比 = 带截桩半径信息的后验（切断规则的「细支」选择效应经半径特征进入）。
    （第一版只在切断候选上拟合，q / π 只剩特征内的细微差别、选择效应被 π 抵消，CV 对数损失仅比箱频率好 0.01–0.09；读任何补全结果之前改为本版。）
  特征 x（残缺树上同样可算，且不受删去远端细支的影响）：log s_b、log(s_b / s_b(父))、log(s_b / 本树最大 s_b)、深度（根 = 0）、
    父分支的子数、截桩到根的弧长（r12n 曲线弦长之和，mm，取 log1p）。
  一致性：残缺树上截桩特征取自其码库树（R12s_B4 码的 s_b、par，r12n 解码曲线），训练特征取自 Train 码库树的同一量。
子命令：fit（CPU）→ outputs/e3/topofix/model.pkl、fit.json（每解剖：样本数、箱频率、5 折交叉验证对数损失 vs 只用箱频率）。
接口：TF = load(); TF.logw(an, feats) → (8,) 箱的对数似然比；TF.logw_m(an, feats, ms) → 每个 m 的对数权重。解释器 nnunet_v4。
"""
import json, pickle, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/repr"))
for _p in ("experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts"):
    sys.path.insert(0, str(ROOT / _p))
OUT = ROOT / "outputs/e3/topofix"
BANK_TR = ROOT / "outputs/gen4/bank_R12s_B4/Train"
EDGES = np.array([1, 2, 3, 5, 9, 17, 33, 65])                                         # 箱下沿


def bin_of(m):
    return np.searchsorted(EDGES, np.asarray(m), side="right") - 1


def tree_feats(par, sb, z, an):
    """码库树（码流编号）→ 每分支的特征 (n, 6)、深度、子数、子树叶数。"""
    import r12n_common as RN
    par = np.asarray(par, np.int64); n = len(par); sb = np.asarray(sb, np.float64)
    dep = np.zeros(n, np.int64)
    for i in range(n):
        dep[i] = dep[par[i]] + 1 if par[i] >= 0 else 0
    nch = np.bincount(par[par >= 0], minlength=n); lc = (nch == 0).astype(np.int64)
    for i in range(n - 1, -1, -1):
        if par[i] >= 0:
            lc[par[i]] += lc[i]
    D = RN.decode(z, par, sb, an, "r12ns").reshape(n, 4, 3); chord = np.linalg.norm(D[:, 0] - D[:, 3], axis=1)
    arc = np.zeros(n)
    for i in range(n):
        arc[i] = (arc[par[i]] if par[i] >= 0 else 0.0) + chord[i]
    psb = np.where(par >= 0, sb[np.maximum(par, 0)], sb)
    pnc = np.where(par >= 0, nch[np.maximum(par, 0)], 1)
    X = np.stack([np.log(sb), np.log(sb / psb), np.log(sb / sb.max()), dep.astype(float), pnc.astype(float), np.log1p(arc - chord)], 1)
    return X, dep, nch, lc


def candidates(par, sb, dep, nch):
    """训练样本：内部分支且深度 ≥ 2（不加半径条件——半径信息由特征带入似然比；切断规则里的「半径低于中位数」正是 v3 不知道、要靠似然比补上的选择效应）。"""
    return np.nonzero((nch > 0) & (dep >= 2))[0]


def cmd_fit():
    import g1_common as C1
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold
    sp = C1.load_split()["train"]; models, rep = {}, {}
    for an in C1.AN_ORDER:
        Xs, ys, gs = [], [], []
        for ti, u in enumerate(sp[an]):
            b = np.load(BANK_TR / f"{u}.npz"); par = b["par"]; sb = b["sb"].astype(np.float64)
            X, dep, nch, lc = tree_feats(par, sb, b["z"], an); c = candidates(par, sb, dep, nch)
            Xs.append(X[c]); ys.append(bin_of(lc[c])); gs.append(np.full(len(c), ti))
        X = np.concatenate(Xs); y = np.concatenate(ys); g = np.concatenate(gs); K = len(EDGES)
        prior = np.bincount(y, minlength=K) + 0.5; prior = prior / prior.sum()
        mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        P = np.zeros((len(y), K))
        for tr, te in GroupKFold(5).split(X, y, g):
            m = mk().fit(X[tr], y[tr]); pr = m.predict_proba(X[te]); P[np.ix_(te, m[-1].classes_)] = pr
        ll_model = float(-np.mean(np.log(np.maximum(P[np.arange(len(y)), y], 1e-12))))
        ll_prior = float(-np.mean(np.log(prior[y])))
        m = mk().fit(X, y); models[an] = dict(model=m, prior=prior, classes=m[-1].classes_)
        rep[an] = dict(n_tree=len(sp[an]), n_sample=int(len(y)), bin_freq=prior.round(4).tolist(), cv_logloss_model=ll_model, cv_logloss_prior=ll_prior,
                       mean_leaves=float(np.mean([EDGES[k] for k in y])))
        print(an, rep[an], flush=True)
    OUT.mkdir(parents=True, exist_ok=True); pickle.dump(dict(models=models, edges=EDGES.tolist()), open(OUT / "model.pkl", "wb"))
    (OUT / "fit.json").write_text(json.dumps(rep, indent=1))


class TopoFix:
    def __init__(self, path=OUT / "model.pkl"):
        d = pickle.load(open(path, "rb")); self.models = d["models"]

    def logw(self, an, x):
        M = self.models[an]; K = len(EDGES); q = np.full(K, 1e-12)
        q[M["classes"]] = M["model"].predict_proba(np.asarray(x, float)[None])[0]
        return np.log(np.maximum(q, 1e-12)) - np.log(M["prior"])

    def logw_m(self, an, x, ms):
        return self.logw(an, x)[bin_of(ms)]


def load():
    return TopoFix()


if __name__ == "__main__":
    assert sys.argv[1:] == ["fit"], "用法：e3_topo_fix.py fit"
    cmd_fit()
