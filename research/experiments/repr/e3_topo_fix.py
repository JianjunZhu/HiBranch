#!/usr/bin/env python3
"""E3 topology correction arm (ours_tf; EXPERIMENT_LOG E3 §82.42.140 pre-registered): posterior number of stub leaf nodes m = v3 exact posterior × likelihood ratio of stub information (fitted only on Train).

Motivation (§82.42.138): v3 only considers topology and is unaware of stub radius; reconstructed subtrees are approximately 2.5–2.8 times the ground truth; when topology is used, clDice_H = 6.33 (> nn = 4.29).
Method (Bayesian combination, no change to v3, no retraining of generator):
  p_tf(m | Observe topology, stub feature x) ∝ p_v3(m) | Observe topology, stub not leaf) · q(b(m)) | x) / π(b(m))
  b(m): leaf count bin {1, 2, 3–4, 5–8, 9–16, 17–32, 33–64, ≥ 65}; q(b | x): anatomy one multi-logistic regression (sklearn LogisticRegression, C = 1, standardized features);
  π(b): box frequency (q's training prior) on the same training set — q / π is the "stub feature likelihood ratio" for the box; no weighting for individual m values within the box (box shape remains determined by v3).
  Training sample: generator training set (train in outputs/repr/g1/split.json; excluding sel_ref and its group; Val / Test untouched) all 'internal branches' with depth ≥ 2 in each tree
    (Without radius constraint), target = number of leaves in this branch subtree. π = frequency of this overall box, thus q / π = p(x) | stub feature likelihood ratio is p(x) / p(x);
    v3 prior leaf count at general internal nodes × this likelihood ratio = posterior with stub radius information (cutting rule's "fine branching" selection effect enters via radius feature).
    (Version 1 only fits on cut candidates; q/π retains only subtle differences within features, selection effects are canceled by π, CV log loss is only 0.01–0.09 better than box frequencies; read completion results from this version before any previous one
  Feature x (applicable to incomplete trees as well, unaffected by removal of distal branches): log s_b, log(s_b / s_b(parent)), log(s_b / max s_b in this tree), depth (root = 0),
    number of children of parent branch, arc length from stub to root (sum of chord lengths of r12n curve, mm, take log1p).
  Consistency: stub features on incomplete trees are taken from their code bank tree (R12s_B4 code's s_b, par, r12n decoding curve), training features are taken from the same quantity in the Train code bank tree.
subcommand: fit (CPU) → outputs/e3/topofix/model.pkl, fit.json (per anatomy: sample count, box frequency, 5-fold cross-validation log loss vs box frequency only).
Interface: TF = load(); TF.logw(an, feats) → (8,) log-likelihood ratio of the box; TF.logw_m(an, feats, ms) → log-weight for each m. Interpreter nnunet_v4.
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
EDGES = np.array([1, 2, 3, 5, 9, 17, 33, 65])                                         # bottom of box


def bin_of(m):
    return np.searchsorted(EDGES, np.asarray(m), side="right") - 1


def tree_feats(par, sb, z, an):
    """Code bank tree (bitstream ID) → feature per branch (n, 6), depth, child count, child leaf count."""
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
    """Training sample: internal branch with depth ≥ 2 (no radius condition—radius information is introduced via likelihood ratio; the "radius below median" cutoff in the pruning rule is exactly the selection effect that v3 originally lacked and is now corrected by the likelihood ratio)."""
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
    assert sys.argv[1:] == ["fit"], "Usage: e3_topo_fix.py fit"
    cmd_fit()
