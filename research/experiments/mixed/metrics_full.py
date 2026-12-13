from pathlib import Path
"""Complete accuracy metrics (EXPERIMENT_LOG §81.17): Dice, clDice, TD, BD, precision, recall.

Adopt ATM'22 branch parsing convention
(skeleton_parsing / tree_parsing, split at branching points, discard fragments with < 5 voxels, assign mask voxels to nearest branch via EDT
With BD threshold (skeleton coverage ≥ 80% considered detected), only one instance was extended based on this project's data:

  Connectivity requirement: ATM retains only the predicted **maximum** connected component (6-adjacent) since it evaluates a single airway tree. In this project, the coronary (left and right trees),
            Hepatic veins (1–4 trees), cerebral arteries, and mesenteric arteries are multi-trees; reference mask retains all components ≥ max(100 voxels, 1% of maximum component)
            (`keep_components`, 26 adjacent), so main protocol uses the same rule for prediction. Single tree and no large fragments, both are identical.
            Also report ATM strict protocol (`*_lcc`: prediction takes only the largest connected component) for comparison with airway literature.

  Definition (reference = preprocessed mask L from bank and its Lee skeleton S; P = prediction; K = keep_components(P)):
    clDice Shit et al. 2021, same as `probe_datasets.score_multi` (original P skeleton)
    Dice       2|P∧L| / (|P|+|L|), original P (same as atm_metrics' DSC)
    TD         |K∧S| / |S|                             Detected tree length ratio (%)
    BD S branch coverage ratio ≥ 0.8 / total branches: detected branch proportion (%)
    precision  |K∧L| / |K|
    recall     |K∧L| / |L|                              (= 100 − (false negative ratio in ATM code)
clDice / TD / Dice has the same value bit by bit as the previous `score_multi`; the old result is unaffected.

§82.42.39 Item 1 (2026-10-10): `score_full(..., with_raw=True)` — a group reporting "no connected component processing applied to predictions"
(`TD_raw` / `BD_raw` / `precision_raw` / `recall_raw`: Replace K with raw P as defined above. Default with_raw=False, output remains identical to previous key-wise output.
"""
import os
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/spectral/scripts"))
from atm_metrics import skeleton_parsing, tree_parsing, largest_cc, BD_THRESH      # noqa: E402
from tree_reconstruct import keep_components                                       # noqa: E402


def reference_full(uid, mk, skel, bank):
    """Reference branch parsing, cache by case <uid>.refbranch.npz (store only branch indices on skeleton voxels, aligned with refskel)."""
    p = bank / f"{uid}.refbranch.npz"
    idx = np.flatnonzero(skel)
    if p.is_file():
        ids_on = np.load(p)["ids"]
    else:
        parse, cd, _ = skeleton_parsing(skel.astype(np.uint8))
        pars = tree_parsing(parse, mk.astype(np.uint8), cd)
        ids_on = (pars.ravel()[idx]).astype(np.uint32)
        tmp = bank / f"{uid}.refbranch.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, ids=ids_on); tmp.replace(p)
    counts = np.bincount(ids_on, minlength=1)[1:]
    return dict(label=mk, skeleton=skel, skel_idx=idx, ids_on=ids_on, counts=counts, keep=counts > 0)


def _branch_detect(ref, cover):
    """cover: boolean array aligned with the skeleton voxels (whether the skeleton voxels are covered after the connectivity requirement is applied)."""
    cov = np.bincount(ref["ids_on"][cover], minlength=len(ref["counts"]) + 1)[1:]
    keep = ref["keep"]
    if not keep.any():
        return 0.0, 0
    ratio = cov[keep] / ref["counts"][keep]
    n_det = int((ratio >= BD_THRESH).sum())
    return 100.0 * n_det / int(keep.sum()), int(keep.sum())


def score_full(pred, ref, with_raw=False):
    from skimage.morphology import skeletonize
    lab = ref["label"]; sg = ref["skeleton"]; pred = np.asarray(pred, bool)
    sp_ = skeletonize(pred) > 0
    tprec = float((sp_ & lab).sum() / max(sp_.sum(), 1)); tsens = float((sg & pred).sum() / max(sg.sum(), 1))
    out = dict(clDice=round(2 * tprec * tsens / max(tprec + tsens, 1e-12), 4), tprec=round(tprec, 4), tsens=round(tsens, 4),
               DSC=round(100.0 * 2 * float((pred & lab).sum()) / max(float(pred.sum() + lab.sum()), 1e-9), 2))
    n_lab = max(float(lab.sum()), 1e-9); n_skel = max(float(sg.sum()), 1)
    for tag, K in (("", keep_components(pred) if pred.any() else pred),
                   ("_lcc", (largest_cc(pred) > 0) if pred.any() else pred)) + ((("_raw", pred),) if with_raw else ()):
        cover = K.ravel()[ref["skel_idx"]]
        bd, nb = _branch_detect(ref, cover)
        tp = float((K & lab).sum())
        out.update({f"TD{tag}": round(100.0 * float(cover.sum()) / n_skel, 2), f"BD{tag}": round(bd, 2),
                    f"precision{tag}": round(100.0 * tp / max(float(K.sum()), 1e-9), 2),
                    f"recall{tag}": round(100.0 * tp / n_lab, 2)})
    out["n_branch_ref"] = nb
    return out
