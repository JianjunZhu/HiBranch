from pathlib import Path
"""完整精度指标（EXPERIMENT_LOG §81.17）：Dice、clDice、TD、BD、precision、recall。

采用 ATM'22 的分支解析约定
（`skeleton_parsing` / `tree_parsing`，分叉处断开、丢弃 < 5 体素的残段、按 EDT 把掩膜体素归到最近分支）
与 BD 阈值（骨架覆盖 ≥ 80% 算检出），只在一处按本项目的数据做了推广：

  连通要求  ATM 只保留预测的**最大**连通分量（6 邻接），因为它只评单棵气道树。本项目的冠脉（左右两棵）、
            肝静脉（1–4 棵）、脑动脉、肠系膜是多棵树，参照掩膜本身就保留了全部 ≥ max(100 体素, 最大分量 1%) 的分量
            （`keep_components`，26 邻接），所以主口径对预测用**同一条规则**。单棵树且无大碎片时两者相同。
            另报 ATM 严格口径（`*_lcc`：预测只取最大连通分量），供与气道文献对照。

  定义（参照 = 库中预处理后掩膜 L 及其 Lee 骨架 S；P = 预测；K = keep_components(P)）：
    clDice     Shit et al. 2021，与 `probe_datasets.score_multi` 相同（原始 P 的骨架）
    Dice       2|P∧L| / (|P|+|L|)，原始 P（同 atm_metrics 的 DSC）
    TD         |K∧S| / |S|                             检出的树长比例（%）
    BD         S 上逐分支覆盖率 ≥ 0.8 的分支数 / 分支数  检出的分支比例（%）
    precision  |K∧L| / |K|
    recall     |K∧L| / |L|                             （= 100 − ATM 代码里的 false negative ratio）
clDice / TD / Dice 与此前 `score_multi` 的数值逐位相同，旧结果不受影响。

§82.42.39 第 1 条（2026-10-10）：`score_full(..., with_raw=True)` 另报「对预测不做任何连通域处理」的一组
（`TD_raw` / `BD_raw` / `precision_raw` / `recall_raw`：上面定义里的 K 换成原始 P）。缺省 with_raw=False，输出与此前逐键相同。
"""
import os
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/spectral/scripts"))
from atm_metrics import skeleton_parsing, tree_parsing, largest_cc, BD_THRESH      # noqa: E402
from tree_reconstruct import keep_components                                       # noqa: E402


def reference_full(uid, mk, skel, bank):
    """参照的分支解析，按例缓存 `<uid>.refbranch.npz`（只存骨架体素上的分支编号，与 refskel 对齐）。"""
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
    """cover：与骨架体素对齐的布尔数组（该骨架体素是否被连通要求后的预测覆盖）。"""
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
