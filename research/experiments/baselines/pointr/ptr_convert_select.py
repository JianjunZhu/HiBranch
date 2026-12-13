#!/usr/bin/env python3
"""Select point cloud → mask conversion in (EXPERIMENT_LOG E3-PoinTr pre-registration step): IF-Net holdout of 225 Train trees (ifn split.json val, excluding sel_ref),
Complete mask L surface sampled uniformly with 16,384 points (= PoinTr training ground truth sampling, seeds crc32(uid)) → ptr_convert.points_to_mask (closing operation) → Dice, clDice comparison with L.
f ∈ {2, 3, 4, 5, 6, 8}; select the tree with the highest average Dice (tie-breaker: smaller f). Use only ground truth point clouds, do not consider any method output or sel_ref / Val.
outputs/e3/pointr/convert_select.{jsonl,json}. interpreter nnunet_v4 (CPU)."""
import json, os, sys, zlib
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = Path(__file__).resolve().parents[3]
for _p in ("experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/repr", "experiments/baselines/ifnet", "experiments/baselines/pointr"):
    sys.path.insert(0, str(ROOT / _p))
import numpy as np                                                                   # noqa: E402
FS = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
OUT = ROOT / "outputs/e3/pointr"


def cldice(P, L):
    from skimage.morphology import skeletonize
    SP = skeletonize(P, method="lee").astype(bool); SL = skeletonize(L, method="lee").astype(bool)
    tp = (SP & L).sum() / max(SP.sum(), 1); ts = (SL & P).sum() / max(SL.sum(), 1)
    return float(2 * tp * ts / (tp + ts)) if tp + ts > 0 else 0.0


def one(u):
    try:
        import ptr_convert as PC, ptr_data as PD, ifn_common as IC, e3_cut as EC
        from common import load_mask
        d = np.load(PD.SHARED / f"{u}.npz"); L = load_mask(d); sp = EC.spacing64(u, d); c, s = IC.norm_frame(L.shape, sp)
        g = PD.DATA / "gt" / f"{u}.npy"
        P = np.load(g) if g.exists() else ((PD.surface_points(L, sp, PD.N_GT, zlib.crc32(u.encode())) - c) / s)
        r = dict(uid=u, an=str(d["anatomy"]))
        for f in FS:
            m, rho = PC.points_to_mask(P, L.shape, sp, c, s, f)
            r[f"dice_{f}"] = float(200 * (m & L).sum() / (m.sum() + L.sum())); r[f"cldice_{f}"] = cldice(m, L); r[f"rho_{f}"] = rho
        return r
    except Exception as e:                                                           # noqa: BLE001
        return dict(uid=u, error=f"{type(e).__name__}: {e}")


def main():
    from multiprocessing import Pool
    us = json.loads((Path(__file__).resolve().parents[3] / "data/e3_ifnet/split.json").read_text())["val"]; OUT.mkdir(parents=True, exist_ok=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 24) as p:
        rows = list(p.imap_unordered(one, us, chunksize=1))
    with open(OUT / "convert_select.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    ok = [r for r in rows if "error" not in r]
    summ = {f: dict(dice=float(np.mean([r[f"dice_{f}"] for r in ok])), cldice=float(np.mean([r[f"cldice_{f}"] for r in ok]))) for f in FS}
    best = max(FS, key=lambda f: (round(summ[f]["dice"], 6), -f))
    by_an = {}
    for r in ok:
        by_an.setdefault(r["an"], []).append(r)
    res = dict(n=len(ok), errors=len(rows) - len(ok), by_f=summ, chosen_f=best,
               by_anat_chosen={a: dict(n=len(v), dice=float(np.mean([r[f"dice_{best}"] for r in v])), cldice=float(np.mean([r[f"cldice_{best}"] for r in v]))) for a, v in by_an.items()})
    (OUT / "convert_select.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
