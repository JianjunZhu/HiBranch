#!/usr/bin/env python3
"""E3 Control: Nearest-neighbor template completion (design draft §3 E3a "In Train, find the tree most similar to the observed part (rigidly aligned and matched by branch anchor distances), and attach the corresponding subtree to the matching position"). New file.

Rule (pre-registered EXPERIMENT_LOG E3):
  template_pool = train_from_generator_dataset(outputs/repr/g1/split.json, excluding sel_ref and its group) within the same anatomy trees from code bank bank_R12s_B4/Train.
  branch anchor = point on decoded curve (cubic Bézier) of each branch at t = 0.5, patient mm (quantified root pose, same decoding chain).
  Alignment: align tree anchors → template anchors via rigid ICP (point-to-point, nearest neighbor, remove 10% of farthest points per iteration, 25 iterations, Kabsch without scaling);
        Two anchors (① centroid alignment of both trees; ② alignment of proximal endpoints of the largest root branches of both trees); take the one with lower score. Score = average nearest neighbor distance from observed anchors to template anchors (all points, no truncation).
  Select template: the one with the lowest score (ignore missing parts, ignore ground truth).
  Stub curve after alignment transformation corresponds to branches in the template that have descendants |proximal endpoint difference| + |distal endpoint difference| the smallest branch b; all descendants of b are the attached subtrees
    (Search only within branches with offspring: cut point position is known, stub has existing offspring, and satisfies the same prior knowledge as the "stub not leaf" condition; 10-29 small batch post-determined, read any metric before).
  Connection method: the branch curves of each subtree are transformed inversely back to the observed patient frame; the entire structure is translated such that the distal endpoint of b equals the distal endpoint of the stub; in the observed root frame, a new branch z is obtained using the r12n closed-loop encoding;
        s_b, surface code u takes the template value; observation branch token remains unchanged (fixed). Rendered once (K = 1, no randomness).
outputs/e3/nn/<split>/<cid>.npz (full tree nchild, obspos, tok_gen original values) + nn.jsonl. interpreter nnunet_v4 (CPU).
"""
import argparse, json, os, pickle, sys, time
from pathlib import Path

os.environ["ARBOR_BANK"] = str(Path(__file__).resolve().parents[2] / 'data' / 'e3_bank')
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = Path(__file__).resolve().parents[2]
for _p in ("experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/repr"):
    sys.path.insert(0, str(ROOT / _p))
import numpy as np                                                                   # noqa: E402
import r12n_common as RN                                                             # noqa: E402

OUT = ROOT / "outputs/e3"
SHARED = Path(__file__).resolve().parents[2] / 'data' / 'mixed_bank_v1'
BANK_TR = ROOT / "outputs/gen4/bank_R12s_B4/Train"
ICP_IT, TRIM = 25, 0.10


def quant_pose_of(rep):
    from geo_bitstream import pose_sym, pose_from
    o, Fr = pose_from(pose_sym(rep["root_pos"], rep["root_frame"]))
    return np.asarray(o, np.float64), np.asarray(Fr, np.float64)


def curves_patient(b, an, o, Fr):
    par = b["par"].astype(np.int64); sb = b["sb"].astype(np.float64); z = b["z"]
    D = RN.decode(z, par, sb, an, "r12ns").reshape(len(par), 4, 3)
    return D @ Fr + o                                                                # (n, 4, 3): [0] distal, [3] proximal


def mid(Dp):
    return (Dp[:, 0] + 3 * Dp[:, 1] + 3 * Dp[:, 2] + Dp[:, 3]) / 8.0


def shared_pose(uid):
    s = np.load(SHARED / f"{uid}.rep_os2s2.npz"); d = np.load(SHARED / f"{uid}.npz")
    rep = dict(root_pos=s["root_pos"] if "root_pos" in s.files else d["root_pos"], root_frame=s["root_frame"] if "root_frame" in s.files else d["root_frame"])
    return quant_pose_of(rep)


def pool(an):
    f = OUT / "nn" / f"pool_{an}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    import g1_common as C1
    us = C1.load_split()["train"][an]; P = []
    for u in us:
        b = np.load(BANK_TR / f"{u}.npz"); o, Fr = shared_pose(u); Dp = curves_patient(b, an, o, Fr)
        P.append(dict(uid=u, par=b["par"].astype(np.int64), Dp=Dp, mid=mid(Dp), sb=b["sb"].astype(np.float64), u=b["u"].astype(np.float64),
                      nchild=b["nchild"].astype(np.int64), order=b["order"].astype(np.int64)))
    f.parent.mkdir(parents=True, exist_ok=True); pickle.dump(P, open(f, "wb"))
    return P


def kabsch(A, B):
    ca, cb = A.mean(0), B.mean(0); H = (A - ca).T @ (B - cb); U, _, Vt = np.linalg.svd(H); d = np.sign(np.linalg.det(Vt.T @ U.T))
    Rm = Vt.T @ np.diag([1, 1, d]) @ U.T
    return Rm, cb - ca @ Rm.T


def icp(X, tree, Y, t0):
    Rm = np.eye(3); t = t0.copy()
    for _ in range(ICP_IT):
        Xt = X @ Rm.T + t; d, j = tree.query(Xt); keep = d <= np.quantile(d, 1 - TRIM)
        Rm, t = kabsch(X[keep], Y[j[keep]])
    d, _ = tree.query(X @ Rm.T + t)
    return Rm, t, float(d.mean())


def root_prox(Dp, par):
    roots = np.nonzero(par < 0)[0]
    nch = np.zeros(len(par), np.int64)
    for i in range(len(par) - 1, -1, -1):
        nch[i] += 1
        if par[i] >= 0:
            nch[par[i]] += nch[i]
    r = roots[np.argmax(nch[roots])]
    return Dp[r, 3]


def job(args):
    split, c = args
    try:
        from scipy.spatial import cKDTree
        from common import load_rep
        import g5_topo_subtree as TS
        import g5_sample as S5
        import g4_common as G4
        t0 = time.monotonic(); an = c["an"]; cid = c["cid"]
        b = np.load(OUT / "bank" / split / f"{cid}.npz"); z = np.load(OUT / "cut" / split / "cases" / f"{cid}.npz"); rep = load_rep(cid, "os2s2")
        o, Fr = quant_pose_of(rep); Do = curves_patient(b, an, o, Fr); Xo = mid(Do); paro = b["par"].astype(np.int64)
        best = None
        for T in pool(an):
            tr = cKDTree(T["mid"])
            for t0_ in (T["mid"].mean(0) - Xo.mean(0), root_prox(T["Dp"], T["par"]) - root_prox(Do, paro)):
                Rm, t, sc = icp(Xo, tr, T["mid"], t0_)
                if best is None or sc < best[0]:
                    best = (sc, T, Rm, t)
        sc, T, Rm, t = best
        ordo = b["order"].astype(np.int64); n_o = len(ordo); pos = np.empty(n_o, np.int64); pos[ordo] = np.arange(1, n_o + 1)
        Tpos = np.empty(len(T["order"]), np.int64); Tpos[T["order"]] = np.arange(1, len(T["order"]) + 1)
        subs, graft, leafs = {}, {}, 0
        for s in z["stubs"]:
            if s < 0:
                continue
            Ds = Do[s] @ Rm.T + t
            cost = np.linalg.norm(T["Dp"][:, 3] - Ds[3], axis=1) + np.linalg.norm(T["Dp"][:, 0] - Ds[0], axis=1)
            cost[np.bincount(T["par"][T["par"] >= 0], minlength=len(T["par"])) == 0] = np.inf    # Search only in template branches with offspring (same prior knowledge as the method "stub not leaf")
            bb = int(np.argmin(cost))
            loc, gpos = TS.subtree_local(T["nchild"], int(Tpos[bb]))
            if len(loc) == 1:
                leafs += 1; continue
            subs[int(pos[s])] = loc; graft[int(pos[s])] = (int(s), bb, T["order"][gpos - 1])        # Local position → Template bitstream index
        nco = b["nchild"].astype(np.int64); full, op, sp = TS.merge(nco, subs); tp = S5.topo_arrays(full); n = tp["n"]; D = b["tok"].shape[1]
        tok = np.zeros((n + 1, D)); tok[op[1:]] = b["tok"][1:].astype(np.float64)
        # New branch curve (observed patient system) → observed local coordinates of the root system → closed-loop encoding (entire tree, bitstream index)
        full_order = tp["order"]; spos = np.empty(n, np.int64); spos[full_order] = np.arange(1, n + 1)        # bitstream → generation location
        curve = np.zeros((n, 4, 3)); sb = np.zeros(n); isnew = np.ones(n, bool)
        zo, sbo = b["z"], b["sb"].astype(np.float64)
        obs_to_full = np.empty(n_o, np.int64); obs_to_full[ordo] = full_order[op[1:] - 1]
        Dloc_o = RN.decode(zo, paro, sbo, an, "r12ns").reshape(n_o, 4, 3)
        curve[obs_to_full] = Dloc_o; sb[obs_to_full] = sbo; isnew[obs_to_full] = False
        Rinv = Rm.T
        for sg, (s, bb, tstream) in graft.items():
            shift = (T["Dp"][bb, 0] - t) @ Rm                                        # Template b endpoint → Observation system
            shift = Do[s, 0] - shift
            gp_full = sp[sg]
            for lp in range(1, len(gp_full)):
                ts = int(tstream[lp]); P = (T["Dp"][ts] - t) @ Rm + shift           # (4, 3) Observed patient branch
                fs = int(full_order[gp_full[lp] - 1]); curve[fs] = (P - o) @ Fr.T; sb[fs] = T["sb"][ts]
                tok[gp_full[lp], G4.ZD + 1:] = T["u"][ts]
        par_full = tp["par"]
        zf, Dz, _ = RN.encode(curve.reshape(n, 12), par_full, sb.astype(np.float32).astype(np.float64), an, "r12ns")
        new_gen = spos[np.nonzero(isnew)[0]]
        tok[new_gen, :G4.ZD] = zf[isnew]; tok[new_gen, G4.ZD] = np.log(sb[isnew].astype(np.float32)).astype(np.float64)
        em = G4.elem_mask(n, tp["droot"], D); tok = tok * em
        dst = OUT / "nn" / split; dst.mkdir(parents=True, exist_ok=True)
        info = dict(cid=cid, template=T["uid"], score_mm=sc, n_stub=int((z["stubs"] >= 0).sum()), n_graft=len(graft), n_leaf_match=leafs, n_new=int(isnew.sum()),
                    sec=round(time.monotonic() - t0, 1))
        np.savez_compressed(dst / f"{cid}.npz", nchild=full, obspos=op, tok_gen=tok, info=np.array(json.dumps(info)))
        return info
    except Exception as e:                                                           # noqa: BLE001
        import traceback
        return dict(cid=c.get("cid"), error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1200:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="sel_ref"); ap.add_argument("--workers", type=int, default=32); ap.add_argument("--only", default="")
    a = ap.parse_args()
    sys.argv = [sys.argv[0]]
    import e3_complete as EC
    from multiprocessing import Pool
    cs = [c for c in EC.cases(a.split, a.only) if (OUT / "bank" / a.split / f"{c['cid']}.npz").exists() and not (OUT / "nn" / a.split / f"{c['cid']}.npz").exists()]
    for an in sorted({c["an"] for c in cs}):
        pool(an)                                                                     # Build template pool cache (main process)
    with Pool(a.workers) as p, open(OUT / "nn" / f"nn_{a.split}.jsonl", "a") as fh:
        for r in p.imap_unordered(job, [(a.split, c) for c in cs], chunksize=1):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n"); fh.flush(); print(r.get("cid"), r.get("error") or f"{r['template']} {r['score_mm']:.2f}mm graft {r['n_graft']} leaf {r['n_leaf_match']} {r['sec']}s", flush=True)


if __name__ == "__main__":
    main()
