#!/usr/bin/env python3
"""Correction representation for E3 missing cases: sidecar + stub re-identification (Scheme reports/repfix_e3e4_plan.md §1.2 Step 2; EXPERIMENT_LOG §82.42.197). CPU, rerunnable.
Do not modify any frozen files; only import the original functions of e3_cut / rebuild_anchor_fix. For each original Val feasible case cid (outputs/e3/cut/<split>/cases/<cid>.npz):
  (a) Input reproduction: original shared library os2s2 + original plan's cuts → branch_owner → H′, O′ = fill_holes(keep_components(L ∧ ¬H′)), assertion matches original cases' H / O bit by bit.
  (sidecar: on O (= build_from_mask step: EDT(sampling = float64 spacing) → Lee skeleton → build_anchor_graph(..., 1.0, 2.0))
      → encode_anchor_graph(os2s2's (d, κ), oversample 2) respectively calculated once with original ordering and corrected ordering (rebuild_anchor_fix.ordered_fix);
      Field-by-field comparison between the original sorted version and the original private bank data/e3_bank/<cid>.rep_os2s2.npz (reproducibility check, record reproduces_e3bank, no assertion);
      Corrected version: write data/e3_bank_fix/<cid>.rep_os2s2.npz; main npz and refbranch / refskel chains return to original private bank (same as full bank correction view approach).
  (c) Stub identification: rules and e3_cut.build_case are identical (original stub centerline D0 comes from the cut branch of the original shared bank os2s2; new leaf branch distal endpoint D1 comes from the corrected sidecar).
      Write <OUT>/cut/<split>/cases/<cid>.npz (H, O, cuts unchanged, stubs new) and cases.jsonl; also record original stubs and stub_fail.
Usage: python rf_e3_side.py --split val --workers 24 [--only cid,...] [--out outputs/repfix/e3]
"""
import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLDB = Path(__file__).resolve().parents[2] / 'data' / 'e3_bank'; FIXB = Path(__file__).resolve().parents[2] / 'data' / 'e3_bank_fix'
os.environ["ARBOR_BANK"] = str(OLDB)                                            # e3_cut / common read original private bank fields; correct sidecar explicitly written to FIXB
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
for _p in ("experiments/repr", "experiments/mixed/norad", "experiments/mixed", "experiments/spectral/scripts", "experiments/data_prep"):
    sys.path.insert(0, str(ROOT / _p))
import numpy as np                                                              # noqa: E402
import e3_cut as EC                                                             # noqa: E402
import rebuild_anchor_fix as RAF                                                # noqa: E402
import tree_graph as TG                                                         # noqa: E402

OLDOUT = ROOT / "outputs/e3/cut"
CMP_KEYS = ("curve", "rprof", "parent_idx", "arity", "n_anchor", "extra", "junc_flat", "junc_off", "root_pos", "root_frame")


def side_of(O, sp, an, mode):
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize
    from graph_rep import encode_anchor_graph, extra_edge_bits
    TG._ordered = RAF.ORIG_ORDERED if mode == "orig" else RAF.ordered_fix       # Each explicit setting
    ein = ndi.distance_transform_edt(O, sampling=sp); skel = skeletonize(O, method="lee").astype(bool)
    G = TG.build_anchor_graph(skel, ein, sp, 1.0, 2.0); C, R = G["C"].astype(np.float64), G["R"].astype(np.float64)
    d, kap = EC.os2s2_params(an)
    r2, _ = encode_anchor_graph(C, R / 2.0, G["E_all"].astype(np.int64), deg=d, rdeg=1, basis="bern", split_len_r=kap, oversample=2)
    fl2 = [np.asarray(g, np.int64).reshape(-1, 2) for g in r2["junc"]]; of2 = np.cumsum([0] + [len(f) for f in fl2]).astype(np.int64)
    side = dict(curve=r2["curve"].astype(np.float32), rprof=r2["rprof"].astype(np.float32), arity=r2["arity"], parent_idx=r2["parent_idx"], n_anchor=r2["n_anchor"],
                n_branch=np.int64(r2["n_branch"]), deg=np.int64(r2["deg"]), rdeg=np.int64(r2["rdeg"]), basis=r2["basis"], root_pos=r2["root_pos"],
                root_frame=r2["root_frame"], junc_flat=(np.concatenate(fl2) if fl2 else np.zeros((0, 2), np.int64)), junc_off=of2, extra=r2["extra"],
                extra_bits=np.float64(extra_edge_bits(r2["n_branch"], len(r2["extra"]))), n_components=np.int64(r2["n_components"]),
                n_cuts=np.int64(r2["n_cuts"]), fit_oversample=np.int64(2), kappa=np.float64(np.nan if kap is None else kap))
    E = np.asarray(G["E_all"], np.int64); L = np.linalg.norm(C[E[:, 0]] - C[E[:, 1]], axis=1) if len(E) else np.zeros(0)
    return side, dict(C=C.astype(np.float32), R=R.astype(np.float32), E=G["E_all"].astype(np.int32), edge_max=float(L.max()) if len(L) else 0.0)


def stubs_of(rep_old, side, cuts, an, sp):
    """= e3_cut.build_case's stub recognition segment (character-by-character following the rule)."""
    D0, _, sb0 = EC.r12_curve(rep_old, an)
    nrep = {k: side[k] for k in side}; nrep.update(rdeg=side["rdeg"], basis=side["basis"])
    D1, par1, sb1 = EC.r12_curve(nrep, an); n1 = len(par1); leaf1 = np.bincount(par1[par1 >= 0], minlength=n1) == 0
    stubs = []; fails = []; tt = np.linspace(0, 1, 64)[:, None]
    for c in cuts:
        B = D0[c]; Q = (1 - tt) ** 3 * B[0] + 3 * (1 - tt) ** 2 * tt * B[1] + 3 * (1 - tt) * tt ** 2 * B[2] + tt ** 3 * B[3]
        dist = np.linalg.norm(D1[:, 0][:, None, :] - Q[None], axis=2).min(1); dist[~leaf1] = np.inf
        if stubs:
            dist[[x for x in stubs if x >= 0]] = np.inf
        j = int(np.argmin(dist)); tol = 2.0 * float(sb0[c]) + float(np.mean(sp))
        if dist[j] <= tol and j not in stubs:
            stubs.append(j)
        else:
            stubs.append(-1); fails.append(dict(cut=int(c), dist=float(dist[j]), tol=tol))
    return stubs, fails, int(n1)


def link(src, dst):
    if not dst.exists():
        tmp = dst.with_name(dst.name + f".{os.getpid()}.lnk"); os.symlink(src, tmp); os.replace(tmp, dst)


def job(args):
    cid, split, out = args
    try:
        from common import load_mask
        from scipy import ndimage as ndi
        from tree_reconstruct import keep_components
        t0 = time.monotonic(); out = Path(out)
        z = np.load(OLDOUT / split / "cases" / f"{cid}.npz"); info = json.loads(str(z["info"])); u, an = str(z["uid"]), str(z["an"])
        cuts = [int(x) for x in z["cuts"]]; sh = tuple(int(x) for x in z["shape"]); n = int(np.prod(sh))
        H0 = np.unpackbits(z["H"])[:n].reshape(sh).astype(bool); O0 = np.unpackbits(z["O"])[:n].reshape(sh).astype(bool)
        # (a) Input reproduction
        rep, d = EC.shared_rep(u); L = load_mask(d); sp = EC.spacing64(u, d); assert L.shape == sh
        par = np.asarray(rep["parent_idx"])[: int(rep["n_branch"])].astype(np.int64); rem = EC.descendants(par, cuts)
        vox, own = EC.branch_owner(L, sp, rep); hid = rem[own]; H = np.zeros_like(L); H[tuple(vox[hid].T)] = True
        O = ndi.binary_fill_holes(keep_components(L & ~H))
        assert np.array_equal(H, H0), "H cannot be reproduced"; assert np.array_equal(O, O0), "O cannot be reproduced"
        # (sidecar): original ordering replay check + corrected ordering
        so, ao = side_of(O, sp, an, "orig"); sf, af = side_of(O, sp, an, "fix")
        ob = np.load(OLDB / f"{cid}.rep_os2s2.npz"); om = np.load(OLDB / f"{cid}.npz")
        rep_side = all(np.array_equal(np.asarray(so[k]), np.asarray(ob[k])) for k in CMP_KEYS)
        rep_anc = np.array_equal(ao["C"], om["C"]) and np.array_equal(ao["R"], om["R"]) and np.array_equal(ao["E"], om["E_all"])
        FIXB.mkdir(parents=True, exist_ok=True)
        for suf in (".npz", ".refbranch.npz", ".refskel.npz"):
            if (OLDB / f"{cid}{suf}").exists():
                link(OLDB / f"{cid}{suf}", FIXB / f"{cid}{suf}")
        tmp = FIXB / f"{cid}.rep_os2s2.{os.getpid()}.tmp.npz"; np.savez_compressed(tmp, **sf, order_fix=np.int64(1)); os.replace(tmp, FIXB / f"{cid}.rep_os2s2.npz")
        # (stub recognition)
        stubs, fails, n1 = stubs_of(rep, sf, cuts, an, sp)
        rec = dict(info, stubs=stubs, n_stub_fail=len(fails), stub_fails=fails, nb_obs=n1, stubs_orig=info["stubs"], n_stub_fail_orig=info["n_stub_fail"],
                   nb_obs_orig=info["nb_obs"], reproduces_e3bank_side=bool(rep_side), reproduces_e3bank_anchor=bool(rep_anc),
                   edge_max_orig=ao["edge_max"], edge_max_fix=af["edge_max"], side_sec=round(time.monotonic() - t0, 1), order_fix=True)
        o = out / "cut" / split / "cases"; o.mkdir(parents=True, exist_ok=True); tmp = o / f"{cid}.tmp.npz"
        np.savez_compressed(tmp, H=z["H"], O=z["O"], shape=z["shape"], spacing=z["spacing"], cuts=z["cuts"], stubs=np.array(stubs, np.int64),
                            uid=z["uid"], an=z["an"], info=np.array(json.dumps(rec)))
        os.replace(tmp, o / f"{cid}.npz")
        return {k: rec[k] for k in ("cid", "uid", "an", "tier", "n_stub_fail", "n_stub_fail_orig", "nb_obs", "nb_obs_orig", "reproduces_e3bank_side",
                                    "reproduces_e3bank_anchor", "edge_max_orig", "edge_max_fix", "side_sec")} | dict(n_cut=len(cuts))
    except Exception as e:                                                      # noqa: BLE001
        import traceback
        return dict(cid=cid, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="val"); ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--only", default=""); ap.add_argument("--out", default="outputs/repfix/e3")
    a = ap.parse_args(); out = ROOT / a.out; assert "repfix" in str(out)
    o = out / "cut" / a.split; o.mkdir(parents=True, exist_ok=True)
    src = OLDOUT / a.split / "plan.json"; dst = o / "plan.json"
    if not dst.exists():
        dst.write_bytes(src.read_bytes())
    assert dst.read_bytes() == src.read_bytes(), "plan.json differs from the original"
    cids = sorted(f.name[:-4] for f in (OLDOUT / a.split / "cases").glob("*.npz") if not f.name.endswith(".tmp.npz"))
    if a.only:
        keep = set(a.only.split(",")); cids = [c for c in cids if c in keep]
    todo = [c for c in cids if not (o / "cases" / f"{c}.npz").exists()]
    print(f"[rf_e3_side] {a.split}: original case {len(cids)}, pending {len(todo)}; sidecar → {FIXB}; cases → {o / 'cases'}", flush=True)
    t0 = time.monotonic(); n = 0
    with Pool(a.workers) as p, open(o / "cases.jsonl", "a", encoding="utf-8") as fh:
        for r in p.imap_unordered(job, [(c, a.split, str(out)) for c in todo], chunksize=1):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n"); fh.flush(); n += 1
            if "error" in r:
                print("ERR", r["cid"], r["error"], flush=True)
            elif n % 50 == 0 or a.only:
                print(f"{n}/{len(todo)} {time.monotonic() - t0:.0f}s {r['cid']} stub_fail {r['n_stub_fail_orig']}→{r['n_stub_fail']}/{r['n_cut']} "
                      f"repro {int(r['reproduces_e3bank_side'])}{int(r['reproduces_e3bank_anchor'])} edge {r['edge_max_orig']:.1f}→{r['edge_max_fix']:.1f}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
