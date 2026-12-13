#!/usr/bin/env python3
"""§82.42.78 C: Val indicator for chain generation (referenced = Val). New file; freeze g4_eval / gen_eval / g1_eval / g12_eval unchanged, functions called as original.

Why needed: g4_eval gen-sel reference hardcoded as sel_ref; gen-val hardcoded to G4's Val sample number (val_<anatomy>_t0.5_<i>) and G1.x control set, G5 whole-chain on Val
Sample ID is val_<anatomy>_t1_<i> (g5_sample chain, stage = val). This script follows the line-by-line method of cmd_gen_sel (V.Ctx, BlockDists, compare_sets, validity_cascade),
Replace reference with Val (g0_common.by_anat("Val")), B0 with blocks' b0_val; include D, V, and current integer chains in the same computation (share distance block, paired bootstrap with same reference index).
S6: tau_cc = 0 (same protocol as Train stage gen-sel / validation), also report tau_cc = Val protocol (g1_eval.tau_cc_of, same as gen-val).
Primary anatomy = 4 primary anatomy |P1a − 50| average (g5_decide formula, single seed). Requires FREEZE_G5_FINAL.json to exist. interpreter baselines.
Usage: python experiments/repr/g5_val_eval.py --gen D=<directory> --gen V=<directory> --gen incumbent=<directory> --out outputs/gen5/g5final/C/eval_val
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / 'experiments/repr')))
import g4_eval as GE4                                                                # noqa: E402

ROOT = GE4.ROOT
MAIN_AN = ("airway", "pulmonary", "coronary", "liver")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gen", action="append", required=True, help="name = full_chain_directory (u_sample measured)")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--workers", type=int, default=12); ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--anat", default="airway,cerebral,pulmonary,coronary,liver,aorta,mesenteric")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    a = ap.parse_args()
    if not (ROOT / "outputs/gen5/FREEZE_G5_FINAL.json").exists():
        raise SystemExit("FREEZE_G5_FINAL.json does not exist: Val’s generation metric must be calculated after all freezing is complete")
    if a.split == "test" and not (ROOT / "configs/experiments/freeze_gen_G11_final.json").exists():
        raise SystemExit("Final G11 freeze file does not exist: cannot read Test")
    X, V, E, G = GE4._g1x(); c = V.Ctx(); bl = E.load_blocks(); va = G.by_anat("Test" if a.split == "test" else "Val", allow_test=a.split == "test")
    gens = [g.split("=", 1) for g in a.gen]
    kg = {nm: c.add(f"g5_{nm}", "u_sample", Path(d) / "meas", [Path(d)]) for nm, d in gens}
    summary = {}
    for an in a.anat.split(","):
        t0 = time.monotonic(); n = len(va[an]); sid = [f"{a.split}_{an}_t1_{i:04d}" for i in range(n)]
        sets = {"ref": [("real", u) for u in va[an]], "B0": [("real", u) for u in bl["b0_val"][an]], **{nm: [(k, x) for x in sid] for nm, k in kg.items()}}
        gn = [x for x in sets if x != "ref"]; c.assert_complete(sets, an)
        dists = V.BlockDists(c.store, sets, "ref", c.pre_ok, a.workers)
        res = E.compare_sets(c.store, sets, "ref", gn, an, c.iqr, dists, B=a.boot, pre_ok=c.pre_ok)
        tcc = V.tau_cc_of(c.store, bl, an)
        for x in gn:
            kd = sets[x][0][0]; keys = [k for _, k in sets[x]]
            res[x]["S6"] = E.validity_cascade(c.store, kd, keys, c.rec.get(kd, {}), c.lim, 0.0)
            res[x]["S6_tcc_val"] = E.validity_cascade(c.store, kd, keys, c.rec.get(kd, {}), c.lim, tcc)
            if kd.startswith("gen@"):
                res[x]["n_measured"] = int(sum(c.store.get(kd, k) is not None for k in keys))
        res["_meta"] = dict(n_ref=n, gen_dirs=dict(gens), tau_cc_val=tcc, sec=round(time.monotonic() - t0, 1),
                            note=f"{a.split}; reference = {a.split}; S6 main reading tau_cc = 0 (same as Train validation), S6_tcc_val is gen-val protocol")
        GE4.jdump(a.out / f"{an}.json", res)
        summary[an] = {nm: dict(P1a=res[nm]["P1a"]["acc"], P1b=res[nm].get("P1b", {}).get("acc"), S6=res[nm]["S6"]["+V6"], S6_V4=res[nm]["S6"]["+V4"]) for nm in [*kg, "B0"]}
        print(an, json.dumps(summary[an], ensure_ascii=False), flush=True)
    key = {nm: float(np.mean([abs(summary[an][nm]["P1a"] - 50) for an in MAIN_AN])) for nm in kg if all(an in summary for an in MAIN_AN)}
    GE4.jdump(a.out / "summary.json", dict(chain_key=key, by_anat=summary, split=a.split,
                                             rule="Primary anatomy = 4 primary anatomy |P1a − 50| mean (each arm same test cohort)"))
    print(json.dumps(key, ensure_ascii=False))


if __name__ == "__main__":
    main()
