#!/usr/bin/env python3
"""Coronary protocol reading (b) (Coordinator 10-26): Concatenate k single-tree samples from the same sel_ref case slot j to form one complete case with 96 coronary trees,
Proceed with frozen measure + unpaired P1a (reference to B0) + feature KS (same protocol as other anatomy). Read-only Train output.

Reassembly rules (data adaptation, specify):
  - Alignment: vg_gen.py places the k-th tree of slot j into the mask component bounding box of the k-th largest connected tree of the donor case (sampled by j), with all trees sharing the same voxel coordinate system and spacing from the donor;
    No movement; take the union (logical OR) of all tree masks in the donor voxel coordinate system. Overlapping regions are merged directly (voxel-level OR, no deduplication or smoothing).
  - Missing: if any tree decodes failed / no mask / skip_recon in a case → the entire case is counted as missing (mask_vox = 0, §82.42.88, clause 5); also record the number of cases with at least one mask for reference.
  - Saved grid = union of foreground bounding box expanded by 8 voxels; grid_lo is the donor voxel coordinate system index. Record: n_anchor = sum of number of nodes across all trees; finite = all trees are finite;
    tube_ext_mm = union of bounding boxes of each tree capsule (tube_lo_mm / tube_hi_mm); mask_ext_mm = bounding box of union mask.
  - sample name tau_coronary_t1_<j:04d> (j = sel_ref coronary case index, 0..95), same protocol as Train read in this method.
Usage: vg_combine.py <single tree directory s100_coronary_trees> <output directory s100_coronary>
"""
import json, sys
from pathlib import Path

import numpy as np

MARGIN = 8


def rd(p):
    z = np.load(p, allow_pickle=False); shp = tuple(int(x) for x in z["shape"])
    return np.unpackbits(z["bits"])[: int(np.prod(shp))].reshape(shp).astype(bool), np.asarray(z["grid_lo"], np.int64), np.asarray(z["spacing"], float), str(z["donor"])


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2]); pre = sys.argv[3] if len(sys.argv) > 3 else "tau"   # 10-28 §82.42.127: Optional 3rd val (sample name prefix)
    (dst / "u_sample" / "masks").mkdir(parents=True, exist_ok=True)
    R = {}
    for f in sorted(src.glob("samples_s*.jsonl")):
        for l in open(f):
            r = json.loads(l); R[r["sid"]] = r
    by_j = {}
    for r in R.values():
        by_j.setdefault(int(r["slot"]["j"]), []).append(r)
    out = []; n_partial = 0
    for j in sorted(by_j):
        T = sorted(by_j[j], key=lambda r: r["slot"]["k"])
        sid = f"{pre}_coronary_t1_{j:04d}"
        donor = T[0]["donor"]; assert all(t["donor"] == donor for t in T)
        has = [((t.get("mask_vox") or {}).get("u_sample", 0) > 0) and (src / "u_sample" / "masks" / f"{t['sid']}.npz").exists() for t in T]
        rec = dict(sid=sid, an="coronary", uid=None, donor=donor, s=T[0]["s"], j=j, trees=[t["sid"] for t in T], n_trees=len(T), n_trees_with_mask=int(sum(has)),
                   generator="vesselgpt_official", combined_from_single_trees=True, n_anchor=int(sum(t.get("n_anchor", 0) for t in T)),
                   finite=bool(all(t.get("finite", False) for t in T)))
        if not all(has):
            n_partial += int(any(has))
            rec.update(grid_lo=None, grid_shape=None, mask_vox={"u_sample": 0}, mask_ext_mm=None, mask_ext_mm_by={"u_sample": None}, tube_ext_mm=None,
                       missing_reason="Case slot has tree decoding failure / no mask / skip_recon")
            out.append(rec); continue
        parts = [rd(src / "u_sample" / "masks" / f"{t['sid']}.npz") for t in T]
        sp = parts[0][2]; assert all(np.allclose(p[2], sp) for p in parts)
        lo = np.min([p[1] for p in parts], 0); hi = np.max([p[1] + np.array(p[0].shape) for p in parts], 0)
        U = np.zeros(tuple(int(x) for x in hi - lo), bool)
        for P, g, _, _ in parts:
            o = g - lo; U[o[0]:o[0] + P.shape[0], o[1]:o[1] + P.shape[1], o[2]:o[2] + P.shape[2]] |= P
        nz = np.argwhere(U); a0 = np.maximum(nz.min(0) - MARGIN, 0); a1 = np.minimum(nz.max(0) + 1 + MARGIN, U.shape)
        Q = U[a0[0]:a1[0], a0[1]:a1[1], a0[2]:a1[2]]; glo = (lo + a0).tolist(); ext = ((nz.max(0) - nz.min(0) + 1) * sp).tolist()
        tlo = np.min([t["tube_lo_mm"] for t in T], 0); thi = np.max([t["tube_hi_mm"] for t in T], 0)
        p = dst / "u_sample" / "masks" / f"{sid}.npz"; tmp = p.with_suffix(".tmp.npz")
        np.savez(tmp, bits=np.packbits(Q.ravel()), shape=np.array(Q.shape), spacing=sp, donor=donor, grid_lo=np.asarray(glo, np.int64)); tmp.replace(p)
        ov = int(sum(P.sum() for P, _, _, _ in parts) - U.sum())
        rec.update(spacing=sp.tolist(), grid_lo=glo, grid_shape=list(Q.shape), mask_vox={"u_sample": int(U.sum())}, mask_ext_mm=ext, mask_ext_mm_by={"u_sample": ext},
                   tube_ext_mm=(thi - tlo).tolist(), overlap_vox=ov)
        out.append(rec)
    tmp = dst / "samples_s00.jsonl.tmp"
    with open(tmp, "w") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    tmp.replace(dst / "samples_s00.jsonl")
    ok = sum((r["mask_vox"] or {}).get("u_sample", 0) > 0 for r in out)
    print(f"reassemble {len(out)} Example; with mask {ok}; Some trees have masks (counted by missing){n_partial}; Median of overlapping voxels "
          f"{np.median([r['overlap_vox'] for r in out if 'overlap_vox' in r]) if ok else 'NA'}", flush=True)


if __name__ == "__main__":
    main()
