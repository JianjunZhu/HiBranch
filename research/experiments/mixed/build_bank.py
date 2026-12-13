#!/usr/bin/env python3
"""Representation bank v1 (EXPERIMENT_LOG §81.5 Steps 1–3): one npz per case, CPU, sharded, resumable.

Case roster: `configs/experiments/splits_v2.json` (Train / Val / Test after the morphology v1.1 exclusions),
Read and apply foreground rules from `experiments/data_prep/probe_datasets.py` (reader/rule per case in manifest).
case uniform ID = "<dataset>__<case>" (replace "/" in case with "~"), no longer parse id from filename.

Write one case:
  Characterize U1 decomposition (complete edge anchor graph + graph_rep root entry, cyclic edges as extra edges, each tree as individual root);
           Bernstein stages by anatomy (§78.6 / §79.3); cerebral arterial 3 stages + arc length segment kappa=10
           Fields share the same names as in prep_graph_bank.py (curve / rprof / arity / parent_idx / junc_flat / junc_off /
           extra / extra_bits / root_pos / root_frame / deg / rdeg / basis / n_branch), order_codec can be directly read
  anchor C, R (R = K·r, K=2), E_all; extracted anchor features F / centroid / scale (same as prep_treebank)
  Supervised sample only for Train / Val: |SDF| < 2 voxel band takes N points, y = EDT-SDF, y_mesh = distance to marching-cubes grid
           signed distance (same protocol as add_ref_sidecar), plus per-point coverage patch idx / wgt / off / rad
  ground truth    preprocessed mask (retain component → fill holes) bit-compressed, used directly during evaluation
Preprocessing v1 (§81.2, freeze): keep_components(≥max(100, max_component_percent_1%)) → binary_fill_holes → Lee skeleton; no resampling.
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
sys.path.insert(0, str(ROOT / "experiments/data_prep"))

ANATOMY = {"CrossAir": "airway", "ATM22": "airway",
           "COSTA": "cerebral", "TopBrain-CT-A": "cerebral", "TopBrain-MR-A": "cerebral",
           "Lung3D-A": "pulmonary", "Lung3D-V": "pulmonary", "AirRC-A": "pulmonary", "AirRC-V": "pulmonary",
           "HiPaS-A": "pulmonary", "HiPaS-V": "pulmonary", "PARSE2022": "pulmonary",
           "ImageCAS": "coronary",
           "HVM-PV": "liver", "HVM-HV": "liver", "HVA-CT-PV": "liver", "HVA-CT-HV": "liver",
           "TS-Aorta": "aorta", "AVT": "aorta",
           "ColonVessels-A": "mesenteric", "ColonVessels-V": "mesenteric"}
DEG = {"airway": 4, "cerebral": 3, "pulmonary": 3, "coronary": 8, "liver": 3, "aorta": 6, "mesenteric": 5}
KAPPA = {"cerebral": 10.0}                       # The remaining anatomy is not segmented
BANK = Path(os.environ.get("ARBOR_BANK", "work/mixed_bank_v1"))   # 10-21: Remote machine available ARBOR_BANK to specify bank path; local default remains unchanged


def items():
    man = {(it["ds"], it["case"]): it for it in json.load(open(os.environ.get("HIBRANCH_MANIFEST", ROOT / "configs/experiments/data_probe_2026-09-24/manifest.json")))}
    sp = json.load(open(os.environ.get("HIBRANCH_SPLITS", ROOT / "configs/experiments/splits_v2.json")))["datasets"]
    out = []
    for ds, e in sp.items():
        for part in ("Train", "Val", "Test"):
            for c in e[part]:
                it = dict(man[(ds, c)]); it["split"] = part; it["anatomy"] = ANATOMY[ds]
                it["uid"] = f"{ds}__{c.replace('/', '~')}"
                out.append(it)
    return out


def one(it, n_pts):
    import probe_datasets as PD
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize
    from skimage.measure import marching_cubes
    from tree_reconstruct import keep_components
    from tree_graph import build_anchor_graph
    from graph_rep import encode_anchor_graph, extra_edge_bits
    from prep_treebank import anchor_features, build
    from gate_g1g2 import mesh_distance
    t0 = time.monotonic()
    a, sp, _ = PD.load(it)
    full_shape = a.shape
    m = PD.foreground(a, it["rule"]); del a
    c, lo = PD._crop(m, pad=8); del m
    mk = ndi.binary_fill_holes(keep_components(c))
    ein = ndi.distance_transform_edt(mk, sampling=sp)
    eout = ndi.distance_transform_edt(~mk, sampling=sp)
    skel = skeletonize(mk, method="lee").astype(bool)
    G = build_anchor_graph(skel, ein, sp, 1.0, 2.0)
    C, R = G["C"].astype(np.float64), G["R"].astype(np.float64)
    an = it["anatomy"]
    rep, _ = encode_anchor_graph(C, R / 2.0, G["E_all"], deg=DEG[an], rdeg=1, basis="bern", split_len_r=KAPPA.get(an))
    flat = [np.asarray(g, np.int64).reshape(-1, 2) for g in rep["junc"]]
    offs = np.cumsum([0] + [len(f) for f in flat]).astype(np.int64)
    F, centroid, scale = anchor_features(C, R)
    out = dict(
        uid=it["uid"], ds=it["ds"], anatomy=an, case=it["case"], subject=str(it["subject"]), split=it["split"],
        curve=rep["curve"].astype(np.float32), rprof=rep["rprof"].astype(np.float32),
        arity=rep["arity"], parent_idx=rep["parent_idx"], n_anchor=rep["n_anchor"],
        root_pos=rep["root_pos"], root_frame=rep["root_frame"], deg=np.int64(rep["deg"]), rdeg=np.int64(rep["rdeg"]),
        basis=rep["basis"], n_branch=np.int64(rep["n_branch"]),
        junc_flat=(np.concatenate(flat) if flat else np.zeros((0, 2), np.int64)), junc_off=offs,
        extra=rep["extra"], extra_bits=np.float64(extra_edge_bits(rep["n_branch"], len(rep["extra"]))),
        n_components=np.int64(rep["n_components"]), n_isolated=np.int64(rep["n_isolated"]), n_cuts=np.int64(rep["n_cuts"]),
        C=C.astype(np.float32), R=R.astype(np.float32), E_all=G["E_all"].astype(np.int32),
        F=F, centroid=centroid, scale=np.float32(scale),
        spacing=sp.astype(np.float32), voxel_mm=np.float32(np.mean(sp)), n_foreground=np.int64(mk.sum()),
        crop_lo=np.asarray(lo, np.int64), crop_shape=np.asarray(mk.shape, np.int64), full_shape=np.asarray(full_shape, np.int64),
        mask_bits=np.packbits(mk.ravel()))
    if it["split"] in ("Train", "Val"):
        sdf = (eout - ein).astype(np.float32)
        P, y, idx, wgt, off, rad = build(sdf, sp, C, R, n_pts)
        verts, faces, _, _ = marching_cubes(mk.astype(np.uint8), level=0.5, spacing=tuple(sp))
        dist = mesh_distance(verts.astype(np.float64), faces.astype(np.int64), P.astype(np.float64))
        inside = ndi.map_coordinates(mk.astype(np.float32), (P / sp).T, order=0, mode="nearest") > 0.5
        out.update(P=P, y=y, y_mesh=np.where(inside, -dist, dist).astype(np.float32),
                   idx=idx, wgt=wgt, off=off, rad=rad)
    out["sec"] = np.float32(time.monotonic() - t0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=1); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-points", type=int, default=60000)
    ap.add_argument("--only", default="", help="comma-separated uid, only process these (for small batch checks)")
    a = ap.parse_args()
    BANK.mkdir(parents=True, exist_ok=True)
    its = items()
    if a.only:
        keep = set(a.only.split(",")); its = [it for it in its if it["uid"] in keep]
    its = [it for i, it in enumerate(its) if i % a.shards == a.shard]
    for n, it in enumerate(its, 1):
        dst = BANK / f"{it['uid']}.npz"
        if dst.is_file():
            continue
        try:
            d = one(it, a.n_points)
            tmp = BANK / f"{it['uid']}.{os.getpid()}.tmp.npz"      # Use a process-specific file to avoid overwriting concurrent results for the same case
            np.savez_compressed(tmp, **d); tmp.replace(dst)
            fl = BANK / f"FAILED_{it['uid']}.txt"
            if fl.exists():
                fl.unlink()
            print(f"[{n}/{len(its)}] {it['uid']} {it['split']} branches {int(d['n_branch'])} anchors {len(d['C'])} "
                  f"{float(d['sec']):.0f}s", flush=True)
        except Exception:                                    # Record it, do not silently discard
            (BANK / f"FAILED_{it['uid']}.txt").write_text(traceback.format_exc())
            print(f"[{n}/{len(its)}] {it['uid']} FAILED", flush=True)


if __name__ == "__main__":
    main()
