#!/usr/bin/env python3
"""§82.42.87 VesselGPT generates sample → this project's evaluation mask (npz: bits / shape / spacing, same as g0_common.save_mask, readable by gen_eval measure).

This step is format adaptation for this project, not part of VesselGPT. Rendering (specified):
  - tree: deserialize pre-order array (after threshold) → official tree_functions.deserialize_pre_order_k(k=39); discard and count the extra tail (unconsumed part during deserialization).
  - central line + radius (this project explicitly renders the central line + radius protocol, same as B5 / cap arm): node = sphere center, draw frustum capsule between parent and child nodes
    (node_radius = mean(distance from B-spline 50 sample points on node cross-section to node center) (equivalent circular cross-section);
    Section degeneration (official sdf.sample_spline criterion: node vector mean ≈ 1) uses parent radius (as in official vessel3, inherits from previous section).
    → Lost non-circular cross-section information; official meshing (sdf/d3.vessel3's SDF + marching cubes) point-wise Python loop is infeasible on voxel grid, not used.
  - Physical scale: sample is in normalized units (root at origin), |coordinates| ≤ 1). mm / unit from this anatomy training sample (prep/samples.jsonl's mm_per_unit, r = 0)
    sample seed drawn from empirical distribution; voxel isotropic spacing = median of per-case minimum voxel spacing in the anatomy training set (aorta 1.5 mm, coronary 0.350 mm);
    Mesh = Capsule AABB expanded by 2 units. No component preservation (evaluation pipeline handles this).
"""
import argparse, json, random, sys, zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "third_party/vesselgpt"))
sys.path.insert(0, str(ROOT / "experiments/data_prep"))
from tree_functions import deserialize_pre_order_k          # noqa: E402
import probe_datasets as PD                                  # noqa: E402

SPACING = {"aorta": 1.5, "coronary": 0.34960938}


def node_radius(r36):
    from scipy.interpolate import splev
    t = np.array(r36[24:]); c = [np.array(r36[i * 8:(i * 8) + 8]) for i in range(3)]
    if np.abs(np.mean(t) - 1) < 1e-1:
        return None
    x, y, z = splev(np.linspace(0, 1, 50), (t, c, 3))
    return np.column_stack((x, y, z))


def tree_to_graph(tree):
    C, R, E = [], [], []
    st = [(tree, -1)]
    while st:
        node, par = st.pop()
        if node is None:
            continue
        p = np.array([node.data["x"], node.data["y"], node.data["z"]], float)
        S = node_radius(node.data["r"])
        r = float(np.linalg.norm(S - p, axis=1).mean()) if S is not None else (R[par] if par >= 0 else np.nan)
        i = len(C); C.append(p); R.append(r)
        if par >= 0:
            E.append((par, i))
        st.append((node.right, i)); st.append((node.left, i))
    R = np.array(R, float)
    if np.isnan(R).any():                                  # Root is degenerated and has no parent: take median of entire tree
        R[np.isnan(R)] = np.nanmedian(R) if np.isfinite(R).any() else 0.0
    return np.array(C).reshape(-1, 3), R, np.array(E, np.int64).reshape(-1, 2)


def convert(npy, an, mm_pool, seed, out_path):
    data = np.load(npy)
    tree, rest = deserialize_pre_order_k(list(data.flatten()), k=39)
    if tree is None:
        return dict(ok=False, err="empty tree")
    C, R, E = tree_to_graph(tree)
    mm = float(random.Random(seed).choice(mm_pool))
    sp = SPACING[an]; Cm = C * mm; Rm = np.abs(R) * mm
    lo = Cm.min(0) - Rm.max() - 2 * sp; hi = Cm.max(0) + Rm.max() + 2 * sp
    shape = tuple(int(x) for x in np.ceil((hi - lo) / sp) + 1)
    if np.prod(shape) > 1024 ** 3:
        return dict(ok=False, err=f"grid too large {shape}")
    P = PD.rasterise_capsules(Cm - lo, Rm, E, shape, np.array([sp] * 3))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez(tmp, bits=np.packbits(P.ravel()), shape=np.array(P.shape), spacing=np.array([sp] * 3), mm_per_unit=mm)
    tmp.replace(out_path)
    return dict(ok=True, n_nodes=len(C), leftover_slots=len(rest) // 39, mm_per_unit=mm, shape=list(shape), n_fg=int(P.sum()),
                radius_mm_median=float(np.median(Rm)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anat", required=True)
    ap.add_argument("--samples", required=True, help="output directory of vg_sample (including npy/)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = [json.loads(l) for l in open(ROOT / "outputs/gen6/ext/vesselgpt/prep/samples.jsonl")]
    pool = [r["mm_per_unit"][0] for r in R if r["anatomy"] == a.anat and r["status"] == "ok"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True); logf = open(out / "tomask.jsonl", "a")
    for f in sorted(Path(a.samples, "npy").glob("*.npy"), key=lambda p: int(p.stem)):
        seed = zlib.crc32(f"{a.anat}-{f.stem}".encode()) & 0x7FFFFFFF
        try:
            rec = convert(f, a.anat, pool, seed, out / f"{a.anat}-{f.stem}.npz")
        except Exception as e:                                       # noqa: BLE001
            rec = dict(ok=False, err=repr(e)[:200])
        rec.update(sample=f.stem, seed=seed); logf.write(json.dumps(rec) + "\n"); logf.flush(); print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
