"""§82.42.39 B4 DeepSDF / B8 OccNet Official Repository Public Arm: Partitioning, Test Hard Cutoff, Read Bank Mask, Mask → Grid.

Paths are provided by environment variables (the native and a6000 share the same script):
  OFF_BANK    Mixed bank directory (read-only)        Default ARBOR_BANK or work/mixed_bank_v1
  OFF_SPLITS  split file splits_v2.json  default <bank>/configs/experiments/splits_v2.json
  OFF_WORK Work directory (mesh, official format data, experiment directory)
The list is only retrieved from the partition file; any entry receiving a uid first passes through assert_not_test().
"""
import json, os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BANK = Path(os.environ.get("OFF_BANK", os.environ.get("ARBOR_BANK", "work/mixed_bank_v1")))
SPLITS = Path(os.environ.get("OFF_SPLITS", os.environ.get("HIBRANCH_SPLITS", HERE.parents[2] / "configs/experiments/splits_v2.json")))
WORK = Path(os.environ.get("OFF_WORK", "outputs/official/work")).resolve()


def split_pairs(split):
    if split not in ("Train", "Val"):
        raise SystemExit(f"Refusing to read split {split!r}: Only use Train / Val (do not read Test)")
    sp = json.load(open(SPLITS))["datasets"]
    return [(ds, f"{ds}__{c.replace('/', '~')}") for ds, e in sp.items() for c in e[split]]


def round_robin(split, n, skip=0):
    """Rotate by dataset (lex order), take k-th case, skip first skip, take n cases (for minibatch; follows same rule as deepsdf_global.train_ids)."""
    by = {}
    for ds, u in split_pairs(split):
        by.setdefault(ds, []).append(u)
    out, k = [], 0
    while len(out) < skip + n and k < max(len(v) for v in by.values()):
        for ds in sorted(by):
            if k < len(by[ds]) and len(out) < skip + n:
                out.append(by[ds][k])
        k += 1
    return out[skip:]


_TEST = None


def assert_not_test(ids):
    global _TEST
    if _TEST is None:
        sp = json.load(open(SPLITS))["datasets"]
        _TEST = {f"{ds}__{c.replace('/', '~')}" for ds, e in sp.items() for c in e["Test"]}
    bad = [u for u in ids if u in _TEST]
    if bad:
        raise SystemExit(f"Refuse to process case Test {len(bad)} cases: {bad[:3]}")
    return list(ids)


def read_uids(path):
    return assert_not_test([l.strip() for l in open(path) if l.strip()])


def load_mask(uid):
    """preprocessed mask in bank + spacing (same as experiments/mixed/common.load_mask)."""
    assert_not_test([uid])
    d = np.load(BANK / f"{uid}.npz")
    shape = tuple(int(x) for x in d["crop_shape"])
    m = np.unpackbits(d["mask_bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)
    return m, d["spacing"].astype(np.float64)


def mask_to_mesh(mask, sp):
    """mask → triangular mesh (physical mm; voxel center = index × spacing, per bank agreement).

    Extract the 0.5 isosurface of the binary mask with marching cubes. Pad by one zero voxel to close the surface at the boundary. Orient normals outward.
    method = "lorensen": skimage's default lewiner has 16 cases out of 160 cases exhibiting "4 faces sharing one edge" (trimesh flags as non-closed),
    While OccNet's official sample_mesh.py skips incomplete meshes and does not generate occupied points; Loresen fully closes all 160 cases (verified on 2026-10-11).
    This is a "step required for data swapping": both official preprocessing pipelines start from a mesh; in this project, the data is a mask.
    """
    from skimage.measure import marching_cubes
    v, f, _, _ = marching_cubes(np.pad(mask, 1).astype(np.float32), level=0.5, spacing=tuple(float(x) for x in sp),
                                   method="lorensen")
    v = v - np.asarray(sp, np.float64)[None]                       # Remove the voxel translation caused by border padding
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) < 0:   # Directed volume < 0 → face inward, flip
        f = f[:, ::-1]
    return v.astype(np.float64), np.ascontiguousarray(f).astype(np.int64)


def voxel_centers_mm(shape, sp, lo, hi):
    """C voxel center coordinates [lo, hi) in mm."""
    idx = np.arange(lo, hi, dtype=np.int64)
    ijk = np.stack(np.unravel_index(idx, shape), 1).astype(np.float64)
    return ijk * np.asarray(sp, np.float64)[None]
