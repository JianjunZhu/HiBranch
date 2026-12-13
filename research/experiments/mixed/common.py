"""Shared training: read representation bank, fixed-anchor symbol features, temperature-sampled weights by dataset."""
import json, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/spectral/scripts"))
sys.path.insert(0, str(ROOT / "experiments/mixed"))
from build_bank import ANATOMY, DEG, KAPPA, BANK            # noqa: E402

ANATS = sorted(set(ANATOMY.values()))                          # Anatomy ID is fixed in alphabetical order
SPLITS = Path(os.environ.get("HIBRANCH_SPLITS", ROOT / "configs/experiments/splits_v2.json"))
REP_KEYS = ("curve", "rprof", "arity", "parent_idx", "n_branch", "deg", "rdeg", "basis", "root_pos",
            "root_frame", "junc_flat", "junc_off", "extra", "extra_bits", "n_components")


def uids(split, datasets=None):
    sp = json.load(open(SPLITS))["datasets"]
    out = []
    for ds, e in sp.items():
        if datasets is None or ds in datasets:
            out += [(ds, f"{ds}__{c.replace('/', '~')}") for c in e[split]]
    return out


REP_SIDECAR = {"v1": None, "os2": "rep_os2",    # os2: short branch oversampling fit (EXPERIMENT_LOG §81.13), sidecar only swap curve / rprof
               "os2s": "rep_os2s",                # os2s: os2 + coronary / aorta / mesenteric reselection (d, kappa) (§81.14), sidecar with all characterization fields
               "os2s2": "rep_os2s2"}              # os2s2: os2s + airway (3, 20) (§81.15)


def load_rep(uid, rep="v1"):
    """Read only characterization fields (npz loaded lazily by member, supervision samples not included).

    `rep` explicitly passed in, saved to disk with checkpoints, no module-level switch (EVIDENCE 56: module state silently resets to default across import).
    """
    d = np.load(BANK / f"{uid}.npz")
    r = {k: d[k] for k in REP_KEYS}
    if REP_SIDECAR[rep] is not None:
        s = np.load(BANK / f"{uid}.{REP_SIDECAR[rep]}.npz")
        for k in REP_KEYS:                              # All fields in sidecar are governed by sidecar (os2 has only curve / rprof)
            if k in s.files:
                r[k] = s[k]
    r["rep_version"] = rep
    r["deg"], r["rdeg"], r["n_branch"] = int(r["deg"]), int(r["rdeg"]), int(r["n_branch"])
    r["basis"] = str(r["basis"]); r["ladder"] = None
    r["ds"], r["anatomy"], r["uid"] = str(d["ds"]), str(d["anatomy"]), uid
    return r


def junc_of(r):
    jf, jo = r["junc_flat"], r["junc_off"]
    return [[(int(b), int(e)) for b, e in jf[jo[i]:jo[i + 1]]] for i in range(len(jo) - 1)]


def anchor_features_canon(C, R, k=5):
    """7-dimensional anchor features extracted: normalized position 3 + log support radius 1 + local tangential 3.

    Same as prep_treebank.anchor_features, except tangential takes the first principal direction from SVD and fixes the symbol
    (The component with the largest absolute value takes a positive sign). The old implementation does not fix the sign; switching floating-point precision for the same set of anchors may cause the entire orientation to flip
    (The maximum difference (2.0) between measured prep_treebank and centreline_precision across the same tree indicates inconsistent protocol between training and evaluation inputs.
    """
    from scipy.spatial import cKDTree
    C = np.asarray(C, np.float64); R = np.asarray(R, np.float64)
    centroid = C.mean(0)
    scale = float(np.percentile(np.linalg.norm(C - centroid, axis=1), 95)) + 1e-6
    pos = (C - centroid) / scale
    kk = min(k, len(C))
    _, nn = cKDTree(C).query(C, k=kk)
    nn = np.asarray(nn).reshape(len(C), kk)
    nb = C[nn] - C[:, None, :]
    nb = nb - nb.mean(1, keepdims=True)
    tang = np.zeros_like(C)
    if kk > 1:
        _, _, vt = np.linalg.svd(nb, full_matrices=False)
        t = vt[:, 0, :]
        s = np.sign(t[np.arange(len(t)), np.abs(t).argmax(1)]); s[s == 0] = 1.0
        tang = t * s[:, None]
    return np.concatenate([pos, np.log(R[:, None] + 1e-6), tang], 1).astype(np.float32)


def dataset_weights(counts, temp=0.5):
    """Sample dataset by temperature: p(ds) ∝ n_ds^temp (§81.3 Pre-registered temp = 0.5)."""
    ks = sorted(counts)
    w = np.array([counts[k] ** temp for k in ks], np.float64)
    return ks, w / w.sum()


def support_mask(C, R, shape, sp):
    """Union of anchor supports spheres (radius R = K·r) on the voxel grid; query defined only here (query_patches follow the same rule t < 1)."""
    out = np.zeros(shape, bool)
    for c, r in zip(np.asarray(C, np.float64), np.asarray(R, np.float64)):
        lo = np.maximum(np.floor((c - r) / sp).astype(int), 0); hi = np.minimum(np.ceil((c + r) / sp).astype(int) + 1, shape)
        if (hi <= lo).any():
            continue
        zz, yy, xx = np.meshgrid(*[np.arange(lo[k], hi[k]) * sp[k] for k in range(3)], indexing="ij")
        out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= ((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) < r * r
    return out


def load_mask(d):
    shape = tuple(int(x) for x in d["crop_shape"])
    return np.unpackbits(d["mask_bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)
